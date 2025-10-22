"""Cross-modal semantic reasoning (CMSR) module."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Iterable, List, Optional, Tuple, Union

import torch
from torch import nn
from transformers import (
    AutoConfig,
    AutoModel,
    AutoTokenizer,
    BertConfig,
    BertModel,
)

from .heads import ClsHead, LMHead
from .losses import classification_loss, language_modeling_loss, aggregate_losses
from .nrve import RMSNorm, SwiGLUFFN


class _FallbackTokenizer:
    """Minimal whitespace tokenizer used when HuggingFace tokenizers are unavailable."""

    def __init__(self) -> None:
        self.vocab: Dict[str, int] = {"[PAD]": 0, "[UNK]": 1}

    def __call__(self, text: List[str], padding: bool = True, return_tensors: str = "pt") -> Dict[str, torch.Tensor]:
        tokenized: List[List[int]] = []
        max_len = 0
        for sentence in text:
            tokens = sentence.split()
            ids = []
            for tok in tokens:
                if tok not in self.vocab:
                    self.vocab[tok] = len(self.vocab)
                ids.append(self.vocab[tok])
            if not ids:
                ids = [1]
            tokenized.append(ids)
            max_len = max(max_len, len(ids))
        padded = []
        attention = []
        for ids in tokenized:
            pad_len = max_len - len(ids)
            padded.append(ids + [0] * pad_len)
            attention.append([1] * len(ids) + [0] * pad_len)
        input_ids = torch.tensor(padded, dtype=torch.long)
        attention_mask = torch.tensor(attention, dtype=torch.long)
        return {"input_ids": input_ids, "attention_mask": attention_mask}

    @property
    def vocab_size(self) -> int:
        return len(self.vocab)


class BiCrossAttention(nn.Module):
    """Bidirectional cross-modal attention."""

    def __init__(self, dim: int, heads: int = 8, dropout: float = 0.1) -> None:
        super().__init__()
        self.dim = dim
        self.heads = heads
        self.scale = (dim // heads) ** -0.5
        self.q_v = nn.Linear(dim, dim)
        self.k_v = nn.Linear(dim, dim)
        self.v_v = nn.Linear(dim, dim)
        self.q_l = nn.Linear(dim, dim)
        self.k_l = nn.Linear(dim, dim)
        self.v_l = nn.Linear(dim, dim)
        self.out = nn.Linear(dim, dim)
        self.dropout = nn.Dropout(dropout)

    def _reshape(self, x: torch.Tensor) -> torch.Tensor:
        B, N, D = x.shape
        x = x.view(B, N, self.heads, D // self.heads)
        return x.permute(0, 2, 1, 3)

    def _merge(self, x: torch.Tensor) -> torch.Tensor:
        B, H, N, D = x.shape
        x = x.permute(0, 2, 1, 3).reshape(B, N, H * D)
        return x

    def forward(self, V: torch.Tensor, T: torch.Tensor) -> torch.Tensor:
        q_v = self._reshape(self.q_v(V))
        k_v = self._reshape(self.k_v(V))
        v_v = self._reshape(self.v_v(V))
        q_l = self._reshape(self.q_l(T))
        k_l = self._reshape(self.k_l(T))
        v_l = self._reshape(self.v_l(T))

        attn_v2l = torch.softmax(
            (q_v @ k_l.transpose(-2, -1)) * self.scale, dim=-1
        ) @ v_l
        attn_l2v = torch.softmax(
            (q_l @ k_v.transpose(-2, -1)) * self.scale, dim=-1
        ) @ v_v
        attn_v2l = self._merge(attn_v2l)
        attn_l2v = self._merge(attn_l2v)
        fused = torch.cat([attn_v2l, attn_l2v], dim=1)
        fused = self.out(fused)
        return self.dropout(fused)


class TransformerLayer(nn.Module):
    """Transformer layer with RMSNorm and SwiGLU."""

    def __init__(self, dim: int, heads: int, dropout: float, beta: float = 1.0) -> None:
        super().__init__()
        self.norm1 = RMSNorm(dim)
        self.attn = nn.MultiheadAttention(dim, heads, dropout=dropout, batch_first=True)
        self.norm2 = RMSNorm(dim)
        self.ffn = SwiGLUFFN(dim, dim * 4, beta=beta)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor, attn_mask: Optional[torch.Tensor] = None) -> torch.Tensor:
        residual = x
        x_norm = self.norm1(x)
        attn, _ = self.attn(x_norm, x_norm, x_norm, attn_mask=attn_mask)
        x = residual + self.dropout(attn)
        residual = x
        x = self.norm2(x)
        x = residual + self.dropout(self.ffn(x))
        return x


@dataclass
class CMSROutput:
    """Container with CMSR outputs."""

    H: torch.Tensor
    logits_lm: Optional[torch.Tensor]
    logits_cls: Optional[torch.Tensor]
    losses: Dict[str, torch.Tensor]


class CMSR(nn.Module):
    """Cross-modal semantic reasoning network."""

    def __init__(
        self,
        d: int = 1024,
        L: int = 6,
        heads: int = 8,
        dropout: float = 0.1,
        text_model_name: Optional[str] = "bert-base-uncased",
        tie_word_embeddings: bool = False,
        num_cls_classes: int = 2,
        beta: float = 1.0,
    ) -> None:
        super().__init__()
        self.d = d
        self.tie_word_embeddings = tie_word_embeddings
        self.beta = beta
        self.text_model, self.tokenizer = self._build_text_backbone(text_model_name)
        text_hidden = self.text_model.config.hidden_size
        self.text_proj = nn.Linear(text_hidden, d) if text_hidden != d else nn.Identity()
        vocab_size = self.tokenizer.vocab_size if hasattr(self.tokenizer, "vocab_size") else self.text_model.config.vocab_size
        self.lm_head = LMHead(d, vocab_size)
        if tie_word_embeddings and hasattr(self.text_model, "get_input_embeddings"):
            self.lm_head.tie_weights(self.text_model.get_input_embeddings())
        self.cls_head = ClsHead(d, num_cls_classes, dropout=dropout)
        self.bi_attn = BiCrossAttention(d, heads=heads, dropout=dropout)
        self.layers = nn.ModuleList(
            [TransformerLayer(d, heads=heads, dropout=dropout, beta=beta) for _ in range(L)]
        )
        self.final_norm = RMSNorm(d)

    def _build_text_backbone(
        self, text_model_name: Optional[str]
    ) -> Tuple[nn.Module, Union[AutoTokenizer, _FallbackTokenizer]]:
        if text_model_name is None:
            config = BertConfig(hidden_size=self.d, num_hidden_layers=2, num_attention_heads=4, intermediate_size=self.d * 4)
            model = BertModel(config)
            tokenizer = _FallbackTokenizer()
            tokenizer.vocab_size  # initialize
            return model, tokenizer
        try:
            config = AutoConfig.from_pretrained(text_model_name)
            model = AutoModel.from_config(config)
            tokenizer = AutoTokenizer.from_pretrained(text_model_name)
            return model, tokenizer
        except Exception:
            config = BertConfig(hidden_size=self.d, num_hidden_layers=2, num_attention_heads=4, intermediate_size=self.d * 4)
            model = BertModel(config)
            tokenizer = _FallbackTokenizer()
            tokenizer.vocab_size
            return model, tokenizer

    def tokenize(self, texts: List[str]) -> Dict[str, torch.Tensor]:
        if hasattr(self.tokenizer, "__call__"):
            try:
                outputs = self.tokenizer(texts, padding=True, return_tensors="pt")
            except TypeError:
                outputs = self.tokenizer(text=texts, padding=True, return_tensors="pt")
        else:
            outputs = self.tokenizer(texts)
        return outputs

    def forward(
        self, V: torch.Tensor, input_text: Union[List[str], Dict[str, torch.Tensor]]
    ) -> CMSROutput:
        if isinstance(input_text, dict):
            tokenized = input_text
            texts = [""] * V.size(0)
        else:
            texts = input_text
            tokenized = self.tokenize(texts)
        device = V.device
        tokenized = {k: v.to(device) for k, v in tokenized.items()}
        self.text_model.to(device)
        text_outputs = self.text_model(**tokenized)
        text_tokens = text_outputs.last_hidden_state
        text_tokens = self.text_proj(text_tokens)
        combined = torch.cat([V, text_tokens], dim=1)
        cross = self.bi_attn(V, text_tokens)
        combined = combined + cross
        attn_mask = None
        for layer in self.layers:
            combined = layer(combined, attn_mask=attn_mask)
        H = self.final_norm(combined)
        n_visual = V.size(1)
        visual_tokens = H[:, :n_visual]
        text_hidden = H[:, n_visual:]
        logits_lm = self.lm_head(text_hidden)
        pooled = visual_tokens.mean(dim=1)
        logits_cls = self.cls_head(pooled)
        loss_lm = (
            language_modeling_loss(logits_lm, tokenized["labels"])
            if "labels" in tokenized
            else None
        )
        loss_cls = (
            classification_loss(logits_cls, tokenized["cls_labels"])
            if "cls_labels" in tokenized
            else None
        )
        losses = aggregate_losses(loss_lm=loss_lm, loss_cls=loss_cls)
        return CMSROutput(H=H, logits_lm=logits_lm, logits_cls=logits_cls, losses=losses)


__all__ = ["CMSR", "CMSROutput"]
