"""Native resolution visual encoder (NRVE)."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional, Tuple

import torch
from einops import rearrange
from torch import nn

from .attention import (
    SparseGlobalAttention,
    WindowAttention,
    build_sparse_mask,
    build_window_mask,
)


class RMSNorm(nn.Module):
    """Root mean square layer normalization."""

    def __init__(self, dim: int, eps: float = 1e-6) -> None:
        super().__init__()
        self.scale = nn.Parameter(torch.ones(dim))
        self.eps = eps

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        norm = torch.rsqrt(x.pow(2).mean(dim=-1, keepdim=True) + self.eps)
        return x * norm * self.scale


class SwiGLUFFN(nn.Module):
    """Feed-forward network with SwiGLU activation."""

    def __init__(self, dim: int, hidden_dim: int, beta: float = 1.0) -> None:
        super().__init__()
        self.beta = beta
        self.fc1 = nn.Linear(dim, hidden_dim * 2)
        self.fc2 = nn.Linear(hidden_dim, dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x_proj = self.fc1(x)
        x1, x2 = x_proj.chunk(2, dim=-1)
        x = x1 * torch.sigmoid(self.beta * x2)
        return self.fc2(x)


@dataclass
class NRVEOutput:
    """Container for NRVE forward output."""

    tokens: torch.Tensor
    hw: Tuple[int, int]


class NRVELayer(nn.Module):
    """A transformer layer used in NRVE."""

    def __init__(
        self,
        dim: int,
        num_heads: int,
        hidden_dim: int,
        attn_module: nn.Module,
        beta: float = 1.0,
    ) -> None:
        super().__init__()
        self.norm1 = RMSNorm(dim)
        self.attn = attn_module
        self.norm2 = RMSNorm(dim)
        self.ffn = SwiGLUFFN(dim, hidden_dim, beta=beta)

    def forward(
        self,
        x: torch.Tensor,
        hw: Tuple[int, int],
        mask: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        residual = x
        x = self.norm1(x)
        x = self.attn(x, hw, mask=mask)
        x = residual + x
        residual = x
        x = self.norm2(x)
        x = self.ffn(x)
        return residual + x


class PatchEmbed(nn.Module):
    """Image to token embedding."""

    def __init__(self, in_chans: int = 3, embed_dim: int = 768, patch_size: int = 16) -> None:
        super().__init__()
        self.patch_size = patch_size
        self.proj = nn.Conv2d(
            in_chans, embed_dim, kernel_size=patch_size, stride=patch_size
        )

    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, Tuple[int, int]]:
        x = self.proj(x)
        B, C, H, W = x.shape
        tokens = rearrange(x, "b c h w -> b (h w) c")
        return tokens, (H, W)


class NRVE(nn.Module):
    """FastViT-style native resolution visual encoder.

    Args:
        D: Embedding dimension of the visual tokens.
        heads: Number of attention heads.
        L1: Number of local window attention layers.
        L2: Number of sparse global attention layers.
        window_size_tokens: Window size for local attention measured in tokens.
        patch_size: Patch size for patch embedding.
        beta: SwiGLU beta parameter.
    """

    def __init__(
        self,
        D: int = 768,
        heads: int = 8,
        L1: int = 4,
        L2: int = 2,
        window_size_tokens: int = 8,
        patch_size: int = 16,
        beta: float = 1.0,
    ) -> None:
        super().__init__()
        self.patch_embed = PatchEmbed(embed_dim=D, patch_size=patch_size)
        hidden_dim = D * 4
        self.window_size = window_size_tokens
        self.local_layers = nn.ModuleList(
            [
                NRVELayer(
                    D,
                    heads,
                    hidden_dim,
                    WindowAttention(
                        D, heads, window_size_tokens, rotary_dim=D // heads
                    ),
                    beta=beta,
                )
                for _ in range(L1)
            ]
        )
        self.global_layers = nn.ModuleList(
            [
                NRVELayer(
                    D,
                    heads,
                    hidden_dim,
                    SparseGlobalAttention(D, heads, rotary_dim=D // heads),
                    beta=beta,
                )
                for _ in range(L2)
            ]
        )

    def forward(self, x: torch.Tensor) -> NRVEOutput:
        """Encode an image into visual tokens.

        Args:
            x: Tensor with shape ``(B, 3, H, W)``.

        Returns:
            ``NRVEOutput`` containing the tokens ``(B, N, D)`` and the token
            grid size ``(H_t, W_t)``.
        """

        tokens, hw = self.patch_embed(x)
        H_t, W_t = hw
        window_mask = build_window_mask(H_t, W_t, self.window_size, tokens.device)
        sparse_mask = build_sparse_mask(H_t, W_t, device=tokens.device)
        for layer in self.local_layers:
            tokens = layer(tokens, hw, mask=window_mask)
        for layer in self.global_layers:
            tokens = layer(tokens, hw, mask=sparse_mask)
        return NRVEOutput(tokens=tokens, hw=hw)


__all__ = ["NRVE", "NRVEOutput", "RMSNorm", "SwiGLUFFN"]
