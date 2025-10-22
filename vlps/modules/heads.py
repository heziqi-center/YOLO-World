"""Output heads for CMSR."""

from __future__ import annotations

from typing import Optional

import torch
from torch import nn


class LMHead(nn.Module):
    """Language modeling head with optional weight tying.

    Args:
        hidden_size: Dimension of the hidden representations.
        vocab_size: Size of the tokenizer vocabulary.
        bias: Whether to include bias terms.
        tied_embedding: Optional embedding layer to reuse weights from.
    """

    def __init__(
        self,
        hidden_size: int,
        vocab_size: int,
        bias: bool = True,
        tied_embedding: Optional[nn.Embedding] = None,
    ) -> None:
        super().__init__()
        self.linear = nn.Linear(hidden_size, vocab_size, bias=bias)
        if tied_embedding is not None:
            self.tie_weights(tied_embedding)

    def tie_weights(self, embedding: nn.Embedding) -> None:
        """Tie the LM head weights with the provided embedding."""

        self.linear.weight = embedding.weight

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        """Project hidden states to vocabulary logits."""

        return self.linear(hidden_states)


class ClsHead(nn.Module):
    """Classification head used for risk assessment."""

    def __init__(
        self, hidden_size: int, num_classes: int, dropout: float = 0.1
    ) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Dropout(dropout),
            nn.Linear(hidden_size, hidden_size),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_size, num_classes),
        )

    def forward(self, pooled: torch.Tensor) -> torch.Tensor:
        """Compute class logits from pooled features."""

        return self.net(pooled)


__all__ = ["LMHead", "ClsHead"]
