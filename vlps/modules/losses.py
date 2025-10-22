"""Loss helpers for VLPS training."""

from __future__ import annotations

from typing import Dict, Optional

import torch
from torch.nn import functional as F


def language_modeling_loss(
    logits: torch.Tensor, labels: torch.Tensor, ignore_index: int = -100
) -> torch.Tensor:
    """Compute cross-entropy language modeling loss."""

    vocab = logits.size(-1)
    loss = F.cross_entropy(
        logits.reshape(-1, vocab), labels.reshape(-1), ignore_index=ignore_index
    )
    return loss


def classification_loss(
    logits: torch.Tensor, labels: torch.Tensor, reduction: str = "mean"
) -> torch.Tensor:
    """Compute classification loss supporting multi-label targets."""

    if labels.dtype.is_floating_point:
        return F.binary_cross_entropy_with_logits(logits, labels, reduction=reduction)
    return F.cross_entropy(logits, labels.long(), reduction=reduction)


def alignment_loss(
    visual: torch.Tensor, text: torch.Tensor, temperature: float = 0.07
) -> torch.Tensor:
    """Compute a symmetric contrastive alignment loss."""

    visual = F.normalize(visual, dim=-1)
    text = F.normalize(text, dim=-1)
    logits = visual @ text.transpose(-2, -1) / temperature
    targets = torch.arange(visual.size(0), device=visual.device)
    loss_v = F.cross_entropy(logits, targets)
    loss_t = F.cross_entropy(logits.transpose(-2, -1), targets)
    return 0.5 * (loss_v + loss_t)


def aggregate_losses(**kwargs: Optional[torch.Tensor]) -> Dict[str, torch.Tensor]:
    """Filter and aggregate losses into a dictionary."""

    return {name: loss for name, loss in kwargs.items() if loss is not None}


__all__ = [
    "language_modeling_loss",
    "classification_loss",
    "alignment_loss",
    "aggregate_losses",
]
