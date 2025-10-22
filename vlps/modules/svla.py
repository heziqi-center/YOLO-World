"""Semantic visual-language alignment module (SVLA)."""

from __future__ import annotations

from typing import Tuple

import torch
from einops import rearrange
from torch import nn

from .nrve import RMSNorm


class SVLA(nn.Module):
    """Project visual tokens into the language embedding space.

    Args:
        D: Dimension of the NRVE visual tokens.
        d_h: Hidden dimension of the projection MLP.
        d: Target language embedding dimension.
        beta: SwiGLU beta parameter.

    Shapes:
        * Input: ``z`` of shape ``(B, N, D)`` with token grid ``hw_tokens``.
        * Output: ``(B, N/4, d)`` after 2x2 grouping and projection.
    """

    def __init__(
        self, D: int, d_h: int = 2048, d: int = 1024, beta: float = 1.0
    ) -> None:
        super().__init__()
        self.norm = RMSNorm(D)
        self.proj1 = nn.Linear(4 * D, d_h * 2)
        self.beta = beta
        self.proj2 = nn.Linear(d_h, d)

    @staticmethod
    def group_2x2(z: torch.Tensor, hw_tokens: Tuple[int, int]) -> torch.Tensor:
        """Group tokens in 2x2 windows.

        Args:
            z: Tensor of shape ``(B, N, D)``.
            hw_tokens: Tuple ``(H_t, W_t)`` describing the token grid.

        Returns:
            Tensor of shape ``(B, N/4, 4D)``.
        """

        H_t, W_t = hw_tokens
        assert (H_t % 2 == 0) and (W_t % 2 == 0), "Token grid must be even"
        grid = rearrange(z, "b (h w) d -> b h w d", h=H_t, w=W_t)
        grouped = rearrange(
            grid,
            "b (ht r1) (wt r2) d -> b (ht wt) (r1 r2 d)",
            ht=H_t // 2,
            wt=W_t // 2,
            r1=2,
            r2=2,
        )
        return grouped

    def forward(self, z: torch.Tensor, hw_tokens: Tuple[int, int]) -> torch.Tensor:
        """Project grouped visual tokens.

        Args:
            z: Tensor ``(B, N, D)``.
            hw_tokens: Token grid dimensions ``(H_t, W_t)``.

        Returns:
            Tensor ``(B, N/4, d)`` aligned to the language space.
        """

        z = self.norm(z)
        grouped = self.group_2x2(z, hw_tokens)
        proj = self.proj1(grouped)
        x1, x2 = proj.chunk(2, dim=-1)
        fused = x1 * torch.sigmoid(self.beta * x2)
        return self.proj2(fused)


__all__ = ["SVLA"]
