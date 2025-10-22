"""Convolutional block attention module used in VGM."""

from __future__ import annotations

from typing import Final

import torch
from torch import nn


class CBAM(nn.Module):
    """Implementation of the Convolutional Block Attention Module (CBAM).

    Args:
        c: Number of input/output channels.
        reduction: Reduction factor for the channel attention MLP.
        spatial_kernel: Kernel size of the spatial attention convolution.

    Shapes:
        * Input: ``(B, C, H, W)``
        * Output: ``(B, C, H, W)``
    """

    def __init__(self, c: int, reduction: int = 16, spatial_kernel: int = 7) -> None:
        super().__init__()
        reduced: Final = max(1, c // reduction)
        self.mlp = nn.Sequential(
            nn.Linear(c, reduced),
            nn.ReLU(inplace=True),
            nn.Linear(reduced, c),
        )
        self.spatial = nn.Conv2d(
            2, 1, kernel_size=spatial_kernel, padding=spatial_kernel // 2
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Apply channel and spatial attention.

        Args:
            x: Tensor with shape ``(B, C, H, W)``.

        Returns:
            Attention-refined tensor with the same shape as the input.
        """

        b, c, _, _ = x.shape
        avg = x.mean(dim=(2, 3))
        mx = x.amax(dim=(2, 3))
        ch = torch.sigmoid(self.mlp(avg) + self.mlp(mx)).view(b, c, 1, 1)
        x = x * ch
        pooled = torch.cat(
            [x.mean(dim=1, keepdim=True), x.max(dim=1, keepdim=True).values], dim=1
        )
        spatial_attn = torch.sigmoid(self.spatial(pooled))
        return x * spatial_attn


__all__ = ["CBAM"]
