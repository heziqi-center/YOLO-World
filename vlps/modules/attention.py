"""Attention building blocks for NRVE and CMSR modules."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable, Optional, Tuple

import torch
from torch import nn
from torch.nn import functional as F

from .rope_2d import apply_2d_rope


def build_window_mask(
    grid_h: int, grid_w: int, window_size: int, device: Optional[torch.device] = None
) -> torch.Tensor:
    """Build a block-diagonal attention mask for local window attention.

    Args:
        grid_h: Number of tokens along the height dimension.
        grid_w: Number of tokens along the width dimension.
        window_size: Window edge length measured in tokens.
        device: Optional device for the returned tensor.

    Returns:
        A tensor with shape ``(1, 1, N, N)`` containing ``0`` in allowed
        locations and ``-inf`` elsewhere, where ``N = grid_h * grid_w``.
    """

    total = grid_h * grid_w
    mask = torch.full((total, total), float("-inf"), device=device)
    for h in range(0, grid_h, window_size):
        for w in range(0, grid_w, window_size):
            indices = []
            for dh in range(window_size):
                for dw in range(window_size):
                    if h + dh < grid_h and w + dw < grid_w:
                        idx = (h + dh) * grid_w + (w + dw)
                        indices.append(idx)
            if not indices:
                continue
            ind_tensor = torch.tensor(indices, dtype=torch.long, device=device)
            mask[ind_tensor[:, None], ind_tensor[None, :]] = 0.0
    return mask.view(1, 1, total, total)


def build_sparse_mask(
    grid_h: int,
    grid_w: int,
    stride_windows: int = 2,
    pattern: str = "rowcol",
    device: Optional[torch.device] = None,
) -> torch.Tensor:
    """Build a sparse global attention mask for long-range interactions.

    Args:
        grid_h: Token grid height.
        grid_w: Token grid width.
        stride_windows: Stride controlling the sparsity of the pattern.
        pattern: Either ``"rowcol"`` or ``"diagonal"``.
        device: Device of the returned tensor.

    Returns:
        Tensor shaped ``(1, 1, N, N)`` with additive mask values.
    """

    assert pattern in {"rowcol", "diagonal"}, "Unsupported sparsity pattern"
    total = grid_h * grid_w
    mask = torch.full((total, total), float("-inf"), device=device)
    rows = torch.arange(grid_h, device=device)
    cols = torch.arange(grid_w, device=device)
    grid_y = torch.repeat_interleave(rows, grid_w)
    grid_x = cols.repeat(grid_h)
    for idx in range(total):
        row = grid_y[idx]
        col = grid_x[idx]
        if pattern == "rowcol":
            allow = (grid_y // stride_windows == row // stride_windows) |
            (grid_x // stride_windows == col // stride_windows)
        else:  # diagonal
            main = (grid_y - grid_x) // stride_windows
            anti = (grid_y + grid_x) // stride_windows
            allow = (main == (row - col) // stride_windows) | (
                anti == (row + col) // stride_windows
            )
        allowed_indices = allow.nonzero(as_tuple=False).squeeze(-1)
        mask[idx, allowed_indices] = 0.0
    return mask.view(1, 1, total, total)


@dataclass
class AttentionOutput:
    """Container for attention outputs."""

    values: torch.Tensor


class _BaseAttention(nn.Module):
    """Common utilities for attention layers."""

    def __init__(
        self,
        dim: int,
        num_heads: int,
        attn_drop: float = 0.0,
        proj_drop: float = 0.0,
    ) -> None:
        super().__init__()
        assert dim % num_heads == 0, "dim must be divisible by num_heads"
        self.dim = dim
        self.num_heads = num_heads
        self.head_dim = dim // num_heads
        self.scale = self.head_dim ** -0.5
        self.attn_drop = nn.Dropout(attn_drop)
        self.proj = nn.Linear(dim, dim)
        self.proj_drop = nn.Dropout(proj_drop)

    def _finalize(self, attn: torch.Tensor, v: torch.Tensor) -> torch.Tensor:
        out = attn @ v
        out = out.transpose(1, 2).reshape(attn.size(0), -1, self.dim)
        out = self.proj(out)
        return self.proj_drop(out)


class WindowAttention(_BaseAttention):
    """Multi-head attention restricted to local windows."""

    def __init__(
        self,
        dim: int,
        num_heads: int,
        window_size: int,
        qkv_bias: bool = True,
        attn_drop: float = 0.0,
        proj_drop: float = 0.0,
        base: int = 10000,
        rotary_dim: Optional[int] = None,
    ) -> None:
        super().__init__(dim, num_heads, attn_drop, proj_drop)
        self.window_size = window_size
        self.qkv = nn.Linear(dim, dim * 3, bias=qkv_bias)
        self.base = base
        self.rotary_dim = rotary_dim

    def forward(
        self,
        x: torch.Tensor,
        hw: Tuple[int, int],
        mask: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """Apply windowed attention.

        Args:
            x: Tensor of shape ``(B, N, D)``.
            hw: Tuple of spatial token dimensions ``(H_t, W_t)``.
            mask: Optional additive mask ``(1, 1, N, N)``.

        Returns:
            Tensor of shape ``(B, N, D)``.
        """

        B, N, _ = x.shape
        qkv = self.qkv(x).reshape(B, N, 3, self.num_heads, self.head_dim)
        qkv = qkv.permute(2, 0, 3, 1, 4)
        q, k, v = qkv[0], qkv[1], qkv[2]
        q, k = apply_2d_rope(q, k, hw, base=self.base, rotary_dim=self.rotary_dim)
        attn = (q @ k.transpose(-2, -1)) * self.scale
        if mask is not None:
            attn = attn + mask
        attn = F.softmax(attn, dim=-1)
        attn = self.attn_drop(attn)
        return self._finalize(attn, v)


class SparseGlobalAttention(_BaseAttention):
    """Sparse attention across distant windows."""

    def __init__(
        self,
        dim: int,
        num_heads: int,
        qkv_bias: bool = True,
        attn_drop: float = 0.0,
        proj_drop: float = 0.0,
        base: int = 10000,
        rotary_dim: Optional[int] = None,
    ) -> None:
        super().__init__(dim, num_heads, attn_drop, proj_drop)
        self.qkv = nn.Linear(dim, dim * 3, bias=qkv_bias)
        self.base = base
        self.rotary_dim = rotary_dim

    def forward(
        self,
        x: torch.Tensor,
        hw: Tuple[int, int],
        mask: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """Apply sparse global attention.

        Args:
            x: Tensor of shape ``(B, N, D)``.
            hw: Spatial token dimensions.
            mask: Optional additive mask ``(1, 1, N, N)``.

        Returns:
            Tensor of shape ``(B, N, D)``.
        """

        B, N, _ = x.shape
        qkv = self.qkv(x).reshape(B, N, 3, self.num_heads, self.head_dim)
        qkv = qkv.permute(2, 0, 3, 1, 4)
        q, k, v = qkv[0], qkv[1], qkv[2]
        q, k = apply_2d_rope(q, k, hw, base=self.base, rotary_dim=self.rotary_dim)
        attn = (q @ k.transpose(-2, -1)) * self.scale
        if mask is not None:
            attn = attn + mask
        attn = F.softmax(attn, dim=-1)
        attn = self.attn_drop(attn)
        return self._finalize(attn, v)


__all__ = [
    "AttentionOutput",
    "WindowAttention",
    "SparseGlobalAttention",
    "build_window_mask",
    "build_sparse_mask",
]
