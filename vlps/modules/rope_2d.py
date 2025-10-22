"""Two-dimensional rotary position embedding utilities."""

from __future__ import annotations

from typing import Optional, Tuple

import torch


def _reshape_for_rope(x: torch.Tensor) -> torch.Tensor:
    """Reshape the last dimension into complex pairs for rotation."""

    x_even = x[..., ::2]
    x_odd = x[..., 1::2]
    return torch.stack((-x_odd, x_even), dim=-1)


def apply_rotary(
    x: torch.Tensor, sin: torch.Tensor, cos: torch.Tensor
) -> torch.Tensor:
    """Apply rotary embeddings to a tensor of shape ``(..., dim)``."""

    sin = sin.unsqueeze(-1)
    cos = cos.unsqueeze(-1)
    x_reshaped = torch.stack((x[..., ::2], x[..., 1::2]), dim=-1)
    rotated = x_reshaped * cos + _reshape_for_rope(x) * sin
    return rotated.flatten(-2)


def apply_2d_rope(
    q: torch.Tensor,
    k: torch.Tensor,
    coords_hw: Tuple[int, int],
    base: int = 10000,
    rotary_dim: Optional[int] = None,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Apply 2D rotary embeddings to query and key tensors.

    Args:
        q: Query tensor of shape ``(B, num_heads, N, d_head)``.
        k: Key tensor of shape ``(B, num_heads, N, d_head)``.
        coords_hw: Tuple ``(H_t, W_t)`` with token grid dimensions.
        base: Base frequency for rotary embeddings.
        rotary_dim: Optional rotary dimension, defaults to ``d_head``.

    Returns:
        Tuple of rotated ``(q, k)`` tensors.
    """

    B, num_heads, N, d_head = q.shape
    rotary_dim = rotary_dim or d_head
    rotary_dim = min(rotary_dim, d_head)
    rotary_dim = (rotary_dim // 4) * 4
    if rotary_dim == 0:
        return q, k

    H_t, W_t = coords_hw
    assert H_t * W_t == N, "Token grid mismatch"

    device = q.device
    half_dim = rotary_dim // 2
    quarter_dim = half_dim // 2
    if quarter_dim == 0:
        return q, k
    freq_seq = torch.arange(quarter_dim, device=device).float()
    inv_freq = 1.0 / (base ** (freq_seq / max(1.0, float(quarter_dim))))

    y_coords = torch.arange(H_t, device=device)
    x_coords = torch.arange(W_t, device=device)
    grid_y = torch.repeat_interleave(y_coords, W_t)
    grid_x = x_coords.repeat(H_t)

    sin_x = torch.sin(grid_x[:, None] * inv_freq)
    cos_x = torch.cos(grid_x[:, None] * inv_freq)
    sin_y = torch.sin(grid_y[:, None] * inv_freq)
    cos_y = torch.cos(grid_y[:, None] * inv_freq)

    def _apply(x: torch.Tensor) -> torch.Tensor:
        x_rope = x[..., :rotary_dim]
        x_remain = x[..., rotary_dim:]
        x_x, x_y = x_rope.split(half_dim, dim=-1)
        x_x = apply_rotary(x_x, sin_x, cos_x)
        x_y = apply_rotary(x_y, sin_y, cos_y)
        rotated = torch.cat((x_x, x_y), dim=-1)
        return torch.cat((rotated, x_remain), dim=-1)

    return _apply(q), _apply(k)


__all__ = ["apply_2d_rope"]
