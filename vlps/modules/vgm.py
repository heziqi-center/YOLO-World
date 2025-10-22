"""Visual gating module (VGM) built on top of a YOLO-style backbone."""

from __future__ import annotations

from typing import Dict, List, Optional, Tuple

import torch
from torch import nn

from .cbam import CBAM


class ConvBNAct(nn.Module):
    """Convolution followed by batch normalization and SiLU activation."""

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        kernel_size: int,
        stride: int = 1,
        padding: Optional[int] = None,
    ) -> None:
        super().__init__()
        padding = padding if padding is not None else kernel_size // 2
        self.conv = nn.Conv2d(
            in_channels,
            out_channels,
            kernel_size=kernel_size,
            stride=stride,
            padding=padding,
            bias=False,
        )
        self.bn = nn.BatchNorm2d(out_channels)
        self.act = nn.SiLU(inplace=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.act(self.bn(self.conv(x)))


class ResidualBlock(nn.Module):
    """Simplified residual block used in the backbone."""

    def __init__(self, channels: int) -> None:
        super().__init__()
        self.conv1 = ConvBNAct(channels, channels, kernel_size=1)
        self.conv2 = ConvBNAct(channels, channels, kernel_size=3)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x + self.conv2(self.conv1(x))


class Stage(nn.Module):
    """Backbone stage consisting of down-sampling and residual blocks."""

    def __init__(self, in_channels: int, out_channels: int, depth: int) -> None:
        super().__init__()
        blocks: List[nn.Module] = [
            ConvBNAct(in_channels, out_channels, kernel_size=3, stride=2)
        ]
        blocks.extend(ResidualBlock(out_channels) for _ in range(depth))
        self.layers = nn.Sequential(*blocks)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.layers(x)


class SimpleYOLOBackbone(nn.Module):
    """Lightweight YOLO-style backbone producing C3/C4/C5 feature maps."""

    def __init__(
        self,
        in_channels: int = 3,
        channels: Tuple[int, int, int, int] = (32, 64, 128, 256),
        depths: Tuple[int, int, int] = (1, 2, 1),
    ) -> None:
        super().__init__()
        c2, c3, c4, c5 = channels
        d3, d4, d5 = depths
        self.stem = ConvBNAct(in_channels, c2, kernel_size=3, stride=2)
        self.stage3 = Stage(c2, c3, d3)
        self.stage4 = Stage(c3, c4, d4)
        self.stage5 = Stage(c4, c5, d5)

    def forward(self, x: torch.Tensor) -> Dict[str, torch.Tensor]:
        x = self.stem(x)
        c3 = self.stage3(x)
        c4 = self.stage4(c3)
        c5 = self.stage5(c4)
        return {"C3": c3, "C4": c4, "C5": c5}


class VGM(nn.Module):
    """Visual gating module using a YOLO-style backbone with CBAM attention."""

    def __init__(
        self,
        yolo_backbone_cfg: Optional[Dict] = None,
        tau_conf: float = 0.15,
    ) -> None:
        super().__init__()
        yolo_backbone_cfg = yolo_backbone_cfg or {}
        channels = yolo_backbone_cfg.get("channels", (32, 64, 128, 256))
        depths = yolo_backbone_cfg.get("depths", (1, 2, 1))
        in_channels = yolo_backbone_cfg.get("in_channels", 3)
        self.backbone = SimpleYOLOBackbone(
            in_channels=in_channels, channels=channels, depths=depths
        )
        c3, c4, c5 = channels[1:]
        self.cbam_c3 = CBAM(c3)
        self.cbam_c4 = CBAM(c4)
        self.cbam_c5 = CBAM(c5)
        self.head = nn.Sequential(
            ConvBNAct(c5, c5, kernel_size=3),
            nn.Conv2d(c5, 1, kernel_size=1, bias=True),
        )
        # initialize bias for low confidence on empty inputs
        nn.init.constant_(self.head[-1].bias, -6.0)
        self.tau_conf = tau_conf
        self.stride = 16

    def forward_features(self, x: torch.Tensor) -> Dict[str, torch.Tensor]:
        """Extract features from the backbone with CBAM attention.

        Args:
            x: Tensor with shape ``(B, 3, H, W)``.

        Returns:
            Dictionary containing refined feature maps ``C3``, ``C4`` and ``C5``.
        """

        features = self.backbone(x)
        features["C3"] = self.cbam_c3(features["C3"])
        features["C4"] = self.cbam_c4(features["C4"])
        features["C5"] = self.cbam_c5(features["C5"])
        return features

    def detect_logits(self, features: Dict[str, torch.Tensor]) -> torch.Tensor:
        """Compute detection logits from the deepest feature map."""

        return self.head(features["C5"])

    def pre_filter(self, x: torch.Tensor) -> Tuple[bool, Optional[Dict[str, torch.Tensor]]]:
        """Run the confidence gate and decide whether to keep the sample.

        Args:
            x: Tensor with shape ``(B, 3, H, W)``.

        Returns:
            Tuple ``(keep, meta)`` where ``keep`` indicates whether the sample
            should proceed to NRVE/SVLA/CMSR and ``meta`` optionally contains
            candidate bounding boxes and scores.
        """

        assert x.dim() == 4 and x.size(0) == 1, "pre_filter expects a single image"
        self.eval()
        with torch.no_grad():
            features = self.forward_features(x)
            logits = self.detect_logits(features)
            scores = torch.sigmoid(logits).flatten(start_dim=1)
            s_max = scores.max().item()
            keep = bool(s_max > self.tau_conf)
            meta: Optional[Dict[str, torch.Tensor]] = None
            if keep:
                topk = min(5, scores.shape[1])
                vals, idxs = torch.topk(scores, k=topk, dim=1)
                boxes: List[torch.Tensor] = []
                B, _, Hf, Wf = logits.shape
                for batch_idx in range(B):
                    coords = []
                    for linear_idx in idxs[batch_idx]:
                        linear_idx = int(linear_idx)
                        y = linear_idx // Wf
                        x_coord = linear_idx % Wf
                        x1 = x_coord * self.stride
                        y1 = y * self.stride
                        x2 = (x_coord + 1) * self.stride
                        y2 = (y + 1) * self.stride
                        coords.append([x1, y1, x2, y2])
                    boxes.append(torch.tensor(coords, device=vals.device, dtype=torch.float32))
                meta = {
                    "scores": vals.cpu(),
                    "boxes": [b.cpu() for b in boxes],
                    "max_score": torch.tensor([s_max], dtype=torch.float32),
                }
            return keep, meta


__all__ = ["VGM"]
