"""Unit tests validating tensor shapes and VLPS components."""

from __future__ import annotations

import pytest

torch = pytest.importorskip("torch")

from vlps.modules import CMSR, NRVE, SVLA, VGM
from vlps.modules.rope_2d import apply_2d_rope


def test_vgm_gate_rejects_low_confidence() -> None:
    vgm = VGM({"channels": (16, 32, 64, 128)}, tau_conf=0.15)
    image = torch.zeros(1, 3, 256, 256)
    keep, meta = vgm.pre_filter(image)
    assert keep is False
    assert meta is None


def test_nrve_output_shapes() -> None:
    nrve = NRVE(D=64, heads=4, L1=1, L2=1, window_size_tokens=4, patch_size=16)
    x = torch.randn(2, 3, 128, 128)
    out = nrve(x)
    expected_tokens = (128 // 16) * (128 // 16)
    assert out.tokens.shape == (2, expected_tokens, 64)
    assert out.hw == (128 // 16, 128 // 16)


def test_apply_2d_rope_shape_preserved() -> None:
    q = torch.randn(2, 4, 64, 32)
    k = torch.randn_like(q)
    q_rot, k_rot = apply_2d_rope(q, k, (8, 8))
    assert q_rot.shape == q.shape
    assert k_rot.shape == k.shape


def test_svla_grouping() -> None:
    svla = SVLA(D=64, d_h=128, d=32)
    tokens = torch.randn(2, 64, 64)
    hw = (8, 8)
    projected = svla(tokens, hw)
    assert projected.shape == (2, 16, 32)


def test_cmsr_forward_shapes_and_losses() -> None:
    cmsr = CMSR(d=64, L=2, heads=4, dropout=0.1, text_model_name=None, num_cls_classes=3)
    visual = torch.randn(2, 16, 64)
    texts = ["fire near tower", "normal condition"]
    tokenized = cmsr.tokenize(texts)
    tokenized["labels"] = tokenized["input_ids"].clone()
    tokenized["cls_labels"] = torch.tensor([1, 2])
    outputs = cmsr(visual, tokenized)
    assert outputs.H.shape[0] == 2
    assert outputs.logits_lm.shape[:2] == tokenized["input_ids"].shape[:2]
    assert outputs.logits_cls.shape == (2, 3)
    assert "loss_lm" in outputs.losses
    assert "loss_cls" in outputs.losses


def test_end_to_end_pipeline() -> None:
    vgm = VGM({"channels": (16, 32, 64, 128)}, tau_conf=0.05)
    nrve = NRVE(D=64, heads=4, L1=1, L2=1, window_size_tokens=4, patch_size=16)
    svla = SVLA(D=64, d_h=128, d=64)
    cmsr = CMSR(d=64, L=2, heads=4, dropout=0.1, text_model_name=None, num_cls_classes=3)
    # force the gate to keep the sample
    vgm.head[-1].bias.data.fill_(6.0)
    image = torch.randn(1, 3, 256, 256)
    keep, meta = vgm.pre_filter(image)
    assert keep is True
    nrve_out = nrve(image)
    visual = svla(nrve_out.tokens, nrve_out.hw)
    tokenized = cmsr.tokenize(["assess fire risk"])
    tokenized["labels"] = tokenized["input_ids"].clone()
    tokenized["cls_labels"] = torch.tensor([1])
    outputs = cmsr(visual, tokenized)
    loss = sum(outputs.losses.values())
    assert torch.isfinite(loss)
