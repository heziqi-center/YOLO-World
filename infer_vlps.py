"""Inference script for the VLPS pipeline."""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Dict

import numpy as np
import torch
from omegaconf import OmegaConf
from PIL import Image

from vlps.modules import CMSR, NRVE, SVLA, VGM


def load_image(path: Path, image_size: int) -> torch.Tensor:
    image = Image.open(path).convert("RGB").resize((image_size, image_size))
    array = np.array(image, dtype=np.float32) / 255.0
    tensor = torch.from_numpy(array).permute(2, 0, 1)
    return tensor.unsqueeze(0)


def build_modules(cfg, device: torch.device) -> Dict[str, torch.nn.Module]:
    vgm = VGM(cfg.model.yolo_backbone, tau_conf=cfg.model.tau_conf).to(device)
    nrve = NRVE(
        D=cfg.model.D,
        heads=cfg.model.heads,
        L1=cfg.model.L1,
        L2=cfg.model.L2,
        window_size_tokens=cfg.model.window_size_tokens,
        patch_size=cfg.model.patch_size,
        beta=cfg.model.beta,
    ).to(device)
    svla = SVLA(D=cfg.model.D, d_h=cfg.model.d_h, d=cfg.model.d, beta=cfg.model.beta).to(device)
    cmsr = CMSR(
        d=cfg.model.d,
        L=cfg.model.cmsr_L,
        heads=cfg.model.cmsr_heads,
        dropout=cfg.model.dropout,
        text_model_name=cfg.model.text_model_name,
        num_cls_classes=cfg.model.num_cls_classes,
        beta=cfg.model.beta,
    ).to(device)
    return {"vgm": vgm, "nrve": nrve, "svla": svla, "cmsr": cmsr}


def maybe_load_weights(modules: Dict[str, torch.nn.Module], weights: Path) -> None:
    if not weights.exists():
        print(f"[WARN] weights file {weights} does not exist; using random initialization")
        return
    checkpoint = torch.load(weights, map_location="cpu")
    for name, module in modules.items():
        if name in checkpoint:
            module.load_state_dict(checkpoint[name], strict=False)
            print(f"Loaded weights for {name} from checkpoint")


def decode_tokens(cmsr: CMSR, token_ids: torch.Tensor) -> str:
    tokenizer = getattr(cmsr, "tokenizer", None)
    if tokenizer is None:
        return "".join(str(int(t)) for t in token_ids)
    if hasattr(tokenizer, "decode"):
        try:
            return tokenizer.decode(token_ids.tolist())
        except Exception:
            pass
    if hasattr(tokenizer, "convert_ids_to_tokens"):
        return " ".join(tokenizer.convert_ids_to_tokens(token_ids.tolist()))
    return " ".join(str(int(t)) for t in token_ids)


def run_inference(args: argparse.Namespace) -> None:
    cfg = OmegaConf.load(args.cfg)
    device = torch.device("cuda" if torch.cuda.is_available() and not args.cpu else "cpu")
    modules = build_modules(cfg, device)
    if args.weights is not None:
        maybe_load_weights(modules, Path(args.weights))
    image_tensor = load_image(Path(args.image), cfg.data.image_size).to(device)
    vgm: VGM = modules["vgm"]
    keep, meta = vgm.pre_filter(image_tensor)
    if not keep:
        print("VGM gate rejected the sample: no fire/smoke detected.")
        return
    print(f"VGM gate passed. Max score: {meta['max_score'].item():.4f}")
    nrve: NRVE = modules["nrve"]
    svla: SVLA = modules["svla"]
    cmsr: CMSR = modules["cmsr"]
    nrve_out = nrve(image_tensor)
    visual_tokens = svla(nrve_out.tokens, nrve_out.hw)
    query = args.text or "Describe observed fire risks"
    tokenized = cmsr.tokenize([query])
    tokenized = {k: v.to(device) for k, v in tokenized.items()}
    outputs = cmsr(visual_tokens, tokenized)
    logits_cls = outputs.logits_cls.softmax(dim=-1)
    print("Risk classification probabilities:", logits_cls.squeeze(0).tolist())
    if outputs.logits_lm is not None:
        topk = torch.topk(outputs.logits_lm[:, -1, :], k=args.topk, dim=-1)
        for score, idx in zip(topk.values[0], topk.indices[0]):
            decoded = decode_tokens(cmsr, torch.tensor([idx]))
            print(f"Top token: {decoded} (logit={score.item():.4f})")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="VLPS inference")
    parser.add_argument("--cfg", type=str, default="vlps/configs/vlps.yaml")
    parser.add_argument("--image", type=str, required=True)
    parser.add_argument("--weights", type=str, default=None)
    parser.add_argument("--text", type=str, default=None)
    parser.add_argument("--topk", type=int, default=5)
    parser.add_argument("--cpu", action="store_true")
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    run_inference(args)
