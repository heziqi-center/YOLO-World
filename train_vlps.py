"""Training script for the VLPS pipeline."""

from __future__ import annotations

import random
from dataclasses import dataclass
from typing import Dict, Iterable, List

import torch
from hydra import main
from omegaconf import DictConfig, OmegaConf
from torch import nn
from torch.utils.data import DataLoader, Dataset

from vlps.modules import CMSR, NRVE, SVLA, VGM


def set_seed(seed: int) -> None:
    random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


@dataclass
class Batch:
    images: torch.Tensor
    texts: List[str]
    gate: torch.Tensor
    cls: torch.Tensor


class RandomFireDataset(Dataset):
    """Synthetic dataset used for smoke tests of the training pipeline."""

    def __init__(self, cfg: DictConfig) -> None:
        self.length = cfg.train.steps_per_epoch * cfg.train.batch_size
        self.image_size = cfg.data.image_size
        self.num_classes = cfg.model.num_cls_classes

    def __len__(self) -> int:
        return self.length

    def __getitem__(self, idx: int) -> Dict:
        image = torch.randn(3, self.image_size, self.image_size)
        has_fire = torch.tensor(idx % 2, dtype=torch.float32)
        cls_label = torch.tensor(idx % self.num_classes, dtype=torch.long)
        text = "Wildfire detected near tower" if has_fire.item() > 0 else "Clear sky"
        return {"image": image, "text": text, "gate": has_fire, "cls": cls_label}


def collate_fn(batch: List[Dict]) -> Batch:
    images = torch.stack([item["image"] for item in batch])
    texts = [item["text"] for item in batch]
    gate = torch.stack([item["gate"] for item in batch])
    cls = torch.stack([item["cls"] for item in batch])
    return Batch(images=images, texts=texts, gate=gate, cls=cls)


def build_modules(cfg: DictConfig, device: torch.device) -> Dict[str, torch.nn.Module]:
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


def train_stage_a(modules: Dict[str, torch.nn.Module], loader: DataLoader, cfg: DictConfig, device: torch.device) -> None:
    vgm: VGM = modules["vgm"]
    vgm.train()
    optimizer = torch.optim.Adam(vgm.parameters(), lr=cfg.train.lr)
    criterion = nn.BCELoss()
    for epoch in range(cfg.train.epochs.A):
        for step, batch in enumerate(loader):
            images = batch.images.to(device)
            gate = batch.gate.to(device)
            feats = vgm.forward_features(images)
            logits = vgm.detect_logits(feats)
            scores = torch.sigmoid(logits).amax(dim=(1, 2, 3))
            loss = criterion(scores, gate)
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            if (step + 1) % cfg.runtime.log_interval == 0:
                print(f"[Stage A][Epoch {epoch}] step {step}: loss={loss.item():.4f}")


def train_stage_b(modules: Dict[str, torch.nn.Module], loader: DataLoader, cfg: DictConfig, device: torch.device) -> None:
    vgm: VGM = modules["vgm"]
    nrve: NRVE = modules["nrve"]
    svla: SVLA = modules["svla"]
    cmsr: CMSR = modules["cmsr"]
    for param in vgm.parameters():
        param.requires_grad = False
    params = list(nrve.parameters()) + list(svla.parameters()) + list(cmsr.parameters())
    optimizer = torch.optim.Adam(params, lr=cfg.train.lr)
    for epoch in range(cfg.train.epochs.B):
        for step, batch in enumerate(loader):
            images = batch.images.to(device)
            cls = batch.cls.to(device)
            tokenized = cmsr.tokenize(batch.texts)
            tokenized["labels"] = tokenized["input_ids"].clone()
            tokenized["cls_labels"] = cls
            tokenized = {k: v.to(device) for k, v in tokenized.items()}
            nrve_out = nrve(images)
            visual = svla(nrve_out.tokens, nrve_out.hw)
            outputs = cmsr(visual, tokenized)
            loss = sum(outputs.losses.values())
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            if (step + 1) % cfg.runtime.log_interval == 0:
                print(f"[Stage B][Epoch {epoch}] step {step}: loss={loss.item():.4f}")


def train_stage_c(modules: Dict[str, torch.nn.Module], loader: DataLoader, cfg: DictConfig, device: torch.device) -> None:
    vgm: VGM = modules["vgm"]
    nrve: NRVE = modules["nrve"]
    svla: SVLA = modules["svla"]
    cmsr: CMSR = modules["cmsr"]
    for param in vgm.parameters():
        param.requires_grad = True
    params = (
        list(vgm.parameters())
        + list(nrve.parameters())
        + list(svla.parameters())
        + list(cmsr.parameters())
    )
    optimizer = torch.optim.Adam(params, lr=cfg.train.lr_stage_c)
    criterion = nn.BCELoss()
    for epoch in range(cfg.train.epochs.C):
        for step, batch in enumerate(loader):
            images = batch.images.to(device)
            cls = batch.cls.to(device)
            gate = batch.gate.to(device)
            tokenized = cmsr.tokenize(batch.texts)
            tokenized["labels"] = tokenized["input_ids"].clone()
            tokenized["cls_labels"] = cls
            tokenized = {k: v.to(device) for k, v in tokenized.items()}
            nrve_out = nrve(images)
            visual = svla(nrve_out.tokens, nrve_out.hw)
            outputs = cmsr(visual, tokenized)
            feats = vgm.forward_features(images)
            logits = vgm.detect_logits(feats)
            scores = torch.sigmoid(logits).amax(dim=(1, 2, 3))
            det_loss = criterion(scores, gate)
            multi_loss = sum(outputs.losses.values())
            loss = multi_loss + cfg.train.lambda_det * det_loss
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            if (step + 1) % cfg.runtime.log_interval == 0:
                print(f"[Stage C][Epoch {epoch}] step {step}: loss={loss.item():.4f}")


@main(config_path="vlps/configs", config_name="vlps", version_base=None)
def run(cfg: DictConfig) -> None:
    print(OmegaConf.to_yaml(cfg))
    device = torch.device("cuda" if cfg.runtime.use_cuda and torch.cuda.is_available() else "cpu")
    set_seed(cfg.train.seed)
    modules = build_modules(cfg, device)
    dataset = RandomFireDataset(cfg)
    loader = DataLoader(
        dataset,
        batch_size=cfg.train.batch_size,
        shuffle=True,
        drop_last=True,
        collate_fn=collate_fn,
    )
    stages = [stage.upper() for stage in cfg.train.stages]
    if "A" in stages:
        train_stage_a(modules, loader, cfg, device)
    if "B" in stages:
        train_stage_b(modules, loader, cfg, device)
    if "C" in stages:
        train_stage_c(modules, loader, cfg, device)


if __name__ == "__main__":
    run()
