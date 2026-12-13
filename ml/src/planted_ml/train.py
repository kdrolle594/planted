"""Fine-tune a timm backbone on a manifest, resuming from run_dir/last.pt after a disconnect.

Free Colab/Kaggle GPUs drop sessions, so every epoch ends with a full checkpoint
(weights, optimizer, scheduler, every RNG) written atomically. Calling train()
again with the same run_dir picks up where it stopped and reaches the same
weights an uninterrupted run would have.
"""

import math
import os
import random
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from torch.utils.data import DataLoader

from planted_ml.config import ModelConfig
from planted_ml.dataset import ManifestDataset, class_weights
from planted_ml.manifest import ManifestRow
from planted_ml.model import create_model
from planted_ml.preprocess import eval_tensor, train_transform


class _EvalTransform:
    """Picklable wrapper around eval_tensor (DataLoader workers pickle the dataset)."""

    def __init__(self, cfg: ModelConfig):
        self.cfg = cfg

    def __call__(self, img: Image.Image) -> torch.Tensor:
        return eval_tensor(img, self.cfg)


def _warmup_cosine(steps_per_epoch: int, total_steps: int):
    warmup = steps_per_epoch

    def factor(step: int) -> float:
        if step < warmup:
            return (step + 1) / warmup
        span = max(1, total_steps - warmup)
        progress = min(1.0, (step - warmup) / span)
        return 0.5 * (1.0 + math.cos(math.pi * progress))

    return factor


def _seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def _rng_state(generator: torch.Generator) -> dict:
    state = {
        "python": random.getstate(),
        "numpy": np.random.get_state(),
        "torch": torch.get_rng_state(),
        "loader": generator.get_state(),
    }
    if torch.cuda.is_available():
        state["cuda"] = torch.cuda.get_rng_state_all()
    return state


def _restore_rng(state: dict, generator: torch.Generator) -> None:
    random.setstate(state["python"])
    np.random.set_state(state["numpy"])
    torch.set_rng_state(state["torch"])
    generator.set_state(state["loader"])
    if "cuda" in state and torch.cuda.is_available():
        torch.cuda.set_rng_state_all(state["cuda"])


def _atomic_save(obj: dict, path: Path) -> None:
    tmp = path.with_name(path.name + ".tmp")
    torch.save(obj, tmp)
    os.replace(tmp, path)


def _evaluate(model: torch.nn.Module, loader: DataLoader, device: str) -> float:
    model.eval()
    correct = total = 0
    with torch.no_grad():
        for x, y in loader:
            x, y = x.to(device), y.to(device)
            pred = model(x).argmax(dim=1)
            correct += (pred == y).sum().item()
            total += y.numel()
    return correct / total


def train(
    cfg: ModelConfig,
    rows: list[ManifestRow],
    labels: list[str],
    backbone: str,
    run_dir: Path,
    pretrained: bool = True,
    device: str | None = None,
    max_epochs: int | None = None,
    manifest_sha256: str | None = None,
    allow_manifest_change: bool = False,
) -> Path:
    """Train on split=="train" rows, validate on split=="val"; return run_dir/"best.pt".

    manifest_sha256 (the manifest file's SHA-256) is stored in every checkpoint. Resuming with a
    different one is refused unless allow_manifest_change: a rebuilt manifest can move photos
    between splits, so val or test photos could leak into training halfway through a run.
    """
    run_dir = Path(run_dir)
    device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    cuda = device.startswith("cuda")
    last_path = run_dir / "last.pt"
    best_path = run_dir / "best.pt"

    train_rows = [r for r in rows if r.split == "train"]
    val_rows = [r for r in rows if r.split == "val"]
    if not val_rows:
        raise ValueError("no val rows in the manifest: train() needs a val split")
    labels = list(labels)

    resume = None
    if last_path.exists():
        resume = torch.load(last_path, map_location="cpu", weights_only=False)
        if resume["labels"] != labels:
            raise ValueError(
                f"labels differ from the checkpoint in {run_dir}: a new manifest needs a new run dir"
            )
        if resume["backbone"] != backbone:
            raise ValueError(
                f"backbone {backbone!r} differs from the checkpoint's {resume['backbone']!r} "
                f"in {run_dir}: use a new run dir"
            )
        old_sha = resume.get("manifest_sha256")
        if old_sha and manifest_sha256 and old_sha != manifest_sha256 and not allow_manifest_change:
            raise ValueError(
                f"the manifest has changed since this run started in {run_dir} (SHA-256 "
                f"{old_sha[:12]}... then, {manifest_sha256[:12]}... now). A rebuilt manifest can move "
                "photos between train, val and test. Start a new run (a new RUN name), or pass "
                "--allow-manifest-change to continue anyway"
            )
        if resume["epoch"] >= cfg.epochs:
            return best_path

    _seed_everything(cfg.seed)
    generator = torch.Generator()
    generator.manual_seed(cfg.seed)

    workers = 2 if cuda else 0
    train_ds = ManifestDataset(train_rows, labels, train_transform(cfg))
    val_ds = ManifestDataset(val_rows, labels, _EvalTransform(cfg))
    train_loader = DataLoader(
        train_ds,
        batch_size=cfg.batch_size,
        shuffle=True,
        generator=generator,
        num_workers=workers,
        pin_memory=cuda,
        # A trailing batch of 1 breaks BatchNorm in train mode.
        drop_last=len(train_ds) >= cfg.batch_size,
    )
    val_loader = DataLoader(
        val_ds, batch_size=cfg.batch_size, shuffle=False, num_workers=workers, pin_memory=cuda
    )

    model = create_model(backbone, len(labels), pretrained).to(device)
    criterion = torch.nn.CrossEntropyLoss(weight=class_weights(rows, labels).to(device))
    optimizer = torch.optim.AdamW(model.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay)
    steps_per_epoch = len(train_loader)
    scheduler = torch.optim.lr_scheduler.LambdaLR(
        optimizer, _warmup_cosine(steps_per_epoch, steps_per_epoch * cfg.epochs)
    )
    scaler = torch.amp.GradScaler("cuda", enabled=cuda)

    start_epoch = 0
    best_val_top1 = -1.0
    if resume is not None:
        model.load_state_dict(resume["model_state"])
        optimizer.load_state_dict(resume["optimizer_state"])
        scheduler.load_state_dict(resume["scheduler_state"])
        if "scaler_state" in resume:
            scaler.load_state_dict(resume["scaler_state"])
        _restore_rng(resume["rng_state"], generator)
        start_epoch = resume["epoch"]
        best_val_top1 = resume["best_val_top1"]

    stop_at = cfg.epochs if max_epochs is None else min(cfg.epochs, max_epochs)
    run_dir.mkdir(parents=True, exist_ok=True)
    sources = sorted({r.source for r in train_rows})

    for epoch in range(start_epoch + 1, stop_at + 1):
        model.train()
        loss_sum = 0.0
        seen = 0
        for x, y in train_loader:
            x = x.to(device, non_blocking=cuda)
            y = y.to(device, non_blocking=cuda)
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast("cuda", enabled=cuda):
                loss = criterion(model(x), y)
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
            scheduler.step()
            loss_sum += loss.item() * y.size(0)
            seen += y.size(0)

        val_top1 = _evaluate(model, val_loader, device)
        improved = val_top1 > best_val_top1
        if improved:
            best_val_top1 = val_top1
        print(
            f"epoch {epoch}/{cfg.epochs}  train loss {loss_sum / max(1, seen):.4f}  "
            f"val top-1 {val_top1:.3f}",
            flush=True,
        )

        ckpt = {
            "model_state": model.state_dict(),
            "optimizer_state": optimizer.state_dict(),
            "scheduler_state": scheduler.state_dict(),
            "scaler_state": scaler.state_dict(),
            "rng_state": _rng_state(generator),
            "epoch": epoch,
            "labels": labels,
            "backbone": backbone,
            "config_name": cfg.name,
            "input_size": cfg.input_size,
            "best_val_top1": best_val_top1,
            "sources": sources,
            "manifest_sha256": manifest_sha256,
        }
        if improved:
            _atomic_save(ckpt, best_path)
        _atomic_save(ckpt, last_path)

    return best_path


def load_checkpoint(path: Path, device: str = "cpu") -> tuple[torch.nn.Module, dict]:
    """Rebuild the model from a checkpoint written by train(); returns (model in eval mode, metadata)."""
    # weights_only=False: the checkpoint is our own file and holds RNG states (python objects).
    meta = torch.load(path, map_location=device, weights_only=False)
    model = create_model(meta["backbone"], len(meta["labels"]), pretrained=False)
    model.load_state_dict(meta["model_state"])
    return model.to(device).eval(), meta
