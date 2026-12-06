from __future__ import annotations

import argparse
import json
import random
import sys
import time
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import h5py
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Subset
from torchvision import models, transforms as T

from src.dataset import Imagenet100, Imagenet100XZK
from src.model import NormalizedModel


IMAGENET_RGB_MEAN = [0.485, 0.456, 0.406]
IMAGENET_RGB_STD = [0.229, 0.224, 0.225]


def seed_everything(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def load_xzk_stats(h5_dir: Path, mode: str):
    stats_path = h5_dir / "xzk_stats.json"
    if stats_path.exists():
        with open(stats_path, encoding="utf-8") as f:
            data = json.load(f)
        mean = list(data["mean"])
        std = list(data["std"])
    else:
        with h5py.File(h5_dir / "train_xzk.h5", "r") as f:
            mean = f.attrs["mean"].tolist()
            std = f.attrs["std"].tolist()
    if mode == "kkk":
        return [mean[2]] * 3, [std[2]] * 3
    return mean, std


def build_datasets(mode: str, data_dir: Path, h5_dir: Path, max_samples: int | None):
    if mode == "rgb":
        train_tf = T.Compose([
            T.Resize(256),
            T.CenterCrop(224),
            T.RandomHorizontalFlip(p=0.5),
            T.RandomCrop(224, padding=28, padding_mode="reflect"),
            T.ToTensor(),
            T.RandomErasing(p=0.25, scale=(0.02, 0.20), value=0),
        ])
        val_tf = T.Compose([
            T.Resize(256),
            T.CenterCrop(224),
            T.ToTensor(),
        ])
        train_ds = Imagenet100(data_dir, split="train", transform=train_tf)
        val_ds = Imagenet100(data_dir, split="validation", transform=val_tf)
        mean, std = IMAGENET_RGB_MEAN, IMAGENET_RGB_STD
    else:
        train_tf = T.Compose([
            T.RandomHorizontalFlip(p=0.5),
            T.RandomCrop(224, padding=28, padding_mode="reflect"),
            T.RandomErasing(p=0.25, scale=(0.02, 0.20), value=0),
        ])
        train_ds = Imagenet100XZK(h5_dir / "train_xzk.h5", mode=mode, transform=train_tf)
        val_ds = Imagenet100XZK(h5_dir / "validation_xzk.h5", mode=mode, transform=None)
        mean, std = load_xzk_stats(h5_dir, mode)

    if max_samples is not None:
        train_ds = Subset(train_ds, range(min(len(train_ds), max_samples)))
        val_ds = Subset(val_ds, range(min(len(val_ds), max_samples)))

    return train_ds, val_ds, mean, std


def apply_cutmix(x: torch.Tensor, y: torch.Tensor, alpha: float = 1.0):
    b, _, h, w = x.shape
    lam = float(np.random.beta(alpha, alpha))
    perm = torch.randperm(b, device=x.device)

    cut_rat = float(np.sqrt(1.0 - lam))
    cut_w = int(w * cut_rat)
    cut_h = int(h * cut_rat)

    cx = random.randint(0, w - 1)
    cy = random.randint(0, h - 1)

    x1 = max(cx - cut_w // 2, 0)
    y1 = max(cy - cut_h // 2, 0)
    x2 = min(cx + cut_w // 2, w)
    y2 = min(cy + cut_h // 2, h)

    x_mixed = x.clone()
    x_mixed[:, :, y1:y2, x1:x2] = x[perm, :, y1:y2, x1:x2]
    lam_adj = 1.0 - ((x2 - x1) * (y2 - y1) / float(w * h))
    return x_mixed, y, y[perm], lam_adj


@torch.no_grad()
def evaluate(model: nn.Module, loader: DataLoader, criterion: nn.Module, device: torch.device):
    model.eval()
    total_loss = 0.0
    correct = 0
    total = 0
    for x, y in loader:
        x = x.to(device, non_blocking=True)
        y = y.to(device, non_blocking=True)
        logits = model(x)
        loss = criterion(logits, y)
        total_loss += float(loss.item()) * y.size(0)
        correct += int((logits.argmax(dim=1) == y).sum().item())
        total += int(y.size(0))
    return total_loss / max(total, 1), correct / max(total, 1)


def main():
    exp_dir = Path(__file__).resolve().parent
    parser = argparse.ArgumentParser(description="Train ResNet-50 on ImageNet-100 (RGB / XZK / KKK)")
    parser.add_argument("--mode", type=str, required=True, choices=["rgb", "xzk", "kkk"])
    parser.add_argument("--data-dir", type=Path, default=exp_dir / "imagenet100")
    parser.add_argument("--h5-dir", type=Path, default=exp_dir / "preprocessed_images")
    parser.add_argument("--out-dir", type=Path, default=exp_dir / "checkpoints")
    parser.add_argument("--results-dir", type=Path, default=None)
    parser.add_argument("--epochs", type=int, default=100)
    parser.add_argument("--warmup-epochs", type=int, default=5)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--weight-decay", type=float, default=1e-2)
    parser.add_argument("--label-smoothing", type=float, default=0.1)
    parser.add_argument("--cutmix-prob", type=float, default=0.5)
    parser.add_argument("--cutmix-alpha", type=float, default=1.0)
    parser.add_argument("--num-workers", type=int, default=6)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--no-amp", action="store_true")
    parser.add_argument("--max-samples", type=int, default=None)
    args = parser.parse_args()

    seed_everything(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    use_amp = (device.type == "cuda") and (not args.no_amp)

    run_dir = args.out_dir / args.mode
    run_dir.mkdir(parents=True, exist_ok=True)
    res_dir = args.results_dir if args.results_dir is not None else run_dir
    res_dir.mkdir(parents=True, exist_ok=True)

    train_ds, val_ds, mean, std = build_datasets(args.mode, args.data_dir, args.h5_dir, args.max_samples)
    print(
        f"[{args.mode}] ResNet-50 | device={device}, amp={use_amp}, "
        f"train={len(train_ds)}, val={len(val_ds)}, "
        f"label_smoothing={args.label_smoothing}, cutmix_p={args.cutmix_prob}, warmup={args.warmup_epochs}",
        flush=True,
    )
    print(f"[{args.mode}] mean={[round(v, 4) for v in mean]}, std={[round(v, 4) for v in std]}", flush=True)

    loader_kwargs = dict(
        batch_size=args.batch_size,
        num_workers=args.num_workers,
        pin_memory=(device.type == "cuda"),
        persistent_workers=(args.num_workers > 0),
    )
    train_loader = DataLoader(train_ds, shuffle=True, **loader_kwargs)
    val_loader = DataLoader(val_ds, shuffle=False, **loader_kwargs)

    backbone = models.resnet50(weights=None, num_classes=100)
    model = NormalizedModel(backbone, mean=mean, std=std).to(device)

    train_criterion = nn.CrossEntropyLoss(label_smoothing=args.label_smoothing)
    val_criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=args.lr,
        weight_decay=args.weight_decay,
    )

    warmup_ep = min(args.warmup_epochs, max(args.epochs - 1, 0))
    if warmup_ep > 0:
        warmup_sched = torch.optim.lr_scheduler.LinearLR(
            optimizer, start_factor=0.1, end_factor=1.0, total_iters=warmup_ep
        )
        cosine_sched = torch.optim.lr_scheduler.CosineAnnealingLR(
            optimizer, T_max=max(args.epochs - warmup_ep, 1)
        )
        scheduler = torch.optim.lr_scheduler.SequentialLR(
            optimizer, schedulers=[warmup_sched, cosine_sched], milestones=[warmup_ep]
        )
    else:
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs)

    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)

    best_val_acc = -1.0
    history = []

    for epoch in range(1, args.epochs + 1):
        t0 = time.perf_counter()
        model.train()
        tr_loss_sum = 0.0
        tr_correct = 0
        tr_total = 0

        for x, y in train_loader:
            x = x.to(device, non_blocking=True)
            y = y.to(device, non_blocking=True)
            optimizer.zero_grad(set_to_none=True)

            use_cm = (args.cutmix_prob > 0.0) and (x.size(0) > 1) and (random.random() < args.cutmix_prob)
            if use_cm:
                x, y_a, y_b, lam = apply_cutmix(x, y, alpha=args.cutmix_alpha)

            with torch.amp.autocast(device_type=device.type, enabled=use_amp):
                logits = model(x)
                if use_cm:
                    loss = lam * train_criterion(logits, y_a) + (1.0 - lam) * train_criterion(logits, y_b)
                else:
                    loss = train_criterion(logits, y)

            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()

            tr_loss_sum += float(loss.item()) * y.size(0)
            preds = logits.argmax(dim=1)
            if use_cm:
                tr_correct += float(lam * (preds == y_a).sum().item() + (1.0 - lam) * (preds == y_b).sum().item())
            else:
                tr_correct += int((preds == y).sum().item())
            tr_total += int(y.size(0))

        scheduler.step()
        tr_loss = tr_loss_sum / max(tr_total, 1)
        tr_acc = tr_correct / max(tr_total, 1)
        val_loss, val_acc = evaluate(model, val_loader, val_criterion, device)
        dt = time.perf_counter() - t0

        row = {
            "epoch": epoch,
            "lr": float(optimizer.param_groups[0]["lr"]),
            "train_loss": tr_loss,
            "train_acc": tr_acc,
            "val_loss": val_loss,
            "val_acc": val_acc,
            "time_s": round(dt, 2),
        }
        history.append(row)
        print(
            f"Epoch {epoch:03d}/{args.epochs} | lr={row['lr']:.6f} | "
            f"train loss={tr_loss:.4f} acc={tr_acc*100:.2f}% | "
            f"val loss={val_loss:.4f} acc={val_acc*100:.2f}% | {dt:.1f}s",
            flush=True,
        )

        ckpt = {
            "arch": "resnet50",
            "mode": args.mode,
            "epoch": epoch,
            "val_acc": val_acc,
            "mean": mean,
            "std": std,
            "model_state_dict": model.state_dict(),
            "config": {k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()},
        }
        torch.save(ckpt, run_dir / "last.pt")
        if val_acc > best_val_acc:
            best_val_acc = val_acc
            torch.save(ckpt, run_dir / "best.pt")

    with open(res_dir / "history.json", "w", encoding="utf-8") as f:
        json.dump(history, f, indent=2)

    ep = [h["epoch"] for h in history]
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5), constrained_layout=True)
    fig.suptitle(f"ResNet-50 Training Curves ({args.mode})", fontsize=13)

    ax1.plot(ep, [h["train_loss"] for h in history], label="Train Loss", linewidth=2.0)
    ax1.plot(ep, [h["val_loss"] for h in history], label="Val Loss", linewidth=2.0)
    ax1.set_xlabel("Epoch")
    ax1.set_ylabel("Loss")
    ax1.set_title("Loss")
    ax1.grid(True, linestyle=":", alpha=0.6)
    ax1.legend(loc="best")

    ax2.plot(ep, [h["train_acc"] * 100.0 for h in history], label="Train Acc", linewidth=2.0)
    ax2.plot(ep, [h["val_acc"] * 100.0 for h in history], label="Val Acc", linewidth=2.0)
    ax2.set_xlabel("Epoch")
    ax2.set_ylabel("Accuracy (%)")
    ax2.set_title("Accuracy")
    ax2.grid(True, linestyle=":", alpha=0.6)
    ax2.legend(loc="best")

    fig.savefig(res_dir / "train_curves.png", dpi=150)
    plt.close(fig)

    print(
        f"[{args.mode}] Done. Best val acc = {best_val_acc*100:.2f}% -> "
        f"weights: {run_dir / 'best.pt'} | logs: {res_dir}",
        flush=True,
    )


if __name__ == "__main__":
    main()
