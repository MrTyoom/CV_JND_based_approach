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
from torchvision import transforms as T
from torch.utils.data import DataLoader, Subset

from src.dataset import Imagenet100, Imagenet100XZK
from src.model import NormalizedModel, ResNet34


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


def build_datasets(mode: str, data_dir: Path, h5_dir: Path, max_samples: int | None, use_norm: bool = True):
    if mode == "rgb":
        train_tf = T.Compose([
            T.Resize((224, 224)),
            T.RandomHorizontalFlip(p=0.5),
            T.ToTensor(),
        ])
        val_tf = T.Compose([
            T.Resize((224, 224)),
            T.ToTensor(),
        ])
        train_ds = Imagenet100(data_dir, split="train", transform=train_tf)
        val_ds = Imagenet100(data_dir, split="validation", transform=val_tf)
        mean, std = (IMAGENET_RGB_MEAN, IMAGENET_RGB_STD) if use_norm else ([0.0, 0.0, 0.0], [1.0, 1.0, 1.0])
    else:
        train_tf = T.RandomHorizontalFlip(p=0.5)
        train_ds = Imagenet100XZK(h5_dir / "train_xzk.h5", mode=mode, transform=train_tf)
        val_ds = Imagenet100XZK(h5_dir / "validation_xzk.h5", mode=mode, transform=None)
        if use_norm:
            mean, std = load_xzk_stats(h5_dir, mode)
        else:
            mean, std = [0.0, 0.0, 0.0], [1.0, 1.0, 1.0]

    if max_samples is not None:
        train_ds = Subset(train_ds, range(min(len(train_ds), max_samples)))
        val_ds = Subset(val_ds, range(min(len(val_ds), max_samples)))

    return train_ds, val_ds, mean, std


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
    parser = argparse.ArgumentParser(description="Train ResNet-34 on ImageNet-100 (RGB / XZK / KKK)")
    parser.add_argument("--mode", type=str, required=True, choices=["rgb", "xzk", "kkk"])
    parser.add_argument("--data-dir", type=Path, default=exp_dir / "imagenet100")
    parser.add_argument("--h5-dir", type=Path, default=exp_dir / "preprocessed_images")
    parser.add_argument("--out-dir", type=Path, default=exp_dir / "checkpoints")
    parser.add_argument("--epochs", type=int, default=100)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--weight-decay", type=float, default=1e-2)
    parser.add_argument("--num-workers", type=int, default=4)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--no-norm", action="store_true")
    parser.add_argument("--no-amp", action="store_true")
    parser.add_argument("--max-samples", type=int, default=None)
    args = parser.parse_args()

    seed_everything(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    use_amp = (device.type == "cuda") and (not args.no_amp)
    use_norm = not args.no_norm

    run_name = args.mode if args.mode == "rgb" else f"{args.mode}_{'norm' if use_norm else 'raw'}"
    run_dir = args.out_dir / run_name
    run_dir.mkdir(parents=True, exist_ok=True)

    train_ds, val_ds, mean, std = build_datasets(
        args.mode, args.data_dir, args.h5_dir, args.max_samples, use_norm=use_norm
    )
    print(f"[{run_name}] device={device}, amp={use_amp}, norm={use_norm}, train={len(train_ds)}, val={len(val_ds)}")
    print(f"[{run_name}] mean={[round(v, 4) for v in mean]}, std={[round(v, 4) for v in std]}")

    loader_kwargs = dict(
        batch_size=args.batch_size,
        num_workers=args.num_workers,
        pin_memory=(device.type == "cuda"),
        persistent_workers=(args.num_workers > 0),
    )
    train_loader = DataLoader(train_ds, shuffle=True, **loader_kwargs)
    val_loader = DataLoader(val_ds, shuffle=False, **loader_kwargs)

    model = NormalizedModel(ResNet34(num_classes=100), mean=mean, std=std).to(device)
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=args.lr,
        weight_decay=args.weight_decay,
    )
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

            with torch.amp.autocast(device_type=device.type, enabled=use_amp):
                logits = model(x)
                loss = criterion(logits, y)

            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()

            tr_loss_sum += float(loss.item()) * y.size(0)
            tr_correct += int((logits.argmax(dim=1) == y).sum().item())
            tr_total += int(y.size(0))

        scheduler.step()
        tr_loss = tr_loss_sum / max(tr_total, 1)
        tr_acc = tr_correct / max(tr_total, 1)
        val_loss, val_acc = evaluate(model, val_loader, criterion, device)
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
            f"Epoch {epoch:03d}/{args.epochs} | "
            f"train loss={tr_loss:.4f} acc={tr_acc*100:.2f}% | "
            f"val loss={val_loss:.4f} acc={val_acc*100:.2f}% | {dt:.1f}s",
            flush=True,
        )

        ckpt = {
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

    with open(run_dir / "history.json", "w", encoding="utf-8") as f:
        json.dump(history, f, indent=2)

    ep = [h["epoch"] for h in history]
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5), constrained_layout=True)
    fig.suptitle(f"Training Curves ({run_name})", fontsize=13)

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

    fig.savefig(run_dir / "train_curves.png", dpi=150)
    plt.close(fig)

    print(f"[{run_name}] Done. Best val acc = {best_val_acc*100:.2f}% -> {run_dir / 'best.pt'}")


if __name__ == "__main__":
    main()
