from __future__ import annotations

import argparse
import csv
import json
import os
import sys
from multiprocessing import Pool
from pathlib import Path

EXP_DIR = Path(__file__).resolve().parent
REPO_ROOT = EXP_DIR.parent
for _p in (str(REPO_ROOT), str(EXP_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Subset
from torchvision import models, transforms as T
from tqdm.auto import tqdm

from plot_eval_summary import plot_all_models_summary, plot_single_model_curves
from src.dataset import Imagenet100
from src.foveation.retina import load_retina_biology
from src.geometry import ViewingGeometry
from src.keypoints.saliency.inspyrenet_model import load_inspyrenet_model
from src.keypoints.saliency.unisal_model import load_unisal_model
from src.model import NormalizedModel
from src.utils.bpda import FoveatedBPDAModelWrapper, init_bpda_worker
from src.utils.converter import ImageConverter


def load_trained_model(ckpt_path: Path, device: torch.device) -> tuple[NormalizedModel, dict]:
    ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
    backbone = models.resnet50(weights=None, num_classes=100)
    model = NormalizedModel(
        backbone,
        mean=ckpt["mean"],
        std=ckpt["std"],
    ).to(device)
    model.load_state_dict(ckpt["model_state_dict"])
    model.eval()
    return model, ckpt


def fgsm_attack(model: nn.Module, x: torch.Tensor, y: torch.Tensor, eps: float) -> torch.Tensor:
    criterion = nn.CrossEntropyLoss()
    x_adv = x.detach().clone().requires_grad_(True)
    logits = model(x_adv)
    loss = criterion(logits, y)
    grad = torch.autograd.grad(loss, x_adv)[0]
    x_adv = (x_adv + eps * grad.sign()).clamp(0.0, 1.0).detach()
    return x_adv


def pgd_attack(
    model: nn.Module,
    x: torch.Tensor,
    y: torch.Tensor,
    eps: float,
    steps: int = 10,
    alpha: float | None = None,
    random_start: bool = True,
) -> torch.Tensor:
    if alpha is None or alpha <= 0:
        alpha = max(1.0 / 255.0, eps / 4.0)
    criterion = nn.CrossEntropyLoss()

    if random_start:
        x_adv = (x + torch.empty_like(x).uniform_(-eps, eps)).clamp(0.0, 1.0).detach()
    else:
        x_adv = x.detach().clone()

    for _ in range(steps):
        x_adv.requires_grad_(True)
        logits = model(x_adv)
        loss = criterion(logits, y)
        grad = torch.autograd.grad(loss, x_adv)[0]
        x_adv = x_adv.detach() + alpha * grad.sign()
        delta = torch.clamp(x_adv - x, min=-eps, max=eps)
        x_adv = torch.clamp(x + delta, min=0.0, max=1.0).detach()

    return x_adv


@torch.no_grad()
def eval_clean(model: nn.Module, loader: DataLoader, device: torch.device, desc: str) -> float:
    model.eval()
    correct = 0
    total = 0
    for x, y in tqdm(loader, desc=desc):
        x = x.to(device)
        y = y.to(device)
        preds = model(x).argmax(dim=1)
        correct += int((preds == y).sum().item())
        total += int(y.size(0))
    return correct / max(total, 1)


def eval_rgb_and_transfer(
    rgb_model: nn.Module,
    xzk_wrapper: nn.Module | None,
    loader: DataLoader,
    device: torch.device,
    attack_name: str,
    eps: float,
    pgd_steps: int,
    pgd_alpha: float | None,
) -> tuple[float, float | None]:
    rgb_correct = 0
    tr_correct = 0
    total = 0

    for x, y in tqdm(loader, desc=f"RGB+Transfer {attack_name} eps={eps*255:.0f}/255"):
        x = x.to(device)
        y = y.to(device)
        if attack_name == "fgsm":
            x_adv = fgsm_attack(rgb_model, x, y, eps=eps)
        else:
            x_adv = pgd_attack(rgb_model, x, y, eps=eps, steps=pgd_steps, alpha=pgd_alpha)

        with torch.no_grad():
            rgb_preds = rgb_model(x_adv).argmax(dim=1)
            rgb_correct += int((rgb_preds == y).sum().item())
            if xzk_wrapper is not None:
                tr_preds = xzk_wrapper(x_adv).argmax(dim=1)
                tr_correct += int((tr_preds == y).sum().item())
        total += int(y.size(0))

    rgb_acc = rgb_correct / max(total, 1)
    tr_acc = (tr_correct / max(total, 1)) if xzk_wrapper is not None else None
    return rgb_acc, tr_acc


def eval_bpda(
    xzk_wrapper: nn.Module,
    loader: DataLoader,
    device: torch.device,
    attack_name: str,
    eps: float,
    pgd_steps: int,
    pgd_alpha: float | None,
) -> float:
    correct = 0
    total = 0

    for x, y in tqdm(loader, desc=f"BPDA {attack_name} eps={eps*255:.0f}/255"):
        x = x.to(device)
        y = y.to(device)
        if attack_name == "fgsm":
            x_adv = fgsm_attack(xzk_wrapper, x, y, eps=eps)
        else:
            x_adv = pgd_attack(xzk_wrapper, x, y, eps=eps, steps=pgd_steps, alpha=pgd_alpha)

        with torch.no_grad():
            preds = xzk_wrapper(x_adv).argmax(dim=1)
            correct += int((preds == y).sum().item())
        total += int(y.size(0))

    return correct / max(total, 1)


def main():
    exp_dir = Path(__file__).resolve().parent
    default_workers = int(os.environ.get("SLURM_CPUS_PER_TASK", 4))
    parser = argparse.ArgumentParser(description="Evaluate Clean, Transfer, and BPDA attacks on ResNet-50 ImageNet-100 test")
    parser.add_argument("--data-dir", type=Path, default=exp_dir / "imagenet100")
    parser.add_argument("--h5-dir", type=Path, default=exp_dir / "preprocessed_images")
    parser.add_argument("--rgb-ckpt", type=Path, default=exp_dir / "checkpoints" / "rgb" / "best.pt")
    parser.add_argument("--xzk-ckpt", type=Path, default=exp_dir / "checkpoints" / "unisal" / "xzk" / "best.pt")
    parser.add_argument("--xzk-mode", type=str, default="xzk", choices=["xzk", "kkk"])
    parser.add_argument("--detector", type=str, default=None, choices=["unisal", "inspyrenet"])
    parser.add_argument("--inspyrenet-mode", type=str, default="fast", choices=["fast", "base"])
    parser.add_argument("--mask-threshold", type=float, default=None)
    parser.add_argument("--min-component-pixels", type=int, default=None)
    parser.add_argument("--out-dir", type=Path, default=exp_dir / "eval_results")
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--num-workers", type=int, default=default_workers)
    parser.add_argument("--eps", nargs="+", type=float, default=[1, 2, 4, 8])
    parser.add_argument("--pgd-steps", type=int, default=10)
    parser.add_argument("--pgd-alpha", type=float, default=0.0)
    parser.add_argument("--skip-clean", action="store_true")
    parser.add_argument("--skip-bpda", action="store_true")
    parser.add_argument("--no-summary", action="store_true")
    parser.add_argument("--max-samples", type=int, default=None)
    args = parser.parse_args()

    args.out_dir.mkdir(parents=True, exist_ok=True)

    stats_path = args.h5_dir / "xzk_stats.json"
    if stats_path.exists():
        with open(stats_path, encoding="utf-8") as f:
            st = json.load(f)
        l_min = float(st.get("L_MIN", 0.1))
        l_max = float(st.get("L_MAX", 300.0))
        loss_mode = st.get("loss_mode", "square")
        view_dist_mm = float(st.get("view_dist_mm", 600.0))
        width_px = int(st.get("width_px", 1920))
        height_px = int(st.get("height_px", 1080))
        diagonal_inch = float(st.get("diagonal_inch", 16.0))
        scale_to_screen = bool(st.get("scale_to_screen", False))
        detector = args.detector or str(st.get("detector", "unisal"))
        mask_threshold = float(args.mask_threshold if args.mask_threshold is not None else st.get("mask_threshold", 0.5))
        min_component_pixels = int(
            args.min_component_pixels if args.min_component_pixels is not None else st.get("min_component_pixels", 50)
        )
    else:
        l_min, l_max, loss_mode, view_dist_mm = 0.1, 300.0, "square", 600.0
        width_px, height_px, diagonal_inch, scale_to_screen = 1920, 1080, 16.0, False
        detector = args.detector or "unisal"
        mask_threshold = float(args.mask_threshold if args.mask_threshold is not None else 0.5)
        min_component_pixels = int(args.min_component_pixels if args.min_component_pixels is not None else 50)

    pool = None
    if args.xzk_ckpt.exists() and args.num_workers > 1:
        pool = Pool(
            processes=args.num_workers,
            initializer=init_bpda_worker,
            initargs=(
                l_min,
                l_max,
                view_dist_mm,
                diagonal_inch,
                loss_mode,
                args.xzk_mode,
                width_px,
                height_px,
                scale_to_screen,
                detector,
                mask_threshold,
                min_component_pixels,
            ),
        )

    try:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

        test_tf = T.Compose([
            T.Resize(256),
            T.CenterCrop(224),
            T.ToTensor(),
        ])
        test_ds = Imagenet100(args.data_dir, split="test", transform=test_tf)
        if args.max_samples is not None:
            test_ds = Subset(test_ds, range(min(len(test_ds), args.max_samples)))
        test_loader = DataLoader(test_ds, batch_size=args.batch_size, shuffle=False, num_workers=0)
        print(
            f"Test set: {len(test_ds)} samples | ResNet-50 | detector={detector} | device={device} | "
            f"screen={width_px}x{height_px} {diagonal_inch}\" (scale={scale_to_screen}) | "
            f"batch_size={args.batch_size} | cpu_workers={args.num_workers}",
            flush=True,
        )

        rgb_model = None
        if args.rgb_ckpt.exists():
            rgb_model, _ = load_trained_model(args.rgb_ckpt, device)
            print(f"Loaded RGB checkpoint: {args.rgb_ckpt}", flush=True)

        xzk_wrapper = None
        if args.xzk_ckpt.exists():
            xzk_model, ckpt = load_trained_model(args.xzk_ckpt, device)
            mode = ckpt.get("mode", args.xzk_mode)
            geometry = ViewingGeometry(
                view_dist_mm=view_dist_mm,
                l_min=l_min,
                l_max=l_max,
                width_px=width_px,
                height_px=height_px,
                diagonal_inch=diagonal_inch,
                scale_to_screen=scale_to_screen,
            )
            retina = load_retina_biology()
            if detector == "inspyrenet":
                saliency_model = load_inspyrenet_model(device=device, mode=args.inspyrenet_mode)
            else:
                saliency_model = load_unisal_model(device=str(device))
            converter = ImageConverter(L_MIN=l_min, L_MAX=l_max)

            xzk_wrapper = FoveatedBPDAModelWrapper(
                classifier=xzk_model,
                m_unisal=saliency_model,
                geometry=geometry,
                retina=retina,
                converter=converter,
                mode=mode,
                loss_mode=loss_mode,
                pool=pool,
                detector=detector,
                mask_threshold=mask_threshold,
                min_component_pixels=min_component_pixels,
            ).to(device)
            xzk_wrapper.eval()
            print(f"Loaded {detector}/{mode.upper()} checkpoint: {args.xzk_ckpt}", flush=True)

        rows = []

        if not args.skip_clean:
            if rgb_model is not None:
                rgb_clean = eval_clean(rgb_model, test_loader, device, desc="Clean RGB")
                rows.append({"scenario": "rgb_clean", "attack": "none", "eps_255": 0, "accuracy": rgb_clean})
                print(f"  [DONE] rgb_clean = {rgb_clean*100:.2f}%", flush=True)
            if xzk_wrapper is not None:
                xzk_clean = eval_clean(xzk_wrapper, test_loader, device, desc="Clean XZK")
                rows.append({"scenario": "xzk_clean", "attack": "none", "eps_255": 0, "accuracy": xzk_clean})
                print(f"  [DONE] xzk_clean = {xzk_clean*100:.2f}%", flush=True)

        alpha_val = (args.pgd_alpha / 255.0) if args.pgd_alpha > 0 else None

        for eps_255 in args.eps:
            eps = float(eps_255) / 255.0
            for attack_name in ["fgsm", "pgd"]:
                if rgb_model is not None:
                    rgb_acc, tr_acc = eval_rgb_and_transfer(
                        rgb_model=rgb_model,
                        xzk_wrapper=xzk_wrapper,
                        loader=test_loader,
                        device=device,
                        attack_name=attack_name,
                        eps=eps,
                        pgd_steps=args.pgd_steps,
                        pgd_alpha=alpha_val,
                    )
                    rows.append({
                        "scenario": "rgb_whitebox",
                        "attack": attack_name,
                        "eps_255": eps_255,
                        "accuracy": rgb_acc,
                    })
                    print(f"  [DONE] rgb_whitebox {attack_name} eps={eps_255:g}/255 = {rgb_acc*100:.2f}%", flush=True)
                    if tr_acc is not None:
                        rows.append({
                            "scenario": "transfer_rgb_to_xzk",
                            "attack": attack_name,
                            "eps_255": eps_255,
                            "accuracy": tr_acc,
                        })
                        print(f"  [DONE] transfer_rgb_to_xzk {attack_name} eps={eps_255:g}/255 = {tr_acc*100:.2f}%", flush=True)

                if xzk_wrapper is not None and not args.skip_bpda:
                    bpda_acc = eval_bpda(
                        xzk_wrapper=xzk_wrapper,
                        loader=test_loader,
                        device=device,
                        attack_name=attack_name,
                        eps=eps,
                        pgd_steps=args.pgd_steps,
                        pgd_alpha=alpha_val,
                    )
                    rows.append({
                        "scenario": "xzk_bpda_whitebox",
                        "attack": attack_name,
                        "eps_255": eps_255,
                        "accuracy": bpda_acc,
                    })
                    print(f"  [DONE] xzk_bpda_whitebox {attack_name} eps={eps_255:g}/255 = {bpda_acc*100:.2f}%", flush=True)

        print("\n=== Evaluation Summary ===", flush=True)
        for r in rows:
            print(f"  {r['scenario']:22s} | {r['attack']:5s} | eps={r['eps_255']:4g}/255 | acc={r['accuracy']*100:6.2f}%", flush=True)

        with open(args.out_dir / "eval_results.json", "w", encoding="utf-8") as f:
            json.dump(rows, f, indent=2)
        with open(args.out_dir / "eval_results.csv", "w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=["scenario", "attack", "eps_255", "accuracy"])
            writer.writeheader()
            writer.writerows(rows)

        if not args.no_summary:
            plot_single_model_curves(rows, args.out_dir / "attack_curves.png", model_name=args.out_dir.name)
            plot_all_models_summary(args.out_dir.parent)
        print(f"Saved results -> {args.out_dir}", flush=True)
    finally:
        if pool is not None:
            pool.close()
            pool.join()


if __name__ == "__main__":
    main()
