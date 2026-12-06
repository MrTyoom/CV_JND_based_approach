from __future__ import annotations

import argparse
import json
import os
import sys
from multiprocessing import Pool
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import h5py
import numpy as np
import torch
from PIL import Image
from torchvision import transforms as T
from tqdm.auto import tqdm

from src.dataset import Imagenet100
from src.keypoints.saliency.inspyrenet_model import (
    load_inspyrenet_model,
    predict_inspyrenet_attention_batch,
)
from src.keypoints.saliency.unisal_model import load_unisal_model
from src.utils.bpda import _heat_to_xzk_inv_d_worker, init_bpda_worker


@torch.no_grad()
def predict_saliency_batch(
    imgs_uint8: list[np.ndarray],
    model: torch.nn.Module,
    detector: str,
    device: torch.device,
    source: str = "SALICON",
) -> list[np.ndarray]:
    if detector == "inspyrenet":
        arr = np.stack(imgs_uint8, axis=0)
        heats = predict_inspyrenet_attention_batch(model, arr, device=device)
        return [heats[i].astype(np.float64) for i in range(len(imgs_uint8))]

    unisal_norm = T.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
    tensors = [unisal_norm(T.ToTensor()(Image.fromarray(im))) for im in imgs_uint8]
    batch = torch.stack(tensors, dim=0).unsqueeze(1).to(device, non_blocking=True)
    pred = model(batch, source=source)
    dens = np.exp(pred.squeeze(1).squeeze(1).cpu().numpy())
    heats = []
    for d in dens:
        d_min = float(d.min())
        d_max = float(d.max())
        heats.append(((d - d_min) / (d_max - d_min + 1e-8)).astype(np.float64))
    return heats


def preprocess_split(
    data_dir: Path,
    out_dir: Path,
    split: str,
    saliency_model: torch.nn.Module,
    detector: str,
    device: torch.device,
    pool,
    l_min: float,
    l_max: float,
    view_dist_mm: float,
    width_px: int,
    height_px: int,
    diagonal_inch: float,
    scale_to_screen: bool,
    loss_mode: str = "square",
    mask_threshold: float = 0.5,
    min_component_pixels: int = 50,
    batch_size: int = 64,
    max_samples: int | None = None,
):
    ds = Imagenet100(
        data_dir,
        split=split,
        transform=T.Compose([T.Resize(256), T.CenterCrop(224)]),
    )
    total_n = len(ds) if max_samples is None else min(len(ds), max_samples)
    if total_n == 0:
        print(f"[{split}] 0 samples found in {data_dir}, skipping.")
        return None

    out_path = out_dir / f"{split}_xzk.h5"
    ch_sum = np.zeros(3, dtype=np.float64)
    ch_sq_sum = np.zeros(3, dtype=np.float64)

    with h5py.File(out_path, "w") as f:
        xzk_ds = f.create_dataset(
            "xzk",
            shape=(total_n, 3, 224, 224),
            dtype="float16",
            chunks=(1, 3, 224, 224),
        )
        lbl_ds = f.create_dataset("labels", shape=(total_n,), dtype="int64")

        pbar = tqdm(total=total_n, desc=f"Preprocess [{detector}] {split}")
        for start in range(0, total_n, batch_size):
            end = min(start + batch_size, total_n)
            imgs_batch = []
            lbls_batch = []
            for i in range(start, end):
                img, label = ds[i]
                imgs_batch.append(np.asarray(img, dtype=np.uint8))
                lbls_batch.append(int(label))

            heats_batch = predict_saliency_batch(imgs_batch, saliency_model, detector=detector, device=device)
            tasks = [(im, h, False) for im, h in zip(imgs_batch, heats_batch)]

            if pool is not None:
                results = pool.map(_heat_to_xzk_inv_d_worker, tasks)
            else:
                results = [_heat_to_xzk_inv_d_worker(t) for t in tasks]

            xzk_arr = np.stack([r[0] for r in results], axis=0)
            xzk_ds[start:end] = xzk_arr.astype(np.float16)
            lbl_ds[start:end] = np.asarray(lbls_batch, dtype=np.int64)

            if split == "train":
                xzk64 = xzk_arr.astype(np.float64)
                ch_sum += xzk64.sum(axis=(0, 2, 3))
                ch_sq_sum += (xzk64 ** 2).sum(axis=(0, 2, 3))

            pbar.update(end - start)
        pbar.close()

        f.attrs["detector"] = detector
        f.attrs["L_MIN"] = float(l_min)
        f.attrs["L_MAX"] = float(l_max)
        f.attrs["loss_mode"] = loss_mode
        f.attrs["view_dist_mm"] = float(view_dist_mm)
        f.attrs["width_px"] = int(width_px)
        f.attrs["height_px"] = int(height_px)
        f.attrs["diagonal_inch"] = float(diagonal_inch)
        f.attrs["scale_to_screen"] = bool(scale_to_screen)
        f.attrs["mask_threshold"] = float(mask_threshold)
        f.attrs["min_component_pixels"] = int(min_component_pixels)

        stats = None
        if split == "train":
            total_px = float(total_n * 224 * 224)
            mean = ch_sum / total_px
            var = np.maximum(ch_sq_sum / total_px - mean ** 2, 1e-12)
            std = np.sqrt(var)
            f.attrs["mean"] = mean
            f.attrs["std"] = std
            stats = {
                "detector": detector,
                "mean": mean.tolist(),
                "std": std.tolist(),
                "L_MIN": float(l_min),
                "L_MAX": float(l_max),
                "loss_mode": loss_mode,
                "view_dist_mm": float(view_dist_mm),
                "width_px": int(width_px),
                "height_px": int(height_px),
                "diagonal_inch": float(diagonal_inch),
                "scale_to_screen": bool(scale_to_screen),
                "mask_threshold": float(mask_threshold),
                "min_component_pixels": int(min_component_pixels),
                "num_train_samples": int(total_n),
            }
            with open(out_dir / "xzk_stats.json", "w", encoding="utf-8") as sf:
                json.dump(stats, sf, indent=2)
            print(f"[train] mean={mean.round(4).tolist()}, std={std.round(4).tolist()}")

    print(f"[{split}] saved {total_n} samples -> {out_path}")
    return stats


def main():
    exp_dir = Path(__file__).resolve().parent
    default_workers = int(os.environ.get("SLURM_CPUS_PER_TASK", 4))
    parser = argparse.ArgumentParser(
        description="Preprocess ImageNet-100 RGB -> XZK HDF5 (UNISAL or InSPyReNet, 16in 1920x1080 1:1)"
    )
    parser.add_argument("--detector", type=str, required=True, choices=["unisal", "inspyrenet"])
    parser.add_argument("--inspyrenet-mode", type=str, default="fast", choices=["fast", "base"])
    parser.add_argument("--mask-threshold", type=float, default=0.5)
    parser.add_argument("--min-component-pixels", type=int, default=50)
    parser.add_argument("--data-dir", type=Path, default=exp_dir / "imagenet100")
    parser.add_argument("--out-dir", type=Path, default=exp_dir / "preprocessed_images")
    parser.add_argument("--splits", nargs="+", default=["train", "validation", "test"])
    parser.add_argument("--loss-mode", type=str, default="square", choices=["abs", "square"])
    parser.add_argument("--l-min", type=float, default=0.1)
    parser.add_argument("--l-max", type=float, default=300.0)
    parser.add_argument("--view-dist-mm", type=float, default=600.0)
    parser.add_argument("--width-px", type=int, default=1920)
    parser.add_argument("--height-px", type=int, default=1080)
    parser.add_argument("--diagonal-inch", type=float, default=16.0)
    parser.add_argument("--scale-to-screen", action="store_true", default=False)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--num-workers", type=int, default=default_workers)
    parser.add_argument("--max-samples", type=int, default=None)
    parser.add_argument("--device", type=str, default=None)
    args = parser.parse_args()

    args.out_dir.mkdir(parents=True, exist_ok=True)

    worker_args = (
        args.l_min,
        args.l_max,
        args.view_dist_mm,
        args.diagonal_inch,
        args.loss_mode,
        "xzk",
        args.width_px,
        args.height_px,
        args.scale_to_screen,
        args.detector,
        args.mask_threshold,
        args.min_component_pixels,
    )
    pool = None
    if args.num_workers > 1:
        pool = Pool(
            processes=args.num_workers,
            initializer=init_bpda_worker,
            initargs=worker_args,
        )
    else:
        init_bpda_worker(*worker_args)

    try:
        device = torch.device(args.device if args.device else ("cuda" if torch.cuda.is_available() else "cpu"))
        print(
            f"[preprocess] detector={args.detector}, device={device}, "
            f"batch_size={args.batch_size}, cpu_workers={args.num_workers}, "
            f"screen={args.width_px}x{args.height_px} {args.diagonal_inch}\" "
            f"(scale_to_screen={args.scale_to_screen})"
        )
        if args.detector == "inspyrenet":
            saliency_model = load_inspyrenet_model(device=device, mode=args.inspyrenet_mode)
        else:
            saliency_model = load_unisal_model(device=device)

        for split in args.splits:
            preprocess_split(
                data_dir=args.data_dir,
                out_dir=args.out_dir,
                split=split,
                saliency_model=saliency_model,
                detector=args.detector,
                device=device,
                pool=pool,
                l_min=args.l_min,
                l_max=args.l_max,
                view_dist_mm=args.view_dist_mm,
                width_px=args.width_px,
                height_px=args.height_px,
                diagonal_inch=args.diagonal_inch,
                scale_to_screen=args.scale_to_screen,
                loss_mode=args.loss_mode,
                mask_threshold=args.mask_threshold,
                min_component_pixels=args.min_component_pixels,
                batch_size=args.batch_size,
                max_samples=args.max_samples,
            )
    finally:
        if pool is not None:
            pool.close()
            pool.join()


if __name__ == "__main__":
    main()
