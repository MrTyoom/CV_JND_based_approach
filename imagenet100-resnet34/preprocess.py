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

import cv2
import h5py
import numpy as np
import torch
from PIL import Image
from sklearn.cluster import DBSCAN
from torchvision import transforms as T
from tqdm.auto import tqdm

from src.dataset import Imagenet100
from src.foveation.foveation import extract_fixation_luminances
from src.foveation.retina import load_retina_biology
from src.geometry import ViewingGeometry
from src.keypoints.saliency.unisal_model import load_unisal_model
from src.keypoints.types import ClusterInfo
from src.utils.converter import ImageConverter
from src.utils.jnd import FoveatedJND


_WORKER_STATE = {}


def _init_worker(l_min: float, l_max: float, view_dist_mm: float, diagonal_inch: float, loss_mode: str):
    os.environ["OMP_NUM_THREADS"] = "1"
    os.environ["MKL_NUM_THREADS"] = "1"
    os.environ["OPENBLAS_NUM_THREADS"] = "1"
    cv2.setNumThreads(1)

    _WORKER_STATE["geometry"] = ViewingGeometry(
        view_dist_mm=view_dist_mm,
        l_min=l_min,
        l_max=l_max,
        width_px=224,
        height_px=224,
        diagonal_inch=diagonal_inch,
    )
    _WORKER_STATE["retina"] = load_retina_biology()
    _WORKER_STATE["converter"] = ImageConverter(L_MIN=l_min, L_MAX=l_max)
    _WORKER_STATE["loss_mode"] = loss_mode


def _heat_to_xzk_worker(item: tuple[np.ndarray, np.ndarray]) -> np.ndarray:
    img_rgb, heat = item
    geometry = _WORKER_STATE["geometry"]
    retina = _WORKER_STATE["retina"]
    converter = _WORKER_STATE["converter"]
    loss_mode = _WORKER_STATE["loss_mode"]

    xyzL = converter.RGB_to_xyzL(img_rgb)
    l_map = xyzL[..., 3]

    wh, ww = img_rgb.shape[:2]
    rad_per_px = geometry.rad_per_px(ww)

    q_th = float(np.percentile(heat, 95.0))
    ys, xs = np.where(heat >= q_th)

    la = None
    if len(xs) > 0:
        points_full = np.column_stack([xs, ys])
        weights_full = heat[ys, xs]

        stride = max(1, int(np.ceil(len(xs) / 20000)))
        points = points_full[::stride]
        weights = weights_full[::stride]
        eff_min_samples = max(5, int(10 / stride))

        labels = DBSCAN(eps=4.0, min_samples=eff_min_samples).fit(points).labels_
        unique_labels = [k for k in sorted(set(labels)) if k != -1]

        if unique_labels:
            clusters = []
            for k in unique_labels:
                mask = (labels == k)
                c_pts = points[mask]
                c_w = weights[mask]
                n_pts = len(c_pts) * stride
                (cx_mec, cy_mec), r_mec = cv2.minEnclosingCircle(c_pts.astype(np.float32))
                r_mec = float(r_mec)
                w_sum = float(np.sum(c_w)) * stride
                clusters.append(ClusterInfo(
                    center=(float(cx_mec), float(cy_mec)),
                    radius_px=r_mec,
                    angular_size_rad=2.0 * max(r_mec, 1e-6) * rad_per_px,
                    weight=w_sum,
                    num_pixels=n_pts,
                    points=c_pts,
                ))

            lums = extract_fixation_luminances(img_rgb, clusters, geometry, retina, converter, use_energy=False)
            cl_weights = np.array([c.weight for c in clusters], dtype=np.float64)
            phi_mec = np.array([c.angular_size_rad for c in clusters], dtype=np.float64)

            jnd_la = FoveatedJND(geometry=geometry, angular_size_rad=rad_per_px)
            la = float(jnd_la.find_la(lums, weights=cl_weights, angular_sizes=phi_mec, loss_mode=loss_mode))

    if la is None:
        la = float(np.mean(l_map))

    jnd = FoveatedJND(geometry=geometry, angular_size_rad=rad_per_px)
    jnd.la = la
    jnd.build_level_boundaries(l_min=converter.L_MIN, l_max=converter.L_MAX, phi_d=rad_per_px)
    k_map = jnd.l_to_k(l_map)

    xzk = np.stack([xyzL[..., 0], xyzL[..., 2], k_map], axis=0)
    return xzk.astype(np.float32)


@torch.no_grad()
def predict_unisal_batch(
    imgs_uint8: list[np.ndarray],
    model: torch.nn.Module,
    device: torch.device,
    source: str = "SALICON",
) -> list[np.ndarray]:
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
    m_unisal: torch.nn.Module,
    device: torch.device,
    pool,
    l_min: float,
    l_max: float,
    view_dist_mm: float,
    diagonal_inch: float,
    loss_mode: str = "square",
    batch_size: int = 64,
    max_samples: int | None = None,
):
    ds = Imagenet100(data_dir, split=split, transform=T.Resize((224, 224)))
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

        pbar = tqdm(total=total_n, desc=f"Preprocess {split}")
        for start in range(0, total_n, batch_size):
            end = min(start + batch_size, total_n)
            imgs_batch = []
            lbls_batch = []
            for i in range(start, end):
                img, label = ds[i]
                imgs_batch.append(np.asarray(img, dtype=np.uint8))
                lbls_batch.append(int(label))

            heats_batch = predict_unisal_batch(imgs_batch, m_unisal, device=device)
            tasks = list(zip(imgs_batch, heats_batch))

            if pool is not None:
                xzk_list = pool.map(_heat_to_xzk_worker, tasks)
            else:
                xzk_list = [_heat_to_xzk_worker(t) for t in tasks]

            xzk_arr = np.stack(xzk_list, axis=0)
            xzk_ds[start:end] = xzk_arr.astype(np.float16)
            lbl_ds[start:end] = np.asarray(lbls_batch, dtype=np.int64)

            if split == "train":
                xzk64 = xzk_arr.astype(np.float64)
                ch_sum += xzk64.sum(axis=(0, 2, 3))
                ch_sq_sum += (xzk64 ** 2).sum(axis=(0, 2, 3))

            pbar.update(end - start)
        pbar.close()

        f.attrs["L_MIN"] = float(l_min)
        f.attrs["L_MAX"] = float(l_max)
        f.attrs["loss_mode"] = loss_mode
        f.attrs["view_dist_mm"] = float(view_dist_mm)
        f.attrs["diagonal_inch"] = float(diagonal_inch)

        stats = None
        if split == "train":
            total_px = float(total_n * 224 * 224)
            mean = ch_sum / total_px
            var = np.maximum(ch_sq_sum / total_px - mean ** 2, 1e-12)
            std = np.sqrt(var)
            f.attrs["mean"] = mean
            f.attrs["std"] = std
            stats = {
                "mean": mean.tolist(),
                "std": std.tolist(),
                "L_MIN": float(l_min),
                "L_MAX": float(l_max),
                "loss_mode": loss_mode,
                "view_dist_mm": float(view_dist_mm),
                "diagonal_inch": float(diagonal_inch),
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
    parser = argparse.ArgumentParser(description="Preprocess ImageNet-100 RGB -> XZK HDF5 (batched GPU + multiprocessing CPU)")
    parser.add_argument("--data-dir", type=Path, default=exp_dir / "imagenet100")
    parser.add_argument("--out-dir", type=Path, default=exp_dir / "preprocessed_images")
    parser.add_argument("--splits", nargs="+", default=["train", "validation", "test"])
    parser.add_argument("--loss-mode", type=str, default="square", choices=["abs", "square"])
    parser.add_argument("--l-min", type=float, default=0.1)
    parser.add_argument("--l-max", type=float, default=300.0)
    parser.add_argument("--view-dist-mm", type=float, default=600.0)
    parser.add_argument("--diagonal-inch", type=float, default=2.3008)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--num-workers", type=int, default=default_workers)
    parser.add_argument("--max-samples", type=int, default=None)
    args = parser.parse_args()

    args.out_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device={device}, batch_size={args.batch_size}, cpu_workers={args.num_workers}")

    init_args = (args.l_min, args.l_max, args.view_dist_mm, args.diagonal_inch, args.loss_mode)
    if args.num_workers > 1:
        with Pool(processes=args.num_workers, initializer=_init_worker, initargs=init_args) as pool:
            m_unisal = load_unisal_model(device=device)
            for split in args.splits:
                preprocess_split(
                    data_dir=args.data_dir,
                    out_dir=args.out_dir,
                    split=split,
                    m_unisal=m_unisal,
                    device=device,
                    pool=pool,
                    l_min=args.l_min,
                    l_max=args.l_max,
                    view_dist_mm=args.view_dist_mm,
                    diagonal_inch=args.diagonal_inch,
                    loss_mode=args.loss_mode,
                    batch_size=args.batch_size,
                    max_samples=args.max_samples,
                )
    else:
        _init_worker(*init_args)
        m_unisal = load_unisal_model(device=device)
        for split in args.splits:
            preprocess_split(
                data_dir=args.data_dir,
                out_dir=args.out_dir,
                split=split,
                m_unisal=m_unisal,
                device=device,
                pool=None,
                l_min=args.l_min,
                l_max=args.l_max,
                view_dist_mm=args.view_dist_mm,
                diagonal_inch=args.diagonal_inch,
                loss_mode=args.loss_mode,
                batch_size=args.batch_size,
                max_samples=args.max_samples,
            )


if __name__ == "__main__":
    main()
