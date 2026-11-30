from __future__ import annotations

import os
import cv2
import numpy as np
import torch
import torch.nn as nn
from PIL import Image
from sklearn.cluster import DBSCAN
from torchvision import transforms as T

from src.foveation.foveation import extract_fixation_luminances
from src.foveation.retina import load_retina_biology
from src.geometry import ViewingGeometry
from src.keypoints.types import ClusterInfo
from src.utils.converter import ImageConverter
from src.utils.jnd import FoveatedJND


_BPDA_WORKER = {}


def init_bpda_worker(
    l_min: float,
    l_max: float,
    view_dist_mm: float,
    diagonal_inch: float,
    loss_mode: str,
    mode: str,
):
    os.environ["OMP_NUM_THREADS"] = "1"
    os.environ["MKL_NUM_THREADS"] = "1"
    os.environ["OPENBLAS_NUM_THREADS"] = "1"
    cv2.setNumThreads(1)

    _BPDA_WORKER["geometry"] = ViewingGeometry(
        view_dist_mm=view_dist_mm,
        l_min=l_min,
        l_max=l_max,
        width_px=224,
        height_px=224,
        diagonal_inch=diagonal_inch,
    )
    _BPDA_WORKER["retina"] = load_retina_biology()
    _BPDA_WORKER["converter"] = ImageConverter(L_MIN=l_min, L_MAX=l_max)
    _BPDA_WORKER["loss_mode"] = loss_mode
    _BPDA_WORKER["mode"] = mode


def _heat_to_xzk_inv_d_worker(item: tuple[np.ndarray, np.ndarray, bool]) -> tuple[np.ndarray, np.ndarray | None]:
    img_rgb, heat, need_inv_d = item
    geometry = _BPDA_WORKER["geometry"]
    retina = _BPDA_WORKER["retina"]
    converter = _BPDA_WORKER["converter"]
    loss_mode = _BPDA_WORKER["loss_mode"]
    mode = _BPDA_WORKER["mode"]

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

    xzk = np.stack([xyzL[..., 0], xyzL[..., 2], k_map], axis=0).astype(np.float32)
    if mode == "kkk":
        xzk = np.repeat(xzk[2:3], 3, axis=0)

    inv_d = None
    if need_inv_d:
        d_map = np.maximum(jnd.D(L=l_map, La=la, phi_d=rad_per_px), 1e-12)
        inv_d = (1.0 / d_map).astype(np.float32)

    return xzk, inv_d


class FoveatedBPDAModelWrapper(nn.Module):
    def __init__(
        self,
        classifier: nn.Module,
        m_unisal,
        geometry,
        retina,
        converter,
        mode: str = "xzk",
        loss_mode: str = "square",
        pool=None,
    ):
        super().__init__()
        if mode not in ("xzk", "kkk"):
            raise ValueError(f"Unsupported mode: {mode}")
        self.classifier = classifier
        self.m_unisal = m_unisal
        self.geometry = geometry
        self.retina = retina
        self.converter = converter
        self.mode = mode
        self.loss_mode = loss_mode
        self.pool = pool
        self.register_buffer(
            "rgb_to_xyz_m",
            torch.as_tensor(converter.M, dtype=torch.float32),
        )
        self.register_buffer(
            "unisal_mean",
            torch.tensor([0.485, 0.456, 0.406], dtype=torch.float32).view(1, 3, 1, 1),
        )
        self.register_buffer(
            "unisal_std",
            torch.tensor([0.229, 0.224, 0.225], dtype=torch.float32).view(1, 3, 1, 1),
        )
        if pool is None:
            init_bpda_worker(
                l_min=float(converter.L_MIN),
                l_max=float(converter.L_MAX),
                view_dist_mm=float(geometry.view_dist_mm),
                diagonal_inch=float(geometry.diagonal_inch),
                loss_mode=loss_mode,
                mode=mode,
            )

    def _diff_approx(self, x_rgb: torch.Tensor, inv_d: torch.Tensor) -> torch.Tensor:
        x_c = x_rgb.clamp(0.0, 1.0)
        lin = torch.where(
            x_c <= 0.04045,
            x_c / 12.92,
            ((x_c + 0.055) / 1.055).clamp(min=1e-8) ** 2.4,
        )
        xyz = torch.einsum("bchw,dc->bdhw", lin, self.rgb_to_xyz_m)
        denom = xyz.sum(dim=1, keepdim=True).clamp(min=1e-8)
        x_ch = xyz[:, 0:1] / denom
        z_ch = xyz[:, 2:3] / denom
        l_phys = self.converter.L_MIN + xyz[:, 1:2].clamp(0.0, 1.0) * (
            self.converter.L_MAX - self.converter.L_MIN
        )
        k_soft = l_phys * inv_d.detach()
        if self.mode == "kkk":
            return k_soft.repeat(1, 3, 1, 1)
        return torch.cat([x_ch, z_ch, k_soft], dim=1)

    @torch.no_grad()
    def _hard_jnd(self, x_rgb: torch.Tensor, need_inv_d: bool) -> tuple[torch.Tensor, torch.Tensor | None]:
        x_c = x_rgb.detach().clamp(0.0, 1.0)
        x_q = x_c.mul(255.0).round()
        x_u8 = x_q.to(torch.uint8).permute(0, 2, 3, 1).cpu().numpy()

        unisal_in = ((x_q / 255.0) - self.unisal_mean) / self.unisal_std
        pred = self.m_unisal(unisal_in.unsqueeze(1), source="SALICON")
        dens = np.exp(pred.squeeze(1).squeeze(1).cpu().numpy())

        tasks = []
        for idx in range(len(x_u8)):
            d = dens[idx]
            d_min = float(d.min())
            d_max = float(d.max())
            heat = ((d - d_min) / (d_max - d_min + 1e-8)).astype(np.float64)
            tasks.append((x_u8[idx], heat, need_inv_d))

        if self.pool is not None:
            results = self.pool.map(_heat_to_xzk_inv_d_worker, tasks)
        else:
            results = [_heat_to_xzk_inv_d_worker(t) for t in tasks]

        batch_out = [r[0] for r in results]
        y_hard = torch.from_numpy(np.stack(batch_out, axis=0)).to(
            device=x_rgb.device, dtype=x_rgb.dtype
        )
        inv_d_t = None
        if need_inv_d:
            batch_inv_d = [r[1] for r in results]
            inv_d_t = torch.from_numpy(np.stack(batch_inv_d, axis=0)).unsqueeze(1).to(
                device=x_rgb.device, dtype=x_rgb.dtype
            )
        return y_hard, inv_d_t

    def forward(self, x_rgb: torch.Tensor) -> torch.Tensor:
        need_grad = x_rgb.requires_grad
        y_hard, inv_d = self._hard_jnd(x_rgb, need_inv_d=need_grad)
        if not need_grad:
            return self.classifier(y_hard)
        y_soft = self._diff_approx(x_rgb, inv_d)
        y_bpda = y_soft + (y_hard - y_soft).detach()
        return self.classifier(y_bpda)
