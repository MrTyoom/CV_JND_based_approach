from pathlib import Path
import time
import cv2
import numpy as np
from PIL import Image, ImageOps, ExifTags
from sklearn.cluster import DBSCAN

from src.geometry import ViewingGeometry
from src.foveation.retina import RetinalBiology
from src.foveation.foveation import extract_fixation_luminances
from src.keypoints.types import ClusterInfo
from src.keypoints.saliency.unisal_model import predict_unisal_attention
from src.utils.converter import ImageConverter
from src.utils.jnd import FoveatedJND


def estimate_scene_luminance_from_exif(
    img_path: Path | str,
    default_min: float = 0.01,
    default_max: float = 300.0
) -> tuple[float, float, dict]:
    """Оценивает диапазон яркости сцены (кд/м2) по экспопараметрам EXIF."""
    with Image.open(str(img_path)) as pil_img:
        exif = pil_img.getexif()
        exif_ifd = exif.get_ifd(0x8769) if exif else {}
        tags = {}
        for k, v in (exif.items() if exif else []):
            tags[ExifTags.TAGS.get(k, k)] = v
        for k, v in (exif_ifd.items() if exif_ifd else []):
            tags[ExifTags.TAGS.get(k, k)] = v

    fnum = tags.get("FNumber")
    exp = tags.get("ExposureTime")
    iso = tags.get("ISOSpeedRatings") or tags.get("PhotographicSensitivity")
    bv = tags.get("BrightnessValue")

    if fnum and exp and iso:
        n_val = float(fnum)
        t_val = float(exp)
        s_val = float(iso[0] if isinstance(iso, (list, tuple)) else iso)
        if t_val > 0 and s_val > 0:
            l_18 = 12.5 * (n_val ** 2) / (t_val * s_val)
            l_max = float(l_18 / 0.18)
            l_min = float(max(default_min, l_max / 1000.0))
            info = {
                "f_number": n_val,
                "exposure_s": t_val,
                "iso": s_val,
                "l_18": float(l_18),
                "l_min": l_min,
                "l_max": l_max,
                "brightness_value": float(bv) if bv is not None else None
            }
            return l_min, l_max, info

    return float(default_min), float(default_max), {}


def load_and_prepare_16x9(
    img_path: Path | str,
    target_width: int = 1920,
    target_height: int = 1080
) -> np.ndarray | None:
    """Загружает горизонтальное фото, кропает по центру под 16:9 и масштабирует под экран."""
    with Image.open(str(img_path)) as pil_img:
        pil_img = ImageOps.exif_transpose(pil_img).convert("RGB")
        img_rgb = np.asarray(pil_img, dtype=np.uint8)

    h, w = img_rgb.shape[:2]
    if h > w:
        return None

    target_aspect = target_width / target_height
    cur_aspect = w / h

    if cur_aspect > target_aspect:
        new_w = int(round(h * target_aspect))
        x0 = (w - new_w) // 2
        cropped = img_rgb[:, x0:x0 + new_w]
    else:
        new_h = int(round(w / target_aspect))
        y0 = (h - new_h) // 2
        cropped = img_rgb[y0:y0 + new_h, :]

    resized = cv2.resize(cropped, (target_width, target_height), interpolation=cv2.INTER_AREA)
    return resized


def analyze_attention_clusters(
    img_rgb: np.ndarray,
    m_unisal,
    geometry: ViewingGeometry,
    retina: RetinalBiology,
    converter: ImageConverter,
    top_pct: float = 5.0,
    eps: float = 4.0,
    min_samples: int = 10
) -> dict:
    """Вычисляет карту внимания UNISAL, кластеры DBSCAN + R_mec и их фовеированные яркости."""
    wh, ww = img_rgb.shape[:2]
    rad_per_px = geometry.rad_per_px(ww)

    heat = predict_unisal_attention(img_rgb, m_unisal, resize=False)
    q_th = float(np.percentile(heat, 100.0 - top_pct))
    ys, xs = np.where(heat >= q_th)

    if len(xs) == 0:
        fallback_la = float(np.mean(converter.RGB_to_xyzL(img_rgb)[..., 3]))
        return {
            'heat': heat,
            'clusters': [],
            'lums': None,
            'weights': None,
            'phi_mec': None,
            'eff_phi_d': rad_per_px,
            'rad_per_px': rad_per_px,
            'fallback_la': fallback_la,
        }

    points_full = np.column_stack([xs, ys])
    weights_full = heat[ys, xs]

    stride = max(1, int(np.ceil(len(xs) / 20000)))
    points = points_full[::stride]
    weights = weights_full[::stride]
    eff_min_samples = max(5, int(min_samples / stride))

    labels = DBSCAN(eps=eps, min_samples=eff_min_samples).fit(points).labels_
    unique_labels = [k for k in sorted(set(labels)) if k != -1]

    if not unique_labels:
        fallback_la = float(np.mean(converter.RGB_to_xyzL(img_rgb)[..., 3]))
        return {
            'heat': heat,
            'clusters': [],
            'lums': None,
            'weights': None,
            'phi_mec': None,
            'eff_phi_d': rad_per_px,
            'rad_per_px': rad_per_px,
            'fallback_la': fallback_la,
        }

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
            points=c_pts
        ))

    lums = extract_fixation_luminances(img_rgb, clusters, geometry, retina, converter, use_energy=False)
    cl_weights = np.array([c.weight for c in clusters], dtype=np.float64)
    phi_mec = np.array([c.angular_size_rad for c in clusters], dtype=np.float64)
    eff_phi_d = float(np.sum((cl_weights / np.sum(cl_weights)) * phi_mec))

    return {
        'heat': heat,
        'clusters': clusters,
        'lums': lums,
        'weights': cl_weights,
        'phi_mec': phi_mec,
        'eff_phi_d': eff_phi_d,
        'rad_per_px': rad_per_px,
        'fallback_la': None,
    }


def compute_la_from_analysis(
    analysis: dict,
    geometry: ViewingGeometry,
    loss_mode: str = "square"
) -> tuple[float, float]:
    """Оптимизирует La по готовому анализу кластеров для выбранного лосса."""
    if not analysis['clusters']:
        return float(analysis['fallback_la']), float(analysis['rad_per_px'])

    jnd = FoveatedJND(geometry=geometry, angular_size_rad=analysis['rad_per_px'])
    la = jnd.find_la(
        analysis['lums'],
        weights=analysis['weights'],
        angular_sizes=analysis['phi_mec'],
        loss_mode=loss_mode
    )
    return float(la), float(analysis['eff_phi_d'])


def estimate_adaptation_la(
    img_rgb: np.ndarray,
    m_unisal,
    geometry: ViewingGeometry,
    retina: RetinalBiology,
    converter: ImageConverter,
    loss_mode: str = "square",
    top_pct: float = 5.0,
    eps: float = 4.0,
    min_samples: int = 10
) -> tuple[float, float]:
    """Оценивает яркость адаптации La через UNISAL + DBSCAN + R_mec."""
    analysis = analyze_attention_clusters(
        img_rgb, m_unisal, geometry, retina, converter,
        top_pct=top_pct, eps=eps, min_samples=min_samples
    )
    return compute_la_from_analysis(analysis, geometry, loss_mode=loss_mode)


def render_jnd_iterative(
    img_rgb_1080: np.ndarray,
    m_unisal,
    geometry: ViewingGeometry,
    retina: RetinalBiology,
    scene_l_min: float,
    scene_l_max: float,
    disp_l_min: float = 0.29,
    disp_l_max: float = 300.0,
    loss_mode: str = "square",
    init_la_disp: float | None = None,
    max_iters: int = 10,
    tol: float = 0.5,
    damping: float = 0.7,
    scene_analysis: dict | None = None,
    verbose: bool = True
) -> dict:
    """Линейно отображает целые уровни JND сцены в целые уровни JND дисплея и итеративно сводит La дисплея."""
    conv_scene = ImageConverter(L_MIN=scene_l_min, L_MAX=scene_l_max)
    xyzL_scene = conv_scene.RGB_to_xyzL(img_rgb_1080)
    L_scene = xyzL_scene[..., 3]

    if scene_analysis is None:
        scene_analysis = analyze_attention_clusters(
            img_rgb_1080, m_unisal, geometry, retina, conv_scene
        )
    la_scene, phi_scene = compute_la_from_analysis(
        scene_analysis, geometry, loss_mode=loss_mode
    )

    jnd_scene = FoveatedJND(geometry=geometry, angular_size_rad=phi_scene)
    jnd_scene.la = la_scene
    jnd_scene.build_level_boundaries(l_min=scene_l_min, l_max=scene_l_max, phi_d=phi_scene)

    k_scene = jnd_scene.l_to_k(L_scene)
    k_scene_min = int(np.min(k_scene))
    k_scene_max = int(np.max(k_scene))

    conv_disp = ImageConverter(L_MIN=disp_l_min, L_MAX=disp_l_max)
    if init_la_disp is None:
        raw_init = float(np.mean(conv_disp.RGB_to_xyzL(img_rgb_1080)[..., 3]))
    else:
        raw_init = float(init_la_disp)
    la_disp = float(np.clip(raw_init, disp_l_min, disp_l_max))
    phi_disp = phi_scene
    la_measured = la_disp
    converged = False
    history = []
    rgb_disp = img_rgb_1080.copy()

    cur_damping = float(damping)
    prev_signed_diff: float | None = None
    best_diff = float("inf")
    best_rgb = rgb_disp
    best_la_disp = la_disp
    best_la_measured = la_measured
    best_phi_disp = phi_disp

    for it in range(max_iters):
        t0 = time.perf_counter()
        jnd_disp = FoveatedJND(geometry=geometry, angular_size_rad=phi_disp)
        jnd_disp.la = la_disp
        jnd_disp.build_level_boundaries(l_min=disp_l_min, l_max=disp_l_max, phi_d=phi_disp)

        k_disp_min = int(jnd_disp.k_grid[0])
        k_disp_max = int(jnd_disp.k_grid[-1])

        if k_scene_max > k_scene_min:
            scaled_k = k_disp_min + ((k_scene - k_scene_min) / (k_scene_max - k_scene_min)) * (k_disp_max - k_disp_min)
            k_disp = np.clip(np.rint(scaled_k).astype(np.int64), k_disp_min, k_disp_max)
        else:
            k_disp = np.full(k_scene.shape, int(round(0.5 * (k_disp_min + k_disp_max))), dtype=np.int64)

        L_disp = jnd_disp.k_to_l(k_disp)
        xyzL_disp = xyzL_scene.copy()
        xyzL_disp[..., 3] = L_disp
        rgb_disp = conv_disp.xyzL_to_RGB(xyzL_disp)

        la_measured, phi_measured = estimate_adaptation_la(
            rgb_disp, m_unisal, geometry, retina, conv_disp,
            loss_mode=loss_mode
        )
        signed_diff = la_measured - la_disp
        diff = abs(signed_diff)
        dt = time.perf_counter() - t0
        if verbose:
            print(
                f"  [{loss_mode}] iter {it + 1}/{max_iters}: "
                f"la_in={la_disp:.2f} -> la_out={la_measured:.2f} "
                f"(|ΔLa|={diff:.2f}, levels={len(jnd_disp.k_grid)}, {dt:.1f}s)",
                flush=True
            )
        history.append({
            'iter': it + 1,
            'la_in': la_disp,
            'la_out': la_measured,
            'diff': diff,
            'n_levels': len(jnd_disp.k_grid),
            'phi_disp': phi_disp,
        })

        if diff < best_diff:
            best_diff = diff
            best_rgb = rgb_disp.copy()
            best_la_disp = la_disp
            best_la_measured = la_measured
            best_phi_disp = phi_disp

        if diff <= tol:
            converged = True
            break

        if prev_signed_diff is not None and (signed_diff * prev_signed_diff < 0.0):
            cur_damping = max(0.1, cur_damping * 0.5)
        prev_signed_diff = signed_diff

        la_disp = float(np.clip(la_disp + cur_damping * signed_diff, disp_l_min, disp_l_max))
        phi_disp = phi_measured

    return {
        'rgb': best_rgb,
        'la_scene': la_scene,
        'la_disp': best_la_disp,
        'la_measured': best_la_measured,
        'phi_scene': phi_scene,
        'phi_disp': best_phi_disp,
        'converged': converged,
        'history': history
    }
