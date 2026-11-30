import numpy as np

from src.utils.jnd import FoveatedJND
from visual_experiments.jnd_renderer import estimate_adaptation_la


def rgb_to_xzk(
    img_rgb,
    m_unisal,
    geometry,
    retina,
    converter,
    loss_mode="square",
    return_inv_d=False,
):
    xyzL = converter.RGB_to_xyzL(img_rgb)
    l_map = xyzL[..., 3]

    la, _ = estimate_adaptation_la(
        img_rgb, m_unisal, geometry, retina, converter, loss_mode=loss_mode
    )

    phi_px = geometry.rad_per_px(img_rgb.shape[1])
    jnd = FoveatedJND(geometry=geometry, angular_size_rad=phi_px)
    jnd.la = la
    jnd.build_level_boundaries(
        l_min=converter.L_MIN, l_max=converter.L_MAX, phi_d=phi_px
    )

    k_map = jnd.l_to_k(l_map)
    xzk = np.stack([xyzL[..., 0], xyzL[..., 2], k_map], axis=0)
    if return_inv_d:
        d_map = np.maximum(jnd.D(L=l_map, La=la, phi_d=phi_px), 1e-12)
        inv_d = (1.0 / d_map).astype(np.float32)
        return xzk, inv_d
    return xzk
