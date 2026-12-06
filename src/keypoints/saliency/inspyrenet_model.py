from __future__ import annotations

import numpy as np
import torch
import torch.nn.functional as F

IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)


def load_inspyrenet_model(device: str | torch.device | None = None, mode: str = "fast"):
    """Load InSPyReNet (Swin-B) via transparent_background.Remover and return its nn.Module."""
    from transparent_background import Remover

    dev_str = str(device) if device is not None else ("cuda:0" if torch.cuda.is_available() else "cpu")
    remover = Remover(mode=mode, device=dev_str)
    model = remover.model
    model.eval()
    base_size = tuple(int(v) for v in remover.meta.base_size)
    model._inspyrenet_base_size = base_size
    return model


@torch.no_grad()
def predict_inspyrenet_attention_batch(
    model,
    imgs_rgb: np.ndarray | torch.Tensor,
    device: str | torch.device | None = None,
) -> np.ndarray:
    """Batched InSPyReNet saliency prediction with per-image normalization.

    Args:
        model: nn.Module returned by load_inspyrenet_model.
        imgs_rgb: uint8 [B, H, W, 3] numpy array or float32 [B, 3, H, W] tensor in [0, 1].
        device: optional device override (inferred from model parameters by default).

    Returns:
        float32 numpy array [B, H, W] in [0, 1].
    """
    if device is None:
        device = next(model.parameters()).device
    else:
        device = torch.device(device)

    base_h, base_w = getattr(model, "_inspyrenet_base_size", (384, 384))

    if isinstance(imgs_rgb, torch.Tensor):
        x = imgs_rgb.to(device=device, dtype=torch.float32)
        if x.ndim == 3:
            x = x.unsqueeze(0)
        orig_h, orig_w = int(x.shape[2]), int(x.shape[3])
    else:
        arr = np.asarray(imgs_rgb)
        if arr.ndim == 3:
            arr = arr[None, ...]
        orig_h, orig_w = int(arr.shape[1]), int(arr.shape[2])
        x = torch.from_numpy(arr).to(device=device, dtype=torch.float32)
        if x.max() > 1.5:
            x = x / 255.0
        x = x.permute(0, 3, 1, 2).contiguous()

    x = F.interpolate(x, size=(base_h, base_w), mode="bilinear", align_corners=False)
    mean = torch.tensor(IMAGENET_MEAN, device=device, dtype=torch.float32).view(1, 3, 1, 1)
    std = torch.tensor(IMAGENET_STD, device=device, dtype=torch.float32).view(1, 3, 1, 1)
    x = (x - mean) / std

    out = model.forward_inspyre(x)
    d0 = out["saliency"][-1]
    pred = torch.sigmoid(d0)
    p_min = pred.amin(dim=(2, 3), keepdim=True)
    p_max = pred.amax(dim=(2, 3), keepdim=True)
    pred = (pred - p_min) / (p_max - p_min + 1e-8)

    if pred.shape[-2:] != (orig_h, orig_w):
        pred = F.interpolate(pred, size=(orig_h, orig_w), mode="bilinear", align_corners=False)

    return pred[:, 0].detach().cpu().numpy().astype(np.float32)
