"""Real-world surface area from one photo: MoGe-2 metric depth + intrinsics + normals.

Each pixel covers a patch of surface. At depth z, a pixel of a camera with focal lengths fx, fy (pixels)
spans z/fx by z/fy metres on a plane facing the camera; a surface tilted away by angle theta covers
1/cos(theta) more. Summing over a class's pixels gives its visible area. Only visible surface counts:
whatever hides it (furniture, people) is not added back."""
from __future__ import annotations

import numpy as np

M2_TO_FT2 = 10.763910416709722
MIN_COS = 0.1  # grazing angles: cap the 1/cos blow-up (surfaces seen almost edge-on)


def pixel_areas(depth: np.ndarray, normal: np.ndarray, intrinsics) -> np.ndarray:
    """depth [H,W] metres (0 or inf = unknown), normal [H,W,3] camera space, intrinsics (fx, fy, cx, cy)
    normalised to the image size -> area in m^2 per pixel (0 where depth unknown)."""
    h, w = depth.shape
    fx, fy, cx, cy = [float(v) for v in intrinsics]
    fxp, fyp = fx * w, fy * h
    u = (np.arange(w, dtype=np.float32) + 0.5) / w
    v = (np.arange(h, dtype=np.float32) + 0.5) / h
    rx = (u[None, :] - cx) * w / fxp
    ry = (v[:, None] - cy) * h / fyp
    ray = np.stack(np.broadcast_arrays(rx, ry, np.ones((h, w), np.float32)), -1)
    ray /= np.linalg.norm(ray, axis=-1, keepdims=True)
    n = normal.astype(np.float32)
    n = n / (np.linalg.norm(n, axis=-1, keepdims=True) + 1e-6)
    cos = np.clip(np.abs((n * ray).sum(-1)), MIN_COS, 1.0)
    z = depth.astype(np.float32)
    ok = np.isfinite(z) & (z > 0)
    # pixel solid angle = ray_z^3 / (fxp*fyp); surface patch = r^2 * solid angle / cos, with r = z / ray_z
    z2 = np.where(ok, z, 0) ** 2
    return np.where(ok, z2 * ray[..., 2] / (fxp * fyp) / cos, 0).astype(np.float32)


def class_areas(label: np.ndarray, area: np.ndarray, classes: list[dict]) -> dict[str, float]:
    out = {}
    for c in classes:
        if c["index"] > 1:
            m = label == c["index"]
            out[c["name"]] = round(float(area[m].sum()), 3)
    return out
