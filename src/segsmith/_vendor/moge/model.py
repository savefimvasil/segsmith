# Adapted from MoGe moge/model/v2.py and moge/utils/geometry_torch.py (https://github.com/microsoft/MoGe),
# MIT License, Copyright (c) Microsoft Corporation. Inference only.
from functools import partial
from pathlib import Path
from typing import Any, Dict, Optional

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from .modules.conv_stack import ConvStack
from .modules.dinov2_encoder import DINOv2Encoder
from .modules.mlp import MLP


def normalized_view_plane_uv(width, height, aspect_ratio=None, dtype=None, device=None):
    if aspect_ratio is None:
        aspect_ratio = width / height
    span_x = aspect_ratio / (1 + aspect_ratio ** 2) ** 0.5
    span_y = 1 / (1 + aspect_ratio ** 2) ** 0.5
    u = torch.linspace(-span_x * (width - 1) / width, span_x * (width - 1) / width, width, dtype=dtype, device=device)
    v = torch.linspace(-span_y * (height - 1) / height, span_y * (height - 1) / height, height, dtype=dtype, device=device)
    u, v = torch.meshgrid(u, v, indexing="xy")
    return torch.stack([u, v], dim=-1)


def _solve_focal_shift(uv: np.ndarray, xyz: np.ndarray):
    from scipy.optimize import least_squares

    uv, xy, z = uv.reshape(-1, 2), xyz[..., :2].reshape(-1, 2), xyz[..., 2].reshape(-1)

    def fn(uv, xy, z, shift):
        xy_proj = xy / (z + shift)[:, None]
        f = (xy_proj * uv).sum() / np.square(xy_proj).sum()
        return (f * xy_proj - uv).ravel()

    sol = least_squares(partial(fn, uv, xy, z), x0=0, ftol=1e-3, method="lm")
    shift = sol["x"].squeeze().astype(np.float32)
    xy_proj = xy / (z + shift)[:, None]
    focal = (xy_proj * uv).sum() / np.square(xy_proj).sum()
    return float(shift), float(focal)


def recover_focal_shift(points: torch.Tensor, mask: Optional[torch.Tensor], size=(64, 64)):
    """points [H,W,3] affine point map, mask [H,W] -> (focal relative to half diagonal, z shift)."""
    h, w = points.shape[:2]
    uv = normalized_view_plane_uv(w, h, dtype=points.dtype, device=points.device)
    p = F.interpolate(points.permute(2, 0, 1)[None], size, mode="nearest")[0].permute(1, 2, 0).cpu().numpy()
    u = F.interpolate(uv.permute(2, 0, 1)[None], size, mode="nearest")[0].permute(1, 2, 0).cpu().numpy()
    if mask is not None:
        m = F.interpolate(mask.float()[None, None], size, mode="nearest")[0, 0].cpu().numpy() > 0
        p, u = p[m], u[m]
    if len(u) < 2:
        return 1.0, 0.0
    shift, focal = _solve_focal_shift(u, p)
    return focal, shift


class MoGeModel(nn.Module):
    def __init__(self, encoder, neck, points_head=None, mask_head=None, normal_head=None, scale_head=None,
                 remap_output="linear", num_tokens_range=(1200, 3600), **_):
        super().__init__()
        self.remap_output = remap_output
        self.num_tokens_range = list(num_tokens_range)
        self.encoder = DINOv2Encoder(**encoder)
        self.neck = ConvStack(**neck)
        if points_head is not None:
            self.points_head = ConvStack(**points_head)
            self.points_head.fp32_output_projection = True
        if mask_head is not None:
            self.mask_head = ConvStack(**mask_head)
        if normal_head is not None:
            self.normal_head = ConvStack(**normal_head)
            self.normal_head.fp32_output_projection = True
        if scale_head is not None:
            self.scale_head = MLP(**scale_head)

    @classmethod
    def from_pretrained(cls, name_or_path: str, **hf_kwargs) -> "MoGeModel":
        if Path(name_or_path).exists():
            path = Path(name_or_path)
            if path.is_dir():
                path = path / "model.pt"
        else:
            from huggingface_hub import hf_hub_download

            path = hf_hub_download(repo_id=name_or_path, filename="model.pt", **hf_kwargs)
        ckpt = torch.load(path, map_location="cpu", weights_only=True)
        model = cls(**ckpt["model_config"])
        missing, unexpected = model.load_state_dict(ckpt["model"], strict=False)
        if missing:
            raise RuntimeError(f"MoGe checkpoint is missing {len(missing)} parameters: {missing[:5]}")
        return model

    def _remap_points(self, points):
        if self.remap_output == "exp":
            xy, z = points.split([2, 1], dim=-1)
            z = torch.exp(z)
            return torch.cat([xy * z, z], dim=-1)
        if self.remap_output == "sinh":
            return torch.sinh(points)
        if self.remap_output == "sinh_exp":
            xy, z = points.split([2, 1], dim=-1)
            return torch.cat([torch.sinh(xy), torch.exp(z)], dim=-1)
        return points

    def forward(self, image: torch.Tensor, num_tokens: int) -> Dict[str, torch.Tensor]:
        b, _, img_h, img_w = image.shape
        device, dtype = image.device, image.dtype
        ar = img_w / img_h
        base_h, base_w = round((num_tokens / ar) ** 0.5), round((num_tokens * ar) ** 0.5)
        features, cls_token = self.encoder(image, base_h, base_w, return_class_token=True)
        features = [features, None, None, None, None]
        for level in range(5):
            uv = normalized_view_plane_uv(base_w * 2 ** level, base_h * 2 ** level, ar, dtype=dtype, device=device)
            uv = uv.permute(2, 0, 1).unsqueeze(0).expand(b, -1, -1, -1)
            features[level] = uv if features[level] is None else torch.cat([features[level], uv], dim=1)
        features = self.neck(features)
        out: Dict[str, Any] = {}
        for name in ("points", "normal", "mask"):
            head = getattr(self, name + "_head", None)
            if head is not None:
                v = F.interpolate(head(features)[-1], (img_h, img_w), mode="bilinear", align_corners=False)
                out[name] = v
        if "points" in out:
            out["points"] = self._remap_points(out["points"].permute(0, 2, 3, 1))
        if "normal" in out:
            out["normal"] = F.normalize(out["normal"].permute(0, 2, 3, 1), dim=-1)
        if "mask" in out:
            out["mask"] = out["mask"].squeeze(1).sigmoid()
        if hasattr(self, "scale_head"):
            out["metric_scale"] = self.scale_head(cls_token).squeeze(1).exp()
        return out

    @staticmethod
    def depth_from_output(out: Dict[str, torch.Tensor], index: int = 0):
        """Metric depth [H,W] (inf where MoGe's validity mask is off), plus fx, fy, cx, cy normalised to image size."""
        points = out["points"][index].float()
        h, w = points.shape[:2]
        ar = w / h
        mask = out["mask"][index] > 0.5 if "mask" in out else None
        focal, shift = recover_focal_shift(points, mask)
        depth = points[..., 2] + shift
        if "metric_scale" in out:
            depth = depth * out["metric_scale"][index].float()
        valid = depth > 0 if mask is None else mask & (depth > 0)
        depth = torch.where(valid, depth, torch.full_like(depth, float("inf")))
        fx = focal / 2 * (1 + ar ** 2) ** 0.5 / ar
        fy = focal / 2 * (1 + ar ** 2) ** 0.5
        return depth, (fx, fy, 0.5, 0.5)
