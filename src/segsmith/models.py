"""Model runners. Everything is downloaded from the official Hugging Face repos on first use and cached
by huggingface_hub (~/.cache/huggingface). Nothing is bundled."""
from __future__ import annotations

import os
import warnings

import numpy as np
from PIL import Image

# Official repos; an environment variable may point at a local copy of the same weights (offline machines).
SAM3_REPO = os.environ.get("SEGSMITH_SAM3_MODEL", "facebook/sam3")
ONEFORMER_REPO = os.environ.get("SEGSMITH_ONEFORMER_MODEL", "shi-labs/oneformer_ade20k_swin_tiny")
MOGE_REPO = os.environ.get("SEGSMITH_MOGE_MODEL", "Ruicheng/moge-2-vitb-normal")
ONEFORMER_SIZE = 768
MOGE_TOKENS = 2500


class AccessError(RuntimeError):
    pass


SAM3_HELP = """
SAM 3 weights are gated by Meta and could not be downloaded ({detail}).

  1. Open https://huggingface.co/facebook/sam3 while logged in to Hugging Face and accept the
     SAM License (you only do this once; access may take a while to be granted).
  2. Create a token at https://huggingface.co/settings/tokens (type "Read").
  3. Log in on this machine:   hf auth login     (or set HF_TOKEN=<your token>)

Then run the same command again. `segsmith check` tests access without labelling anything.
"""


def pick_device(name: str = "auto") -> str:
    import torch

    if name == "auto":
        if torch.cuda.is_available():
            return "cuda"
        if getattr(torch.backends, "mps", None) and torch.backends.mps.is_available():
            return "mps"
        return "cpu"
    if name == "cuda" and not torch.cuda.is_available():
        raise SystemExit("--device cuda: no CUDA GPU visible to PyTorch")
    if name == "mps" and not torch.backends.mps.is_available():
        raise SystemExit("--device mps: Apple Metal (MPS) is not available")
    return name


def _is_access_error(e: Exception) -> bool:
    text = f"{type(e).__name__} {e}".lower()
    return any(k in text for k in ("gated", "401", "403", "access to model", "restricted", "authenticat"))


class Sam3:
    """SAM 3 with text (concept) prompts: vision features once per image, then one pass per prompt."""

    def __init__(self, device: str, repo: str = SAM3_REPO):
        import torch
        from transformers import Sam3Model, Sam3Processor

        try:
            self.proc = Sam3Processor.from_pretrained(repo)
            self.model = Sam3Model.from_pretrained(repo).eval().to(device)
        except Exception as e:  # noqa: BLE001
            if not os.path.isdir(repo) and _is_access_error(e):
                raise AccessError(SAM3_HELP.format(detail=type(e).__name__)) from e
            raise
        self.device = device
        self.torch = torch
        self._text: dict[str, dict] = {}

    def _prompt(self, q: str):
        if q not in self._text:
            with self.torch.inference_mode():
                self._text[q] = self.proc(text=q, return_tensors="pt").to(self.device)
        return self._text[q]

    def __call__(self, image: Image.Image, prompts: list[str], size: tuple[int, int], threshold: float):
        """-> {prompt: [(score, bool mask [h, w]), ...]} at size (h, w)."""
        torch = self.torch
        out: dict[str, list] = {}
        with torch.inference_mode():
            ii = self.proc(images=image, return_tensors="pt").to(self.device)
            ve = self.model.get_vision_features(pixel_values=ii.pixel_values)
            for q in prompts:
                t = self._prompt(q)
                r = self.model(vision_embeds=ve, input_ids=t.input_ids, attention_mask=t.attention_mask)
                rr = self.proc.post_process_instance_segmentation(
                    r, threshold=threshold, mask_threshold=0.5, target_sizes=[size])[0]
                masks = rr["masks"].bool().cpu().numpy()
                scores = rr["scores"].float().cpu().numpy()
                out[q] = [(float(s), m) for s, m in zip(scores, masks)]
        return out


class OneFormer:
    """OneFormer Swin-T ADE20K, semantic task, input squashed to 768x768 -> argmax at the label size."""

    def __init__(self, device: str, repo: str = ONEFORMER_REPO):
        import torch
        from transformers import OneFormerForUniversalSegmentation, OneFormerProcessor

        self.proc = OneFormerProcessor.from_pretrained(repo)
        self.model = OneFormerForUniversalSegmentation.from_pretrained(repo).eval().float().to(device)
        self.device = device
        self.torch = torch

    def __call__(self, image: Image.Image, size: tuple[int, int]) -> np.ndarray:
        torch = self.torch
        import torch.nn.functional as F

        sq = image.resize((ONEFORMER_SIZE, ONEFORMER_SIZE), Image.BILINEAR)
        inp = self.proc(images=sq, task_inputs=["semantic"], return_tensors="pt", do_resize=False)
        inp = {k: (v.float() if v.is_floating_point() else v).to(self.device) for k, v in inp.items()}
        with torch.inference_mode():
            o = self.model(**inp)
            cls = o.class_queries_logits.softmax(-1)[..., :-1]
            masks = o.masks_queries_logits.sigmoid()
            seg = torch.einsum("bqc,bqhw->bchw", cls, masks)
            best_v, best_i = None, None
            for c0 in range(0, seg.shape[1], 30):  # upsample in chunks: bounded memory at large label sizes
                up = F.interpolate(seg[:, c0:c0 + 30], size, mode="bilinear", align_corners=False)[0]
                v, i = up.max(0)
                i = i + c0
                if best_v is None:
                    best_v, best_i = v, i
                else:
                    better = v > best_v
                    best_v = torch.where(better, v, best_v)
                    best_i = torch.where(better, i, best_i)
        return best_i.cpu().numpy().astype(np.uint8)


class MoGe:
    """MoGe-2 ViT-B (normals head): camera-space normals, optional metric depth."""

    def __init__(self, device: str, repo: str = MOGE_REPO):
        import torch

        os.environ.setdefault("XFORMERS_DISABLED", "1")
        from ._vendor.moge import MoGeModel

        self.model = MoGeModel.from_pretrained(repo).eval().to(device)
        self.device = device
        self.torch = torch

    def __call__(self, image: Image.Image, size: tuple[int, int], depth=False):
        torch = self.torch
        import torch.nn.functional as F

        x = torch.from_numpy(np.array(image)).float().permute(2, 0, 1)[None].to(self.device) / 255
        with torch.inference_mode(), warnings.catch_warnings():
            warnings.simplefilter("ignore")
            out = self.model(x, MOGE_TOKENS)
            nrm = F.interpolate(out["normal"].permute(0, 3, 1, 2), size, mode="bilinear", align_corners=False)
            nrm = nrm[0].permute(1, 2, 0).cpu().numpy()
            res = {"normal": nrm}
            if depth:
                d, intr = self.model.depth_from_output(out)
                d = torch.nan_to_num(d, posinf=0.0)[None, None]
                res["depth"] = F.interpolate(d, size, mode="nearest")[0, 0].cpu().numpy()
                res["intrinsics"] = np.array(intr, np.float32)
        return res
