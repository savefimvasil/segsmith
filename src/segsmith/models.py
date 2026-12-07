"""Model runners. Everything is downloaded from the official Hugging Face repos on first use (about 4 GB in
all) and cached by huggingface_hub (~/.cache/huggingface). Nothing is bundled."""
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


class ModelError(RuntimeError):
    """A model could not be loaded; the message says what to do."""


class AccessError(ModelError):
    pass


SAM3_HELP = """
SAM 3 weights are gated by Meta and could not be downloaded ({detail}).

  1. Open https://huggingface.co/facebook/sam3 while logged in to Hugging Face, fill in the access form and
     accept the SAM License (you only do this once; access may take a while to be granted).
  2. Create a token at https://huggingface.co/settings/tokens (type "Read").
  3. Log in on this machine:   hf auth login     (or set HF_TOKEN=<your token>)

Then run the same command again. `segsmith check` tests access without labelling anything.
"""

OFFLINE_HELP = """
{name}: {repo} is not in the local Hugging Face cache and could not be downloaded ({detail}).
Check the internet connection (the first run downloads the models from huggingface.co){offline},
or point {option} at a folder with the model files.{gated}
"""

OFFLINE_FLAG = "\nand that HF_HUB_OFFLINE / TRANSFORMERS_OFFLINE are not set"
GATED_TOO = """
If the connection is fine: SAM 3 is gated. Get access on https://huggingface.co/facebook/sam3 and run
`hf auth login` (`segsmith check` tests it)."""

NO_FOLDER = """
{name}: {option} points at {repo}, which is not a folder.
Give the folder that holds the model files (config.json, model.safetensors, ...) or a Hugging Face repo id.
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
        raise SystemExit("--device cuda: no CUDA GPU visible to PyTorch (is the CUDA build of torch installed?)")
    if name == "mps" and not (getattr(torch.backends, "mps", None) and torch.backends.mps.is_available()):
        raise SystemExit("--device mps: Apple Metal (MPS) is not available")
    return name


def half_dtype(device: str, half: bool):
    """float16 on a GPU when asked for, else float32 (half precision on a CPU is slower, not faster)."""
    import torch

    return torch.float16 if half and device != "cpu" else torch.float32


def _is_access_error(e: BaseException) -> bool:
    text = f"{type(e).__name__} {e}".lower()
    return any(k in text for k in ("gated", "401", "403", "access to model", "restricted", "authenticat"))


def _chain(e: BaseException):
    seen = 0
    while e is not None and seen < 10:
        yield e
        e, seen = e.__cause__ or e.__context__, seen + 1


def _offline_flag() -> bool:
    return any(os.environ.get(k, "").strip().lower() in ("1", "true", "yes", "on") for k in ("HF_HUB_OFFLINE", "TRANSFORMERS_OFFLINE"))


def _is_offline_error(e: BaseException) -> bool:
    text = " ".join(f"{type(x).__name__} {x}" for x in _chain(e)).lower()
    return any(k in text for k in ("connect", "offline", "localentrynotfound", "timed out", "timeout", "name resolution",
                                   "nodename nor servname", "cached files", "network",
                                   # what transformers says when nothing is cached and nothing could be fetched
                                   "can't load", "is not a local folder", "disk cache"))


def _looks_like_path(repo: str) -> bool:
    """A file system path rather than a Hugging Face repo id ("owner/name")."""
    return (repo.startswith(("/", ".", "~")) or "\\" in repo or repo.count("/") > 1
            or (len(repo) > 1 and repo[1] == ":") or os.path.exists(repo))


def local_or_repo(repo: str) -> str:
    """`~` in a folder given through an environment variable is not expanded by the shell: do it here."""
    return os.path.expanduser(repo) if repo.startswith("~") else repo


def _load_error(name: str, repo: str, option: str, e: Exception) -> Exception:
    """A clearer error for the usual reasons a model does not load; the original one otherwise."""
    if os.path.isdir(repo):
        return e
    if _looks_like_path(repo):
        return ModelError(NO_FOLDER.format(name=name, repo=repo, option=option))
    if name == "SAM 3" and _is_access_error(e):
        return AccessError(SAM3_HELP.format(detail=type(e).__name__))
    if _is_offline_error(e):
        return ModelError(OFFLINE_HELP.format(name=name, repo=repo, detail=type(e).__name__, option=option,
                                              offline=OFFLINE_FLAG if _offline_flag() else "",
                                              gated=GATED_TOO if name == "SAM 3" else ""))
    return e


def _transformers(*names):
    try:
        import transformers
    except ImportError as e:
        raise ModelError("the `transformers` package is missing: pip install 'transformers>=5.0'") from e
    try:
        return [getattr(transformers, n) for n in names]
    except AttributeError as e:
        raise ModelError(f"transformers {transformers.__version__} is too old for segsmith (no {names[0]}): "
                         "pip install -U 'transformers>=5.0'") from e


class Sam3:
    """SAM 3 with text (concept) prompts: vision features once per image, then one pass per prompt."""

    def __init__(self, device: str, repo: str = SAM3_REPO, half: bool = False):
        import torch

        model_cls, proc_cls = _transformers("Sam3Model", "Sam3Processor")
        repo = local_or_repo(repo)
        self.dtype = half_dtype(device, half)
        try:
            self.proc = proc_cls.from_pretrained(repo)
            self.model = model_cls.from_pretrained(repo, dtype=self.dtype).eval().to(device)
        except Exception as e:  # noqa: BLE001
            err = _load_error("SAM 3", repo, "--sam3-model", e)
            if err is e:
                raise
            raise err from e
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
            ve = self.model.get_vision_features(pixel_values=ii.pixel_values.to(self.dtype))
            for q in prompts:
                t = self._prompt(q)
                r = self.model(vision_embeds=ve, input_ids=t.input_ids, attention_mask=t.attention_mask)
                if self.dtype != torch.float32:      # thresholds and mask resizing in full precision
                    for k, v in list(r.items()):
                        if torch.is_tensor(v) and v.is_floating_point():
                            r[k] = v.float()
                rr = self.proc.post_process_instance_segmentation(
                    r, threshold=threshold, mask_threshold=0.5, target_sizes=[size])[0]
                masks = rr["masks"].bool().cpu().numpy()
                scores = rr["scores"].float().cpu().numpy()
                out[q] = [(float(s), m) for s, m in zip(scores, masks)]
        return out


class OneFormer:
    """OneFormer Swin-T ADE20K, semantic task, input squashed to 768x768 -> argmax at the label size."""

    def __init__(self, device: str, repo: str = ONEFORMER_REPO, half: bool = False):
        import torch

        model_cls, proc_cls = _transformers("OneFormerForUniversalSegmentation", "OneFormerProcessor")
        repo = local_or_repo(repo)
        self.dtype = half_dtype(device, half)
        try:
            self.proc = proc_cls.from_pretrained(repo)
            self.model = model_cls.from_pretrained(repo).eval().to(device=device, dtype=self.dtype)
        except Exception as e:  # noqa: BLE001
            err = _load_error("OneFormer", repo, "--oneformer-model", e)
            if err is e:
                raise
            raise err from e
        self.device = device
        self.torch = torch

    def __call__(self, image: Image.Image, size: tuple[int, int]) -> np.ndarray:
        torch = self.torch
        import torch.nn.functional as F

        sq = image.resize((ONEFORMER_SIZE, ONEFORMER_SIZE), Image.BILINEAR)
        inp = self.proc(images=sq, task_inputs=["semantic"], return_tensors="pt", do_resize=False)
        inp = {k: (v.to(self.dtype) if v.is_floating_point() else v).to(self.device) for k, v in inp.items()}
        with torch.inference_mode():
            o = self.model(**inp)
            cls = o.class_queries_logits.float().softmax(-1)[..., :-1]
            masks = o.masks_queries_logits.float().sigmoid()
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

        repo = local_or_repo(repo)
        try:
            self.model = MoGeModel.from_pretrained(repo).eval().to(device)
        except Exception as e:  # noqa: BLE001
            err = _load_error("MoGe-2", repo, "--moge-model", e)
            if err is e:
                raise
            raise err from e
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
