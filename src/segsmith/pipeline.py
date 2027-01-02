"""Batch labelling: discover photos, run the models once per photo, write outputs, keep a resumable manifest."""
from __future__ import annotations

import json
import os
import sys
import threading
import time
import traceback
import warnings
from dataclasses import dataclass, field
from functools import lru_cache
from pathlib import Path

import numpy as np
from PIL import Image, ImageOps

from . import __version__, room
from .classes import FIRST, IGNORE, ClassSpec, table
from .merge import Instance, dedupe, final_instances, merge, thing_seen, tidy
from .models import MOGE_REPO, ONEFORMER_REPO, SAM3_REPO

EXTS = {".jpg", ".jpeg", ".png", ".webp", ".bmp", ".tif", ".tiff"}
HEIF_EXTS = {".heic", ".heif"}  # read only when pillow-heif is installed
WORK = 1024          # long side the models see
MIN_SIDE = 32        # smaller images are skipped as broken
MAX_PIXELS = 500_000_000  # larger images are skipped (a 200 MP phone photo is fine, a gigapixel scan is not)
MIN_INSTANCE = 0.0005  # instances under this share of the frame are dropped
MIN_PIECE = 0.0005     # size rule: pieces of a label under this share of the frame -> ignore ...
MAX_HOLE = 0.0002      # ... and enclosed ignore holes under this share take the label around them
ABORT_AFTER = 3      # a run stops when its first photos all fail inside the models


_PIL_LIMIT = threading.Lock()   # load_photo lifts Pillow's global size limit for a moment


class BadPhoto(Exception):
    """The file could not be read as a photo (as opposed to a failure inside the models)."""


# ---------------------------------------------------------------- files

def tmp_path(path: Path) -> Path:
    return path.with_name(".tmp-" + path.name)


def atomic(path: Path, write):
    """Run write(temporary path), then move the result into place: readers never see a half-written file."""
    path = Path(path)
    tmp = tmp_path(path)
    try:
        write(tmp)
        os.replace(tmp, path)
    finally:
        if tmp.exists():
            tmp.unlink()


def write_text(path: Path, text: str):
    atomic(path, lambda t: t.write_text(text, encoding="utf-8"))


def read_json(path: Path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def read_run(out: Path) -> dict:
    """classes.json of an output folder, or a clear error when the folder is not one."""
    cj = Path(out) / "classes.json"
    if not cj.is_file():
        raise SystemExit(f"{out} is not a segsmith output folder (no classes.json). "
                         "Pass the folder you gave to `segsmith label --out`.")
    return read_json(cj)


# ---------------------------------------------------------------- inputs

@lru_cache(maxsize=1)
def image_exts() -> frozenset:
    """Extensions that can be read here: the fixed list, AVIF when Pillow has it, HEIC/HEIF with pillow-heif."""
    exts = set(EXTS)
    try:
        from PIL import features

        if features.check("avif"):
            exts.add(".avif")
    except Exception:  # noqa: BLE001
        pass
    try:
        import pillow_heif

        pillow_heif.register_heif_opener()
        exts |= HEIF_EXTS
    except ImportError:
        pass
    return frozenset(exts)


@dataclass
class Found:
    root: Path                      # folder the keys and relative paths are counted from
    items: list                     # [(path, key)]
    unsupported: list = field(default_factory=list)   # HEIC/HEIF files that cannot be read without pillow-heif

    def note(self) -> str:
        if not self.unsupported:
            return ""
        n = len(self.unsupported)
        return (f"{n} HEIC/HEIF file{'s' if n != 1 else ''} skipped (e.g. {self.unsupported[0].name}): "
                "`pip install pillow-heif` to read them, or convert them to JPEG first")


def find(inp: str | Path) -> Found:
    """Photos under a folder (recursive; hidden files, folders starting with '_' or '.' and segsmith output
    folders are skipped), a single image, or a .txt file with one path per line."""
    inp = Path(inp)
    exts = image_exts()
    unsupported: list[Path] = []
    if inp.is_file() and inp.suffix.lower() == ".txt":
        paths = []
        for line in inp.read_text(encoding="utf-8-sig").splitlines():
            line = line.strip()
            if not line or line.startswith("#"):
                continue
            q = Path(line).expanduser()
            if not q.is_absolute() and not q.exists() and (inp.parent / q).exists():
                q = inp.parent / q          # paths relative to the list file
            paths.append(q)
        try:
            root = Path(os.path.commonpath([os.path.abspath(q.parent) for q in paths])) if paths else inp.parent
        except ValueError:                  # different drives on Windows
            root = inp.parent
    elif inp.is_file():
        if inp.suffix.lower() in HEIF_EXTS - exts:
            unsupported.append(inp)
            paths = []
        else:
            paths = [inp]
        root = inp.parent
    elif inp.is_dir():
        paths, root = [], inp
        for dp, dns, fns in os.walk(inp):
            if "classes.json" in fns and "manifest.jsonl" in fns:
                dns[:] = []                 # a segsmith output folder inside the photos: not photos
                continue
            dns[:] = sorted(d for d in dns if not d.startswith((".", "_")))
            for f in sorted(fns):
                if f.startswith("."):
                    continue
                ext = Path(f).suffix.lower()
                if ext in exts:
                    paths.append(Path(dp) / f)
                elif ext in HEIF_EXTS:
                    unsupported.append(Path(dp) / f)
    else:
        raise SystemExit(f"no such file or folder: {inp}")
    return Found(root, list(zip(paths, _keys(paths, root))), unsupported)


def discover(inp: str | Path) -> list[tuple[Path, str]]:
    """-> [(path, key)]. The key names every output of a photo: its path below the input folder with '/' -> '__'
    and the extension dropped. Clashes (a.jpg + a.png, or two files that flatten to the same name) get the
    extension and then a number appended, so two photos never share a key."""
    return find(inp).items


def _rel(p: Path, root: Path) -> Path:
    try:
        return Path(os.path.abspath(p)).relative_to(os.path.abspath(root))
    except ValueError:
        return Path(p.name)


def _keys(paths: list[Path], root: Path) -> list[str]:
    base = ["__".join(_rel(p, root).with_suffix("").parts) for p in paths]
    count: dict[str, int] = {}
    for b in base:
        count[b.lower()] = count.get(b.lower(), 0) + 1   # lower(): keys become file names, some disks ignore case
    keys = [b + "_" + p.suffix.lower().lstrip(".") if count[b.lower()] > 1 else b for p, b in zip(paths, base)]
    used: set[str] = set()
    out = []
    for k in keys:
        k2, n = k, 1
        while k2.lower() in used:
            n += 1
            k2 = f"{k}_{n}"
        used.add(k2.lower())
        out.append(k2)
    return out


def _to_rgb(im: Image.Image) -> Image.Image:
    if im.mode.startswith("I") or im.mode == "F":
        # 16/32-bit greyscale: Pillow's own conversion clips at 255 (an all-white photo). Scale by bit depth.
        a = np.asarray(im).astype(np.float32)
        hi = float(a.max()) if a.size else 0.0
        if im.mode == "F":
            scale = 255.0 if hi <= 1.0 else 1.0 if hi <= 255 else 255.0 / hi
        else:
            scale = 1.0 if hi <= 255 else 255.0 / 4095 if hi <= 4095 else 255.0 / 65535 if hi <= 65535 else 255.0 / hi
        im = Image.fromarray(np.clip(a * scale, 0, 255).astype(np.uint8))
    if im.mode in ("RGBA", "LA", "PA", "RGBa", "La") or (im.mode == "P" and "transparency" in im.info):
        im = im.convert("RGBA")
        bg = Image.new("RGBA", im.size, (255, 255, 255, 255))
        im = Image.alpha_composite(bg, im)       # transparent areas become white
    return im.convert("RGB")


def load_photo(path: Path) -> Image.Image:
    """The photo as 8-bit RGB, upright (EXIF rotation applied), transparency on white."""
    with _PIL_LIMIT:
        limit = Image.MAX_IMAGE_PIXELS
        Image.MAX_IMAGE_PIXELS = None        # our own limit below, with a clearer message
        try:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore", Image.DecompressionBombWarning)
                with Image.open(path) as im:
                    w, h = im.size
                    if w * h > MAX_PIXELS:
                        raise ValueError(f"image too large ({w}x{h}, limit {MAX_PIXELS // 1_000_000} MP)")
                    if min(w, h) < MIN_SIDE:
                        raise ValueError(f"image too small ({w}x{h})")
                    im = _to_rgb(ImageOps.exif_transpose(im))
        finally:
            Image.MAX_IMAGE_PIXELS = limit
    return im


def work_image(im: Image.Image) -> Image.Image:
    w, h = im.size
    s = WORK / max(w, h)
    return im.resize((max(1, round(w * s)), max(1, round(h * s))), Image.BICUBIC) if s < 1 else im


def label_size(work: Image.Image, original: Image.Image, spec) -> tuple[int, int]:
    """(h, w) of the output maps. spec: long side in px (never larger than the photo itself), or 'full'."""
    w, h = original.size
    if spec == "full":
        return h, w
    s = min(1.0, int(spec) / max(w, h))
    return max(1, round(h * s)), max(1, round(w * s))


def find_photo(row: dict, run: dict | None = None) -> Path:
    """Where the photo of a manifest row is now: the recorded path, or the same relative path below the
    input folder of the latest run (the photo folder was moved)."""
    p = Path(row["file"])
    if p.exists():
        return p
    if run and row.get("rel") and run.get("root"):
        q = Path(run["root"]) / row["rel"]
        if q.exists():
            return q
    raise FileNotFoundError(f"photo not found: {p} (moved or deleted? label the folder again from its new place "
                            "with the same --out to update the paths)")


# ---------------------------------------------------------------- labelling

@dataclass
class Result:
    label: np.ndarray
    instances: list            # [(class position, score, mask)]
    confidence: float
    stats: dict
    timings: dict
    depth: dict | None = None
    areas: dict | None = None
    original_size: tuple[int, int] = (0, 0)   # (width, height) of the photo, upright
    work: Image.Image | None = None


@dataclass
class Labeler:
    specs: list[ClassSpec] | None          # None = room preset
    device: str
    depth: bool = False
    size: object = 1024
    tie_margin: float = 0.02
    half: bool = False                     # half precision for SAM 3 and OneFormer (GPU only)
    tidy: bool = True                      # the size rule (merge.tidy): specks -> ignore, pin-prick holes filled
    sam3_repo: str = SAM3_REPO
    oneformer_repo: str = ONEFORMER_REPO
    moge_repo: str = MOGE_REPO
    models: dict = field(default_factory=dict)

    def __post_init__(self):
        if self.specs is not None and not self.specs:
            raise ValueError("no classes given")

    @property
    def preset(self) -> bool:
        return self.specs is None

    @property
    def class_specs(self) -> list[ClassSpec]:
        return room.SPECS if self.preset else self.specs

    def classes_table(self) -> list[dict]:
        return table(self.class_specs, room.BACKGROUND_NAME if self.preset else "background")

    def needs(self) -> list[str]:
        need = ["sam3"]
        if self.preset or any(s.ade20k for s in self.specs):
            need.append("oneformer")
        if self.preset or self.depth:
            need.append("moge")
        return need

    def load(self):
        from .models import MoGe, OneFormer, Sam3

        make = {"sam3": lambda: Sam3(self.device, self.sam3_repo, half=self.half),
                "oneformer": lambda: OneFormer(self.device, self.oneformer_repo, half=self.half),
                "moge": lambda: MoGe(self.device, self.moge_repo)}
        for name in self.needs():
            if name not in self.models:
                self.models[name] = make[name]()

    def unload(self):
        """Drop the models and give their GPU memory back, e.g. before another Labeler is used in the same process."""
        self.models.clear()
        _free(self.device)

    def __call__(self, path: Path) -> Result:
        t = {}
        t0 = time.perf_counter()
        try:
            original = load_photo(path)
        except Exception as e:  # noqa: BLE001
            raise BadPhoto(f"{type(e).__name__}: {e}") from e
        work = work_image(original)
        size = label_size(work, original, self.size)
        t["load"] = time.perf_counter() - t0

        specs = self.class_specs
        prompts = room.PROMPTS if self.preset else list(dict.fromkeys(p for s in specs for p in s.prompts))
        thr = room.THRESHOLD if self.preset else min(s.threshold for s in specs)
        t0 = time.perf_counter()
        found = self.models["sam3"](work, prompts, size, thr)
        t["sam3"] = time.perf_counter() - t0

        ade = None
        if "oneformer" in self.models:
            t0 = time.perf_counter()
            ade = self.models["oneformer"](work, size)
            t["oneformer"] = time.perf_counter() - t0
        geo = None
        if "moge" in self.models:
            t0 = time.perf_counter()
            geo = self.models["moge"](work, size, depth=self.depth)
            t["moge"] = time.perf_counter() - t0

        t0 = time.perf_counter()
        h, w = size
        insts: list[Instance] = []
        if self.preset:
            union = {q: np.zeros((h, w), bool) for q in room.PROMPTS}
            for q, lst in found.items():
                for _score, m in lst:
                    union[q] |= m
            lab = room.label_room(union, ade, geo["normal"])
            insts = [Instance(room.OWNER[q], s, m) for q, lst in found.items() if q in room.OWNER for s, m in lst]
            claimed = np.zeros((h, w), bool)
            for q in room.OWNER:
                claimed |= union[q]
        else:
            by_prompt = {}
            for i, s in enumerate(specs):
                for q in s.prompts:
                    by_prompt.setdefault(q, []).append(i)
            for q, lst in found.items():
                for sc, m in lst:
                    insts += [Instance(i, sc, m) for i in by_prompt[q]]
            insts = dedupe(insts)
            lab = merge(specs, insts, ade, size, self.tie_margin)
            claimed = np.zeros((h, w), bool)
            for inst in insts:
                if inst.score >= specs[inst.cls].threshold:
                    claimed |= inst.mask
        if self.tidy:
            things, protect = (), None
            if not self.preset:
                things = {FIRST + i for i, s in enumerate(specs) if s.kind == "thing"}
                protect = thing_seen(specs, insts, ade, size)
            lab = tidy(lab, max(2, round(MIN_PIECE * h * w)), round(MAX_HOLE * h * w), things, protect)
        final = final_instances(insts, lab, specs, max(4, int(MIN_INSTANCE * h * w)))
        t["merge"] = time.perf_counter() - t0

        ignore = float((lab == IGNORE).mean())
        disagree = float((claimed & (lab == IGNORE)).mean())
        areas_px = [m.sum() for _, _, m in final]
        mean_score = float(np.average([s for _, s, _ in final], weights=areas_px)) if final else 1.0
        confidence = round((1 - ignore) * (1 - disagree) * mean_score, 4)
        stats = {"ignore": round(ignore, 4), "disagree": round(disagree, 4), "mean_score": round(mean_score, 4)}

        res = Result(lab, final, confidence, stats, t, original_size=original.size, work=work)
        if self.depth and geo is not None:
            from .geometry import M2_TO_FT2, class_areas, pixel_areas

            area = pixel_areas(geo["depth"], geo["normal"], geo["intrinsics"])
            res.depth = geo
            m2 = class_areas(lab, area, self.classes_table())
            res.areas = {"m2": m2, "ft2": {k: round(v * M2_TO_FT2, 2) for k, v in m2.items()}}
        return res


# ---------------------------------------------------------------- outputs

SUBDIRS = ("labels", "instances", "overlays", "depth")


class Output:
    """One output folder. A photo is finished when its line is in manifest.jsonl: every file of the photo is
    written to a temporary name and moved into place first, the manifest line comes last."""

    def __init__(self, out: Path, labeler: Labeler, inp: Path, overwrite=False, root: Path | None = None):
        self.out = out
        self.labeler = labeler
        for d in ("labels", "instances", "overlays"):
            (out / d).mkdir(parents=True, exist_ok=True)
        if labeler.depth:
            (out / "depth").mkdir(exist_ok=True)
        for d in SUBDIRS:                      # leftovers of a run that was killed mid-write
            for stale in (out / d).glob(".tmp-*") if (out / d).is_dir() else ():
                stale.unlink()
        self.classes = labeler.classes_table()
        inp = Path(os.path.abspath(inp))
        self.root = Path(os.path.abspath(root)) if root is not None else (inp if inp.is_dir() else inp.parent)
        run = {"tool": "segsmith", "version": __version__, "preset": "room" if labeler.preset else None,
               "label_size": labeler.size, "tie_margin": labeler.tie_margin, "tidy": labeler.tidy, "half": bool(labeler.half),
               "depth": bool(labeler.depth),
               "input": str(inp), "root": str(self.root),
               "models": {"sam3": labeler.sam3_repo, "oneformer": labeler.oneformer_repo if "oneformer" in labeler.needs() else None,
                          "moge": labeler.moge_repo if "moge" in labeler.needs() else None},
               "classes": self.classes}
        cj = out / "classes.json"
        if cj.exists() and not overwrite and read_manifest(out):   # an empty folder (a first try that failed) is free
            old = read_json(cj)
            # every setting that changes the labels (or adds depth) must match, or finished photos would
            # silently keep labels made with the old settings while classes.json claims the new ones.
            # Missing keys are folders from before the key was recorded: take the default of the time.
            same = (_class_key(old.get("classes", [])) == _class_key(self.classes)
                    and old.get("label_size") == labeler.size
                    and old.get("preset") == run["preset"]
                    and old.get("tie_margin", 0.02) == labeler.tie_margin
                    and old.get("tidy", True) == labeler.tidy
                    and old.get("half", False) == bool(labeler.half)
                    and old.get("depth", False) == bool(labeler.depth)
                    and (old.get("models") is None or old.get("models") == run["models"]))
            if not same:
                raise SystemExit(f"{out} was labelled with other classes or label size or settings. "
                                 "Use a new --out, or --overwrite to redo it.")
        write_text(cj, json.dumps(run, indent=1))
        self.manifest = out / "manifest.jsonl"
        if overwrite and self.manifest.exists():
            self.manifest.unlink()
        rows = read_manifest(out)
        self.done = set(rows)
        self.done_files = {r.get("file") for r in rows.values()}
        self.errors = open(out / "errors.jsonl", "a", encoding="utf-8")
        if self.manifest.exists() and self.manifest.stat().st_size:
            with open(self.manifest, "rb") as f:   # a line cut by a crash must not swallow the next one
                f.seek(-1, os.SEEK_END)
                cut = f.read(1) != b"\n"
            if cut:
                with open(self.manifest, "a", encoding="utf-8") as f:
                    f.write("\n")
        self.mf = open(self.manifest, "a", encoding="utf-8")

    def is_done(self, path: Path, key: str) -> bool:
        return key in self.done or os.path.abspath(path) in self.done_files

    def write(self, path: Path, key: str, r: Result):
        from .overlay import render
        from .rle import bbox, encode

        o = self.out
        h, w = r.label.shape
        ids = np.zeros((h, w), np.uint16)
        anns = []
        specs = self.labeler.class_specs
        for j, (ci, score, m) in enumerate(r.instances, 1):
            ids[m] = j
            anns.append({"id": j, "category_id": FIRST + ci, "category": specs[ci].name, "score": round(score, 4),
                         "area": int(m.sum()), "bbox": bbox(m), "segmentation": encode(m)})
        extra = None
        if r.areas:
            stuff = {s.name for s in specs if s.kind == "stuff"}
            extra = {k: f"{v:.1f} m²" for k, v in r.areas["m2"].items() if k in stuff and v > 0}
        overlay = render(r.work, r.label, self.classes, extra=extra)
        frag = json.dumps({"key": key, "width": w, "height": h, "annotations": anns})
        if r.depth is not None:
            atomic(o / "depth" / f"{key}.npz", lambda t: np.savez_compressed(
                t, depth=r.depth["depth"].astype(np.float16), normal=r.depth["normal"].astype(np.float16),
                intrinsics=r.depth["intrinsics"]))
        atomic(o / "overlays" / f"{key}.jpg", lambda t: overlay.save(t, quality=88))
        atomic(o / "instances" / f"{key}.png", lambda t: Image.fromarray(ids).save(t))
        write_text(o / "instances" / f"{key}.json", frag)
        atomic(o / "labels" / f"{key}.png", lambda t: Image.fromarray(r.label).save(t, optimize=True))
        n = r.label.size
        shares = {c["name"]: round(float((r.label == c["index"]).sum()) / n, 4) for c in self.classes}
        counts = {}
        for ci, _, _ in r.instances:
            counts[specs[ci].name] = counts.get(specs[ci].name, 0) + 1
        row = {"key": key, "file": os.path.abspath(path), "rel": _rel(Path(path), self.root).as_posix(),
               "width": r.original_size[0], "height": r.original_size[1],
               "label_size": [w, h], "shares": shares, "instances": counts, "confidence": r.confidence,
               **r.stats, "timings": {k: round(v, 3) for k, v in r.timings.items()}}
        if r.areas:
            row["area_m2"] = r.areas["m2"]
            row["area_ft2"] = r.areas["ft2"]
        self.mf.write(json.dumps(row) + "\n")
        self.mf.flush()
        return row

    def error(self, path: Path, key: str, e: BaseException):
        self.errors.write(json.dumps({"key": key, "file": os.path.abspath(path), "error": _describe(e),
                                      "time": time.strftime("%Y-%m-%dT%H:%M:%S")}) + "\n")
        self.errors.flush()

    def close(self):
        self.mf.close()
        self.errors.close()


def _describe(e: BaseException) -> str:
    return str(e) if isinstance(e, BadPhoto) else f"{type(e).__name__}: {e}"


def _class_key(rows):
    return [(r["index"], r["name"], tuple(r.get("prompts") or []), r.get("threshold"), r.get("kind"),
             tuple(a["id"] if isinstance(a, dict) else a for a in r.get("ade20k") or [])) for r in rows]


def read_manifest(out: Path) -> dict[str, dict]:
    """key -> last row, only for photos whose label PNG still exists."""
    rows = {}
    p = Path(out) / "manifest.jsonl"
    if p.exists():
        for line in p.read_text(encoding="utf-8").splitlines():
            try:
                r = json.loads(line)
                key = r["key"]
            except (json.JSONDecodeError, KeyError, TypeError):
                continue  # a line cut by a crash
            if (Path(out) / "labels" / f"{key}.png").exists():
                rows[key] = {**rows.get(key, {}), **r}
    return rows


def write_manifest(out: Path, rows: dict[str, dict]):
    write_text(Path(out) / "manifest.jsonl", "".join(json.dumps(r) + "\n" for r in rows.values()))


# ---------------------------------------------------------------- run

def peak_rss_gb() -> float | None:
    try:
        import resource
    except ImportError:          # Windows
        return None
    r = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return round(r / 1e9 if sys.platform == "darwin" else r / 1e6, 2)


def _hint(e: BaseException, labeler: Labeler) -> str:
    text = f"{type(e).__name__} {e}".lower()
    if "out of memory" in text or "outofmemory" in text:
        tips = ["close other programs that use the GPU", "a smaller --label-size"]
        if labeler.device != "cpu" and not labeler.half:
            tips.insert(0, "--half (half precision, about half the model memory)")
        return "Out of memory. Try: " + "; ".join(tips) + "; or --device cpu."
    if labeler.device == "mps":
        return "If this is a Metal (MPS) problem, `--device cpu` is slower but always works. Updating PyTorch may help too."
    if labeler.half:
        return "Try again without --half."
    return "Set SEGSMITH_DEBUG=1 for the full traceback."


def run(inp, out, labeler: Labeler, *, limit=None, overwrite=False, sheets=False, exports=("coco",),
        review_below=0.6, quiet=False) -> dict:
    from tqdm import tqdm

    out = Path(out)
    found = find(inp)
    items = found.items
    say = (lambda *a: None) if quiet else (lambda *a: print(*a, file=sys.stderr, flush=True))
    if limit:
        items = items[:limit]
    if not items:
        raise SystemExit(f"no photos found in {inp} ({', '.join(sorted(image_exts()))})"
                         + (f"\n{found.note()}" if found.unsupported else ""))
    if found.unsupported:
        say(found.note())
    o = Output(out, labeler, Path(inp), overwrite, root=found.root)
    todo = [(p, k) for p, k in items if not o.is_done(p, k)]
    skipped = len(items) - len(todo)
    say(f"segsmith {__version__}: {len(items)} photo{'s' if len(items) != 1 else ''}, {skipped} already done, "
        f"{len(todo)} to label on {labeler.device}" + (" (half precision)" if labeler.half and labeler.device != "cpu" else ""))
    t_load = time.perf_counter()
    try:
        if todo:
            say("loading models (the first run downloads them, about 4 GB) ...")
            labeler.load()
    except KeyboardInterrupt:
        o.close()
        raise SystemExit("\ninterrupted while loading the models - nothing was labelled") from None
    except BaseException:
        o.close()
        raise
    t_load = time.perf_counter() - t_load
    done, failed, model_failed = 0, 0, 0
    t_start = time.perf_counter()
    interrupted = False
    fatal: BaseException | None = None
    bar = tqdm(todo, unit="photo", dynamic_ncols=True, disable=quiet or not todo, smoothing=0.1)
    try:
        for p, k in bar:
            try:
                r = labeler(p)
                o.write(p, k, r)
                done += 1
            except KeyboardInterrupt:
                raise
            except Exception as e:  # noqa: BLE001 - one bad photo must not stop a batch
                failed += 1
                o.error(p, k, e)
                if os.environ.get("SEGSMITH_DEBUG"):
                    traceback.print_exc()
                _free(labeler.device)
                if not isinstance(e, BadPhoto):
                    model_failed += 1
                    if done == 0 and model_failed >= ABORT_AFTER:   # not the photos: every further one would fail too
                        fatal = e
                        break
            bar.set_postfix_str(f"{failed} failed")
            if (done + failed) % 25 == 0:
                _free(labeler.device)
    except KeyboardInterrupt:
        interrupted = True
        say("\ninterrupted - finished photos are saved; run the same command to continue")
    finally:
        bar.close()
        o.close()
    wall = time.perf_counter() - t_start
    if fatal is not None:
        raise SystemExit(f"stopped: the first {model_failed} photos all failed inside the models, so the rest would too.\n"
                         f"  {type(fatal).__name__}: {fatal}\n{_hint(fatal, labeler)}")

    from .export import export_all

    rows = read_manifest(out)
    written = export_all(out, exports) if rows else []
    if sheets and rows:
        from .overlay import contact_sheets

        n = contact_sheets(out / "overlays", out / "sheets", keys=list(rows))
        written.append(f"sheets/ ({n})")
    summary = summarise(rows, o.classes, done=done, failed=failed, skipped=skipped, wall=wall, load=t_load,
                        device=labeler.device, review_below=review_below, interrupted=interrupted)
    summary["outputs"] = written
    write_text(out / "summary.json", json.dumps(summary, indent=1))
    if not quiet:
        print_summary(summary, out)
    return summary


def _free(device):
    import gc

    gc.collect()
    try:
        import torch

        if device == "mps":
            torch.mps.empty_cache()
        elif device == "cuda":
            torch.cuda.empty_cache()
    except Exception:  # noqa: BLE001
        pass


def summarise(rows: dict, classes, *, done, failed, skipped, wall, load, device, review_below, interrupted=False):
    vals = list(rows.values())
    shares = {c["name"]: round(float(np.mean([r["shares"].get(c["name"], 0) for r in vals])), 4) for c in classes} if vals else {}
    conf = np.array([r.get("confidence", 1.0) for r in vals]) if vals else np.zeros(0)
    low = int((conf < review_below).sum())
    s = {"photos_labelled": len(vals), "this_run": {"done": done, "failed": failed, "skipped": skipped,
         "seconds": round(wall, 1), "model_load_seconds": round(load, 1),
         "seconds_per_photo": round(wall / done, 2) if done else None, "interrupted": interrupted},
         "device": device, "peak_rss_gb": peak_rss_gb(), "mean_shares": shares,
         "confidence": {"mean": round(float(conf.mean()), 3) if len(conf) else None, "review_below": review_below,
                        "to_review": low, "to_review_share": round(low / len(vals), 3) if vals else 0}}
    try:
        import torch

        if device == "mps":
            s["mps_driver_gb"] = round(torch.mps.driver_allocated_memory() / 1e9, 2)
        elif device == "cuda":
            s["cuda_peak_gb"] = round(torch.cuda.max_memory_allocated() / 1e9, 2)
    except Exception:  # noqa: BLE001
        pass
    return s


def _last_errors(out: Path, n: int) -> list[str]:
    p = Path(out) / "errors.jsonl"
    if not n or not p.exists():
        return []
    lines = []
    for line in p.read_text(encoding="utf-8").splitlines()[-n:]:
        try:
            e = json.loads(line)
            lines.append(f"  {Path(e['file']).name}: {e['error']}")
        except (json.JSONDecodeError, KeyError):
            continue
    return lines


def print_summary(s: dict, out: Path):
    r = s["this_run"]
    lines = ["", f"Done: {r['done']} labelled, {r['skipped']} skipped (already done), {r['failed']} failed"
             + (f" - see {out / 'errors.jsonl'}" if r["failed"] else "")]
    shown = _last_errors(out, min(r["failed"], 3))
    lines += shown + ([f"  ... and {r['failed'] - len(shown)} more"] if r["failed"] > len(shown) else [])
    if r["seconds_per_photo"]:
        gpu = s.get("mps_driver_gb") or s.get("cuda_peak_gb")
        mem = " + ".join(x for x in (f"RAM {s['peak_rss_gb']} GB" if s.get("peak_rss_gb") else "",
                                    f"{gpu} GB {'Metal' if s['device'] == 'mps' else 'GPU'}" if gpu else "") if x)
        lines.append(f"Speed: {r['seconds_per_photo']} s/photo on {s['device']} "
                     f"(~{r['seconds_per_photo'] * 1000 / 3600:.1f} h per 1000)" + (f", {mem}" if mem else ""))
    if s["mean_shares"]:
        lines.append("Mean share of pixels: " + ", ".join(f"{k} {v:.0%}" for k, v in s["mean_shares"].items()))
    c = s["confidence"]
    if c["mean"] is not None:
        lines.append(f"Review queue: {c['to_review']} of {s['photos_labelled']} photos ({c['to_review_share']:.0%}) "
                     f"under confidence {c['review_below']} - review only those: segsmith review {out}")
    lines.append(f"Outputs in {out}: " + ", ".join(["labels/", "instances/", "overlays/", "manifest.jsonl", *s.get("outputs", [])]))
    print("\n".join(lines), file=sys.stderr)
