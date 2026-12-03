"""Batch labelling: discover photos, run the models once per photo, write outputs, keep a resumable manifest."""
from __future__ import annotations

import json
import os
import sys
import time
import traceback
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
from PIL import Image, ImageOps

from . import __version__, room
from .classes import FIRST, IGNORE, ClassSpec, table
from .merge import Instance, dedupe, final_instances, merge
from .models import MOGE_REPO, ONEFORMER_REPO, SAM3_REPO

EXTS = {".jpg", ".jpeg", ".png", ".webp", ".bmp", ".tif", ".tiff"}
WORK = 1024          # long side the models see
MIN_SIDE = 32        # smaller images are skipped as broken
MIN_INSTANCE = 0.0005  # instances under this share of the frame are dropped


# ---------------------------------------------------------------- inputs

def discover(inp: str | Path) -> list[tuple[Path, str]]:
    """Photos under a folder (recursive; folders starting with '_' or '.' skipped), or listed in a .txt file.
    -> [(path, key)], key = path relative to the root with '/' -> '__', extension dropped (kept on clashes)."""
    inp = Path(inp)
    if inp.is_file() and inp.suffix.lower() == ".txt":
        paths = [Path(l.strip()).expanduser() for l in inp.read_text().splitlines() if l.strip() and not l.startswith("#")]
        root = None
    elif inp.is_file():
        paths, root = [inp], inp.parent
    elif inp.is_dir():
        paths, root = [], inp
        for dp, dns, fns in os.walk(inp):
            dns[:] = sorted(d for d in dns if not d.startswith((".", "_")))
            paths += [Path(dp) / f for f in sorted(fns) if Path(f).suffix.lower() in EXTS and not f.startswith(".")]
    else:
        raise SystemExit(f"no such file or folder: {inp}")
    keys = []
    for p in paths:
        rel = p.relative_to(root) if root is not None and p.is_relative_to(root) else Path(p.name)
        keys.append(str(rel.with_suffix("")).replace(os.sep, "__"))
    seen: dict[str, int] = {}
    for k in keys:
        seen[k] = seen.get(k, 0) + 1
    out = []
    for p, k in zip(paths, keys):
        out.append((p, k + "_" + p.suffix.lower().lstrip(".") if seen[k] > 1 else k))
    return out


def load_photo(path: Path) -> Image.Image:
    with Image.open(path) as im:
        im = ImageOps.exif_transpose(im)
        if im.mode in ("RGBA", "LA", "P"):
            im = im.convert("RGBA")
            bg = Image.new("RGBA", im.size, (255, 255, 255, 255))
            im = Image.alpha_composite(bg, im)
        im = im.convert("RGB")
    if min(im.size) < MIN_SIDE:
        raise ValueError(f"image too small ({im.size[0]}x{im.size[1]})")
    return im


def work_image(im: Image.Image) -> Image.Image:
    w, h = im.size
    s = WORK / max(w, h)
    return im.resize((round(w * s), round(h * s)), Image.BICUBIC) if s < 1 else im


def label_size(work: Image.Image, original: Image.Image, spec) -> tuple[int, int]:
    """(h, w) of the output maps. spec: int long side (scaled from the work image), or 'full'."""
    if spec == "full":
        return original.size[1], original.size[0]
    w, h = work.size
    s = int(spec) / max(w, h)
    return max(1, int(h * s)), max(1, int(w * s))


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


@dataclass
class Labeler:
    specs: list[ClassSpec] | None          # None = room preset
    device: str
    depth: bool = False
    size: object = 1024
    tie_margin: float = 0.02
    sam3_repo: str = SAM3_REPO
    oneformer_repo: str = ONEFORMER_REPO
    moge_repo: str = MOGE_REPO
    models: dict = field(default_factory=dict)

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

        make = {"sam3": lambda: Sam3(self.device, self.sam3_repo),
                "oneformer": lambda: OneFormer(self.device, self.oneformer_repo),
                "moge": lambda: MoGe(self.device, self.moge_repo)}
        for name in self.needs():
            if name not in self.models:
                self.models[name] = make[name]()

    def __call__(self, path: Path) -> Result:
        t = {}
        t0 = time.perf_counter()
        original = load_photo(path)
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
            owner = {"floor": 0, "rug": 0, "wall": 1, "ceiling": 2}
            insts = [Instance(owner[q], s, m) for q, lst in found.items() if q in owner for s, m in lst]
            claimed = union["wall"] | union["floor"] | union["rug"] | union["ceiling"]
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
        final = final_instances(insts, lab, specs, max(4, int(MIN_INSTANCE * h * w)))
        t["merge"] = time.perf_counter() - t0

        ignore = float((lab == IGNORE).mean())
        disagree = float((claimed & (lab == IGNORE)).mean())
        areas_px = [m.sum() for _, _, m in final]
        mean_score = float(np.average([s for _, s, _ in final], weights=areas_px)) if final else 1.0
        confidence = round((1 - ignore) * (1 - disagree) * mean_score, 4)
        stats = {"ignore": round(ignore, 4), "disagree": round(disagree, 4), "mean_score": round(mean_score, 4)}

        res = Result(lab, final, confidence, stats, t)
        res.original_size = original.size
        res.work = work
        if self.depth and geo is not None:
            from .geometry import M2_TO_FT2, class_areas, pixel_areas

            area = pixel_areas(geo["depth"], geo["normal"], geo["intrinsics"])
            res.depth = geo
            m2 = class_areas(lab, area, self.classes_table())
            res.areas = {"m2": m2, "ft2": {k: round(v * M2_TO_FT2, 2) for k, v in m2.items()}}
        return res


# ---------------------------------------------------------------- outputs

class Output:
    def __init__(self, out: Path, labeler: Labeler, inp: Path, overwrite=False):
        self.out = out
        self.labeler = labeler
        for d in ("labels", "instances", "overlays"):
            (out / d).mkdir(parents=True, exist_ok=True)
        if labeler.depth:
            (out / "depth").mkdir(exist_ok=True)
        self.classes = labeler.classes_table()
        run = {"tool": "segsmith", "version": __version__, "preset": "room" if labeler.preset else None,
               "label_size": labeler.size, "tie_margin": labeler.tie_margin, "input": str(Path(inp).resolve()),
               "models": {"sam3": labeler.sam3_repo, "oneformer": labeler.oneformer_repo if "oneformer" in labeler.needs() else None,
                          "moge": labeler.moge_repo if "moge" in labeler.needs() else None},
               "classes": self.classes}
        cj = out / "classes.json"
        if cj.exists() and not overwrite:
            old = json.loads(cj.read_text())
            same = _class_key(old.get("classes", [])) == _class_key(self.classes) and old.get("label_size") == labeler.size
            if not same:
                raise SystemExit(f"{out} was labelled with other classes or label size. Use a new --out, or --overwrite to redo it.")
        cj.write_text(json.dumps(run, indent=1))
        self.manifest = out / "manifest.jsonl"
        if overwrite and self.manifest.exists():
            self.manifest.unlink()
        self.done = set(read_manifest(out))
        self.errors = open(out / "errors.jsonl", "a")
        self.mf = open(self.manifest, "a")

    def write(self, path: Path, key: str, r: Result):
        from .overlay import render
        from .rle import bbox, encode

        o = self.out
        Image.fromarray(r.label).save(o / "labels" / f"{key}.png", optimize=True)
        h, w = r.label.shape
        ids = np.zeros((h, w), np.uint16)
        anns = []
        specs = self.labeler.class_specs
        for j, (ci, score, m) in enumerate(r.instances, 1):
            ids[m] = j
            anns.append({"id": j, "category_id": FIRST + ci, "category": specs[ci].name, "score": round(score, 4),
                         "area": int(m.sum()), "bbox": bbox(m), "segmentation": encode(m)})
        Image.fromarray(ids).save(o / "instances" / f"{key}.png")
        (o / "instances" / f"{key}.json").write_text(json.dumps({"key": key, "width": w, "height": h, "annotations": anns}))
        extra = None
        if r.areas:
            stuff = {s.name for s in specs if s.kind == "stuff"}
            extra = {k: f"{v:.1f} m²" for k, v in r.areas["m2"].items() if k in stuff and v > 0}
        render(r.work, r.label, self.classes, extra=extra).save(o / "overlays" / f"{key}.jpg", quality=88)
        if r.depth is not None:
            np.savez_compressed(o / "depth" / f"{key}.npz", depth=r.depth["depth"].astype(np.float16),
                                normal=r.depth["normal"].astype(np.float16), intrinsics=r.depth["intrinsics"])
        n = r.label.size
        shares = {c["name"]: round(float((r.label == c["index"]).sum()) / n, 4) for c in self.classes}
        counts = {}
        for ci, _, _ in r.instances:
            counts[specs[ci].name] = counts.get(specs[ci].name, 0) + 1
        row = {"key": key, "file": str(path), "width": r.original_size[0], "height": r.original_size[1],
               "label_size": [w, h], "shares": shares, "instances": counts, "confidence": r.confidence,
               **r.stats, "timings": {k: round(v, 3) for k, v in r.timings.items()}}
        if r.areas:
            row["area_m2"] = r.areas["m2"]
            row["area_ft2"] = r.areas["ft2"]
        self.mf.write(json.dumps(row) + "\n")
        self.mf.flush()
        return row

    def error(self, path: Path, key: str, e: BaseException):
        self.errors.write(json.dumps({"key": key, "file": str(path), "error": f"{type(e).__name__}: {e}",
                                      "time": time.strftime("%Y-%m-%dT%H:%M:%S")}) + "\n")
        self.errors.flush()

    def close(self):
        self.mf.close()
        self.errors.close()


def _class_key(rows):
    return [(r["index"], r["name"], tuple(r.get("prompts") or []), r.get("threshold"), r.get("kind"),
             tuple(a["id"] if isinstance(a, dict) else a for a in r.get("ade20k") or [])) for r in rows]


def read_manifest(out: Path) -> dict[str, dict]:
    """key -> last row, only for photos whose label PNG still exists."""
    rows = {}
    p = Path(out) / "manifest.jsonl"
    if p.exists():
        for line in p.read_text().splitlines():
            try:
                r = json.loads(line)
            except json.JSONDecodeError:
                continue  # a line cut by a crash
            if (Path(out) / "labels" / f"{r['key']}.png").exists():
                rows[r["key"]] = {**rows.get(r["key"], {}), **r}
    return rows


def write_manifest(out: Path, rows: dict[str, dict]):
    p = Path(out) / "manifest.jsonl"
    tmp = p.with_suffix(".jsonl.tmp")
    tmp.write_text("".join(json.dumps(r) + "\n" for r in rows.values()))
    tmp.replace(p)


# ---------------------------------------------------------------- run

def peak_rss_gb() -> float:
    import resource

    r = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return r / 1e9 if sys.platform == "darwin" else r / 1e6


def run(inp, out, labeler: Labeler, *, limit=None, overwrite=False, sheets=False, exports=("coco",),
        review_below=0.6, quiet=False) -> dict:
    from tqdm import tqdm

    out = Path(out)
    items = discover(inp)
    if limit:
        items = items[:limit]
    if not items:
        raise SystemExit(f"no photos found in {inp} ({', '.join(sorted(EXTS))})")
    o = Output(out, labeler, Path(inp), overwrite)
    todo = [(p, k) for p, k in items if k not in o.done]
    skipped = len(items) - len(todo)
    say = (lambda *a: None) if quiet else (lambda *a: print(*a, file=sys.stderr, flush=True))
    say(f"segsmith {__version__}: {len(items)} photo{'s' if len(items) != 1 else ''}, {skipped} already done, "
        f"{len(todo)} to label on {labeler.device}")
    t_load = time.perf_counter()
    if todo:
        say("loading models (first run downloads them) ...")
        labeler.load()
    t_load = time.perf_counter() - t_load
    done, failed, t_sum = 0, 0, 0.0
    t_start = time.perf_counter()
    interrupted = False
    bar = tqdm(todo, unit="photo", dynamic_ncols=True, disable=quiet or not todo, smoothing=0.1)
    try:
        for p, k in bar:
            t0 = time.perf_counter()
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
            t_sum += time.perf_counter() - t0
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

    from .export import export_all

    rows = read_manifest(out)
    written = export_all(out, exports) if rows else []
    if sheets and rows:
        from .overlay import contact_sheets

        n = contact_sheets(out / "overlays", out / "sheets")
        written.append(f"sheets/ ({n})")
    summary = summarise(rows, o.classes, done=done, failed=failed, skipped=skipped, wall=wall, load=t_load,
                        device=labeler.device, review_below=review_below, interrupted=interrupted)
    summary["outputs"] = written
    (out / "summary.json").write_text(json.dumps(summary, indent=1))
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
         "device": device, "peak_rss_gb": round(peak_rss_gb(), 2), "mean_shares": shares,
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


def print_summary(s: dict, out: Path):
    r = s["this_run"]
    lines = ["", f"Done: {r['done']} labelled, {r['skipped']} skipped (already done), {r['failed']} failed"
             + (f" - see {out / 'errors.jsonl'}" if r["failed"] else "")]
    if r["seconds_per_photo"]:
        gpu = s.get("mps_driver_gb") or s.get("cuda_peak_gb")
        mem = f"RAM {s['peak_rss_gb']} GB" + (f" + {gpu} GB {'Metal' if s['device'] == 'mps' else 'GPU'}" if gpu else "")
        lines.append(f"Speed: {r['seconds_per_photo']} s/photo on {s['device']} "
                     f"(~{r['seconds_per_photo'] * 1000 / 3600:.1f} h per 1000), {mem}")
    if s["mean_shares"]:
        lines.append("Mean share of pixels: " + ", ".join(f"{k} {v:.0%}" for k, v in s["mean_shares"].items()))
    c = s["confidence"]
    if c["mean"] is not None:
        lines.append(f"Review queue: {c['to_review']} of {s['photos_labelled']} photos ({c['to_review_share']:.0%}) "
                     f"under confidence {c['review_below']} - review only those: segsmith review {out}")
    lines.append(f"Outputs in {out}: " + ", ".join(["labels/", "instances/", "overlays/", "manifest.jsonl", *s.get("outputs", [])]))
    print("\n".join(lines), file=sys.stderr)
