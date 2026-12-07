"""`segsmith clean <photos>`: tidy a photo folder before labelling. Rejects are moved to <photos>/_rejected/<reason>/
(never deleted) and listed in <photos>/_rejected/report.jsonl. Checks, in order:

- unreadable   the file does not open as an image
- tiny         shorter side under --min-side px
- grey         black-and-white (colourfulness under 4, Hasler & Suesstrunk). Sepia and other toned prints
               are not caught: they score like a photo of a white or grey room, which must stay
- graphic      screenshots, drawings, diagrams: most pixels sit in perfectly flat areas
- holdout      near-duplicate (dHash) of a photo in --holdout (keeps eval sets out of training data)
- duplicate    near-duplicate of a larger photo in the same folder
- not-room     (--rooms-only) OneFormer ADE20K does not see floor + wall, or sees outdoors/people
Rendered (CG) interiors look like photos to all of these and are not caught."""
from __future__ import annotations

import json
import shutil
import sys
from pathlib import Path

import numpy as np
from PIL import Image, ImageOps

from .pipeline import EXTS, discover, load_photo

GREY_BELOW = 4.0   # true greyscale scores 0-2; photos of white or grey rooms start around 7
FLAT_ABOVE = 0.55


def dhash(im: Image.Image, n=16) -> np.ndarray:
    g = np.asarray(im.convert("L").resize((n + 1, n), Image.BILINEAR), np.float32)
    return np.packbits((g[:, 1:] > g[:, :-1]).reshape(-1))


def hashes(im: Image.Image):
    return dhash(im), dhash(im.transpose(Image.FLIP_LEFT_RIGHT))


def distance(a, b) -> int:
    return int(np.unpackbits(a ^ b).sum())


def colourfulness(im: Image.Image) -> float:
    a = np.asarray(im.convert("RGB").resize((128, 96)), np.float32)
    rg = a[..., 0] - a[..., 1]
    yb = 0.5 * (a[..., 0] + a[..., 1]) - a[..., 2]
    return float(np.hypot(rg.std(), yb.std()) + 0.3 * np.hypot(rg.mean(), yb.mean()))


def flat_share(im: Image.Image) -> float:
    """Share of pixels whose 3x3 neighbourhood is exactly one colour. Photos have sensor noise and JPEG
    texture almost everywhere (typically < 0.2); screenshots and drawings are mostly flat."""
    a = np.asarray(im.convert("RGB").resize((256, 256), Image.NEAREST)).astype(np.int16)
    same = np.ones((254, 254), bool)
    c = a[1:-1, 1:-1]
    for dy in (-1, 0, 1):
        for dx in (-1, 0, 1):
            same &= (a[1 + dy:255 + dy, 1 + dx:255 + dx] == c).all(-1)
    return float(same.mean())


def room_screen(device="auto"):
    """OneFormer 512 screen: floor (+rug) >= 6 %, wall >= 8 %, outdoor stuff < 8 %, people < 8 %."""
    from .models import OneFormer, pick_device

    of = OneFormer(pick_device(device))
    outdoor = [2, 4, 9, 6, 1]  # sky, tree, grass, road, building

    def check(im: Image.Image):
        top = of(im, (128, 128))
        fr = lambda ids: float(np.isin(top, ids).mean())
        ok = fr([3, 28]) >= 0.06 and fr([0]) >= 0.08 and fr(outdoor) < 0.08 and fr([12]) < 0.08
        return ok, f"floor {fr([3, 28]):.2f}, wall {fr([0]):.2f}, outdoor {fr(outdoor):.2f}, people {fr([12]):.2f}"

    return check


def clean(inp, holdout=None, dry_run=False, min_side=480, rooms_only=False, dup_distance=10, device="auto"):
    from tqdm import tqdm

    root = Path(inp)
    if not root.is_dir():
        raise SystemExit(f"{inp} is not a folder")
    if min_side < 1 or dup_distance < 0:
        raise SystemExit("--min-side must be at least 1 and --dup-distance at least 0")
    items = [p for p, _ in discover(root)]
    rej_root = root / "_rejected"
    held = []
    if holdout:
        if not Path(holdout).exists():
            raise SystemExit(f"--holdout: no such file or folder: {holdout}")
        hp = [p for p, _ in discover(holdout)]
        inside = {p.resolve() for p in hp}
        n = len(items)
        items = [p for p in items if p.resolve() not in inside]     # a holdout folder inside the input stays put
        if len(items) < n:
            print(f"{n - len(items)} holdout photos are inside {root}: left where they are. Keep the holdout in a "
                  "folder that starts with '_' (or outside) so that `segsmith label` skips it.", file=sys.stderr)
        for p in tqdm(hp, desc="hashing holdout", unit="photo"):
            try:
                held.append((p, *hashes(load_photo(p))))
            except Exception:  # noqa: BLE001
                continue
    screen = room_screen(device) if rooms_only else None
    verdict: dict[Path, tuple[str, str]] = {}
    kept = []  # (path, pixels, hash, flipped hash)
    for p in tqdm(items, desc="checking", unit="photo"):
        try:
            with Image.open(p) as im:
                w, h = ImageOps.exif_transpose(im).size
            if min(w, h) < min_side:
                verdict[p] = ("tiny", f"{w}x{h}")
                continue
            im = load_photo(p)               # the same reader as `segsmith label`: 16-bit, CMYK, alpha, EXIF
        except Exception as e:  # noqa: BLE001
            verdict[p] = ("unreadable", f"{type(e).__name__}: {e}")
            continue
        w, h = im.size
        if min(w, h) < min_side:
            verdict[p] = ("tiny", f"{w}x{h}")
            continue
        c = colourfulness(im)
        if c < GREY_BELOW:
            verdict[p] = ("grey", f"colourfulness {c:.1f}")
            continue
        f = flat_share(im)
        if f > FLAT_ABOVE:
            verdict[p] = ("graphic", f"flat share {f:.2f}")
            continue
        h1, h2 = hashes(im)
        hit = min(((min(distance(h1, a), distance(h1, b)), q) for q, a, b in held), default=None, key=lambda t: t[0])
        if hit and hit[0] <= dup_distance:
            verdict[p] = ("holdout", f"dHash {hit[0]} to {hit[1]}")
            continue
        if screen is not None:
            ok, why = screen(im)
            if not ok:
                verdict[p] = ("not-room", why)
                continue
        kept.append((p, w * h, h1, h2))
    # duplicates: keep the largest of each near-duplicate group
    kept.sort(key=lambda t: -t[1])
    reps = []
    for p, _px, h1, h2 in kept:
        dup = next((q for q, a, b in reps if min(distance(h1, a), distance(h1, b)) <= dup_distance), None)
        if dup is not None:
            verdict[p] = ("duplicate", f"of {dup}")
        else:
            reps.append((p, h1, h2))
    report = []
    for p, (reason, detail) in sorted(verdict.items()):
        dst = _free_name(rej_root / reason / p.relative_to(root))
        report.append({"file": str(p), "reason": reason, "detail": detail, "moved_to": None if dry_run else str(dst)})
        if not dry_run:
            dst.parent.mkdir(parents=True, exist_ok=True)
            shutil.move(str(p), dst)
    if report and not dry_run:
        with open(rej_root / "report.jsonl", "a", encoding="utf-8") as f:
            f.write("".join(json.dumps(r) + "\n" for r in report))
    counts = {}
    for r in report:
        counts[r["reason"]] = counts.get(r["reason"], 0) + 1
    print(f"\n{len(items)} photos checked: {len(items) - len(report)} kept, {len(report)} "
          + ("would be moved" if dry_run else f"moved to {rej_root}")
          + (" (" + ", ".join(f"{k} {v}" for k, v in sorted(counts.items())) + ")" if counts else ""), file=sys.stderr)
    if dry_run:
        for r in report:
            print(f"{r['reason']:<10} {r['file']}  ({r['detail']})")
    return report


def _free_name(dst: Path) -> Path:
    """dst, or dst with -2, -3 ... before the extension when something is already there: a move never
    replaces a file rejected earlier."""
    n, out = 1, dst
    while out.exists() or out.is_symlink():
        n += 1
        out = dst.with_name(f"{dst.stem}-{n}{dst.suffix}")
    return out


__all__ = ["clean", "EXTS"]
