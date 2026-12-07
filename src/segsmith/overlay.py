"""Colour overlays and contact sheets for checking labels by eye."""
from __future__ import annotations

from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont

from .classes import BACKGROUND, IGNORE

_FONTS = ["DejaVuSans.ttf", "Arial.ttf", "/System/Library/Fonts/Supplemental/Arial.ttf", "/Library/Fonts/Arial.ttf",
          "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf", "C:/Windows/Fonts/arial.ttf"]


def font(size: int):
    for name in _FONTS:
        try:
            f = ImageFont.truetype(name, size)
            f.has_sup = True
            return f
        except OSError:
            continue
    try:
        f = ImageFont.load_default(size=size)
    except TypeError:  # Pillow without FreeType
        f = ImageFont.load_default()
    f.has_sup = False  # the bundled font has no superscript digits
    return f


def _edges(label: np.ndarray) -> np.ndarray:
    e = np.zeros(label.shape, bool)
    e[:-1] |= label[:-1] != label[1:]
    e[1:] |= label[:-1] != label[1:]
    e[:, :-1] |= label[:, :-1] != label[:, 1:]
    e[:, 1:] |= label[:, :-1] != label[:, 1:]
    return e


def render(photo: Image.Image, label: np.ndarray, classes: list[dict], alpha=0.5, legend=True,
           only: set[int] | None = None, extra: dict[str, str] | None = None) -> Image.Image:
    """photo: RGB; label: index map (any size, scaled nearest to the photo); classes: rows of classes.json.
    only: show just these indices (others drawn as plain photo) - used for animations."""
    w, h = photo.size
    if label.shape != (h, w):
        label = np.array(Image.fromarray(label).resize((w, h), Image.NEAREST))
    im = np.asarray(photo.convert("RGB")).astype(np.float32)
    grey = im.mean(2, keepdims=True)
    base = (0.8 * im + 0.2 * grey) * 0.82
    out = base.copy()
    show = lambda i: only is None or i in only
    colours = {c["index"]: np.array(c["color"], np.float32) for c in classes if c["index"] > BACKGROUND}
    for i, col in colours.items():
        m = label == i
        if m.any() and show(i):
            out[m] = (1 - alpha) * base[m] + alpha * col
    if show(IGNORE):
        ign = label == IGNORE
        if ign.any():
            yy, xx = np.mgrid[0:h, 0:w]
            stripe = ((xx + yy) // max(2, w // 160)) % 2 == 0
            out[ign] = 0.55 * base[ign] + 0.45 * np.where(stripe[ign, None], 235.0, 120.0)
    edge = _edges(label)
    if w >= 600:  # 2 px edges on larger renders
        edge[1:] |= edge[:-1]
        edge[:, 1:] |= edge[:, :-1]
    for i, col in colours.items():
        m = edge & (label == i)
        if show(i):
            out[m] = col
    img = Image.fromarray(np.clip(out, 0, 255).astype(np.uint8))
    if legend:
        present = [c for c in classes if c["index"] > BACKGROUND and (label == c["index"]).any() and show(c["index"])]
        draw_legend(img, present, hatch=show(IGNORE) and (label == IGNORE).any(), extra=extra)
    return img


def draw_legend(img: Image.Image, rows: list[dict], hatch=False, extra: dict[str, str] | None = None):
    if not rows and not hatch:
        return
    w, h = img.size
    fs = max(11, round(min(w, h) * 0.032))
    f = font(fs)
    pad, sw, gap = fs // 2, fs, fs // 2
    extra = extra or {}
    items = [(r["name"] + (f"  {extra[r['name']]}" if r["name"] in extra else ""), tuple(r["color"])) for r in rows]
    items += [("ignore", None)] if hatch else []
    d = ImageDraw.Draw(img, "RGBA")
    widths = [d.textlength(n if f.has_sup else n.replace("²", "2"), font=f) for n, _ in items]
    bw = int(pad * 2 + sw + gap + max(widths))
    bh = int(pad * 2 + len(items) * fs * 1.35)
    x0, y0 = pad, h - bh - pad
    d.rounded_rectangle([x0, y0, x0 + bw, y0 + bh], radius=fs // 3, fill=(20, 20, 22, 170))
    for k, (name, col) in enumerate(items):
        y = y0 + pad + k * fs * 1.35
        box = [x0 + pad, y + fs * 0.12, x0 + pad + sw, y + fs * 0.12 + sw * 0.85]
        if col is None:
            d.rectangle(box, fill=(180, 180, 180, 255))
            for s in range(0, sw * 2, 4):
                d.line([box[0] + s, box[1], box[0] + s - sw, box[3]], fill=(90, 90, 90, 255), width=1)
        else:
            d.rounded_rectangle(box, radius=2, fill=col + (255,))
        d.text((x0 + pad + sw + gap, y), name if f.has_sup else name.replace("²", "2"), font=f, fill=(245, 245, 245, 255))


def contact_sheets(overlay_dir: Path, out_dir: Path, per=24, cols=6, tile=(320, 240), keys: list[str] | None = None) -> int:
    """Sheets of the overlays (all of them, or those of the given photo keys). Old sheets are replaced."""
    if keys is None:
        files = sorted(q for q in Path(overlay_dir).glob("*.jpg") if not q.name.startswith("."))
    else:
        files = [q for q in (Path(overlay_dir) / f"{k}.jpg" for k in sorted(keys)) if q.exists()]
    out_dir.mkdir(parents=True, exist_ok=True)
    for old in out_dir.glob("sheet-*.jpg"):
        old.unlink()
    f = font(12)
    n = 0
    for s in range(0, len(files), per):
        chunk = files[s:s + per]
        rows = (len(chunk) + cols - 1) // cols
        tw, th = tile
        sheet = Image.new("RGB", (cols * tw, rows * (th + 18)), (250, 250, 250))
        d = ImageDraw.Draw(sheet)
        for i, p in enumerate(chunk):
            with Image.open(p) as im:
                im = im.convert("RGB")
                im.thumbnail((tw - 6, th - 6))
            x, y = (i % cols) * tw, (i // cols) * (th + 18)
            sheet.paste(im, (x + 3, y + 3))
            name = p.stem if len(p.stem) <= 40 else p.stem[:37] + "..."
            d.text((x + 4, y + th - 1), name, fill=(60, 60, 60), font=f)
        sheet.save(out_dir / f"sheet-{s // per:03d}.jpg", quality=85)
        n += 1
    return n
