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


FROST = 205.0        # ignore: the photo greyed and hazed towards this light grey ...
FROST_MIX = 0.45     # ... this much,
HAIR = 0.22          # with fine diagonal hairlines this much darker, so it also shows on white surfaces
EDGE_MIX = 0.3       # outlines: the class colour mixed this much towards white


def _soft(mask: np.ndarray, size: tuple[int, int], sigma: float) -> tuple[np.ndarray, tuple[slice, slice]] | None:
    """A bool mask (any size) as coverage in [0, 1] at size (w, h): scaled with bilinear filtering and slightly
    blurred, so fills and outlines get smooth, anti-aliased edges instead of a pixel staircase. Only the
    mask's bounding box (plus a margin) is computed: -> (coverage, (rows, cols) of the photo) or None."""
    from PIL import ImageFilter

    w, h = size
    mh, mw = mask.shape
    ys, xs = np.nonzero(mask.any(1))[0], np.nonzero(mask.any(0))[0]
    if not len(ys):
        return None
    sy, sx = h / mh, w / mw
    py, px = int(np.ceil((3 * sigma + 1) / sy)) + 1, int(np.ceil((3 * sigma + 1) / sx)) + 1   # margin, mask px
    my0, my1 = max(0, ys[0] - py), min(mh, ys[-1] + 1 + py)
    mx0, mx1 = max(0, xs[0] - px), min(mw, xs[-1] + 1 + px)
    y0, y1 = round(my0 * sy), round(my1 * sy)
    x0, x1 = round(mx0 * sx), round(mx1 * sx)
    part = Image.fromarray(mask[my0:my1, mx0:mx1].astype(np.uint8) * 255)
    if part.size != (x1 - x0, y1 - y0):
        part = part.resize((x1 - x0, y1 - y0), Image.BILINEAR)
    if sigma > 0:
        part = part.filter(ImageFilter.GaussianBlur(sigma))
    return np.asarray(part, np.float32) / 255, (slice(y0, y1), slice(x0, x1))


def _hairlines(ry: slice, rx: slice, long_side: int) -> np.ndarray:
    """Anti-aliased diagonal lines, ~1 px wide, every ~0.6 % of the long side: 0 between lines, 1 on them."""
    period = max(5, round(long_side / 170))
    yy, xx = np.mgrid[ry, rx]
    t = (xx + yy) % period
    dist = np.minimum(t, period - t) / np.sqrt(2)          # distance to the nearest line, px
    return np.clip(1 - dist / 0.75, 0, 1).astype(np.float32)


def render(photo: Image.Image, label: np.ndarray, classes: list[dict], alpha=0.5, legend=True,
           only: set[int] | None = None, extra: dict[str, str] | None = None) -> Image.Image:
    """photo: RGB; label: index map (any size, scaled smoothly to the photo); classes: rows of classes.json.
    Classes are a colour tint with a thin anti-aliased outline; ignore is the photo washed out to light grey.
    only: show just these indices (others drawn as plain photo) - used for animations."""
    w, h = photo.size
    im = np.asarray(photo.convert("RGB")).astype(np.float32)
    grey = im.mean(2, keepdims=True)
    base = (0.8 * im + 0.2 * grey) * 0.82
    out = base.copy()
    show = lambda i: only is None or i in only
    sigma = max(0.6, max(w, h) / 1400)            # ~0.7 px at 1024: enough to smooth, too little to blur
    colours = {c["index"]: np.array(c["color"], np.float32) for c in classes if c["index"] > BACKGROUND}
    soft = {}
    for i in ([IGNORE] if show(IGNORE) else []) + [i for i in colours if show(i)]:
        s = _soft(label == i, (w, h), sigma)
        if s is not None:
            soft[i] = s
    if IGNORE in soft:
        a, (ry, rx) = soft[IGNORE]
        frost = grey[ry, rx] * (1 - FROST_MIX) + FROST * FROST_MIX
        frost *= 1 - HAIR * _hairlines(ry, rx, max(w, h))[..., None]
        out[ry, rx] += (frost - out[ry, rx]) * a[..., None]
    for i, col in colours.items():
        if i in soft:
            a, (ry, rx) = soft[i]
            out[ry, rx] += (col - out[ry, rx]) * (alpha * a)[..., None]
    for i, col in colours.items():                # outlines last, so no fill covers them
        if i in soft:
            a, (ry, rx) = soft[i]
            line = np.clip(1 - np.abs(a - 0.5) / 0.3, 0, 1)   # a ~1.5 px band around the 50 % contour
            edge = col + (255 - col) * EDGE_MIX
            out[ry, rx] += (edge - out[ry, rx]) * line[..., None]
    img = Image.fromarray(np.clip(out + 0.5, 0, 255).astype(np.uint8))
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
        if col is None:    # ignore: the light grey wash, with a thin rim so it reads as a swatch
            x0s, y0s = round(box[0]), round(box[1])
            sws = Image.new("RGB", (round(box[2]) - x0s, round(box[3]) - y0s), (int(FROST),) * 3)
            ds = ImageDraw.Draw(sws)
            for s in range(-sws.size[1], sws.size[0], max(3, sw // 4)):
                ds.line([s, sws.size[1], s + sws.size[1], 0], fill=(165, 165, 165), width=1)
            img.paste(sws, (x0s, y0s))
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
