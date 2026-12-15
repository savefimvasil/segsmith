"""Exports built from the per-photo instance files: COCO (also imports into CVAT as "COCO 1.0"),
YOLO segmentation, Label Studio pre-annotations.

Masks are stored at the label size; every export is written in the photo's own coordinates (COCO pixels of
the upright photo, YOLO and Label Studio as fractions / percent), so the files line up with the photos as
they are on disk."""
from __future__ import annotations

import json
import os
from pathlib import Path
from urllib.parse import quote
from xml.sax.saxutils import quoteattr

import numpy as np

from .rle import bbox, decode, encode

FORMATS = ("coco", "yolo", "labelstudio")


def _load(out: Path):
    from .pipeline import read_manifest, read_run

    run = read_run(out)
    cats = [c for c in run["classes"] if c["index"] > 1]
    rows = read_manifest(out)
    return run, cats, rows


def _relpath(run: dict, row: dict) -> str:
    """The photo's path below the input folder, with forward slashes."""
    if row.get("rel"):
        return row["rel"]
    root = Path(run.get("root") or run.get("input", "/"))
    root = root if root.is_dir() else root.parent
    try:
        return Path(row["file"]).resolve().relative_to(root.resolve()).as_posix()
    except ValueError:
        return Path(row["file"]).name


def _fragments(out: Path, rows):
    from .pipeline import read_json

    for key, row in rows.items():
        if row.get("review") == "rejected":
            continue
        p = out / "instances" / f"{key}.json"
        if p.exists():
            yield key, row, read_json(p)


def export_all(out: Path, formats) -> list[str]:
    out = Path(out)
    formats = [f.strip().lower() for f in formats if f and f.strip()]
    unknown = [f for f in formats if f not in FORMATS]
    if unknown:
        raise SystemExit(f"unknown export format {unknown[0]!r} (choose from {', '.join(FORMATS)})")
    make = {"coco": coco, "yolo": yolo, "labelstudio": labelstudio}
    return [make[f](out) for f in dict.fromkeys(formats)]


def _at_photo_size(mask: np.ndarray, width: int, height: int) -> np.ndarray:
    if mask.shape == (height, width):
        return mask
    import cv2

    return cv2.resize(mask.astype(np.uint8), (width, height), interpolation=cv2.INTER_NEAREST).astype(bool)


def coco(out: Path) -> str:
    """coco.json: instances as compressed RLE in the photo's own pixels (EXIF rotation applied), so
    `width`/`height` match the image files and pycocotools, Detectron2 or CVAT can use it with the photos."""
    from .pipeline import atomic

    run, cats, rows = _load(out)
    n_img = n_ann = 0

    def write(tmp: Path):
        nonlocal n_img, n_ann
        with open(tmp, "w", encoding="utf-8") as f:
            f.write('{"info": %s, "licenses": [], "categories": %s, "images": [' % (
                json.dumps({"description": "segsmith pseudo-labels", "version": run.get("version")}),
                json.dumps([{"id": c["index"], "name": c["name"], "supercategory": c.get("kind", "thing"),
                             "isthing": int(c.get("kind", "thing") == "thing")} for c in cats])))
            images = []
            for i, (key, row, frag) in enumerate(_fragments(out, rows), 1):
                f.write(("," if i > 1 else "") + json.dumps({
                    "id": i, "file_name": _relpath(run, row), "width": row["width"], "height": row["height"], "key": key,
                    "label_width": frag["width"], "label_height": frag["height"],
                    "confidence": row.get("confidence"), "review": row.get("review")}))
                images.append((i, key, row["width"], row["height"]))
            n_img = len(images)
            f.write('], "annotations": [')
            aid = 0
            for img_id, key, width, height in images:
                for _key, _row, frag in _fragments(out, {key: rows[key]}):
                    for a in frag["annotations"]:
                        seg, area, box = a["segmentation"], a["area"], a["bbox"]
                        if (frag["height"], frag["width"]) != (height, width):
                            m = _at_photo_size(decode(seg), width, height)
                            if not m.any():
                                continue
                            seg, area, box = encode(m), int(m.sum()), bbox(m)
                        aid += 1
                        f.write(("," if aid > 1 else "") + json.dumps({
                            "id": aid, "image_id": img_id, "category_id": a["category_id"], "segmentation": seg,
                            "area": area, "bbox": box, "iscrowd": 0, "score": a["score"]}))
            n_ann = aid
            f.write("]}")

    atomic(out / "coco.json", write)
    return f"coco.json ({n_img} images, {n_ann} instances)"


def _polygons(mask: np.ndarray, min_points=3) -> list[np.ndarray]:
    """Outlines of a mask as simple polygons [[x, y], ...] in pixels. YOLO and Label Studio polygons cannot
    have holes, so each hole is joined to its outline by a zero-width cut (a window stays out of its wall).
    Pieces and holes under 0.02 % of the frame are dropped."""
    import cv2

    cs, hier = cv2.findContours(mask.astype(np.uint8), cv2.RETR_CCOMP, cv2.CHAIN_APPROX_SIMPLE)
    if hier is None:
        return []
    hier = hier[0]
    min_area = max(16, 2e-4 * mask.size)
    simple = lambda c: cv2.approxPolyDP(c, 1.0, True).reshape(-1, 2)
    out = []
    for i, c in enumerate(cs):
        if hier[i][3] != -1 or cv2.contourArea(c) < min_area:      # a hole, or too small
            continue
        poly = simple(c)
        if len(poly) < min_points:
            continue
        k = hier[i][2]                                              # first hole of this outline
        while k != -1:
            if cv2.contourArea(cs[k]) >= min_area:
                hole = simple(cs[k])
                if len(hole) >= min_points:
                    poly = _cut_in(poly, hole)
            k = hier[k][0]
        out.append(poly)
    return out


def _cut_in(outer: np.ndarray, hole: np.ndarray) -> np.ndarray:
    """One polygon that walks the outline, crosses to the hole at the two closest corners, walks the hole
    and comes back the same way."""
    d = ((outer[:, None, :].astype(np.int64) - hole[None, :, :]) ** 2).sum(-1)
    i, j = np.unravel_index(d.argmin(), d.shape)
    return np.concatenate([outer[:i + 1], hole[j:], hole[:j + 1], outer[i:]])


def _link(src: Path, dst: Path) -> bool:
    """dst -> src as a symlink, else a hard link. A real file already at dst is left alone (your own copy).
    False when no link could be made (e.g. Windows without the right to make links)."""
    if dst.is_symlink():
        dst.unlink()
    elif dst.exists():
        return True
    for make in (os.symlink, os.link):
        try:
            make(src, dst)
            return True
        except OSError:
            continue
    return False


def _is_link_to(path: Path, row: dict | None, run: dict) -> bool:
    """Whether `path` is a hard link to the photo of this manifest row. With a link count of 1 it is the
    only copy of the photo, so never a link that may be removed."""
    from .pipeline import find_photo

    try:
        return row is not None and path.stat().st_nlink > 1 and os.path.samefile(path, find_photo(row, run))
    except OSError:
        return False


def _frac(poly: np.ndarray, w: int, h: int) -> np.ndarray:
    """Pixel corners (centres of the mask's border pixels) -> fractions of the frame."""
    return np.clip((poly + 0.5) / np.array([w, h], np.float64), 0.0, 1.0)


def yolo(out: Path) -> str:
    """yolo/labels/<key>.txt (class x1 y1 x2 y2 ... as fractions of the photo), yolo/images/<key>.<ext> (links
    to the photos) and yolo/data.yaml. Class ids 0.. in category order. Label files and links are rebuilt
    every time; files you copied into images/ yourself are never touched."""
    from .pipeline import find_photo, write_text

    run, cats, rows = _load(out)
    labels, images = out / "yolo" / "labels", out / "yolo" / "images"
    for d in (labels, images):
        d.mkdir(parents=True, exist_ok=True)
    for old in labels.glob("*.txt"):
        old.unlink()
    for old in images.iterdir():                                    # a photo left here without labels would train as empty
        if old.is_symlink() or _is_link_to(old, rows.get(old.stem), run):
            old.unlink()
    cid = {c["index"]: i for i, c in enumerate(cats)}
    n = n_img = unlinked = 0
    for key, row, frag in _fragments(out, rows):
        w, h = frag["width"], frag["height"]
        lines = []
        for a in frag["annotations"]:
            for poly in _polygons(decode(a["segmentation"])):
                lines.append(f"{cid[a['category_id']]} " + " ".join(f"{x:.5f} {y:.5f}" for x, y in _frac(poly, w, h)))
                n += 1
        write_text(labels / f"{key}.txt", "\n".join(lines) + ("\n" if lines else ""))
        n_img += 1
        try:
            src = find_photo(row, run)
            if not _link(Path(os.path.abspath(src)), images / f"{key}{src.suffix.lower()}"):
                unlinked += 1
        except FileNotFoundError:
            unlinked += 1
    note = ("# images/ holds links to your photos, named like the label files.\n" if not unlinked else
            f"# {unlinked} photo(s) could not be linked into images/: copy them there as <key>.<ext>\n"
            "# (the key and the path of each photo are in ../manifest.jsonl).\n")
    write_text(out / "yolo" / "data.yaml",
               "# YOLO segmentation dataset written by segsmith.\n" + note
               + "# No `path:` on purpose: Ultralytics then reads images/ next to this file.\n"
               + "# train and val are the same folder here: split it before you train for real.\n"
               + "train: images\nval: images\n"
               + f"nc: {len(cats)}\nnames:\n" + "".join(f"  {i}: {json.dumps(c['name'])}\n" for i, c in enumerate(cats)))
    return f"yolo/ ({n_img} images, {n} polygons" + (f", {unlinked} photos not linked" if unlinked else "") + ")"


def labelstudio(out: Path, image_prefix: str | None = None) -> str:
    """labelstudio/tasks.json (predictions as polygons, in percent) + labelstudio/config.xml.
    Image URLs are `image_prefix` + the photo's path below the input folder (URL-quoted). The default prefix
    is Label Studio's local file serving with the photo folder's parent as document root:
    /data/local-files/?d=<photo folder name>/<path>."""
    from .pipeline import write_text

    run, cats, rows = _load(out)
    if image_prefix is None:
        folder = Path(run.get("root") or ".").name
        image_prefix = "/data/local-files/?d=" + (quote(folder) + "/" if folder else "")
    d = out / "labelstudio"
    d.mkdir(exist_ok=True)
    tasks = []
    for key, row, frag in _fragments(out, rows):
        w, h = frag["width"], frag["height"]
        result = []
        for a in frag["annotations"]:
            for k, poly in enumerate(_polygons(decode(a["segmentation"]))):
                result.append({"id": f"{key}-{a['id']}-{k}", "from_name": "label", "to_name": "image",
                               "type": "polygonlabels", "original_width": row["width"], "original_height": row["height"],
                               "image_rotation": 0, "score": a["score"],
                               "value": {"points": [[round(100 * x, 3), round(100 * y, 3)] for x, y in _frac(poly, w, h)],
                                         "polygonlabels": [a["category"]], "closed": True}})
        tasks.append({"data": {"image": image_prefix + quote(_relpath(run, row), safe="/")},
                      "predictions": [{"model_version": f"segsmith-{run.get('version')}", "score": row.get("confidence"),
                                       "result": result}]})
    write_text(d / "tasks.json", json.dumps(tasks))
    hexcol = lambda c: "#" + "".join(f"{v:02x}" for v in c["color"])
    labels = "".join(f"    <Label value={quoteattr(c['name'])} background=\"{hexcol(c)}\"/>\n" for c in cats)
    write_text(d / "config.xml", '<View>\n  <Image name="image" value="$image" zoom="true"/>\n'
                                 f'  <PolygonLabels name="label" toName="image">\n{labels}  </PolygonLabels>\n</View>\n')
    return f"labelstudio/ ({len(tasks)} tasks)"
