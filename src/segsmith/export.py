"""Exports built from the per-photo instance files: COCO (also imports into CVAT as "COCO 1.0"),
YOLO segmentation, Label Studio pre-annotations."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from .rle import decode

FORMATS = ("coco", "yolo", "labelstudio")


def _load(out: Path):
    from .pipeline import read_manifest

    run = json.loads((out / "classes.json").read_text())
    cats = [c for c in run["classes"] if c["index"] > 1]
    rows = read_manifest(out)
    return run, cats, rows


def _relpath(run: dict, file: str) -> str:
    root = Path(run.get("input", "/"))
    root = root if root.is_dir() else root.parent
    try:
        return str(Path(file).resolve().relative_to(root.resolve()))
    except ValueError:
        return Path(file).name


def _fragments(out: Path, rows):
    for key, row in rows.items():
        if row.get("review") == "rejected":
            continue
        p = out / "instances" / f"{key}.json"
        if p.exists():
            yield key, row, json.loads(p.read_text())


def export_all(out: Path, formats) -> list[str]:
    out = Path(out)
    done = []
    for f in formats:
        if f == "coco":
            done.append(coco(out))
        elif f == "yolo":
            done.append(yolo(out))
        elif f == "labelstudio":
            done.append(labelstudio(out))
        else:
            raise SystemExit(f"unknown export format {f!r} (choose from {', '.join(FORMATS)})")
    return done


def coco(out: Path) -> str:
    """coco.json: masks as compressed RLE at the label size (image width/height = label size)."""
    run, cats, rows = _load(out)
    tmp = out / "coco.json.tmp"
    n_img = n_ann = 0
    with open(tmp, "w") as f:
        f.write('{"info": %s, "licenses": [], "categories": %s, "images": [' % (
            json.dumps({"description": "segsmith pseudo-labels", "version": run.get("version")}),
            json.dumps([{"id": c["index"], "name": c["name"], "supercategory": c.get("kind", "thing"),
                         "isthing": int(c.get("kind", "thing") == "thing")} for c in cats])))
        ann_rows = []
        for i, (key, row, frag) in enumerate(_fragments(out, rows), 1):
            f.write(("," if i > 1 else "") + json.dumps({
                "id": i, "file_name": _relpath(run, row["file"]), "width": frag["width"], "height": frag["height"], "key": key,
                "original_width": row["width"], "original_height": row["height"],
                "confidence": row.get("confidence"), "review": row.get("review")}))
            ann_rows.append((i, key))
            n_img += 1
        f.write('], "annotations": [')
        aid = 0
        for img_id, key in ann_rows:
            frag = json.loads((out / "instances" / f"{key}.json").read_text())
            for a in frag["annotations"]:
                aid += 1
                f.write(("," if aid > 1 else "") + json.dumps({
                    "id": aid, "image_id": img_id, "category_id": a["category_id"], "segmentation": a["segmentation"],
                    "area": a["area"], "bbox": a["bbox"], "iscrowd": 0, "score": a["score"]}))
        n_ann = aid
        f.write("]}")
    tmp.replace(out / "coco.json")
    return f"coco.json ({n_img} images, {n_ann} instances)"


def _polygons(mask: np.ndarray, min_points=3):
    import cv2

    cs, _ = cv2.findContours(mask.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    out = []
    for c in cs:
        if cv2.contourArea(c) < max(16, 2e-4 * mask.size):
            continue
        c = cv2.approxPolyDP(c, 1.0, True).reshape(-1, 2)
        if len(c) >= min_points:
            out.append(c)
    return out


def yolo(out: Path) -> str:
    """yolo/labels/<key>.txt (class x1 y1 x2 y2 ... normalised), yolo/data.yaml. Class ids 0.. in category order."""
    run, cats, rows = _load(out)
    d = out / "yolo" / "labels"
    d.mkdir(parents=True, exist_ok=True)
    cid = {c["index"]: i for i, c in enumerate(cats)}
    n = 0
    for key, _row, frag in _fragments(out, rows):
        w, h = frag["width"], frag["height"]
        lines = []
        for a in frag["annotations"]:
            for poly in _polygons(decode(a["segmentation"])):
                xy = " ".join(f"{x / w:.5f} {y / h:.5f}" for x, y in poly)
                lines.append(f"{cid[a['category_id']]} {xy}")
                n += 1
        (d / f"{key}.txt").write_text("\n".join(lines) + ("\n" if lines else ""))
    with open(out / "yolo" / "data.yaml", "w") as f:
        f.write("# image paths are in ../manifest.jsonl (field 'file'); copy or link the photos next to labels/\n")
        f.write(f"nc: {len(cats)}\nnames:\n" + "".join(f"  {i}: {json.dumps(c['name'])}\n" for i, c in enumerate(cats)))
    return f"yolo/ ({n} polygons)"


def labelstudio(out: Path, image_prefix: str = "/data/local-files/?d=") -> str:
    """labelstudio/tasks.json (predictions as polygons, in percent) + labelstudio/config.xml."""
    run, cats, rows = _load(out)
    d = out / "labelstudio"
    d.mkdir(exist_ok=True)
    tasks = []
    for key, row, frag in _fragments(out, rows):
        w, h = frag["width"], frag["height"]
        rel = _relpath(run, row["file"])
        result = []
        for a in frag["annotations"]:
            for k, poly in enumerate(_polygons(decode(a["segmentation"]))):
                result.append({"id": f"{key}-{a['id']}-{k}", "from_name": "label", "to_name": "image",
                               "type": "polygonlabels", "original_width": row["width"], "original_height": row["height"],
                               "image_rotation": 0, "score": a["score"],
                               "value": {"points": [[round(100 * x / w, 3), round(100 * y / h, 3)] for x, y in poly],
                                         "polygonlabels": [a["category"]], "closed": True}})
        tasks.append({"data": {"image": image_prefix + str(rel)},
                      "predictions": [{"model_version": f"segsmith-{run.get('version')}", "score": row.get("confidence"),
                                       "result": result}]})
    (d / "tasks.json").write_text(json.dumps(tasks))
    hexcol = lambda c: "#" + "".join(f"{v:02x}" for v in c["color"])
    labels = "".join(f'    <Label value="{c["name"]}" background="{hexcol(c)}"/>\n' for c in cats)
    (d / "config.xml").write_text(f'<View>\n  <Image name="image" value="$image" zoom="true"/>\n'
                                  f'  <PolygonLabels name="label" toName="image">\n{labels}  </PolygonLabels>\n</View>\n')
    return f"labelstudio/ ({len(tasks)} tasks)"
