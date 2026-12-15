"""Exports line up with the photos on disk and survive a round trip through the tools that read them."""
import json
import os
import xml.etree.ElementTree as ET
from urllib.parse import unquote

import numpy as np
import pytest
from conftest import frame_with_window, noise_photo
from PIL import Image

from segsmith import export, pipeline
from segsmith.export import _polygons, coco, export_all, labelstudio, yolo
from segsmith.pipeline import load_photo, read_manifest, run
from segsmith.rle import decode


def rasterise(polys, h, w):
    cv2 = pytest.importorskip("cv2")
    m = np.zeros((h, w), np.uint8)
    for p in polys:
        cv2.fillPoly(m, [np.round(np.asarray(p)).astype(np.int32)], 1)
    return m.astype(bool)


def iou(a, b):
    return (a & b).sum() / max(1, (a | b).sum())


# ---------------------------------------------------------------- polygons

def ring(h=80, w=100):
    m = np.zeros((h, w), bool)
    m[10:70, 10:90] = True
    m[25:55, 30:70] = False
    return m


def test_polygon_keeps_the_hole():
    m = ring()
    polys = _polygons(m)
    assert len(polys) == 1                                         # one polygon: outline + hole joined by a cut
    back = rasterise(polys, *m.shape)
    assert iou(back, m) > 0.97
    assert not back[30:50, 35:65].any()                            # the hole is still a hole
    assert len(polys[0]) == 10                                     # 4 corners + 4 corners + the cut there and back


def test_polygon_shapes_round_trip():
    yy, xx = np.mgrid[0:120, 0:160]
    two_holes = ring(120, 160)
    two_holes[20:100, 20:140] = True
    two_holes[30:50, 30:60] = False
    two_holes[60:90, 90:130] = False
    island = two_holes.copy()
    island[68:82, 100:120] = True                                  # a piece inside a hole
    disc = (yy - 60) ** 2 + (xx - 80) ** 2 < 50 ** 2
    donut = disc & ~((yy - 60) ** 2 + (xx - 80) ** 2 < 25 ** 2)
    pieces = np.zeros((120, 160), bool)
    pieces[5:40, 5:60] = True
    pieces[70:115, 90:150] = True
    for name, m in (("two holes", two_holes), ("island", island), ("donut", donut), ("pieces", pieces),
                    ("window", frame_with_window(120, 160)), ("full", np.ones((120, 160), bool))):
        polys = _polygons(m)
        assert polys, name
        assert iou(rasterise(polys, *m.shape), m) > 0.96, name
    assert len(_polygons(island)) == 2 and len(_polygons(pieces)) == 2
    assert _polygons(np.zeros((50, 50), bool)) == []


def test_small_pieces_and_small_holes_are_dropped():
    m = np.zeros((200, 200), bool)
    m[20:180, 20:180] = True
    m[100:102, 100:102] = False                                    # a 4 px hole
    m[2:4, 2:4] = True                                             # a 4 px speck
    polys = _polygons(m)
    assert len(polys) == 1 and len(polys[0]) == 4


# ---------------------------------------------------------------- COCO

def test_coco_is_valid_for_pycocotools(labelled, photos):
    COCO = pytest.importorskip("pycocotools.coco").COCO
    mask_util = pytest.importorskip("pycocotools.mask")
    c = COCO(str(labelled / "coco.json"))
    assert sorted(cat["name"] for cat in c.loadCats(c.getCatIds())) == ["mug", "sofa", "wall"]
    imgs = c.loadImgs(c.getImgIds())
    assert len(imgs) == 3 and len({i["file_name"] for i in imgs}) == 3
    n = 0
    for img in imgs:
        photo = load_photo(photos / img["file_name"])              # file_name is relative to the input folder
        assert (img["width"], img["height"]) == photo.size        # the photo's own size, not the label size
        for ann in c.loadAnns(c.getAnnIds(imgIds=img["id"])):
            m = c.annToMask(ann)
            assert m.shape == (img["height"], img["width"])
            assert ann["area"] == int(m.sum()) > 0
            assert ann["iscrowd"] == 0 and ann["category_id"] in c.getCatIds()
            x, y, w, h = ann["bbox"]
            assert list(mask_util.toBbox(ann["segmentation"])) == [x, y, w, h]
            assert 0 <= x and 0 <= y and x + w <= img["width"] and y + h <= img["height"]
            n += 1
    assert n == len(c.getAnnIds()) == 9
    ids = c.getAnnIds()
    assert len(ids) == len(set(ids))


def test_coco_masks_are_scaled_to_the_photo(labelled, photos):
    coco_json = json.loads((labelled / "coco.json").read_text())
    img = next(i for i in coco_json["images"] if i["key"] == "a")
    assert (img["width"], img["height"], img["label_width"], img["label_height"]) == (160, 120, 64, 48)
    frag = json.loads((labelled / "instances" / "a.json").read_text())
    anns = [a for a in coco_json["annotations"] if a["image_id"] == img["id"]]
    assert len(anns) == len(frag["annotations"])
    for small, big in zip(frag["annotations"], anns):
        s, b = decode(small["segmentation"]), decode(big["segmentation"])
        assert b.shape == (120, 160)
        up = np.array(Image.fromarray(s).resize((160, 120), Image.NEAREST))
        assert iou(up, b) > 0.98
        assert abs(big["area"] / small["area"] - 6.25) < 0.4       # (160/64)^2
    wall = decode(next(a for a in anns if a["category_id"] == 2)["segmentation"])
    assert not wall[35:55, 60:100].any()                           # the window is still a hole in RLE


def test_coco_full_size_and_exif_rotation(tmp_path, custom):
    src = tmp_path / "src"
    src.mkdir()
    im = noise_photo(1, (200, 100))
    ex = im.getexif()
    ex[0x0112] = 6
    im.save(src / "turned.jpg", exif=ex)                           # stored 200x100, shown 100x200
    out = tmp_path / "out"
    run(src, out, custom(size="full"), quiet=True)
    c = json.loads((out / "coco.json").read_text())
    assert (c["images"][0]["width"], c["images"][0]["height"]) == (100, 200)
    frag = json.loads((out / "instances" / "turned.json").read_text())
    assert [a["segmentation"] for a in c["annotations"]] == [a["segmentation"] for a in frag["annotations"]]


def test_coco_subfolders_and_rejected(labelled):
    c = json.loads((labelled / "coco.json").read_text())
    assert sorted(i["file_name"] for i in c["images"]) == ["a.jpg", "c.jpeg", "sub/b.png"]
    from segsmith.review import Store

    Store(labelled).set_review("c", "rejected")
    assert coco(labelled) == "coco.json (2 images, 6 instances)"
    c = json.loads((labelled / "coco.json").read_text())
    assert sorted(i["key"] for i in c["images"]) == ["a", "sub__b"]
    assert {a["image_id"] for a in c["annotations"]} == {i["id"] for i in c["images"]}


# ---------------------------------------------------------------- YOLO

def test_yolo_round_trip_with_holes(labelled, photos):
    yaml = pytest.importorskip("yaml")
    data = yaml.safe_load((labelled / "yolo" / "data.yaml").read_text())
    assert data["names"] == {0: "wall", 1: "sofa", 2: "mug"} and data["nc"] == 3
    assert data["train"] == "images" and "path" not in data       # relative to the yaml: the folder can be moved
    lab = np.array(Image.open(labelled / "labels" / "a.png"))
    h, w = lab.shape
    per_class = {}
    for line in (labelled / "yolo" / "labels" / "a.txt").read_text().splitlines():
        parts = line.split()
        xy = np.array(parts[1:], float).reshape(-1, 2)
        assert len(xy) >= 3 and xy.min() >= 0 and xy.max() <= 1
        per_class.setdefault(int(parts[0]), []).append(xy * [w, h] - 0.5)
    assert set(per_class) == {0, 1, 2}
    for cid, polys in per_class.items():
        assert iou(rasterise(polys, h, w), lab == cid + 2) > 0.9, cid
    wall = rasterise(per_class[0], h, w)
    assert not wall[14:22, 24:40].any()                            # the window is not painted over as wall


def test_yolo_images_are_links_named_like_the_labels(labelled, photos):
    images, labels = labelled / "yolo" / "images", labelled / "yolo" / "labels"
    assert sorted(p.stem for p in images.iterdir()) == sorted(p.stem for p in labels.iterdir()) == ["a", "c", "sub__b"]
    for p in images.iterdir():
        assert p.is_symlink() or p.stat().st_nlink > 1
        with Image.open(p) as im:
            assert im.size == (160, 120)
    assert os.path.samefile(images / "sub__b.png", photos / "sub" / "b.png")


@pytest.mark.parametrize("links", ["symlinks", "hard links"])
def test_yolo_rebuild_drops_rejected_and_keeps_your_own_copies(labelled, photos, monkeypatch, links):
    from segsmith.review import Store

    if links == "hard links":                                      # Windows without the right to make symlinks
        def no_symlinks(*a, **kw):
            raise OSError("symlinks are not allowed here")

        monkeypatch.setattr(os, "symlink", no_symlinks)
        yolo(labelled)
        assert not any(p.is_symlink() for p in (labelled / "yolo" / "images").iterdir())
    own = labelled / "yolo" / "images" / "c.jpeg"
    own.unlink()
    own.write_bytes((photos / "c.jpeg").read_bytes())             # a real copy instead of the link
    Store(labelled).set_review("a", "rejected")
    assert yolo(labelled).startswith("yolo/ (2 images")
    assert sorted(os.listdir(labelled / "yolo" / "labels")) == ["c.txt", "sub__b.txt"]
    assert sorted(os.listdir(labelled / "yolo" / "images")) == ["c.jpeg", "sub__b.png"]
    assert own.exists() and not own.is_symlink()
    assert all(p.exists() for p in photos.rglob("*.jp*g"))        # the photos themselves are never touched


def test_yolo_when_photos_cannot_be_linked(labelled, monkeypatch):
    def no_links(*a, **kw):
        raise OSError("links are not allowed here")

    monkeypatch.setattr(os, "symlink", no_links)
    monkeypatch.setattr(os, "link", no_links)
    line = yolo(labelled)
    assert "3 photos not linked" in line
    assert "copy them there" in (labelled / "yolo" / "data.yaml").read_text()


# ---------------------------------------------------------------- Label Studio

def test_label_studio_tasks_and_config(labelled):
    tasks = json.loads((labelled / "labelstudio" / "tasks.json").read_text())
    assert isinstance(tasks, list) and len(tasks) == 3
    root = ET.parse(labelled / "labelstudio" / "config.xml").getroot()
    img, poly = root.find("Image"), root.find("PolygonLabels")
    assert img.get("value") == "$image" and poly.get("toName") == img.get("name")
    names = [el.get("value") for el in poly.findall("Label")]
    assert names == ["wall", "sofa", "mug"]
    for t in tasks:
        assert set(t) == {"data", "predictions"}
        assert t["data"]["image"].startswith("/data/local-files/?d=")
        pred = t["predictions"][0]
        assert pred["model_version"].startswith("segsmith-") and 0 <= pred["score"] <= 1
        ids = [r["id"] for r in pred["result"]]
        assert len(ids) == len(set(ids)) and ids
        for r in pred["result"]:
            assert r["type"] == "polygonlabels" and r["from_name"] == poly.get("name") and r["to_name"] == img.get("name")
            assert (r["original_width"], r["original_height"]) == (160, 120)
            pts = np.array(r["value"]["points"])
            assert pts.shape[1] == 2 and len(pts) >= 3 and pts.min() >= 0 and pts.max() <= 100
            assert r["value"]["polygonlabels"][0] in names
    # document root = the parent of the photo folder, as in Label Studio's own local-files example
    assert sorted(unquote(t["data"]["image"].split("?d=")[1]) for t in tasks) == [
        "photos/a.jpg", "photos/c.jpeg", "photos/sub/b.png"]


def test_label_studio_odd_names(tmp_path, monkeypatch):
    from conftest import FakeSam3

    from segsmith.classes import parse_classes
    from segsmith.pipeline import Labeler

    src = tmp_path / "my photos"
    (src / "été & co").mkdir(parents=True)
    noise_photo().save(src / "été & co" / "salon #1?.jpg")
    monkeypatch.setattr(Labeler, "load", lambda self: None)
    lab = Labeler(parse_classes('tiles <30x30> & "grout"'), "cpu", size=64)
    lab.models = {"sam3": FakeSam3({'tiles <30x30> & "grout"': [(0.9, (0, 0.5, 0, 1))]})}
    out = tmp_path / "out"
    run(src, out, lab, exports=("labelstudio", "yolo", "coco"), quiet=True)
    root = ET.parse(out / "labelstudio" / "config.xml").getroot()     # still valid XML
    assert root.find("PolygonLabels").find("Label").get("value") == 'tiles <30x30> & "grout"'
    url = json.loads((out / "labelstudio" / "tasks.json").read_text())[0]["data"]["image"]
    d = url.split("?d=")[1]
    assert not set(d) & set(" #?&") and unquote(d) == "my photos/été & co/salon #1?.jpg"
    yaml = pytest.importorskip("yaml")
    assert yaml.safe_load((out / "yolo" / "data.yaml").read_text())["names"][0] == 'tiles <30x30> & "grout"'
    assert labelstudio(out, image_prefix="https://cdn.example/").startswith("labelstudio/")
    assert json.loads((out / "labelstudio" / "tasks.json").read_text())[0]["data"]["image"].startswith("https://cdn.example/")


# ---------------------------------------------------------------- export command

def test_export_all_formats_and_errors(labelled, tmp_path):
    lines = export_all(labelled, [" COCO", "yolo ", "labelstudio", "coco"])
    assert [line.split("/")[0].split(".")[0] for line in lines] == ["coco", "yolo", "labelstudio"]
    with pytest.raises(SystemExit, match="unknown export format 'voc'"):
        export_all(labelled, ["coco", "voc"])
    with pytest.raises(SystemExit, match="not a segsmith output folder"):
        export_all(tmp_path / "nowhere", ["coco"])
    assert export.FORMATS == ("coco", "yolo", "labelstudio")


def test_exports_follow_a_moved_photo_folder(labelled, photos, custom):
    moved = photos.parent / "moved"
    photos.rename(moved)
    assert "3 photos not linked" in yolo(labelled)                # the old paths are gone ...
    run(moved, labelled, custom(), exports=("yolo",), quiet=True)  # ... labelling again from the new place fixes that
    rows = read_manifest(labelled)
    assert pipeline.find_photo(rows["sub__b"], pipeline.read_run(labelled)) == moved / "sub" / "b.png"
    assert os.path.samefile(labelled / "yolo" / "images" / "sub__b.png", moved / "sub" / "b.png")
