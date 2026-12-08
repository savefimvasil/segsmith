"""End-to-end tests on real photos with the real models (slow; download about 4 GB; need SAM 3 access).

    SEGSMITH_E2E_PHOTOS=docs/media/samples pytest -m e2e

They are left out of a plain `pytest` (marker `e2e`), skipped when SEGSMITH_E2E_PHOTOS is not set, and
skipped (not failed) when the weights cannot be loaded, e.g. no Hugging Face access to SAM 3.
SEGSMITH_E2E_LIMIT caps the number of photos (default 30)."""
import json
import os

import numpy as np
import pytest
from PIL import Image

PHOTOS = os.environ.get("SEGSMITH_E2E_PHOTOS")
LIMIT = int(os.environ.get("SEGSMITH_E2E_LIMIT", 30))
pytestmark = [pytest.mark.e2e, pytest.mark.skipif(not PHOTOS, reason="set SEGSMITH_E2E_PHOTOS to a folder of photos")]


def _run(tmp_path, name, specs, depth=False, half=False, limit=LIMIT):
    from segsmith.models import ModelError, pick_device
    from segsmith.pipeline import Labeler, run

    out = tmp_path / name
    lab = Labeler(specs, pick_device("auto"), depth=depth, half=half)
    try:
        s = run(PHOTOS, out, lab, limit=limit, exports=("coco", "yolo", "labelstudio"), quiet=True)
    except ModelError as e:
        pytest.skip(f"model weights not available: {' '.join(str(e).split())[:200]}")
    finally:
        lab.unload()                # one set of models in memory at a time: these tests must fit a 16 GB Mac
    assert s["this_run"]["failed"] == 0
    rows = [json.loads(line) for line in (out / "manifest.jsonl").read_text().splitlines()]
    assert rows and all((out / "labels" / f"{r['key']}.png").exists() for r in rows)
    return out, rows


def _labels(out, rows):
    return {r["key"]: np.array(Image.open(out / "labels" / f"{r['key']}.png")) for r in rows}


def test_room_preset(tmp_path):
    out, rows = _run(tmp_path, "room", None, depth=True)
    shares = {k: np.mean([r["shares"][k] for r in rows]) for k in ("ignore", "other", "floor", "wall", "ceiling")}
    assert shares["wall"] > 0.05 and shares["floor"] > 0.05 and shares["ignore"] < 0.4
    assert all(r["area_m2"]["floor"] >= 0 for r in rows)
    assert all(0 <= r["area_m2"]["floor"] < 500 for r in rows)      # square metres of a room, not of a city
    lab = np.array(Image.open(out / "labels" / f"{rows[0]['key']}.png"))
    assert set(np.unique(lab)) <= {0, 1, 2, 3, 4}
    prompts = json.loads((out / "classes.json").read_text())["classes"][2]["prompts"]
    assert prompts == ["floor", "rug", "carpet"]


def test_custom_classes_and_exports(tmp_path):
    from segsmith.classes import parse_classes

    out, rows = _run(tmp_path, "custom", parse_classes("sofa|couch, rug, lamp, plant, window, door"))
    coco = json.loads((out / "coco.json").read_text())
    assert len(coco["categories"]) == 6 and len(coco["images"]) == len(rows)
    by_key = {r["key"]: r for r in rows}
    for img in coco["images"]:
        assert (img["width"], img["height"]) == (by_key[img["key"]]["width"], by_key[img["key"]]["height"])
    try:
        from pycocotools.coco import COCO
    except ImportError:
        return
    c = COCO(str(out / "coco.json"))
    for ann in c.loadAnns(c.getAnnIds()):
        img = c.loadImgs(ann["image_id"])[0]
        assert c.annToMask(ann).shape == (img["height"], img["width"])


def test_half_precision_agrees_with_full(tmp_path):
    """--half must give (almost) the same labels as full precision on this machine's GPU."""
    from segsmith.models import pick_device

    if pick_device("auto") == "cpu":
        pytest.skip("half precision is for GPUs")
    limit = min(LIMIT, 5)
    out_f, rows = _run(tmp_path, "full", None, limit=limit)
    out_h, rows_h = _run(tmp_path, "half", None, half=True, limit=limit)
    assert json.loads((out_h / "classes.json").read_text())["half"] is True
    full, half = _labels(out_f, rows), _labels(out_h, rows_h)
    same = np.mean([(full[k] == half[k]).mean() for k in full])
    assert same > 0.99, f"half precision changes {100 * (1 - same):.2f} % of the pixels"


def test_review_point_prompt(tmp_path):
    """Shift+click in the review page: the SAM 3 tracker head adds an object and it is written back."""
    from segsmith.classes import parse_classes
    from segsmith.models import ModelError
    from segsmith.review import Store

    out, rows = _run(tmp_path, "point", parse_classes("sofa|couch, lamp"), limit=1)
    key = rows[0]["key"]
    st = Store(out)
    lab = np.array(Image.open(out / "labels" / f"{key}.png"))
    h, w = lab.shape
    try:
        st.edit(key, {"op": "point", "x": w // 2, "y": int(h * 0.9), "cls": 2})
    except ModelError as e:
        pytest.skip(f"model weights not available: {' '.join(str(e).split())[:200]}")
    finally:
        st.tracker = None
    lab2 = np.array(Image.open(out / "labels" / f"{key}.png"))
    assert lab2[int(h * 0.9), w // 2] == 2 and (lab2 != lab).sum() > 50
    anns = json.loads((out / "instances" / f"{key}.json").read_text())["annotations"]
    assert any(a.get("source") == "review" for a in anns)
    st.edit(key, {"op": "revert"})
    assert (np.array(Image.open(out / "labels" / f"{key}.png")) == lab).all()
