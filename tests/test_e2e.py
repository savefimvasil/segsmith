"""End-to-end smoke test on real photos with the real models (slow; downloads weights; needs SAM 3 access).

    SEGSMITH_E2E_PHOTOS=docs/media/samples pytest -m e2e
"""
import json
import os

import numpy as np
import pytest
from PIL import Image

PHOTOS = os.environ.get("SEGSMITH_E2E_PHOTOS")
pytestmark = [pytest.mark.e2e, pytest.mark.skipif(not PHOTOS, reason="set SEGSMITH_E2E_PHOTOS to a folder of photos")]


def _run(tmp_path, name, specs, depth=False):
    from segsmith.models import pick_device
    from segsmith.pipeline import Labeler, run

    out = tmp_path / name
    s = run(PHOTOS, out, Labeler(specs, pick_device("auto"), depth=depth), limit=int(os.environ.get("SEGSMITH_E2E_LIMIT", 30)),
            exports=("coco", "yolo", "labelstudio"), quiet=True)
    assert s["this_run"]["failed"] == 0
    rows = [json.loads(l) for l in (out / "manifest.jsonl").read_text().splitlines()]
    assert rows and all((out / "labels" / f"{r['key']}.png").exists() for r in rows)
    return out, rows


def test_room_preset(tmp_path):
    out, rows = _run(tmp_path, "room", None, depth=True)
    shares = {k: np.mean([r["shares"][k] for r in rows]) for k in ("ignore", "other", "floor", "wall", "ceiling")}
    assert shares["wall"] > 0.05 and shares["floor"] > 0.05 and shares["ignore"] < 0.4
    assert all(r["area_m2"]["floor"] >= 0 for r in rows)
    lab = np.array(Image.open(out / "labels" / f"{rows[0]['key']}.png"))
    assert set(np.unique(lab)) <= {0, 1, 2, 3, 4}


def test_custom_classes(tmp_path):
    from segsmith.classes import parse_classes

    out, rows = _run(tmp_path, "custom", parse_classes("sofa|couch, rug, lamp, plant, window, door"))
    coco = json.loads((out / "coco.json").read_text())
    assert len(coco["categories"]) == 6 and len(coco["images"]) == len(rows)
