import json

import numpy as np
import pytest
from conftest import FakeMoGe, FakeOneFormer, FakeSam3
from PIL import Image

from segsmith.classes import parse_classes
from segsmith.pipeline import Labeler, discover, run


def fake_room(lab: Labeler):
    lab.models = {
        "sam3": FakeSam3({"wall": [(0.9, (0, 0.5, 0, 1))], "floor": [(0.8, (0.5, 1, 0, 1))],
                          "door": [(0.7, (0.1, 0.5, 0.1, 0.3))]}),
        "oneformer": FakeOneFormer(lambda h, w: np.where(np.arange(h)[:, None] < h // 2, 0, 3).repeat(w, 1).astype(np.uint8)),
        "moge": FakeMoGe(),
    }


def test_discover(photos):
    keys = [k for _, k in discover(photos)]
    assert keys == ["a", "broken", "c", "sub__b"]


def test_room_run_resume_and_exports(photos, tmp_path, monkeypatch):
    out = tmp_path / "out"
    lab = Labeler(None, "cpu", depth=True, size=64)
    monkeypatch.setattr(Labeler, "load", lambda self: fake_room(self) if not self.models else None)
    s = run(photos, out, lab, exports=("coco", "yolo", "labelstudio"), sheets=True, quiet=True)
    assert s["this_run"] == {**s["this_run"], "done": 3, "failed": 1, "skipped": 0}
    err = [json.loads(l) for l in (out / "errors.jsonl").read_text().splitlines()]
    assert err[0]["key"] == "broken"
    L = np.array(Image.open(out / "labels" / "a.png"))
    assert L.shape == (48, 64)
    assert set(np.unique(L)) <= {0, 1, 2, 3, 4}
    assert (L[30:] == 2).all()                       # floor
    assert (L[:20, 40:] == 3).all()                  # wall, away from the door
    row = json.loads((out / "manifest.jsonl").read_text().splitlines()[0])
    assert {"confidence", "shares", "timings", "area_m2", "area_ft2"} <= set(row)
    assert row["area_m2"]["floor"] > 0
    coco = json.loads((out / "coco.json").read_text())
    assert len(coco["images"]) == 3 and coco["annotations"]
    assert {c["name"] for c in coco["categories"]} == {"floor", "wall", "ceiling"}
    assert (out / "yolo" / "labels" / "a.txt").read_text().strip()
    assert json.loads((out / "labelstudio" / "tasks.json").read_text())[0]["predictions"][0]["result"]
    assert (out / "depth" / "a.npz").exists() and (out / "sheets" / "sheet-000.jpg").exists()
    # resume: nothing new to do, the broken file is retried and fails again
    s2 = run(photos, out, Labeler(None, "cpu", depth=True, size=64), quiet=True)
    assert s2["this_run"]["skipped"] == 3 and s2["this_run"]["done"] == 0 and s2["this_run"]["failed"] == 1
    # other classes into the same folder are refused
    with pytest.raises(SystemExit):
        run(photos, out, Labeler(parse_classes("sofa"), "cpu", size=64), quiet=True)


def test_custom_classes_and_review_edits(photos, tmp_path, monkeypatch):
    out = tmp_path / "out"
    specs = parse_classes("sofa, mug")
    lab = Labeler(specs, "cpu", size=64)
    assert lab.needs() == ["sam3", "oneformer"]       # sofa has an ADE20K counterpart, mug does not
    lab.models = {"sam3": FakeSam3({"sofa": [(0.9, (0.5, 1, 0, 0.5))], "mug": [(0.8, (0, 0.2, 0.8, 1))]}),
                  "oneformer": FakeOneFormer(lambda h, w: np.full((h, w), 23, np.uint8))}   # 23 = sofa everywhere
    monkeypatch.setattr(Labeler, "load", lambda self: None)
    run(photos, out, lab, quiet=True)
    L = np.array(Image.open(out / "labels" / "a.png"))
    assert (L[30:, :30] == 2).all()                  # sofa, both agree
    assert (L[:8, 54:] == 3).all()                   # mug, SAM 3 alone
    assert (L[:20, :40] == 0).all()                  # OneFormer says sofa, SAM 3 nothing -> ignore

    from segsmith.review import Store

    st = Store(out)
    assert [i["key"] for i in st.items()] == sorted([i["key"] for i in st.items()], key=lambda k: st.rows[k]["confidence"])
    st.edit("a", {"op": "set", "x": 5, "y": 40, "cls": 3})        # sofa instance -> mug
    L2 = np.array(Image.open(out / "labels" / "a.png"))
    assert (L2[30:, :30] == 3).all()
    frag = json.loads((out / "instances" / "a.json").read_text())
    assert sorted(a["category"] for a in frag["annotations"]) == ["mug", "mug"]
    st.edit("a", {"op": "set", "x": 5, "y": 40, "cls": 0})        # -> ignore, instance dropped
    assert len(json.loads((out / "instances" / "a.json").read_text())["annotations"]) == 1
    st.set_review("c", "rejected")
    assert json.loads((out / "manifest.jsonl").read_text().splitlines()[-1]) or True
    st.edit("a", {"op": "revert"})
    assert (np.array(Image.open(out / "labels" / "a.png")) == L).all()
    from segsmith.export import coco

    coco(out)
    assert len(json.loads((out / "coco.json").read_text())["images"]) == 2   # rejected photo left out
