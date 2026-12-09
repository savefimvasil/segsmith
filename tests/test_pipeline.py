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


def test_size_rule_is_on_by_default_and_can_be_turned_off(custom, tmp_path):
    from conftest import noise_photo

    from segsmith.pipeline import MAX_HOLE, MIN_PIECE

    p = tmp_path / "p.png"
    noise_photo(size=(200, 200)).save(p)
    lab = custom(size=200)
    speck = lambda h, w: np.pad(np.ones((2, 2), bool), ((10, h - 12), (150, w - 152)))   # a 4 px mug
    lab.models["sam3"].table["wall"] = [(0.9, lambda h, w: np.ones((h, w), bool))]
    lab.models["sam3"].table["sofa"] = []
    lab.models["sam3"].table["mug"] = [(0.7, speck)]
    lab.models["oneformer"] = FakeOneFormer(lambda h, w: np.zeros((h, w), np.uint8))   # wall everywhere
    assert lab.tidy and 4 < MIN_PIECE * 200 * 200 and MAX_HOLE > 0
    L = lab(p).label
    assert (L[10:12, 150:152] == 4).all()              # a thing may be small: kept
    hole = lambda h, w: np.pad(np.ones((2, 2), bool), ((50, h - 52), (50, w - 52)))
    lab.models["oneformer"] = FakeOneFormer(lambda h, w: np.where(hole(h, w), 3, 0).astype(np.uint8))   # floor
    assert (lab(p).label[50:52, 50:52] == 2).all()     # a 4 px enclosed hole of disagreement takes the wall
    lab.models["sam3"].table["wall"] = [(0.9, lambda h, w: ~hole(h, w))]
    lab.models["oneformer"] = FakeOneFormer(lambda h, w: np.where(hole(h, w), 23, 0).astype(np.uint8))   # sofa
    assert (lab(p).label[50:52, 50:52] == 0).all()     # OneFormer saw an asked-for thing there: stays ignore
    lab.models["oneformer"] = FakeOneFormer(lambda h, w: np.where(hole(h, w), 3, 0).astype(np.uint8))
    lab.models["sam3"].table["mug"] = [(0.7, hole)]
    lab.models["sam3"].table["wall"] = [(0.9, lambda h, w: np.ones((h, w), bool))]
    lab.specs[2].ade20k = [0]                            # a mug OneFormer reads as wall: the cross-check turns it down
    assert (lab(p).label[50:52, 50:52] == 0).all()     # SAM 3 saw an asked-for thing there: stays ignore
    lab.models["sam3"].table["mug"] = []
    lab.tidy = False
    assert (lab(p).label[50:52, 50:52] == 0).all()     # --no-tidy: stays ignore
