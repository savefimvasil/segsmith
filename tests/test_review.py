"""The review page's edits: what is written back, and that it is still there after a restart."""
import json
import threading
import urllib.error
import urllib.request
from http.server import ThreadingHTTPServer

import numpy as np
import pytest
from PIL import Image

from segsmith.export import coco
from segsmith.pipeline import read_manifest
from segsmith.review import Store, make_handler

WALL, SOFA, MUG = 2, 3, 4          # indices of the `custom` fixture's classes


def state(out, key="a"):
    lab = np.array(Image.open(out / "labels" / f"{key}.png"))
    ids = np.array(Image.open(out / "instances" / f"{key}.png"))
    anns = json.loads((out / "instances" / f"{key}.json").read_text())["annotations"]
    return lab, ids, anns


def check_consistent(out, key="a"):
    """Instance map, instance list and class map tell the same story."""
    lab, ids, anns = state(out, key)
    assert sorted(int(v) for v in np.unique(ids) if v) == sorted(a["id"] for a in anns)
    for a in anns:
        m = ids == a["id"]
        assert (lab[m] == a["category_id"]).all() and a["area"] == int(m.sum())
        from segsmith.rle import decode
        assert (decode(a["segmentation"]) == m).all()
    row = read_manifest(out)[key]
    assert sum(row["instances"].values()) == len(anns)
    assert row["shares"]["ignore"] == round(float((lab == 0).mean()), 4) == row["ignore"]
    return lab, ids, anns


def test_change_the_class_of_an_instance_persists(labelled):
    st = Store(labelled)
    st.edit("a", {"op": "set", "x": 5, "y": 40, "cls": MUG})       # the sofa -> mug
    lab, ids, anns = check_consistent(labelled)
    assert (lab[30:, :30] == MUG).all()
    assert sorted(a["category"] for a in anns) == ["mug", "mug", "wall"]
    assert next(a for a in anns if a.get("source") == "review")["category_id"] == MUG
    again = Store(labelled)                                        # a new server sees the same thing
    assert again.rows["a"]["review"] == "edited" and again.rows["a"]["instances"] == {"mug": 2, "wall": 1}
    assert (again.maps("a")[0] == lab).all()
    c = json.loads((labelled / "coco.json").read_text())
    coco(labelled)
    c2 = json.loads((labelled / "coco.json").read_text())
    img = next(i for i in c2["images"] if i["key"] == "a")
    assert img["review"] == "edited"
    cats = lambda cc, i: sorted(a["category_id"] for a in cc["annotations"] if a["image_id"] == i["id"])
    assert cats(c, img) == [WALL, SOFA, MUG] and cats(c2, img) == [WALL, MUG, MUG]


def test_a_region_without_an_instance_becomes_one(labelled):
    lab0, ids0, anns0 = state(labelled)
    assert lab0[16, 30] == 0 and ids0[16, 30] == 0                 # the window: the models disagreed, no instance
    st = Store(labelled)
    st.edit("a", {"op": "set", "x": 30, "y": 16, "cls": MUG})      # "that is a mug"
    lab, ids, anns = check_consistent(labelled)
    assert (lab[12:24, 21:42] == MUG).all() and len(anns) == len(anns0) + 1
    new = max(anns, key=lambda a: a["id"])
    assert new["category"] == "mug" and new["source"] == "review" and new["score"] == 1.0
    assert new["area"] == int((lab0 == 0).sum()) == 12 * 21
    coco(labelled)                                                 # ... and it is in the export
    c = json.loads((labelled / "coco.json").read_text())
    img = next(i for i in c["images"] if i["key"] == "a")
    assert sum(a["image_id"] == img["id"] and a["category_id"] == MUG for a in c["annotations"]) == 2


def test_ignore_and_background_drop_the_instance(labelled):
    st = Store(labelled)
    st.edit("a", {"op": "set", "x": 5, "y": 40, "cls": 0})         # sofa -> ignore
    lab, ids, anns = check_consistent(labelled)
    assert (lab[30:, :30] == 0).all() and sorted(a["category"] for a in anns) == ["mug", "wall"]
    assert not ids[30:, :30].any()
    st.edit("a", {"op": "set", "x": 50, "y": 40, "cls": 1})        # mug -> background
    lab, ids, anns = check_consistent(labelled)
    assert [a["category"] for a in anns] == ["wall"] and read_manifest(labelled)["a"]["instances"] == {"wall": 1}


def test_part_of_an_instance_is_split_off(labelled):
    st = Store(labelled)
    st.edit("a", {"op": "set", "x": 5, "y": 40, "cls": 0})         # the sofa -> ignore: cuts the wall region ...
    st.edit("a", {"op": "set", "x": 30, "y": 16, "cls": WALL})     # window -> wall: joins the wall around it
    lab, ids, anns = check_consistent(labelled)
    walls = [a for a in anns if a["category"] == "wall"]
    assert len(walls) == 2 and (lab[12:24, 21:42] == WALL).all()
    # select by a class region that holds one whole instance and part of nothing else: categories follow
    st.edit("a", {"op": "set", "x": 30, "y": 16, "cls": SOFA})
    lab, ids, anns = check_consistent(labelled)
    assert sorted(a["category"] for a in anns) == ["mug", "sofa", "wall"]
    assert (lab[12:24, 21:42] == SOFA).all()


def test_point_prompt_adds_an_object(labelled, monkeypatch):
    def fake_point(self, key, x, y, shape):
        m = np.zeros(shape, bool)
        m[max(0, y - 3):y + 3, max(0, x - 4):x + 4] = True
        return m

    monkeypatch.setattr(Store, "point_mask", fake_point)
    st = Store(labelled)
    _, _, anns0 = state(labelled)
    st.edit("a", {"op": "point", "x": 40, "y": 6, "cls": MUG})     # a mug on the wall
    lab, ids, anns = check_consistent(labelled)
    assert (lab[3:9, 36:44] == MUG).all() and len(anns) == len(anns0) + 1
    wall = next(a for a in anns if a["category"] == "wall")
    assert wall["area"] == next(a for a in anns0 if a["category"] == "wall")["area"] - 48   # the wall gave way
    st.edit("a", {"op": "point", "x": 40, "y": 6, "cls": 0})       # the same spot -> ignore
    lab, ids, anns = check_consistent(labelled)
    assert (lab[3:9, 36:44] == 0).all() and len(anns) == len(anns0)
    monkeypatch.setattr(Store, "point_mask", lambda self, key, x, y, shape: np.zeros(shape, bool))
    with pytest.raises(ValueError, match="found nothing"):
        st.edit("a", {"op": "point", "x": 1, "y": 1, "cls": MUG})


def test_undo_restores_the_original_files_and_manifest(labelled):
    names = [("labels", "a.png"), ("instances", "a.png"), ("instances", "a.json")]
    before = [(labelled / d / n).read_bytes() for d, n in names]
    row0 = dict(read_manifest(labelled)["a"])
    st = Store(labelled)
    st.edit("a", {"op": "set", "x": 5, "y": 40, "cls": 0})
    st.edit("a", {"op": "set", "x": 30, "y": 16, "cls": MUG})
    assert [(labelled / d / n).read_bytes() for d, n in names] != before
    assert [(labelled / "orig" / d / n).read_bytes() for d, n in names] == before   # the first edit kept the originals
    st.edit("a", {"op": "revert"})
    lab, ids, anns = check_consistent(labelled)
    assert [(labelled / d / n).read_bytes() for d, n in names][1:] == before[1:]
    assert (lab == np.array(Image.open(labelled / "orig" / "labels" / "a.png"))).all()
    row = read_manifest(labelled)["a"]
    assert row["review"] is None and row["shares"] == row0["shares"] and row["instances"] == row0["instances"]
    st.edit("c", {"op": "revert"})                                 # nothing to undo: harmless
    assert read_manifest(labelled)["c"]["shares"] == Store(labelled).rows["c"]["shares"]


def test_backups_do_not_sit_among_the_labels(labelled):
    st = Store(labelled)
    st.edit("a", {"op": "set", "x": 5, "y": 40, "cls": MUG})
    assert sorted(p.name for p in (labelled / "labels").iterdir()) == ["a.png", "c.png", "sub__b.png"]
    assert sorted(p.name for p in (labelled / "instances").iterdir()) == [
        "a.json", "a.png", "c.json", "c.png", "sub__b.json", "sub__b.png"]
    assert sorted(read_manifest(labelled)) == ["a", "c", "sub__b"]


def test_bad_edits_change_nothing(labelled):
    st = Store(labelled)
    before = [p.read_bytes() for p in sorted(labelled.rglob("*.png"))], (labelled / "manifest.jsonl").read_text()
    for op in ({"op": "set", "x": 5, "y": 40, "cls": 9}, {"op": "set", "x": 999, "y": 0, "cls": 2},
               {"op": "set", "x": -1, "y": 0, "cls": 2}, {"op": "set", "cls": 2}, {"op": "paint", "x": 1, "y": 1},
               {"op": "set", "x": "left", "y": 1, "cls": 2}, {}):
        with pytest.raises(ValueError):
            st.edit("a", op)
    with pytest.raises(ValueError):
        st.set_review("a", "maybe")
    assert ([p.read_bytes() for p in sorted(labelled.rglob("*.png"))], (labelled / "manifest.jsonl").read_text()) == before
    assert not (labelled / "orig").exists()


def test_review_status_and_order(labelled):
    st = Store(labelled)
    keys = [i["key"] for i in st.items()]
    assert keys == sorted(keys, key=lambda k: (st.rows[k]["confidence"], k))     # least confident first
    st.set_review("c", "rejected")
    st.set_review("a", "accepted")
    rows = read_manifest(labelled)
    assert rows["c"]["review"] == "rejected" and rows["a"]["review"] == "accepted" and "review" not in rows["sub__b"]
    assert rows["c"]["reviewed_at"]
    assert len((labelled / "manifest.jsonl").read_text().splitlines()) == 3
    assert coco(labelled).startswith("coco.json (2 images")


def test_store_errors(tmp_path, photos, custom):
    with pytest.raises(SystemExit, match="not a segsmith output folder"):
        Store(tmp_path / "missing")
    from segsmith.pipeline import run

    out = tmp_path / "out"
    lab = custom()
    lab.models["sam3"] = lambda *a, **k: (_ for _ in ()).throw(KeyboardInterrupt())
    run(photos, out, lab, quiet=True)                              # interrupted before anything was labelled
    with pytest.raises(SystemExit, match="nothing labelled"):
        Store(out)


# ---------------------------------------------------------------- the HTTP side

@pytest.fixture
def server(labelled):
    store = Store(labelled)
    srv = ThreadingHTTPServer(("127.0.0.1", 0), make_handler(store))
    t = threading.Thread(target=srv.serve_forever, daemon=True)
    t.start()
    yield f"http://127.0.0.1:{srv.server_address[1]}", labelled
    srv.shutdown()
    srv.server_close()


def call(url, body=None, headers=None, method=None):
    data = None if body is None else (body if isinstance(body, bytes) else json.dumps(body).encode())
    h = {"Content-Type": "application/json"} if body is not None else {}
    h.update(headers or {})
    req = urllib.request.Request(url, data=data, headers=h, method=method)
    try:
        with urllib.request.urlopen(req, timeout=10) as r:
            return r.status, r.headers.get("Content-Type"), r.read()
    except urllib.error.HTTPError as e:
        return e.code, e.headers.get("Content-Type"), e.read()


def test_page_and_data(server):
    base, out = server
    code, ctype, body = call(base + "/")
    assert code == 200 and "text/html" in ctype and b"segsmith review" in body
    items = json.loads(call(base + "/api/items")[2])
    assert [i["key"] for i in items] == [i["key"] for i in Store(out).items()] and len(items) == 3
    classes = json.loads(call(base + "/api/classes")[2])
    assert [c["name"] for c in classes] == ["ignore", "background", "wall", "sofa", "mug"]
    code, ctype, body = call(base + "/photo/sub__b")
    assert code == 200 and ctype == "image/jpeg"
    import io

    assert Image.open(io.BytesIO(body)).size == (64, 48)           # the photo at the label size
    code, ctype, body = call(base + "/maps/a")
    rgb = np.array(Image.open(io.BytesIO(body)))
    lab, ids, _ = state(out)
    assert (rgb[..., 0] == lab).all() and (rgb[..., 1].astype(int) * 256 + rgb[..., 2] == ids).all()


def test_edits_over_http_persist(server):
    base, out = server
    assert call(base + "/api/a/edit", {"op": "set", "x": 5, "y": 40, "cls": MUG})[0] == 200
    assert call(base + "/api/a/review", {"status": "accepted"})[0] == 200
    lab, ids, anns = check_consistent(out)
    assert (lab[30:, :30] == MUG).all() and read_manifest(out)["a"]["review"] == "accepted"
    item = next(i for i in json.loads(call(base + "/api/items")[2]) if i["key"] == "a")
    assert item["review"] == "accepted" and item["instances"] == {"mug": 2, "wall": 1}
    assert call(base + "/api/a/edit", {"op": "revert"})[0] == 200
    assert read_manifest(out)["a"]["review"] is None


def test_http_errors_are_json_with_a_reason(server):
    base, out = server
    for url, body, want in ((base + "/photo/nope", None, 404), (base + "/maps/..%2F..%2Fclasses", None, 404),
                            (base + "/nothing", None, 404), (base + "/api/nope/edit", {"op": "revert"}, 404),
                            (base + "/api/a/edit", {"op": "set", "x": 5, "y": 40, "cls": 77}, 400),
                            (base + "/api/a/edit", {"op": "set", "x": 5000, "y": 40, "cls": 2}, 400),
                            (base + "/api/a/review", {"status": "nonsense"}, 400),
                            (base + "/api/a/edit", b"{not json", 400), (base + "/api/a/edit", b"[1, 2]", 400)):
        code, ctype, raw = call(url, body)
        assert code == want and "json" in ctype and json.loads(raw)["error"], url


def test_only_the_local_page_may_talk_to_the_server(server):
    base, out = server
    before = (out / "labels" / "a.png").read_bytes()
    edit = {"op": "set", "x": 5, "y": 40, "cls": 0}
    # a form on some other website posting to the local server (no preflight for text/plain)
    assert call(base + "/api/a/edit", json.dumps(edit).encode(), {"Content-Type": "text/plain"})[0] == 415
    assert call(base + "/api/a/edit", edit, {"Origin": "https://evil.example"})[0] == 403
    # another site's hostname pointed at 127.0.0.1 (DNS rebinding) must not read photos either
    assert call(base + "/photo/a", headers={"Host": "evil.example:8765"})[0] == 403
    assert call(base + "/api/items", headers={"Host": "evil.example"})[0] == 403
    assert (out / "labels" / "a.png").read_bytes() == before
    port = base.rsplit(":", 1)[1]
    assert call(base + "/api/a/edit", edit, {"Origin": f"http://localhost:{port}", "Host": f"localhost:{port}"})[0] == 200


def test_missing_photo_is_reported_and_labels_stay_editable(server, photos):
    base, out = server
    (photos / "a.jpg").unlink()
    code, ctype, raw = call(base + "/photo/a")
    assert code == 404 and "photo not found" in json.loads(raw)["error"]
    assert call(base + "/maps/a")[0] == 200
    assert call(base + "/api/a/edit", {"op": "set", "x": 5, "y": 40, "cls": 0})[0] == 200
    check_consistent(out)


def test_page_escapes_names_and_shows_errors():
    from segsmith.review import PAGE

    html = PAGE.read_text(encoding="utf-8")
    assert "esc(it.key)" in html and "esc(c.name)" in html         # file and class names never become markup
    assert "${it.key}" not in html and "${c.name}" not in html
    assert "fail(err)" in html and "http://" not in html and "https://" not in html   # no outside resources


def test_point_prompts_use_the_sam3_that_labelled_the_folder(labelled):
    import segsmith.pipeline as pl
    from segsmith.models import SAM3_REPO

    assert Store(labelled).sam3_repo == SAM3_REPO                  # facebook/sam3 unless SEGSMITH_SAM3_MODEL is set
    run_info = pl.read_run(labelled)
    run_info["models"]["sam3"] = "/models/sam3-local"
    pl.write_text(labelled / "classes.json", json.dumps(run_info))
    assert Store(labelled).sam3_repo == "/models/sam3-local"
    assert Store(labelled, sam3_repo="/other").sam3_repo == "/other"
