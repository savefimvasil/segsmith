"""Interrupted runs: nothing half-written is left in place, and the same command carries on."""
import json
import os

import numpy as np
import pytest
from conftest import noise_photo
from PIL import Image

from segsmith import pipeline
from segsmith.pipeline import BadPhoto, Labeler, atomic, read_manifest, run, write_text


def files(out):
    """Every file below out, relative, sorted."""
    return sorted(p.relative_to(out).as_posix() for p in out.rglob("*") if p.is_file())


def test_atomic_keeps_the_old_file_when_the_write_fails(tmp_path):
    target = tmp_path / "labels" / "a.png"
    target.parent.mkdir()
    target.write_bytes(b"old")

    def half_then_die(tmp):
        tmp.write_bytes(b"ne")
        raise KeyboardInterrupt

    with pytest.raises(KeyboardInterrupt):
        atomic(target, half_then_die)
    assert target.read_bytes() == b"old"
    assert os.listdir(target.parent) == ["a.png"]                  # no temporary file left behind
    write_text(target, "new")
    assert target.read_text() == "new" and os.listdir(target.parent) == ["a.png"]


@pytest.mark.parametrize("die_in", ["overlay", "labels"])
def test_ctrl_c_mid_photo_leaves_no_partial_outputs(photos, tmp_path, custom, monkeypatch, die_in):
    """Ctrl-C while the second photo is being written: the first is complete, the second has nothing."""
    out = tmp_path / "out"
    real_save = Image.Image.save
    seen = {"n": 0}

    def save(self, fp, *a, **kw):
        name = os.path.basename(str(fp))
        hit = (die_in == "overlay" and name.endswith(".jpg") and "tmp" in name) or \
              (die_in == "labels" and os.path.basename(os.path.dirname(str(fp))) == "labels" and name.endswith(".png"))
        if hit:
            seen["n"] += 1
            if seen["n"] == 2:
                with open(fp, "wb") as f:                          # a half-written file, then the interrupt
                    f.write(b"\x89PNG half")
                raise KeyboardInterrupt
        return real_save(self, fp, *a, **kw)

    monkeypatch.setattr(Image.Image, "save", save)
    s = run(photos, out, custom(), exports=("coco", "yolo"), quiet=True)
    monkeypatch.setattr(Image.Image, "save", real_save)
    assert s["this_run"]["interrupted"] and s["this_run"]["done"] == 1
    rows = read_manifest(out)
    assert list(rows) == ["a"]
    assert not [f for f in files(out) if ".tmp-" in f]
    # every image file in place opens completely
    for f in files(out):
        if f.endswith((".png", ".jpg")):
            with Image.open(out / f) as im:
                im.load()
    # the interrupted photo left no label file, and the exports only know the finished one
    assert not (out / "labels" / "broken.png").exists() and not (out / "labels" / "c.png").exists()
    coco = json.loads((out / "coco.json").read_text())
    assert [i["key"] for i in coco["images"]] == ["a"]
    assert sorted(os.listdir(out / "yolo" / "labels")) == ["a.txt"]

    # the same command again: only the rest is labelled
    lab = custom()
    s2 = run(photos, out, lab, exports=("coco", "yolo"), quiet=True)
    assert s2["this_run"]["skipped"] == 1 and s2["this_run"]["done"] == 2 and not s2["this_run"]["interrupted"]
    assert lab.models["sam3"].calls == 2                           # the finished photo was not run again
    assert sorted(read_manifest(out)) == ["a", "c", "sub__b"]
    assert len(json.loads((out / "coco.json").read_text())["images"]) == 3


def test_ctrl_c_inside_the_model(photos, tmp_path, custom):
    out = tmp_path / "out"
    lab = custom()
    sam = lab.models["sam3"]

    def interrupting(image, prompts, size, threshold):
        if sam.calls == 1:
            raise KeyboardInterrupt
        return type(sam).__call__(sam, image, prompts, size, threshold)

    lab.models["sam3"] = interrupting
    s = run(photos, out, lab, quiet=True)
    assert s["this_run"] == {**s["this_run"], "done": 1, "interrupted": True}
    assert list(read_manifest(out)) == ["a"]
    assert sorted(os.listdir(out / "labels")) == ["a.png"]
    assert json.loads((out / "summary.json").read_text())["this_run"]["interrupted"] is True


def test_a_cut_manifest_line_is_skipped_and_does_not_swallow_the_next(photos, tmp_path, custom):
    out = tmp_path / "out"
    run(photos, out, custom(), limit=1, quiet=True)
    with open(out / "manifest.jsonl", "a") as f:
        f.write('{"key": "c", "file": "/somewhere/c.jpeg", "wid')     # the process died while writing this line
    assert list(read_manifest(out)) == ["a"]
    s = run(photos, out, custom(), quiet=True)
    assert s["this_run"]["done"] == 2
    lines = (out / "manifest.jsonl").read_text().splitlines()
    good = []
    for line in lines:
        try:
            good.append(json.loads(line)["key"])
        except json.JSONDecodeError:
            pass
    assert good == ["a", "c", "sub__b"]


def test_stale_temporary_files_are_removed(photos, tmp_path, custom):
    out = tmp_path / "out"
    run(photos, out, custom(), limit=1, quiet=True)
    for sub in ("labels", "instances", "overlays"):
        (out / sub / ".tmp-c.png").write_bytes(b"half")
    run(photos, out, custom(), quiet=True)
    assert not [f for f in files(out) if ".tmp-" in f]


def test_a_manifest_line_without_its_label_file_is_redone(photos, tmp_path, custom):
    out = tmp_path / "out"
    run(photos, out, custom(), quiet=True)
    (out / "labels" / "c.png").unlink()
    s = run(photos, out, custom(), quiet=True)
    assert s["this_run"]["done"] == 1 and s["this_run"]["skipped"] == 2
    assert (out / "labels" / "c.png").exists()


def test_finished_photo_is_not_redone_when_a_new_file_changes_its_key(photos, tmp_path, custom):
    out = tmp_path / "out"
    run(photos, out, custom(), quiet=True)
    noise_photo(5).save(photos / "a.png")                          # a.jpg's key would now be a_jpg
    lab = custom()
    s = run(photos, out, lab, quiet=True)
    assert s["this_run"]["done"] == 1 and lab.models["sam3"].calls == 1
    rows = read_manifest(out)
    assert sorted(rows) == ["a", "a_png", "c", "sub__b"]
    assert len({r["file"] for r in rows.values()}) == 4            # no photo twice in the manifest


def test_overwrite_redoes_everything(photos, tmp_path, custom):
    out = tmp_path / "out"
    run(photos, out, custom(), quiet=True)
    lab = custom()
    s = run(photos, out, lab, overwrite=True, quiet=True)
    assert s["this_run"]["done"] == 3 and s["this_run"]["skipped"] == 0 and lab.models["sam3"].calls == 3
    assert len((out / "manifest.jsonl").read_text().splitlines()) == 3


def test_other_classes_or_label_size_are_refused(photos, tmp_path, custom):
    from segsmith.classes import parse_classes

    out = tmp_path / "out"
    run(photos, out, custom(), quiet=True)
    before = files(out), (out / "classes.json").read_text()
    with pytest.raises(SystemExit, match="other classes or label size"):
        run(photos, out, custom(size=128), quiet=True)
    other = Labeler(parse_classes("sofa"), "cpu", size=64)
    other.models = custom().models
    with pytest.raises(SystemExit, match="--overwrite"):
        run(photos, out, other, quiet=True)
    assert (files(out), (out / "classes.json").read_text()) == before


def test_changed_labelling_settings_are_refused_on_resume(photos, tmp_path, custom):
    out = tmp_path / "out"
    run(photos, out, custom(), quiet=True)
    before = files(out), (out / "classes.json").read_text()
    for changed in (custom(tie_margin=0.5), custom(tidy=False), custom(depth=True), custom(half=True)):
        with pytest.raises(SystemExit, match="--overwrite"):
            run(photos, out, changed, quiet=True)
    assert (files(out), (out / "classes.json").read_text()) == before
    s = run(photos, out, custom(), quiet=True)          # identical settings still resume
    assert s["this_run"]["skipped"] == 3 and s["this_run"]["done"] == 0


def test_broken_photos_are_logged_and_do_not_stop_the_batch(photos, tmp_path, custom, capsys):
    out = tmp_path / "out"
    (photos / "also-broken.png").write_bytes(b"\x89PNG\r\n\x1a\n")
    s = run(photos, out, custom(), quiet=False)
    assert s["this_run"]["done"] == 3 and s["this_run"]["failed"] == 2
    errs = [json.loads(line) for line in (out / "errors.jsonl").read_text().splitlines()]
    assert sorted(e["key"] for e in errs) == ["also-broken", "broken"]
    assert all(os.path.isabs(e["file"]) for e in errs)
    shown = capsys.readouterr().err
    assert "2 failed" in shown and "broken.jpg: " in shown           # the reason is on screen, not only in a file


def test_a_run_stops_when_the_models_fail_on_every_photo(photos, tmp_path, custom):
    out = tmp_path / "out"
    for i in range(6):
        noise_photo(i).save(photos / f"more{i}.jpg")
    lab = custom()

    def out_of_memory(*a, **kw):
        raise RuntimeError("MPS backend out of memory (MPS allocated: 9.00 GB)")

    lab.models["sam3"] = out_of_memory
    with pytest.raises(SystemExit) as e:
        run(photos, out, lab, quiet=True)
    text = str(e.value)
    assert "out of memory" in text and "first 3 photos" in text and "--label-size" in text
    assert len((out / "errors.jsonl").read_text().splitlines()) <= 4   # not one line per remaining photo


def test_bad_photos_alone_never_stop_a_run(tmp_path, custom):
    src = tmp_path / "src"
    src.mkdir()
    for i in range(5):
        (src / f"bad{i}.jpg").write_bytes(b"nope")
    noise_photo().save(src / "z-good.jpg")
    s = run(src, tmp_path / "out", custom(), quiet=True)
    assert s["this_run"]["failed"] == 5 and s["this_run"]["done"] == 1
    with pytest.raises(BadPhoto):
        custom()(src / "bad0.jpg")


def test_manifest_rows_have_absolute_and_relative_paths(photos, tmp_path, custom, monkeypatch):
    monkeypatch.chdir(photos.parent)
    out = tmp_path / "out"
    run("photos", out, custom(), quiet=True)                       # a relative input path
    rows = read_manifest(out)
    assert rows["sub__b"]["rel"] == "sub/b.png" and os.path.isabs(rows["sub__b"]["file"])
    assert rows["a"]["width"] == 160 and rows["a"]["height"] == 120 and rows["a"]["label_size"] == [64, 48]
    run_info = json.loads((out / "classes.json").read_text())
    assert os.path.isabs(run_info["root"]) and run_info["half"] is False


def test_summary_without_the_resource_module(photos, tmp_path, custom, monkeypatch):
    import builtins

    real_import = builtins.__import__

    def no_resource(name, *a, **kw):
        if name == "resource":
            raise ImportError("No module named 'resource'")        # Windows
        return real_import(name, *a, **kw)

    monkeypatch.setattr(builtins, "__import__", no_resource)
    assert pipeline.peak_rss_gb() is None
    s = run(photos, tmp_path / "out", custom(), quiet=False)
    assert s["peak_rss_gb"] is None and s["this_run"]["done"] == 3


def test_label_files_are_complete_and_consistent(labelled):
    rows = read_manifest(labelled)
    for key, row in rows.items():
        lab = np.array(Image.open(labelled / "labels" / f"{key}.png"))
        ids = np.array(Image.open(labelled / "instances" / f"{key}.png"))
        frag = json.loads((labelled / "instances" / f"{key}.json").read_text())
        assert lab.dtype == np.uint8 and ids.dtype == np.uint16 and lab.shape == ids.shape == (48, 64)
        assert [frag["width"], frag["height"]] == row["label_size"]
        assert sorted(np.unique(ids[ids > 0])) == [a["id"] for a in frag["annotations"]]
        for a in frag["annotations"]:
            m = ids == a["id"]
            assert (lab[m] == a["category_id"]).all() and a["area"] == m.sum()
        assert abs(sum(row["shares"].values()) - 1) < 1e-3
        assert sum(row["instances"].values()) == len(frag["annotations"])


def test_a_folder_where_nothing_was_labelled_can_be_reused(photos, tmp_path, custom):
    """A first try that failed (no access, wrong device) must not lock the folder to its classes."""
    from segsmith.models import AccessError

    out = tmp_path / "out"
    lab = Labeler(None, "cpu")

    def no_access(self):
        raise AccessError("no access")

    with pytest.MonkeyPatch.context() as m:
        m.setattr(Labeler, "load", no_access)
        with pytest.raises(AccessError):
            run(photos, out, lab, quiet=True)
    assert json.loads((out / "classes.json").read_text())["preset"] == "room"
    s = run(photos, out, custom(), quiet=True)                     # other classes, same --out: fine
    assert s["this_run"]["done"] == 3


def test_unload_drops_the_models(custom):
    lab = custom()
    assert lab.models
    lab.unload()
    assert lab.models == {}
