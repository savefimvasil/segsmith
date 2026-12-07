from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

from segsmith.clean import clean, colourfulness, flat_share


def photo(seed, size=(640, 480)):
    rng = np.random.default_rng(seed)
    base = rng.integers(0, 255, (6, 8, 3), np.uint8)
    im = Image.fromarray(base).resize(size, Image.BICUBIC)
    a = np.asarray(im).astype(np.int16) + rng.integers(-6, 6, (size[1], size[0], 3))
    return Image.fromarray(np.clip(a, 0, 255).astype(np.uint8))


def test_heuristics():
    p = photo(0)
    assert colourfulness(p) > 12 and flat_share(p) < 0.2
    assert colourfulness(p.convert("L").convert("RGB")) < 1
    g = Image.new("RGB", (640, 480), (240, 240, 250))
    ImageDraw.Draw(g).rectangle([50, 50, 300, 200], fill=(30, 120, 220))
    assert flat_share(g) > 0.9


def test_clean_moves_never_deletes(tmp_path):
    d = tmp_path / "in"
    d.mkdir()
    photo(1).save(d / "a.jpg", quality=95)
    photo(1).resize((800, 600)).save(d / "a_big.jpg", quality=95)   # duplicate, larger -> kept
    photo(2).convert("L").save(d / "grey.jpg")
    photo(3, (200, 150)).save(d / "tiny.jpg")
    photo(4).save(d / "keep.jpg")
    (d / "bad.jpg").write_bytes(b"x")
    hold = tmp_path / "eval"
    hold.mkdir()
    photo(4).save(hold / "same.jpg")
    photo(5).save(d / "fresh.jpg")
    rep = clean(d, holdout=hold, min_side=480)
    why = {r["file"].split("/")[-1]: r["reason"] for r in rep}
    assert why == {"a.jpg": "duplicate", "grey.jpg": "grey", "tiny.jpg": "tiny", "bad.jpg": "unreadable", "keep.jpg": "holdout"}
    assert sorted(p.name for p in d.glob("*.jpg")) == ["a_big.jpg", "fresh.jpg"]
    assert len(list((d / "_rejected").rglob("*.jpg"))) == 5
    assert (d / "_rejected" / "report.jsonl").exists()


# ---------------------------------------------------------------- never deletes, never overwrites

def tree(root):
    import hashlib

    return sorted((hashlib.sha1(p.read_bytes()).hexdigest(), p.name) for p in root.rglob("*")
                  if p.is_file() and p.name != "report.jsonl")


def test_every_file_is_still_there_after_clean(tmp_path):
    d = tmp_path / "in"
    (d / "sub" / "deeper").mkdir(parents=True)
    photo(1).save(d / "a.jpg", quality=95)
    photo(1).save(d / "sub" / "a.jpg", quality=95)                 # same name, same picture, another folder
    photo(2).convert("L").save(d / "sub" / "deeper" / "bw.png")
    photo(3, (100, 80)).save(d / "sub" / "small.webp")
    (d / "notes.txt").write_text("keep me")
    (d / "sub" / "bad.jpeg").write_bytes(b"")
    before = tree(d)
    rep = clean(d)
    assert tree(d) == before                                       # same files, same bytes: only moved
    assert {r["reason"] for r in rep} == {"duplicate", "grey", "tiny", "unreadable"}
    assert (d / "_rejected" / "grey" / "sub" / "deeper" / "bw.png").exists()   # the folder structure is kept
    assert (d / "notes.txt").exists()
    import json

    lines = [json.loads(line) for line in (d / "_rejected" / "report.jsonl").read_text().splitlines()]
    assert len(lines) == len(rep) == 4 and all(Path(r["moved_to"]).exists() for r in lines)


def test_dry_run_moves_nothing(tmp_path, capsys):
    d = tmp_path / "in"
    d.mkdir()
    photo(1).save(d / "a.jpg")
    photo(2).convert("L").save(d / "grey.jpg")
    before = tree(d)
    rep = clean(d, dry_run=True)
    assert tree(d) == before and not (d / "_rejected").exists()
    assert [r["reason"] for r in rep] == ["grey"] and rep[0]["moved_to"] is None
    assert "grey" in capsys.readouterr().out


def test_second_run_never_replaces_an_earlier_reject(tmp_path):
    d = tmp_path / "in"
    d.mkdir()
    photo(2).convert("L").save(d / "scan.jpg")
    clean(d)
    first = (d / "_rejected" / "grey" / "scan.jpg").read_bytes()
    photo(7).convert("L").save(d / "scan.jpg")                     # another photo with the same name arrives
    rep = clean(d)
    assert (d / "_rejected" / "grey" / "scan.jpg").read_bytes() == first
    assert Path(rep[0]["moved_to"]).name == "scan-2.jpg" and Path(rep[0]["moved_to"]).exists()
    assert len(list((d / "_rejected" / "grey").iterdir())) == 2
    assert len((d / "_rejected" / "report.jsonl").read_text().splitlines()) == 2


def test_holdout_inside_the_input_stays_put(tmp_path, capsys):
    d = tmp_path / "in"
    (d / "eval").mkdir(parents=True)
    photo(1).save(d / "eval" / "e1.jpg")
    photo(1).save(d / "train1.jpg")                                # leaks from the holdout
    photo(2).save(d / "train2.jpg")
    rep = clean(d, holdout=d / "eval")
    assert [(Path(r["file"]).name, r["reason"]) for r in rep] == [("train1.jpg", "holdout")]
    assert (d / "eval" / "e1.jpg").exists()
    assert "left where they are" in capsys.readouterr().err


def test_white_rooms_stay_and_true_black_and_white_goes(tmp_path):
    rng = np.random.default_rng(0)
    # a white kitchen: nearly neutral, a little warm light and a little wood
    a = np.full((480, 640, 3), 225.0)
    a[..., 0] += 6
    a[..., 2] -= 8
    a[300:, :, :] = [196, 178, 150]
    a += rng.normal(0, 4, a.shape)
    white_room = Image.fromarray(np.clip(a, 0, 255).astype(np.uint8))
    assert colourfulness(white_room) > 4
    d = tmp_path / "in"
    d.mkdir()
    white_room.save(d / "kitchen.jpg", quality=92)
    photo(3).convert("L").save(d / "bw.jpg")
    photo(4).convert("L").convert("RGB").save(d / "bw-rgb.png")
    rep = clean(d)
    assert sorted(Path(r["file"]).name for r in rep) == ["bw-rgb.png", "bw.jpg"]
    assert (d / "kitchen.jpg").exists()


def test_odd_but_readable_files_are_not_unreadable(tmp_path):
    d = tmp_path / "in"
    d.mkdir()
    photo(1).convert("CMYK").save(d / "cmyk.jpg", quality=95)
    photo(2).convert("RGBA").save(d / "alpha.png")
    im = photo(3, (480, 640))
    ex = im.getexif()
    ex[0x0112] = 6
    im.save(d / "turned.jpg", exif=ex, quality=95)
    assert clean(d) == []


def test_mirrored_copy_is_a_duplicate(tmp_path):
    d = tmp_path / "in"
    d.mkdir()
    photo(1, (800, 600)).save(d / "big.jpg", quality=95)
    photo(1).transpose(Image.FLIP_LEFT_RIGHT).save(d / "mirrored.jpg", quality=95)
    rep = clean(d)
    assert [(Path(r["file"]).name, r["reason"]) for r in rep] == [("mirrored.jpg", "duplicate")]


def test_clean_argument_errors(tmp_path):
    import pytest

    f = tmp_path / "file.jpg"
    photo(1).save(f)
    with pytest.raises(SystemExit, match="not a folder"):
        clean(f)
    with pytest.raises(SystemExit, match="holdout"):
        clean(tmp_path, holdout=tmp_path / "nope")
