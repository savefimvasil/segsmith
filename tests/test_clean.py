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
    assert colourfulness(p.convert("L").convert("RGB")) < 12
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
