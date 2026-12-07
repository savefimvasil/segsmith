"""Finding photos and reading odd image files."""
import numpy as np
import pytest
from conftest import noise_photo
from PIL import Image

from segsmith import pipeline
from segsmith.pipeline import discover, find, label_size, load_photo, work_image


def save(path, im=None, **kw):
    path.parent.mkdir(parents=True, exist_ok=True)
    (im or noise_photo()).save(path, **kw)
    return path


# ---------------------------------------------------------------- discovery

def test_same_name_in_subfolders_gets_distinct_keys(tmp_path):
    for rel in ("a.jpg", "kitchen/a.jpg", "bath/a.jpg", "bath/deep/a.jpg"):
        save(tmp_path / rel)
    keys = [k for _, k in discover(tmp_path)]
    assert keys == ["a", "bath__a", "bath__deep__a", "kitchen__a"]
    assert len(set(keys)) == 4


def test_same_stem_other_extension_and_flattening_clash(tmp_path):
    for rel in ("a.jpg", "a.png", "sub/b.jpg", "sub__b.jpg"):
        save(tmp_path / rel)
    items = dict((p.relative_to(tmp_path).as_posix(), k) for p, k in discover(tmp_path))
    assert items["a.jpg"] == "a_jpg" and items["a.png"] == "a_png"
    assert len(set(items.values())) == 4                          # sub/b.jpg and sub__b.jpg do not share a key
    assert {items["sub/b.jpg"], items["sub__b.jpg"]} == {"sub__b_jpg", "sub__b_jpg_2"}


def test_keys_are_unique_ignoring_case():
    from pathlib import Path

    keys = pipeline._keys([Path("/r/A/x.jpg"), Path("/r/a/x.jpg"), Path("/r/a/X.jpg")], Path("/r"))
    assert len({k.lower() for k in keys}) == 3


def test_skips_hidden_underscore_and_output_folders(tmp_path, custom):
    save(tmp_path / "keep.jpg")
    save(tmp_path / ".hidden.jpg")
    save(tmp_path / ".cache" / "x.jpg")
    save(tmp_path / "_rejected" / "grey" / "x.jpg")
    (tmp_path / "notes.txt").write_text("not a photo")
    # an output folder inside the photo folder: its overlays and label PNGs are not photos
    pipeline.run(tmp_path, tmp_path / "labels", custom(), quiet=True)
    assert (tmp_path / "labels" / "overlays" / "keep.jpg").exists()
    assert [k for _, k in discover(tmp_path)] == ["keep"]
    s = pipeline.run(tmp_path, tmp_path / "labels", custom(), quiet=True)
    assert s["photos_labelled"] == 1 and s["this_run"]["skipped"] == 1


def test_non_ascii_and_spaces(tmp_path):
    for rel in ("кухня/фото 1.jpg", "salle de séjour/été.png", "客厅/照片.jpeg"):
        save(tmp_path / rel)
    keys = [k for _, k in discover(tmp_path)]
    assert sorted(keys) == sorted(["кухня__фото 1", "salle de séjour__été", "客厅__照片"])


def test_txt_list(tmp_path):
    a, b = save(tmp_path / "x" / "p.jpg"), save(tmp_path / "y" / "p.jpg")
    save(tmp_path / "lists" / "rel.jpg")
    lst = tmp_path / "lists" / "photos.txt"
    lst.write_text(f"# my photos\n\n{a}\n  {b}  \nrel.jpg\n", encoding="utf-8")
    f = find(lst)
    assert [p.name for p, _ in f.items] == ["p.jpg", "p.jpg", "rel.jpg"]
    assert len({k for _, k in f.items}) == 3                       # same file name in two folders: two keys
    assert all(p.exists() for p, _ in f.items)                     # rel.jpg resolved next to the list


def test_single_file_and_missing_input(tmp_path):
    p = save(tmp_path / "one.jpg")
    assert discover(p) == [(p, "one")]
    with pytest.raises(SystemExit, match="no such file or folder"):
        discover(tmp_path / "nope")


def test_heic_is_reported_not_silently_ignored(tmp_path, custom):
    pytest.importorskip("PIL")
    try:
        import pillow_heif  # noqa: F401
        pytest.skip("pillow-heif is installed: HEIC files are read")
    except ImportError:
        pass
    (tmp_path / "IMG_0001.HEIC").write_bytes(b"\x00\x00\x00\x18ftypheic")
    f = find(tmp_path)
    assert f.items == [] and len(f.unsupported) == 1 and "pillow-heif" in f.note()
    with pytest.raises(SystemExit) as e:
        pipeline.run(tmp_path, tmp_path / "out", custom(), quiet=True)
    assert "no photos found" in str(e.value) and "pillow-heif" in str(e.value)
    assert not (tmp_path / "out").exists()                         # nothing is created for an empty input


def test_empty_folder(tmp_path, custom):
    with pytest.raises(SystemExit, match="no photos found"):
        pipeline.run(tmp_path, tmp_path / "out", custom(), quiet=True)


# ---------------------------------------------------------------- reading

def test_exif_rotation_is_applied(tmp_path):
    im = Image.fromarray(np.zeros((40, 80, 3), np.uint8))          # 80 wide, 40 high as stored
    ex = im.getexif()
    ex[0x0112] = 6                                                 # "rotate 90 degrees to view"
    im.save(tmp_path / "r.jpg", exif=ex)
    assert load_photo(tmp_path / "r.jpg").size == (40, 80)


def test_alpha_is_put_on_white(tmp_path):
    a = np.zeros((40, 40, 4), np.uint8)
    a[:20] = [200, 0, 0, 255]                                      # top: opaque red; bottom: transparent black
    Image.fromarray(a, "RGBA").save(tmp_path / "rgba.png")
    Image.fromarray(a, "RGBA").convert("LA").save(tmp_path / "la.png")
    pal = Image.fromarray(a[..., :3]).quantize(4)
    pal.save(tmp_path / "p.png", transparency=int(np.asarray(pal)[39, 0]))
    for name in ("rgba.png", "la.png", "p.png"):
        im = load_photo(tmp_path / name)
        assert im.mode == "RGB"
        assert (np.asarray(im)[30, 5] == 255).all(), name          # transparent -> white, not black
    assert tuple(np.asarray(load_photo(tmp_path / "rgba.png"))[5, 5]) == (200, 0, 0)


def test_cmyk_and_bilevel(tmp_path):
    noise_photo().convert("CMYK").save(tmp_path / "c.jpg")
    noise_photo().convert("CMYK").save(tmp_path / "c.tif")
    noise_photo().convert("1").save(tmp_path / "b.png")
    for name in ("c.jpg", "c.tif", "b.png"):
        im = load_photo(tmp_path / name)
        assert im.mode == "RGB" and im.size == (160, 120)
    assert np.asarray(load_photo(tmp_path / "c.jpg")).std() > 20   # still a picture, not a flat frame


@pytest.mark.parametrize("ext", ["png", "tif"])
def test_16_bit_grey_is_scaled_not_clipped(tmp_path, ext):
    ramp = np.linspace(0, 65535, 64 * 64).reshape(64, 64).astype(np.uint16)
    Image.fromarray(ramp).save(tmp_path / f"g16.{ext}")
    a = np.asarray(load_photo(tmp_path / f"g16.{ext}"))
    assert a.shape == (64, 64, 3) and a.min() == 0 and a.max() == 255
    assert 120 < a.mean() < 135                                    # Pillow's own conversion gives ~254 (all white)


def test_16_bit_rgb_32_bit_and_float(tmp_path):
    cv2 = pytest.importorskip("cv2")
    ramp = np.linspace(0, 65535, 64 * 64).reshape(64, 64).astype(np.uint16)
    cv2.imwrite(str(tmp_path / "rgb16.png"), np.stack([ramp, ramp, ramp], -1))
    Image.fromarray(ramp.astype(np.int32)).save(tmp_path / "i32.tif")
    Image.fromarray((ramp / 65535).astype(np.float32)).save(tmp_path / "f32.tif")
    Image.fromarray((ramp // 16).astype(np.uint16)).save(tmp_path / "g12.png")       # 12-bit data in a 16-bit file
    for name in ("rgb16.png", "i32.tif", "f32.tif", "g12.png"):
        a = np.asarray(load_photo(tmp_path / name))
        assert 120 < a.mean() < 135 and a.max() >= 250, name


def test_too_small_too_large_and_broken(tmp_path, monkeypatch):
    Image.new("RGB", (20, 500)).save(tmp_path / "thin.png")
    with pytest.raises(ValueError, match="too small"):
        load_photo(tmp_path / "thin.png")
    save(tmp_path / "big.jpg")
    monkeypatch.setattr(pipeline, "MAX_PIXELS", 1000)
    with pytest.raises(ValueError, match="too large"):
        load_photo(tmp_path / "big.jpg")
    monkeypatch.undo()
    data = (tmp_path / "big.jpg").read_bytes()
    (tmp_path / "cut.jpg").write_bytes(data[: len(data) // 2])     # a download that stopped half-way
    with pytest.raises(OSError):
        load_photo(tmp_path / "cut.jpg")
    (tmp_path / "text.jpg").write_text("hello")
    with pytest.raises(OSError):
        load_photo(tmp_path / "text.jpg")


def test_large_photos_load_and_pillow_limit_is_restored(tmp_path, monkeypatch):
    save(tmp_path / "p.jpg")
    monkeypatch.setattr(Image, "MAX_IMAGE_PIXELS", 100)            # 160x120 is far above Pillow's bomb limit now
    assert load_photo(tmp_path / "p.jpg").size == (160, 120)       # our own limit applies instead
    assert Image.MAX_IMAGE_PIXELS == 100


def test_work_and_label_sizes():
    big, small = Image.new("RGB", (4000, 3000)), Image.new("RGB", (640, 480))
    assert work_image(big).size == (1024, 768) and work_image(small).size == (640, 480)
    assert label_size(work_image(big), big, 1024) == (768, 1024)
    assert label_size(work_image(big), big, "full") == (3000, 4000)
    assert label_size(work_image(big), big, 512) == (384, 512)
    assert label_size(work_image(small), small, 1024) == (480, 640)   # never larger than the photo
    tall = Image.new("RGB", (30, 4000))
    assert min(label_size(work_image(tall), tall, 64)) >= 1


def test_run_with_non_ascii_paths_and_odd_files(tmp_path, custom):
    src = tmp_path / "фото кімнат"
    save(src / "вітальня" / "диван №1.jpg")
    save(src / "спальня" / "диван №1.jpg")
    save(src / "alpha.png", noise_photo().convert("RGBA"))
    save(src / "cmyk.jpg", noise_photo().convert("CMYK"))
    Image.fromarray(np.linspace(0, 65535, 120 * 160).reshape(120, 160).astype(np.uint16)).save(src / "deep.png")
    out = tmp_path / "мітки"
    s = pipeline.run(src, out, custom(), exports=("coco", "yolo", "labelstudio"), quiet=True)
    assert s["this_run"]["done"] == 5 and s["this_run"]["failed"] == 0
    rows = pipeline.read_manifest(out)
    assert {"вітальня__диван №1", "спальня__диван №1"} <= set(rows)
    assert all((out / "labels" / f"{k}.png").exists() and (out / "yolo" / "labels" / f"{k}.txt").exists() for k in rows)
    assert rows["спальня__диван №1"]["rel"] == "спальня/диван №1.jpg"
