import numpy as np
import pytest
from PIL import Image


class FakeSam3:
    """Returns fixed instances: prompt -> [(score, shape)], shape = a box (y0, y1, x0, x1) in fractions of the
    frame, or a function (h, w) -> bool mask."""

    def __init__(self, table):
        self.table = table
        self.calls = 0

    def __call__(self, image, prompts, size, threshold):
        self.calls += 1
        h, w = size
        out = {}
        for q in prompts:
            lst = []
            for s, shape in self.table.get(q, []):
                if s < threshold:
                    continue
                if callable(shape):
                    m = shape(h, w)
                else:
                    y0, y1, x0, x1 = shape
                    m = np.zeros((h, w), bool)
                    m[int(y0 * h):int(y1 * h), int(x0 * w):int(x1 * w)] = True
                lst.append((s, m))
            out[q] = lst
        return out


def frame_with_window(h, w):
    """A wall-like mask with a hole: the whole frame except a window in the middle."""
    m = np.ones((h, w), bool)
    m[h // 4:h // 2, w // 3:2 * w // 3] = False
    return m


def noise_photo(seed=0, size=(160, 120)):
    rng = np.random.default_rng(seed)
    return Image.fromarray(rng.integers(0, 255, (size[1], size[0], 3), np.uint8))


class FakeOneFormer:
    def __init__(self, fn):
        self.fn = fn

    def __call__(self, image, size):
        return self.fn(*size)


class FakeMoGe:
    def __call__(self, image, size, depth=False):
        h, w = size
        n = np.zeros((h, w, 3), np.float32)
        n[: h // 2] = [0, 0, -1]      # top half faces the camera (upright wall)
        n[h // 2:] = [0, -1, 0]       # bottom half faces up (floor)
        out = {"normal": n}
        if depth:
            out["depth"] = np.full((h, w), 3.0, np.float32)
            out["intrinsics"] = np.array([0.8, 1.0, 0.5, 0.5], np.float32)
        return out


@pytest.fixture
def photos(tmp_path):
    d = tmp_path / "photos"
    (d / "sub").mkdir(parents=True)
    rng = np.random.default_rng(0)
    for name in ("a.jpg", "sub/b.png", "c.jpeg"):
        Image.fromarray(rng.integers(0, 255, (120, 160, 3), np.uint8)).save(d / name)
    (d / "broken.jpg").write_bytes(b"not an image")
    (d / "_rejected").mkdir()
    Image.fromarray(np.zeros((50, 50, 3), np.uint8)).save(d / "_rejected" / "skip.jpg")
    return d


@pytest.fixture
def custom(monkeypatch):
    """A Labeler for "wall, sofa, mug" with fake models: a wall with a window-shaped hole, a sofa in front
    of it, a mug (no ADE20K counterpart). -> function(size=64) -> Labeler"""
    from segsmith.classes import parse_classes
    from segsmith.pipeline import Labeler

    monkeypatch.setattr(Labeler, "load", lambda self: None)

    def make(size=64, **kw):
        lab = Labeler(parse_classes("wall, sofa, mug"), "cpu", size=size, **kw)
        lab.models = {
            "sam3": FakeSam3({"wall": [(0.9, frame_with_window)], "sofa": [(0.8, (0.6, 1, 0, 0.5))],
                              "mug": [(0.7, (0.75, 0.95, 0.7, 0.9))]}),
            # OneFormer: sofa (23) bottom-left, wall (0) elsewhere
            "oneformer": FakeOneFormer(lambda h, w: np.where(
                (np.arange(h)[:, None] >= int(0.6 * h)) & (np.arange(w)[None, :] < int(0.5 * w)), 23, 0).astype(np.uint8)),
        }
        return lab

    return make


@pytest.fixture
def labelled(photos, tmp_path, custom):
    """An output folder: the `photos` fixture labelled with the `custom` fake models, all three exports."""
    from segsmith.pipeline import run

    out = tmp_path / "out"
    run(photos, out, custom(), exports=("coco", "yolo", "labelstudio"), quiet=True)
    return out
