import numpy as np
import pytest
from PIL import Image


class FakeSam3:
    """Returns fixed boxes as instances: prompt -> [(score, (y0, y1, x0, x1) as fractions)]."""

    def __init__(self, table):
        self.table = table

    def __call__(self, image, prompts, size, threshold):
        h, w = size
        out = {}
        for q in prompts:
            lst = []
            for s, (y0, y1, x0, x1) in self.table.get(q, []):
                if s < threshold:
                    continue
                m = np.zeros((h, w), bool)
                m[int(y0 * h):int(y1 * h), int(x0 * w):int(x1 * w)] = True
                lst.append((s, m))
            out[q] = lst
        return out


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
