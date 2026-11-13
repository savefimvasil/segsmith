import numpy as np
import pytest

from segsmith.rle import bbox, counts, decode, encode


@pytest.mark.parametrize("seed", range(5))
def test_roundtrip(seed):
    rng = np.random.default_rng(seed)
    m = rng.random((37, 53)) > 0.6
    assert (decode(encode(m)) == m).all()


def test_known_values():
    m = np.zeros((3, 3), bool)
    m[1, 1] = True
    assert counts(m) == [4, 1, 4]
    m[0, 0] = True
    assert counts(m)[0] == 0
    assert bbox(m) == [0, 0, 2, 2]


def test_matches_pycocotools_if_installed():
    mask_util = pytest.importorskip("pycocotools.mask")
    rng = np.random.default_rng(1)
    m = rng.random((64, 48)) > 0.5
    ref = mask_util.encode(np.asfortranarray(m.astype(np.uint8)))
    assert encode(m)["counts"] == ref["counts"].decode()
