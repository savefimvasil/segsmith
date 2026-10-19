import numpy as np

from segsmith.geometry import class_areas, pixel_areas


def test_fronto_parallel_plane():
    # 2 m away, plane facing the camera, 90 deg horizontal FoV: the frame spans 4 m x 3 m
    h, w = 300, 400
    fx = 0.5          # normalised: fx_px = 200 = (w/2)/tan(45 deg)
    fy = fx * w / h   # square pixels
    depth = np.full((h, w), 2.0, np.float32)
    normal = np.zeros((h, w, 3), np.float32)
    normal[..., 2] = -1
    # depth is z, so a plane at z = 2 stays planar; its area is the frame's footprint: 4 x 3 = 12 m^2
    a = pixel_areas(depth, normal, (fx, fy, 0.5, 0.5)).sum()
    assert abs(a - 12.0) < 0.05


def test_tilted_floor_and_unknown_depth():
    h, w = 100, 100
    depth = np.full((h, w), 2.0, np.float32)
    depth[:10] = np.inf
    normal = np.zeros((h, w, 3), np.float32)
    normal[..., 2] = -1
    a = pixel_areas(depth, normal, (1.0, 1.0, 0.5, 0.5))
    assert (a[:10] == 0).all() and (a[10:] > 0).all()
    label = np.full((h, w), 2, np.uint8)
    out = class_areas(label, a, [{"index": 0, "name": "ignore"}, {"index": 2, "name": "floor"}])
    assert out["floor"] > 0 and "ignore" not in out
