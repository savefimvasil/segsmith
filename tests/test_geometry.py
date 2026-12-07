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


# ---------------------------------------------------------------- units and an independent check

def mesh_area(depth, intr):
    """Area of the surface seen through the pixels, from the 3D points themselves (two triangles per pixel
    cell): no normals, no solid angles - a different route to the same number."""
    h, w = depth.shape
    fx, fy, cx, cy = intr
    u = (np.arange(w) + 0.5) / w
    v = (np.arange(h) + 0.5) / h
    x = (u[None, :] - cx) / fx * depth
    y = (v[:, None] - cy) / fy * depth
    p = np.stack([x, y, depth], -1).astype(np.float64)
    a, b, c, d = p[:-1, :-1], p[:-1, 1:], p[1:, :-1], p[1:, 1:]
    tri = lambda p0, p1, p2: 0.5 * np.linalg.norm(np.cross(p1 - p0, p2 - p0), axis=-1)
    return float((tri(a, b, c) + tri(b, d, c)).sum())


def tilted_plane(h, w, intr, n, d0):
    """Depth map and normals of the plane n . X = d0 (camera coordinates, metres)."""
    fx, fy, cx, cy = intr
    u = (np.arange(w) + 0.5) / w
    v = (np.arange(h) + 0.5) / h
    rx, ry = np.broadcast_arrays((u[None, :] - cx) / fx, (v[:, None] - cy) / fy)
    z = d0 / (n[0] * rx + n[1] * ry + n[2])
    normal = np.broadcast_to(np.asarray(n, np.float32), (h, w, 3)).copy()
    return z.astype(np.float32), normal


def test_tilted_wall_matches_mesh_area():
    import pytest

    intr = (0.9, 1.2, 0.5, 0.5)
    for n in ([0.5, 0.0, 0.866], [0.0, -0.6, 0.8], [0.3, -0.3, 0.906]):
        n = np.array(n) / np.linalg.norm(n)
        depth, normal = tilted_plane(240, 320, intr, n, 3.0)
        got = float(pixel_areas(depth, normal, intr).sum())
        ref = mesh_area(depth, intr)
        # the mesh skips half a pixel at each border: compare per covered cell
        assert got == pytest.approx(ref * (240 * 320) / (239 * 319), rel=0.01), n


def test_area_does_not_depend_on_label_resolution():
    intr = (0.8, 1.0667, 0.5, 0.5)
    n = np.array([0.2, -0.5, 0.84])
    n /= np.linalg.norm(n)
    small = pixel_areas(*tilted_plane(120, 160, intr, n, 2.5), intr).sum()
    large = pixel_areas(*tilted_plane(480, 640, intr, n, 2.5), intr).sum()
    assert abs(small - large) / large < 0.005


def test_units_metres_and_square_feet():
    from segsmith.geometry import M2_TO_FT2

    assert abs(M2_TO_FT2 - 1 / 0.3048 ** 2) < 1e-9                  # 1 ft = 0.3048 m exactly
    # twice as far away, same pixels: four times the area (depth is in metres, area in m^2)
    h, w = 60, 80
    normal = np.zeros((h, w, 3), np.float32)
    normal[..., 2] = -1
    intr = (0.5, 0.5 * w / h, 0.5, 0.5)
    near = pixel_areas(np.full((h, w), 1.0, np.float32), normal, intr).sum()
    far = pixel_areas(np.full((h, w), 2.0, np.float32), normal, intr).sum()
    assert abs(far / near - 4) < 1e-3 and abs(near - 2 * 1.5) < 0.02   # 90 degree FoV at 1 m: 2 m x 1.5 m


def test_grazing_angles_are_capped_and_normals_need_not_be_unit():
    h, w = 40, 40
    depth = np.full((h, w), 2.0, np.float32)
    facing = np.zeros((h, w, 3), np.float32)
    facing[..., 2] = -3.0                                          # not normalised
    edge_on = np.zeros((h, w, 3), np.float32)
    edge_on[..., 0] = 1.0                                          # surface seen exactly edge-on
    intr = (1.0, 1.0, 0.5, 0.5)
    a0 = pixel_areas(depth, facing, intr)
    a1 = pixel_areas(depth, edge_on, intr)
    assert np.isfinite(a1).all() and a1.max() <= a0.max() * 10.5   # at most 1 / MIN_COS
    unit = facing / 3
    assert np.allclose(a0, pixel_areas(depth, unit, intr), rtol=1e-4)


def test_class_areas_skip_ignore_and_background():
    label = np.array([[0, 1, 2, 2], [3, 3, 3, 0]], np.uint8)
    area = np.full((2, 4), 0.5, np.float32)
    classes = [{"index": 0, "name": "ignore"}, {"index": 1, "name": "other"}, {"index": 2, "name": "floor"},
               {"index": 3, "name": "wall"}, {"index": 4, "name": "ceiling"}]
    assert class_areas(label, area, classes) == {"floor": 1.0, "wall": 1.5, "ceiling": 0.0}
