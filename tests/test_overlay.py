import numpy as np
from PIL import Image

from segsmith.classes import PALETTE, table
from segsmith.overlay import FROST, render
from segsmith.room import SPECS


def _lab(rgb):
    c = np.asarray(rgb, float) / 255
    c = np.where(c > 0.04045, ((c + 0.055) / 1.055) ** 2.4, c / 12.92)
    m = np.array([[0.4124, 0.3576, 0.1805], [0.2126, 0.7152, 0.0722], [0.0193, 0.1192, 0.9505]])
    xyz = c @ m.T / np.array([0.95047, 1.0, 1.08883])
    f = np.where(xyz > 0.008856, np.cbrt(xyz), 7.787 * xyz + 16 / 116)
    return np.stack([116 * f[..., 1] - 16, 500 * (f[..., 0] - f[..., 1]), 200 * (f[..., 1] - f[..., 2])], -1)


def test_palette_colours_are_far_apart():
    lab = _lab(PALETTE)
    d = np.linalg.norm(lab[:, None] - lab[None], axis=-1)
    np.fill_diagonal(d, np.inf)
    assert d.min() >= 35          # no two classes look alike (the old palette had blue vs indigo at 18)


def _scene(w=200, h=120):
    photo = Image.new("RGB", (w, h), (120, 120, 120))
    lab = np.ones((h, w), np.uint8)           # other
    lab[:, : w // 2] = 3                      # wall on the left half
    lab[h // 2:, w // 2:] = 0                 # ignore bottom right
    return photo, lab, table(SPECS, "other")


def test_render_tints_classes_and_hazes_ignore():
    photo, lab, classes = _scene()
    out = np.asarray(render(photo, lab, classes, legend=False)).astype(int)
    wall = np.array(classes[3]["color"])
    inner = out[30, 30]
    assert np.abs(inner - (np.array([120 * 0.82] * 3) * 0.5 + wall * 0.5)).max() <= 2
    ign = out[100:110, 150:190].reshape(-1, 3)
    assert (np.ptp(ign, axis=1) == 0).all()                     # grey, no colour
    assert ign.max() <= 0.55 * 120 + 0.45 * FROST + 1           # haze ...
    assert ign.min() < ign.max() - 15                           # ... with hairlines
    other = out[20, 150]
    assert np.abs(other - 120 * 0.82).max() <= 1                 # other: the dimmed photo


def test_render_outlines_are_anti_aliased():
    photo, lab, classes = _scene()
    out = np.asarray(render(photo, lab, classes, legend=False)).astype(int)
    row = out[30, 90:110, 2]                  # across the wall's right edge, blue channel
    assert len(set(row.tolist())) >= 4        # a soft ramp, not one hard step


def test_render_scales_small_labels_and_only():
    photo, lab, classes = _scene(400, 240)
    small = np.array(Image.fromarray(lab).resize((100, 60), Image.NEAREST))
    img = render(photo, small, classes, only={3})
    assert img.size == (400, 240)
    out = np.asarray(img).astype(int)
    assert np.ptp(out[200, 300]) == 0 and out[200, 300, 0] == round(120 * 0.82)   # ignore not shown
    empty = render(photo, np.ones((60, 100), np.uint8), classes)
    assert np.asarray(empty).std() < 1                           # nothing to draw, no legend
