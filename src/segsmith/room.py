"""The built-in room preset: main wall / floor / ceiling / other, with the "main wall" convention.

Classes (semantic PNG): 0 ignore, 1 other, 2 floor, 3 wall, 4 ceiling.
- A class only where SAM 3 and OneFormer (ADE20K) agree; "other" only where neither says wall/floor/ceiling.
- Floor includes rugs and carpets: SAM 3 is asked for "floor", "rug" and "carpet" (it reads words literally,
  and a wall-to-wall carpet is often not "floor" to it); OneFormer's floor and rug/carpet classes both count.
- Doors, wardrobes, cabinets, windows, curtains and fireplaces (SAM 3) are never wall -> other or ignore.
- Mirrors (SAM 3) are never floor, wall or ceiling, whatever their reflection shows -> ignore.
- Wall also needs an upright surface normal (MoGe-2) and a connected piece >= 1.5 % of the frame,
  so reveals, fascias, slivers and the sides of things -> ignore.
"""
from __future__ import annotations

import numpy as np

from .classes import PALETTE, ClassSpec

FLOOR_PROMPTS = ["floor", "rug", "carpet"]
NOT_WALL_PROMPTS = ["door", "wardrobe", "cabinet", "window", "curtain", "fireplace"]
NO_SURFACE_PROMPTS = ["mirror"]     # what SAM 3 finds here is never floor, wall or ceiling -> ignore
PROMPTS = ["wall", "floor", "ceiling", *NOT_WALL_PROMPTS, *FLOOR_PROMPTS[1:], *NO_SURFACE_PROMPTS]
OWNER = {"floor": 0, "rug": 0, "carpet": 0, "wall": 1, "ceiling": 2}   # prompt -> position in SPECS
THRESHOLD = 0.4
ADE_WALL, ADE_FLOOR, ADE_RUG, ADE_CEILING = 0, 3, 28, 5
UPRIGHT_MAX_COS = 0.35
MIN_WALL_PIECE = 0.015
MIN_FLOOR_FOR_UP = 0.02

SPECS = [
    ClassSpec("floor", FLOOR_PROMPTS, THRESHOLD, "stuff", [ADE_FLOOR, ADE_RUG], PALETTE[1]),
    ClassSpec("wall", ["wall"], THRESHOLD, "stuff", [ADE_WALL], PALETTE[0]),
    ClassSpec("ceiling", ["ceiling"], THRESHOLD, "stuff", [ADE_CEILING], PALETTE[2]),
]
BACKGROUND_NAME = "other"
FLOOR, WALL, CEILING = 2, 3, 4


def label_room(sam: dict[str, np.ndarray], ade_top: np.ndarray, normal: np.ndarray) -> np.ndarray:
    """sam: prompt -> bool mask (union of instances >= threshold); ade_top: ADE20K argmax; normal: [H,W,3]
    MoGe camera-space normals (y down). All the same H, W. -> uint8 label map."""
    from scipy import ndimage

    h, w = ade_top.shape
    none = np.zeros((h, w), bool)
    any_of = lambda qs: np.logical_or.reduce([sam.get(q, none) for q in qs])
    things = any_of(NOT_WALL_PROMPTS)
    sw, sf, sc = sam.get("wall", none) & ~things, any_of(FLOOR_PROMPTS), sam.get("ceiling", none)
    ow, of_, oc = ade_top == ADE_WALL, (ade_top == ADE_FLOOR) | (ade_top == ADE_RUG), ade_top == ADE_CEILING
    L = np.zeros((h, w), np.uint8)                       # ignore
    floor = sf & of_ & ~sw
    ceiling = sc & oc & ~sw
    L[~(sw | sf | sc) & ~(ow | of_ | oc)] = 1             # other
    L[floor] = FLOOR
    L[ceiling] = CEILING
    n = normal.astype(np.float32)
    up = n[floor].mean(0) if floor.sum() > MIN_FLOOR_FOR_UP * h * w else np.array([0, -1, 0], np.float32)
    up = up / (np.linalg.norm(up) + 1e-6)
    upright = np.abs(n @ up) < UPRIGHT_MAX_COS
    wall = sw & ow & upright
    lab, nlab = ndimage.label(wall)
    if nlab:
        sizes = ndimage.sum(wall, lab, range(1, nlab + 1))
        keep = np.zeros(nlab + 1, bool)
        keep[1:] = sizes >= MIN_WALL_PIECE * h * w
        wall = keep[lab]
    L[wall] = WALL
    if NO_SURFACE_PROMPTS:
        L[any_of(NO_SURFACE_PROMPTS)] = 0   # a mirror is ignore, never floor/wall/ceiling and never "other"
    return L
