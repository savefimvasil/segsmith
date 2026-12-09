"""Turn SAM 3 instances (+ OneFormer's ADE20K argmax) into one semantic map and clean instances. Pure numpy.

Rules (also in the README):
1. A SAM 3 instance counts for its class when its score >= the class threshold.
2. Cross-check: a class with ADE20K counterparts keeps a pixel only where OneFormer's top class is one of
   them. SAM 3 says it, OneFormer says otherwise -> the class cannot claim the pixel.
3. Overlaps: things beat stuff (a sofa in front of a wall is sofa); within the same kind the higher score
   wins; two claims closer than `tie_margin` -> ignore.
4. Unclaimed pixels: background if no class was rejected there by the cross-check and OneFormer does not
   see any of the asked-for classes there; otherwise ignore (the models disagree).
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .classes import BACKGROUND, FIRST, IGNORE, ClassSpec

THING_LIFT = 2.0   # scores are in (0, 1]: a thing always ranks more than 1 above stuff, beyond any tie margin


@dataclass
class Instance:
    cls: int            # position in the class list (0-based)
    score: float
    mask: np.ndarray    # bool [H, W]


def dedupe(instances: list[Instance], iou=0.7) -> list[Instance]:
    """Same class found by several prompts: keep the best-scoring of near-identical masks."""
    kept: list[Instance] = []
    for inst in sorted(instances, key=lambda x: -x.score):
        a = inst.mask.sum()
        dup = False
        for k in kept:
            if k.cls != inst.cls:
                continue
            inter = np.logical_and(k.mask, inst.mask).sum()
            union = a + k.mask.sum() - inter
            if union and inter / union >= iou:
                dup = True
                break
        if not dup:
            kept.append(inst)
    return kept


def merge(specs: list[ClassSpec], instances: list[Instance], ade_top: np.ndarray | None, shape,
          tie_margin=0.02) -> np.ndarray:
    """-> uint8 label map: 0 ignore, 1 background, 2+i class i.
    One class at a time, so memory stays at a few maps however many classes there are."""
    h, w = shape
    by_cls: dict[int, list[Instance]] = {}
    for inst in instances:
        if inst.score >= specs[inst.cls].threshold:
            by_cls.setdefault(inst.cls, []).append(inst)
    best = np.zeros((h, w), np.float32)      # highest rank per pixel
    second = np.zeros((h, w), np.float32)
    winner = np.zeros((h, w), np.uint8)
    rejected = np.zeros((h, w), bool)
    ade_any = np.zeros((h, w), bool)
    for i, s in enumerate(specs):
        cross = bool(s.ade20k) and ade_top is not None
        if cross:
            agree = np.isin(ade_top, s.ade20k)
            ade_any |= agree
        if i not in by_cls:
            continue
        score = np.zeros((h, w), np.float32)
        for inst in by_cls[i]:
            np.maximum(score, np.float32(inst.score), out=score, where=inst.mask)
        if cross:
            rejected |= (score > 0) & ~agree
            score[~agree] = 0
        if s.kind == "thing":                # things outrank stuff: lifted clear of any stuff score and tie margin
            score[score > 0] += THING_LIFT
        wins = score > best
        second = np.where(wins, best, np.maximum(second, score))
        winner[wins] = i
        best = np.where(wins, score, best)
    label = np.full((h, w), IGNORE, np.uint8)
    claimed = best > 0
    tie = claimed & (second > 0) & (best - second < tie_margin)
    keep = claimed & ~tie
    label[keep] = winner[keep] + FIRST
    label[~claimed & ~rejected & ~ade_any] = BACKGROUND
    return label


def thing_seen(specs: list[ClassSpec], instances: list[Instance], ade_top: np.ndarray | None, shape) -> np.ndarray:
    """Pixels where either model saw one of the asked-for things: a SAM 3 instance of a thing class at or over its
    threshold, or OneFormer's top class among a thing class's ADE20K counterparts. Holes there are not filled."""
    seen = np.zeros(shape, bool)
    things = [i for i, s in enumerate(specs) if s.kind == "thing"]
    for inst in instances:
        if inst.cls in things and inst.score >= specs[inst.cls].threshold:
            seen |= inst.mask
    ids = [a for i in things for a in specs[i].ade20k]
    if ade_top is not None and ids:
        seen |= np.isin(ade_top, ids)
    return seen


def tidy(label: np.ndarray, min_piece: int, max_hole: int, keep=(), protect: np.ndarray | None = None) -> np.ndarray:
    """Size rule, applied to the finished map (a new array is returned):
    1. A connected piece of a surface label (stuff classes and background; not the labels in `keep`, i.e.
       things, which may be small and whole) smaller than `min_piece` px becomes ignore: surface specks that
       small agree with careful hand labels about as often as a coin flip.
    2. Then a connected piece of ignore smaller than `max_hole` px that does not touch the frame's edge and is
       enclosed by a single label takes that label: a pin-prick of disagreement inside one surface. A hole that
       touches `protect` (where either model saw one of the asked-for things) stays ignore, so a small lamp the
       cross-check turned down is never painted as the ceiling around it.
    Pieces are 8-connected, so a thin diagonal line counts as one piece."""
    from scipy import ndimage

    out = label.copy()
    eight = np.ones((3, 3), bool)
    if min_piece > 1:
        for v in np.unique(label):
            if v == IGNORE or v in keep:
                continue
            cc, n = ndimage.label(label == v, eight)
            if n:
                small = np.bincount(cc.ravel())[1:] < min_piece
                if small.any():
                    out[np.concatenate([[False], small])[cc]] = IGNORE
    if max_hole > 0:
        h, w = out.shape
        cc, n = ndimage.label(out == IGNORE, eight)
        sizes = np.bincount(cc.ravel())
        for i, sl in enumerate(ndimage.find_objects(cc), 1):
            if sl is None or sizes[i] >= max_hole:
                continue
            ys, xs = sl
            if ys.start == 0 or xs.start == 0 or ys.stop == h or xs.stop == w:
                continue                                    # an edge piece is not enclosed
            win = (slice(ys.start - 1, ys.stop + 1), slice(xs.start - 1, xs.stop + 1))
            hole = cc[win] == i
            if protect is not None and protect[win][hole].any():
                continue
            ring = ndimage.binary_dilation(hole, eight) & ~hole
            around = np.unique(out[win][ring])
            if len(around) == 1 and around[0] != IGNORE:
                out[win][hole] = around[0]
    return out


def final_instances(instances: list[Instance], label: np.ndarray, specs: list[ClassSpec], min_area: int):
    """Instances clipped to their class in the final map, made disjoint (higher score first), small ones dropped.
    -> list of (class position, score, mask)."""
    taken = np.zeros(label.shape, bool)
    out = []
    for inst in sorted(instances, key=lambda x: -x.score):
        if inst.score < specs[inst.cls].threshold:
            continue
        m = inst.mask & (label == FIRST + inst.cls) & ~taken
        if m.sum() < min_area:
            continue
        taken |= m
        out.append((inst.cls, inst.score, m))
    return out
