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
    """-> uint8 label map: 0 ignore, 1 background, 2+i class i."""
    h, w = shape
    n = len(specs)
    score = np.zeros((n, h, w), np.float32)
    for inst in instances:
        if inst.score >= specs[inst.cls].threshold:
            np.maximum(score[inst.cls], np.where(inst.mask, inst.score, 0).astype(np.float32), out=score[inst.cls])
    rejected = np.zeros((h, w), bool)
    ade_any = np.zeros((h, w), bool)
    for i, s in enumerate(specs):
        if s.ade20k and ade_top is not None:
            agree = np.isin(ade_top, s.ade20k)
            ade_any |= agree
            rejected |= (score[i] > 0) & ~agree
            score[i][~agree] = 0
    # things outrank stuff: lift thing scores above any stuff score
    rank = score.copy()
    for i, s in enumerate(specs):
        if s.kind == "thing":
            rank[i][rank[i] > 0] += 1.0
    label = np.full((h, w), IGNORE, np.uint8)
    if n:
        order = np.argsort(-rank, axis=0)
        best = np.take_along_axis(rank, order[:1], 0)[0]
        second = np.take_along_axis(rank, order[1:2], 0)[0] if n > 1 else np.zeros((h, w), np.float32)
        claimed = best > 0
        tie = claimed & (second > 0) & (best - second < tie_margin)
        label[claimed & ~tie] = (order[0][claimed & ~tie] + FIRST).astype(np.uint8)
        unclaimed = ~claimed
    else:
        unclaimed = np.ones((h, w), bool)
    label[unclaimed & ~rejected & ~ade_any] = BACKGROUND
    return label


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
