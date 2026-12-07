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
