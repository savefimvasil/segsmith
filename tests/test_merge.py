import numpy as np

from segsmith.classes import BACKGROUND, IGNORE, ClassSpec
from segsmith.merge import Instance, dedupe, final_instances, merge


def box(h, w, y0, y1, x0, x1):
    m = np.zeros((h, w), bool)
    m[y0:y1, x0:x1] = True
    return m


def spec(name, kind="thing", ade=(), thr=0.4):
    return ClassSpec(name, [name], thr, kind, list(ade))


def test_single_class_no_crosscheck():
    s = [spec("sofa")]
    lab = merge(s, [Instance(0, 0.9, box(10, 10, 2, 6, 2, 6))], None, (10, 10))
    assert (lab[2:6, 2:6] == 2).all()
    assert (lab == BACKGROUND).sum() == 100 - 16


def test_below_threshold_is_ignored_entirely():
    s = [spec("sofa", thr=0.5)]
    lab = merge(s, [Instance(0, 0.45, box(10, 10, 0, 10, 0, 10))], None, (10, 10))
    assert (lab == BACKGROUND).all()


def test_crosscheck_agree_and_disagree():
    s = [spec("wall", "stuff", ade=[0])]
    ade = np.zeros((10, 10), np.uint8)       # OneFormer: wall on the left half, floor (3) on the right
    ade[:, 5:] = 3
    lab = merge(s, [Instance(0, 0.9, box(10, 10, 0, 10, 0, 8))], ade, (10, 10))
    assert (lab[:, :5] == 2).all()           # both say wall
    assert (lab[:, 5:8] == IGNORE).all()     # SAM 3 says wall, OneFormer says floor
    assert (lab[:, 8:] == BACKGROUND).all()  # neither says wall


def test_oneformer_alone_is_ignore_not_background():
    s = [spec("wall", "stuff", ade=[0])]
    ade = np.zeros((10, 10), np.uint8)       # OneFormer sees wall everywhere, SAM 3 nothing
    lab = merge(s, [], ade, (10, 10))
    assert (lab == IGNORE).all()


def test_thing_beats_stuff():
    s = [spec("wall", "stuff"), spec("sofa", "thing")]
    inst = [Instance(0, 0.95, box(10, 10, 0, 10, 0, 10)), Instance(1, 0.5, box(10, 10, 4, 8, 4, 8))]
    lab = merge(s, inst, None, (10, 10))
    assert (lab[4:8, 4:8] == 3).all()
    assert (lab[0, 0] == 2)


def test_higher_score_wins_and_ties_ignore():
    s = [spec("chair"), spec("sofa")]
    inst = [Instance(0, 0.7, box(10, 10, 0, 6, 0, 10)), Instance(1, 0.9, box(10, 10, 4, 10, 0, 10))]
    lab = merge(s, inst, None, (10, 10))
    assert (lab[4:6] == 3).all()             # overlap -> sofa (0.9 > 0.7)
    inst = [Instance(0, 0.80, box(10, 10, 0, 6, 0, 10)), Instance(1, 0.81, box(10, 10, 4, 10, 0, 10))]
    lab = merge(s, inst, None, (10, 10), tie_margin=0.02)
    assert (lab[4:6] == IGNORE).all()        # 0.01 apart -> tie -> ignore
    assert (lab[:4] == 2).all() and (lab[6:] == 3).all()


def test_dedupe_and_final_instances():
    a = Instance(0, 0.9, box(20, 20, 0, 10, 0, 10))
    b = Instance(0, 0.8, box(20, 20, 0, 10, 0, 9))    # IoU 0.9 with a -> dropped
    c = Instance(0, 0.7, box(20, 20, 5, 15, 5, 15))   # overlaps a partially -> kept, clipped
    kept = dedupe([b, c, a])
    assert [k.score for k in kept] == [0.9, 0.7]
    s = [spec("box")]
    lab = merge(s, kept, None, (20, 20))
    fin = final_instances(kept, lab, s, min_area=4)
    assert len(fin) == 2
    m1, m2 = fin[0][2], fin[1][2]
    assert not (m1 & m2).any()
    assert m1.sum() == 100 and m2.sum() == 100 - 25


# ---------------------------------------------------------------- more overlap and cross-check rules

def reference_merge(specs, instances, ade_top, shape, tie_margin=0.02):
    """The rules written the obvious way (one score map per class, then a full sort per pixel)."""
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
    for i, s in enumerate(specs):
        if s.kind == "thing":
            score[i][score[i] > 0] += 2.0          # things rank above any stuff score
    order = np.argsort(-score, axis=0, kind="stable")
    best = np.take_along_axis(score, order[:1], 0)[0]
    second = np.take_along_axis(score, order[1:2], 0)[0] if n > 1 else np.zeros((h, w), np.float32)
    label = np.full((h, w), IGNORE, np.uint8)
    claimed = best > 0
    tie = claimed & (second > 0) & (best - second < tie_margin)
    label[claimed & ~tie] = (order[0][claimed & ~tie] + 2).astype(np.uint8)
    label[~claimed & ~rejected & ~ade_any] = BACKGROUND
    return label


def test_matches_reference_on_random_scenes():
    rng = np.random.default_rng(7)
    h, w = 24, 32
    for trial in range(60):
        n = int(rng.integers(1, 7))
        specs = [spec(f"c{i}", kind=str(rng.choice(["thing", "stuff"])),
                      ade=list(rng.choice(6, size=int(rng.integers(0, 3)), replace=False)),
                      thr=float(rng.choice([0.3, 0.4, 0.6]))) for i in range(n)]
        insts = []
        for _ in range(int(rng.integers(0, 12))):
            y0, x0 = int(rng.integers(0, h - 2)), int(rng.integers(0, w - 2))
            m = box(h, w, y0, int(rng.integers(y0 + 1, h + 1)), x0, int(rng.integers(x0 + 1, w + 1)))
            insts.append(Instance(int(rng.integers(0, n)), float(rng.choice([0.25, 0.41, 0.5, 0.51, 0.7, 0.7, 0.95])), m))
        ade = rng.integers(0, 6, (h, w)).astype(np.uint8) if trial % 3 else None
        margin = float(rng.choice([0.0, 0.02, 0.2, 0.6]))
        got = merge(specs, insts, ade, (h, w), margin)
        assert (got == reference_merge(specs, insts, ade, (h, w), margin)).all(), trial
        assert got.dtype == np.uint8 and got.max() <= n + 1


def test_three_way_overlap_and_stuff_tie():
    s = [spec("wall", "stuff"), spec("floor", "stuff"), spec("sofa"), spec("chair")]
    full = box(10, 10, 0, 10, 0, 10)
    lab = merge(s, [Instance(0, 0.9, full), Instance(1, 0.6, full), Instance(2, 0.5, box(10, 10, 0, 5, 0, 10)),
                    Instance(3, 0.7, box(10, 10, 0, 2, 0, 10))], None, (10, 10))
    assert (lab[:2] == 5).all()        # chair 0.7 beats sofa 0.5 (both things) and all stuff
    assert (lab[2:5] == 4).all()       # sofa beats the stuff behind it although its score is lower
    assert (lab[5:] == 2).all()        # wall 0.9 beats floor 0.6
    lab = merge(s[:2], [Instance(0, 0.60, full), Instance(1, 0.61, full)], None, (10, 10))
    assert (lab == IGNORE).all()       # two stuff claims 0.01 apart
    lab = merge(s[:2], [Instance(0, 0.60, full), Instance(1, 0.61, full)], None, (10, 10), tie_margin=0)
    assert (lab == 3).all()            # no tie margin: the higher score wins


def test_thing_never_ties_with_stuff():
    s = [spec("wall", "stuff"), spec("sofa")]
    full = box(6, 6, 0, 6, 0, 6)
    lab = merge(s, [Instance(0, 0.99, full), Instance(1, 0.41, full)], None, (6, 6), tie_margin=0.5)
    assert (lab == 3).all()


def test_rejected_thing_uncovers_the_stuff_behind_it():
    # SAM 3 says sofa, OneFormer says wall there: sofa cannot claim it, the agreed wall does
    s = [spec("wall", "stuff", ade=[0]), spec("sofa", ade=[23])]
    ade = np.zeros((8, 8), np.uint8)
    lab = merge(s, [Instance(0, 0.8, box(8, 8, 0, 8, 0, 8)), Instance(1, 0.9, box(8, 8, 2, 6, 2, 6))], ade, (8, 8))
    assert (lab == 2).all()


def test_class_without_ade_ignores_oneformer():
    s = [spec("mug")]
    ade = np.full((8, 8), 23, np.uint8)
    lab = merge(s, [Instance(0, 0.9, box(8, 8, 0, 4, 0, 8))], ade, (8, 8))
    assert (lab[:4] == 2).all() and (lab[4:] == BACKGROUND).all()


def test_per_class_thresholds():
    s = [spec("a", thr=0.3), spec("b", thr=0.6)]
    m = box(8, 8, 0, 8, 0, 8)
    lab = merge(s, [Instance(0, 0.35, m), Instance(1, 0.55, m)], None, (8, 8))
    assert (lab == 2).all()            # b's 0.55 is under its own threshold although it is the higher score
    assert len(final_instances([Instance(0, 0.35, m), Instance(1, 0.55, m)], lab, s, 4)) == 1


def test_final_instances_drop_small_and_stay_inside_their_class():
    s = [spec("a"), spec("b")]
    big, small = box(20, 20, 0, 10, 0, 20), box(20, 20, 15, 16, 0, 3)
    other = Instance(1, 0.95, box(20, 20, 5, 20, 10, 20))
    insts = [Instance(0, 0.9, big), Instance(0, 0.8, small), other]
    lab = merge(s, insts, None, (20, 20))
    fin = final_instances(insts, lab, s, min_area=4)
    assert [(c, round(sc, 2)) for c, sc, _ in fin] == [(1, 0.95), (0, 0.9)]      # the 3 px piece is dropped
    for c, _, m in fin:
        assert (lab[m] == c + 2).all()
    assert not (fin[0][2] & fin[1][2]).any()


def test_dedupe_keeps_other_classes_and_distinct_masks():
    m = box(10, 10, 0, 5, 0, 5)
    kept = dedupe([Instance(0, 0.9, m), Instance(1, 0.8, m), Instance(0, 0.7, box(10, 10, 5, 10, 5, 10)),
                   Instance(0, 0.6, np.zeros((10, 10), bool))])
    assert [(k.cls, k.score) for k in kept] == [(0, 0.9), (1, 0.8), (0, 0.7), (0, 0.6)]


def test_many_classes_stay_cheap():
    # 200 classes at 256x256 took ~0.6 GB with one map per class; now a handful of maps
    import tracemalloc

    specs = [spec(f"c{i}") for i in range(200)]
    insts = [Instance(i, 0.5 + i / 1000, box(256, 256, i, i + 40, 0, 256)) for i in range(200)]
    tracemalloc.start()
    lab = merge(specs, insts, None, (256, 256), tie_margin=0)
    peak = tracemalloc.get_traced_memory()[1]
    tracemalloc.stop()
    assert peak < 20e6
    assert lab[0, 0] == 2 and lab[230, 0] == 201
