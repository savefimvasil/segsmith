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


# ---------------------------------------------------------------- size rule (tidy)

def _pieces(mask):
    """8-connected pieces of a bool mask, found the slow way: [(set of (y, x))]."""
    h, w = mask.shape
    seen, out = set(), []
    for y in range(h):
        for x in range(w):
            if mask[y, x] and (y, x) not in seen:
                piece, todo = set(), [(y, x)]
                seen.add((y, x))
                while todo:
                    cy, cx = todo.pop()
                    piece.add((cy, cx))
                    for dy in (-1, 0, 1):
                        for dx in (-1, 0, 1):
                            ny, nx = cy + dy, cx + dx
                            if 0 <= ny < h and 0 <= nx < w and mask[ny, nx] and (ny, nx) not in seen:
                                seen.add((ny, nx))
                                todo.append((ny, nx))
                out.append(piece)
    return out


def reference_tidy(label, min_piece, max_hole, keep=(), protect=None):
    out = label.copy()
    h, w = label.shape
    for v in np.unique(label):
        if v == IGNORE or v in keep:
            continue
        for piece in _pieces(label == v):
            if len(piece) < min_piece:
                for p in piece:
                    out[p] = IGNORE
    filled = out.copy()
    for piece in _pieces(out == IGNORE):
        if len(piece) >= max_hole or any(y in (0, h - 1) or x in (0, w - 1) for y, x in piece):
            continue
        if protect is not None and any(protect[p] for p in piece):
            continue
        around = {int(out[y + dy, x + dx]) for y, x in piece for dy in (-1, 0, 1) for dx in (-1, 0, 1)
                  if (y + dy, x + dx) not in piece}
        if len(around) == 1 and IGNORE not in around:
            v = around.pop()
            for p in piece:
                filled[p] = v
    return filled


def test_tidy_matches_reference_on_random_scenes():
    from segsmith.merge import tidy

    rng = np.random.default_rng(11)
    for trial in range(80):
        h, w = int(rng.integers(6, 20)), int(rng.integers(6, 20))
        lab = np.full((h, w), int(rng.integers(1, 4)), np.uint8)
        for _ in range(int(rng.integers(1, 14))):        # boxes and single pixels of other labels and ignore
            y0, x0 = int(rng.integers(0, h)), int(rng.integers(0, w))
            lab[y0:y0 + int(rng.integers(1, 5)), x0:x0 + int(rng.integers(1, 5))] = int(rng.integers(0, 5))
        noise = rng.random((h, w)) < 0.05
        lab[noise] = rng.integers(0, 5, int(noise.sum()))
        min_piece, max_hole = int(rng.integers(1, 8)), int(rng.integers(0, 10))
        keep = {4} if trial % 2 else ()
        protect = rng.random((h, w)) < 0.1 if trial % 3 else None
        got = tidy(lab, min_piece, max_hole, keep, protect)
        assert (got == reference_tidy(lab, min_piece, max_hole, keep, protect)).all(), trial
        assert got.dtype == np.uint8


def test_tidy_speck_becomes_ignore_hole_takes_the_surface():
    from segsmith.merge import tidy

    lab = np.full((12, 12), 3, np.uint8)
    lab[2, 2] = 4                       # a one-pixel speck of another surface inside a wall
    lab[6:8, 6:8] = IGNORE              # a 4 px hole of disagreement inside the wall
    out = tidy(lab, min_piece=3, max_hole=5)
    assert (out == 3).all()             # speck -> ignore -> an enclosed 1 px hole -> wall again
    out = tidy(lab, min_piece=3, max_hole=4)
    assert out[2, 2] == 3 and (out[6:8, 6:8] == IGNORE).all()    # the 4 px hole is not under 4 px


def test_tidy_keeps_things_and_big_pieces():
    from segsmith.merge import tidy

    lab = np.full((10, 10), 2, np.uint8)
    lab[4, 4] = 5                        # a small thing: kept when its label is in keep
    assert tidy(lab, 4, 0, keep={5})[4, 4] == 5
    assert tidy(lab, 4, 0)[4, 4] == IGNORE
    assert (tidy(lab, 4, 0)[lab == 2] == 2).all()


def test_tidy_hole_at_the_edge_or_between_two_labels_stays_ignore():
    from segsmith.merge import tidy

    lab = np.full((10, 10), 2, np.uint8)
    lab[0, 4] = IGNORE                   # touches the frame: not enclosed
    lab[:, 7:] = 3
    lab[5, 6:8] = IGNORE                 # on the seam between two labels: disputed, stays ignore
    out = tidy(lab, 1, 10)
    assert out[0, 4] == IGNORE and (out[5, 6:8] == IGNORE).all()


def test_tidy_hole_where_a_model_saw_an_asked_for_thing_stays_ignore():
    from segsmith.merge import tidy

    lab = np.full((10, 10), 4, np.uint8)  # a ceiling
    lab[3:5, 3:5] = IGNORE               # a small lamp the cross-check turned down
    lab[7, 7] = IGNORE                   # a pin-prick nobody saw anything in
    seen = np.zeros(lab.shape, bool)
    seen[4, 4] = True                    # one pixel of the hole is enough
    out = tidy(lab, 1, 10, protect=seen)
    assert (out[3:5, 3:5] == IGNORE).all() and out[7, 7] == 4


def test_thing_seen_marks_sam_things_over_threshold_and_oneformer_things():
    from segsmith.classes import parse_classes
    from segsmith.merge import Instance, thing_seen

    specs = parse_classes("wall, lamp")           # lamp is a thing with ADE20K counterparts, wall is stuff
    lamp = specs[1]
    assert lamp.kind == "thing" and lamp.ade20k
    m = np.zeros((6, 6), bool)
    m[1, 1] = True
    low = np.zeros((6, 6), bool)
    low[2, 2] = True
    wall = np.ones((6, 6), bool)
    ade = np.zeros((6, 6), np.uint8)
    ade[5, 5] = lamp.ade20k[0]
    insts = [Instance(1, 0.9, m), Instance(1, lamp.threshold / 2, low), Instance(0, 0.9, wall)]
    seen = thing_seen(specs, insts, ade, (6, 6))
    assert seen[1, 1] and not seen[2, 2] and seen[5, 5] and seen.sum() == 2
    assert thing_seen(specs, insts, None, (6, 6)).sum() == 1


def test_tidy_diagonal_line_is_one_piece():
    from segsmith.merge import tidy

    lab = np.full((10, 10), 2, np.uint8)
    for i in range(10):
        lab[i, i] = 3                    # a 10 px diagonal: one 8-connected piece, kept at min_piece 5
    assert (tidy(lab, 5, 0) == lab).all()
