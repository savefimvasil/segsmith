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
