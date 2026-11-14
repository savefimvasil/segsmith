import numpy as np

from segsmith.room import label_room

H, W = 40, 40


def masks(**kw):
    out = {q: np.zeros((H, W), bool) for q in ["wall", "floor", "ceiling", "door", "wardrobe", "cabinet", "window", "curtain", "rug"]}
    for k, v in kw.items():
        out[k][v] = True
    return out


def normals():
    n = np.zeros((H, W, 3), np.float32)
    n[:30] = [0, 0, -1]    # facing camera: upright
    n[30:] = [0, -1, 0]    # facing up: floor
    return n


def test_main_wall_rule():
    ade = np.full((H, W), 0, np.uint8)       # OneFormer: wall above, floor below
    ade[30:] = 3
    sam = masks(wall=np.s_[:30, :], floor=np.s_[30:, :], door=np.s_[5:30, 5:12])
    L = label_room(sam, ade, normals())
    assert (L[30:] == 2).all()               # floor
    assert (L[:30, 20:] == 3).all()          # wall
    assert (L[5:30, 5:12] == 0).all()        # door: not wall; OneFormer still says wall -> ignore


def test_small_wall_pieces_are_dropped():
    ade = np.zeros((H, W), np.uint8)
    sam = masks(wall=np.s_[0:2, 0:5])        # 10 px = 0.6 % of the frame < 1.5 %
    L = label_room(sam, ade, normals())
    assert (L[0:2, 0:5] == 0).all()


def test_wall_needs_upright_normal():
    ade = np.zeros((H, W), np.uint8)
    sam = masks(wall=np.s_[:, :])
    L = label_room(sam, ade, normals())
    assert (L[:30] == 3).all() and (L[30:] == 0).all()


def test_other_only_where_nobody_says_room_surface():
    ade = np.full((H, W), 15, np.uint8)      # table everywhere
    ade[:, :10] = 5                          # ceiling on the left strip
    sam = masks(ceiling=np.s_[:, :10], rug=np.s_[35:, 20:])
    L = label_room(sam, ade, normals())
    assert (L[:, :10] == 4).all()            # ceiling: both agree
    assert (L[35:, 20:] == 0).all()          # SAM 3 rug, OneFormer table -> ignore
    assert (L[:30, 15:] == 1).all()          # nobody: other
