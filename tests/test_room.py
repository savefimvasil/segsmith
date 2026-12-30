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


# ---------------------------------------------------------------- carpet

def test_carpet_prompt_counts_as_floor():
    from segsmith import room

    assert "carpet" in room.PROMPTS and room.OWNER["carpet"] == room.OWNER["floor"] == 0
    assert room.SPECS[0].name == "floor" and room.SPECS[0].prompts == ["floor", "rug", "carpet"]
    ade = np.zeros((H, W), np.uint8)
    ade[30:, :20] = 3                        # OneFormer: floor on the left ...
    ade[30:, 20:] = 28                       # ... rug/carpet on the right
    sam = masks(wall=np.s_[:30, :])
    sam["carpet"] = np.zeros((H, W), bool)
    sam["carpet"][30:, :] = True             # SAM 3 finds it only as "carpet", not as "floor"
    L = label_room(sam, ade, normals())
    assert (L[30:] == 2).all()               # wall-to-wall carpet is floor, whichever of the two OneFormer says
    assert (L[:30] == 3).all()


def test_carpet_still_needs_oneformer_to_agree():
    ade = np.full((H, W), 15, np.uint8)      # OneFormer: table everywhere
    sam = masks()
    sam["carpet"] = np.zeros((H, W), bool)
    sam["carpet"][30:, :] = True
    L = label_room(sam, ade, normals())
    assert (L[30:] == 0).all() and (L[:30] == 1).all()


def test_without_carpet_prompt_the_carpet_is_ignore():
    # what the preset did before "carpet" was added: OneFormer sees floor, SAM 3 ("floor", "rug") nothing
    ade = np.full((H, W), 28, np.uint8)
    L = label_room(masks(), ade, normals())
    assert (L == 0).all()


def test_missing_prompts_are_tolerated():
    ade = np.zeros((H, W), np.uint8)
    L = label_room({"wall": np.ones((H, W), bool)}, ade, normals())
    assert (L[:30] == 3).all()


# ---------------------------------------------------------------- fireplace, mirror

def test_fireplace_is_not_wall():
    from segsmith import room

    assert "fireplace" in room.NOT_WALL_PROMPTS and "fireplace" in room.PROMPTS
    ade = np.zeros((H, W), np.uint8)
    ade[10:30, 10:30] = 49                   # OneFormer: fireplace
    sam = masks(wall=np.s_[:30, :])          # SAM 3 calls the painted stone wall too ...
    sam["fireplace"] = np.zeros((H, W), bool)
    sam["fireplace"][10:30, 10:30] = True    # ... and also finds the fireplace
    L = label_room(sam, ade, normals())
    assert (L[10:30, 10:30] == 1).all()      # both models agree it is not a room surface: other
    assert (L[:10] == 3).all()


def test_fireplace_where_oneformer_says_wall_is_ignore():
    ade = np.zeros((H, W), np.uint8)
    sam = masks(wall=np.s_[:30, :])
    sam["fireplace"] = np.zeros((H, W), bool)
    sam["fireplace"][10:30, 10:30] = True
    L = label_room(sam, ade, normals())
    assert (L[10:30, 10:30] == 0).all()      # SAM 3 fireplace, OneFormer wall: disagreement


def test_mirror_is_never_a_surface():
    from segsmith import room

    assert "mirror" in room.NO_SURFACE_PROMPTS and "mirror" in room.PROMPTS
    ade = np.full((H, W), 0, np.uint8)
    ade[30:] = 3
    sam = masks(wall=np.s_[:30, :], floor=np.s_[30:, :])
    sam["mirror"] = np.zeros((H, W), bool)
    sam["mirror"][20:36, 5:15] = True        # a mirror whose reflection both models read as wall and floor
    L = label_room(sam, ade, normals())
    assert (L[20:36, 5:15] == 0).all()
    assert (L[:20] == 3).all() and (L[36:] == 2).all()

def test_mirror_where_nobody_says_surface_is_ignore_not_other():
    ade = np.full((H, W), 15, np.uint8)      # OneFormer: table everywhere, no room surface
    sam = masks()
    sam["mirror"] = np.zeros((H, W), bool)
    sam["mirror"][10:30, 10:30] = True       # SAM 3 finds a mirror; neither model reads a surface in it
    L = label_room(sam, ade, normals())
    assert (L[10:30, 10:30] == 0).all()      # ignore, as documented for mirrors
    assert (L[:10] == 1).all()               # the rest is still other
