"""ADE20K-150 class names in the order OneFormer's ADE20K checkpoints predict them (index = model output id).

Each entry lists the dataset's own synonyms; a few common everyday words are added after them so that
class names like "couch" or "fridge" find their ADE20K counterpart. Index -> names only; no data."""

ADE20K = [
    "wall", "building, edifice", "sky", "floor, flooring", "tree", "ceiling", "road, route", "bed",
    "windowpane, window", "grass", "cabinet, cupboard", "sidewalk, pavement", "person, people",
    "earth, ground", "door, double door, doorway", "table", "mountain, mount", "plant, flora, plant life, houseplant",
    "curtain, drape, drapes, drapery", "chair", "car", "water", "painting, picture, artwork, framed picture",
    "sofa, couch, lounge, settee", "shelf, shelves", "house", "sea", "mirror", "rug, carpet, carpeting, mat",
    "field", "armchair", "seat", "fence", "desk", "rock, stone", "wardrobe, closet, press",
    "lamp, floor lamp, table lamp", "tub, bathtub, bath", "rail", "cushion", "base, pedestal, stand", "box",
    "column, pillar", "signboard, sign", "chest of drawers, chest, bureau, dresser", "counter", "sand", "sink",
    "skyscraper", "fireplace, hearth", "refrigerator, icebox, fridge", "grandstand, covered stand", "path",
    "stairs, steps", "runway", "case, display case, showcase, vitrine", "pool table, billiard table, snooker table",
    "pillow", "screen door", "stairway, staircase", "river", "bridge, span", "bookcase, bookshelf",
    "blind, blinds, window blind", "coffee table", "toilet, commode", "flower, flowers", "book, books", "hill",
    "bench", "countertop, worktop", "stove, cooker, range", "palm, palm tree", "kitchen island", "computer, laptop",
    "swivel chair, office chair", "boat", "bar", "arcade machine", "hovel, hut, hutch, shack, shanty", "bus",
    "towel", "light, light fixture, ceiling light", "truck", "tower", "chandelier", "awning, sunshade, sunblind",
    "street lamp", "booth", "tv, television", "plane, airplane", "dirt track", "clothes, clothing", "pole",
    "land, ground, soil", "bannister, banister, balustrade, balusters, handrail",
    "escalator, moving staircase, moving stairway", "ottoman, pouf, pouffe, puff, hassock", "bottle",
    "buffet, sideboard", "poster, posting, placard, notice, bill, card", "stage", "van", "ship", "fountain",
    "conveyer belt, conveyor belt, conveyer, conveyor, transporter", "canopy",
    "washer, automatic washer, washing machine", "plaything, toy", "pool, swimming pool", "stool",
    "barrel, cask", "basket, handbasket", "falls, waterfall", "tent", "bag", "minibike, motorbike", "cradle",
    "oven", "ball", "food, solid food", "step, stair", "tank, storage tank", "trade name", "microwave", "pot",
    "animal", "bicycle", "lake", "dishwasher", "screen, projection screen", "blanket, cover", "sculpture, statue",
    "hood, exhaust hood, range hood", "sconce, wall light", "vase", "traffic light", "tray", "trash can, bin",
    "fan", "pier", "crt screen", "plate", "monitor", "bulletin board", "shower", "radiator",
    "glass, drinking glass", "clock", "flag",
]
assert len(ADE20K) == 150

# ADE20K splits some everyday objects over several classes; a class matching the first also accepts the rest.
RELATED = {
    "floor": ["rug"],  # wall-to-wall carpet is floor; OneFormer often calls it rug
    "lamp": ["light", "chandelier", "sconce"],
    "light": ["lamp", "chandelier", "sconce"],
    "table": ["coffee table", "desk", "kitchen island"],
    "chair": ["armchair", "swivel chair", "seat"],
    "cabinet": ["wardrobe", "chest of drawers", "buffet"],
    "tv": ["screen", "monitor", "crt screen", "computer"],
    "plant": ["flower", "tree", "palm"],
    "shelf": ["bookcase"],
    "stairs": ["stairway", "step"],
    "counter": ["countertop", "kitchen island"],
}

# ADE20K "stuff" (amorphous regions) as opposed to countable things.
STUFF = {"wall", "building", "sky", "floor", "tree", "ceiling", "road", "grass", "sidewalk", "earth", "mountain",
         "water", "sea", "field", "sand", "path", "runway", "river", "hill", "dirt track", "land", "lake", "rock"}


def synonyms(i: int) -> list[str]:
    return [s.strip() for s in ADE20K[i].split(",")]


def primary(i: int) -> str:
    return synonyms(i)[0]


def index_of(name: str) -> int | None:
    n = name.strip().lower()
    for i in range(len(ADE20K)):
        if n in synonyms(i):
            return i
    return None
