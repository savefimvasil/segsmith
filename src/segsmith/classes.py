"""Class tables: what to label, which text prompts SAM 3 gets, and which ADE20K classes cross-check it.

Index convention for the semantic PNG: 0 = ignore (models disagree or unsure), 1 = background
(nothing asked for is there), 2.. = the classes in the order given."""
from __future__ import annotations

import difflib
from dataclasses import asdict, dataclass, field
from pathlib import Path

from .ade20k import ADE20K, RELATED, STUFF, index_of, primary, synonyms

IGNORE, BACKGROUND, FIRST = 0, 1, 2
DEFAULT_THRESHOLD = 0.4

PALETTE = [  # saturated enough to read over photos; any two differ by >= 35 CIELAB units (tests/test_overlay.py)
    (66, 133, 244), (52, 168, 83), (251, 188, 5), (234, 67, 53), (171, 71, 188), (0, 188, 212),
    (255, 128, 0), (244, 114, 182), (180, 215, 40), (141, 90, 60), (33, 11, 230), (115, 57, 98),
    (109, 115, 6), (23, 115, 92), (230, 189, 115), (31, 104, 153),
]


@dataclass
class ClassSpec:
    name: str
    prompts: list[str]
    threshold: float = DEFAULT_THRESHOLD
    kind: str = "thing"            # "thing" (countable) or "stuff" (regions such as wall, floor, sky)
    ade20k: list[int] = field(default_factory=list)  # empty = SAM 3 alone, no cross-check
    color: tuple[int, int, int] = (128, 128, 128)

    def to_json(self, index: int) -> dict:
        d = asdict(self)
        d["index"] = index
        d["ade20k"] = [{"id": i, "name": primary(i)} for i in self.ade20k]
        d["color"] = list(self.color)
        return d


def _norm(s: str) -> str:
    return " ".join(s.lower().replace("_", " ").replace("-", " ").split())


def _singulars(s: str) -> list[str]:
    """Candidate singular forms, most specific first: "shelves" is in the table as it is, "vases" -> "vase",
    "glasses" -> "glass", "benches" -> "bench", "pantries" -> "pantry"."""
    out = []
    if len(s) > 4 and s.endswith("ies"):
        out.append(s[:-3] + "y")
    if len(s) > 4 and s.endswith(("ses", "shes", "ches", "xes", "zes")):
        out.append(s[:-2])
    if len(s) > 3 and s.endswith("s") and not s.endswith("ss"):
        out.append(s[:-1])
    return out


def _singular(s: str) -> str:
    """The first singular form that is an ADE20K name, else the plain one (trailing "s" dropped)."""
    cands = _singulars(s)
    for c in cands:
        if index_of(c) is not None:
            return c
    return cands[-1] if cands else s


def match_ade20k(words: list[str]) -> list[int]:
    """ADE20K ids for a class: exact synonym match of any word (or its singular), then a close fuzzy
    match of the first word; plus the RELATED classes of whatever matched."""
    table = {syn: i for i in range(len(ADE20K)) for syn in synonyms(i)}
    found: list[int] = []
    for w in words:
        n = _norm(w)
        for cand in (n, *_singulars(n)):
            if cand in table:
                if table[cand] not in found:
                    found.append(table[cand])
                break
    if not found and words:
        close = difflib.get_close_matches(_singular(_norm(words[0])), list(table), n=1, cutoff=0.9)
        if close:
            found.append(table[close[0]])
    for i in list(found):
        for rel in RELATED.get(primary(i), []):
            j = index_of(rel)
            if j is not None and j not in found:
                found.append(j)
    return found


def _ade_ids(value) -> list[int]:
    ids = []
    for v in value if isinstance(value, list) else [value]:
        if isinstance(v, int):
            if not 0 <= v < len(ADE20K):
                raise ValueError(f"ADE20K id out of range: {v}")
            ids.append(v)
        else:
            i = index_of(str(v))
            if i is None:
                raise ValueError(f"unknown ADE20K class name: {v!r} (run `segsmith classes --ade20k` for the list)")
            ids.append(i)
    return ids


def make_class(name: str, prompts=None, threshold=None, kind=None, ade20k="auto", default_threshold=DEFAULT_THRESHOLD,
               cross_check=True, index=0) -> ClassSpec:
    name = name.strip()
    if not name:
        raise ValueError("empty class name")
    prompts = list(dict.fromkeys(p.strip() for p in (prompts or []) if p and p.strip())) or [name]
    if ade20k == "auto":
        ids = match_ade20k([name, *prompts])
    elif ade20k in (None, False, "none", []):
        ids = []
    else:
        ids = _ade_ids(ade20k)
    if not cross_check:
        ids = []
    if kind is None:
        names = {primary(i) for i in ids[:1]} | {_norm(name), *_singulars(_norm(name))}  # the direct match, not related ones
        kind = "stuff" if names & STUFF else "thing"
    if kind not in ("thing", "stuff"):
        raise ValueError(f"{name}: kind must be 'thing' or 'stuff', not {kind!r}")
    thr = float(default_threshold if threshold is None else threshold)
    if not 0 < thr < 1:
        raise ValueError(f"{name}: threshold must be between 0 and 1")
    return ClassSpec(name, prompts, thr, kind, ids, PALETTE[index % len(PALETTE)])


def parse_classes(text: str, threshold=DEFAULT_THRESHOLD, cross_check=True) -> list[ClassSpec]:
    """"sofa|couch, rug, wall" -> classes; '|' separates extra prompts (synonyms) for one class."""
    out = []
    for i, item in enumerate(x for x in text.split(",") if x.strip()):
        words = [w.strip() for w in item.split("|") if w.strip()]
        if not words:
            raise ValueError(f"empty class in {text!r}")
        out.append(make_class(words[0], words, default_threshold=threshold, cross_check=cross_check, index=i))
    if not out:
        raise ValueError('no classes given: use e.g. --classes "sofa|couch, rug, lamp"')
    _check_unique(out)
    return out


def load_config(path: str | Path, cross_check=True) -> list[ClassSpec]:
    import yaml

    try:
        data = yaml.safe_load(Path(path).read_text(encoding="utf-8"))
    except OSError as e:
        raise ValueError(f"cannot read the class config {path}: {e.strerror or e}") from e
    except yaml.YAMLError as e:
        raise ValueError(f"{path} is not valid YAML: {e}") from e
    if isinstance(data, list):
        data = {"classes": data}
    if not isinstance(data, dict) or not isinstance(data.get("classes"), list) or not data["classes"]:
        raise ValueError(f"{path}: expected a 'classes:' list (see examples/classes.yaml)")
    default = float(data.get("threshold", DEFAULT_THRESHOLD))
    out = []
    for i, c in enumerate(data["classes"]):
        if isinstance(c, str):
            c = {"name": c}
        if not isinstance(c, dict) or not isinstance(c.get("name"), str):
            raise ValueError(f"{path}: class {i + 1} needs a 'name:' (got {c!r})")
        unknown = set(c) - {"name", "prompts", "threshold", "kind", "ade20k", "color"}
        if unknown:
            raise ValueError(f"{path}: unknown keys for class {c.get('name')!r}: {sorted(unknown)}")
        prompts = c.get("prompts")
        if isinstance(prompts, str):
            prompts = [prompts]
        if prompts is not None and not (isinstance(prompts, list) and all(isinstance(q, str) for q in prompts)):
            raise ValueError(f"{path}: prompts of {c['name']!r} must be a list of words")
        spec = make_class(c["name"], prompts, c.get("threshold"), c.get("kind"), c.get("ade20k", "auto"),
                          default, cross_check, i)
        if c.get("color") is not None:
            col = c["color"]
            if not (isinstance(col, list) and len(col) == 3 and all(isinstance(v, int) and 0 <= v <= 255 for v in col)):
                raise ValueError(f"{path}: color of {c['name']!r} must be [r, g, b] with values 0-255")
            spec.color = tuple(col)
        out.append(spec)
    _check_unique(out)
    return out


def _check_unique(specs: list[ClassSpec]):
    names = [s.name.lower() for s in specs]
    dup = {n for n in names if names.count(n) > 1}
    if dup:
        raise ValueError(f"duplicate class names: {sorted(dup)}")
    reserved = {"ignore", "background"} & set(names)
    if reserved:
        raise ValueError(f"reserved class names: {sorted(reserved)}")
    if not specs:
        raise ValueError("no classes given")
    if len(specs) > 250:
        raise ValueError("at most 250 classes fit in an 8-bit label PNG")


def table(specs: list[ClassSpec], background="background") -> list[dict]:
    """Index table written to classes.json."""
    rows = [{"index": IGNORE, "name": "ignore", "color": [0, 0, 0]},
            {"index": BACKGROUND, "name": background, "color": [0, 0, 0]}]
    rows += [s.to_json(FIRST + i) for i, s in enumerate(specs)]
    return rows
