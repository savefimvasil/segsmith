import pytest

from segsmith.ade20k import ADE20K, index_of
from segsmith.classes import load_config, match_ade20k, parse_classes, table


def test_parse_and_ade_mapping():
    specs = parse_classes("sofa|couch, rugs, lamp, plant, window, door, unicorn")
    by = {s.name: s for s in specs}
    assert by["sofa"].prompts == ["sofa", "couch"]
    assert index_of("sofa") in by["sofa"].ade20k
    assert index_of("rug") in by["rugs"].ade20k               # plural handled
    assert index_of("light") in by["lamp"].ade20k             # related classes
    assert by["unicorn"].ade20k == []                         # SAM 3 alone
    assert by["window"].kind == "thing"
    assert by["plant"].kind == "thing"                        # related "tree" is stuff, plant is not
    assert parse_classes("wall")[0].kind == "stuff"
    assert index_of("rug") in parse_classes("floor")[0].ade20k  # carpeted floors


def test_table_indices():
    rows = table(parse_classes("a1, b2"))
    assert [r["index"] for r in rows] == [0, 1, 2, 3]
    assert rows[0]["name"] == "ignore" and rows[1]["name"] == "background"


def test_yaml(tmp_path):
    p = tmp_path / "c.yaml"
    p.write_text("threshold: 0.5\nclasses:\n  - name: sofa\n    prompts: [sofa, couch]\n    ade20k: [sofa, armchair]\n"
                 "  - name: mug\n    threshold: 0.3\n  - name: floor\n    ade20k: none\n    kind: stuff\n  - painting\n")
    s = load_config(p)
    assert s[0].ade20k == [index_of("sofa"), index_of("armchair")] and s[0].threshold == 0.5
    assert s[1].threshold == 0.3 and s[1].ade20k == []
    assert s[2].ade20k == [] and s[2].kind == "stuff"
    assert s[3].name == "painting" and s[3].ade20k


def test_errors(tmp_path):
    with pytest.raises(ValueError):
        parse_classes("sofa, Sofa")
    with pytest.raises(ValueError):
        parse_classes("background")
    p = tmp_path / "c.yaml"
    p.write_text("classes:\n  - name: x\n    ade20k: [notaclass]\n")
    with pytest.raises(ValueError):
        load_config(p)
    assert len(ADE20K) == 150
    assert match_ade20k(["fridge"]) == [index_of("refrigerator")]
