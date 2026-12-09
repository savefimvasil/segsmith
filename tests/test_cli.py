"""The command line: wrong arguments give one clear line, never a traceback."""
import json
import os
import subprocess
import sys

import pytest
from conftest import noise_photo

from segsmith import __version__
from segsmith.cli import build, main


def fails(argv, capsys):
    """Run the CLI expecting an error exit; -> the message (argparse's stderr or the SystemExit text)."""
    with pytest.raises(SystemExit) as e:
        main(argv)
    assert e.value.code not in (0, None), argv
    return capsys.readouterr().err + (e.value.code if isinstance(e.value.code, str) else "")


@pytest.fixture
def folder(tmp_path):
    d = tmp_path / "photos"
    d.mkdir()
    noise_photo().save(d / "a.jpg")
    return d


@pytest.mark.parametrize("argv, expect", [
    ([], "required"),
    (["label"], "required"),
    (["label", "PHOTOS"], "--out"),
    (["label", "PHOTOS", "--out", "OUT", "--label-size", "abc"], "label size must be a number"),
    (["label", "PHOTOS", "--out", "OUT", "--label-size", "10"], ">= 64"),
    (["label", "PHOTOS", "--out", "OUT", "--limit", "0"], "limit must be at least 1"),
    (["label", "PHOTOS", "--out", "OUT", "--limit", "-3"], "limit must be at least 1"),
    (["label", "PHOTOS", "--out", "OUT", "--classes", "sofa", "--threshold", "2"], "threshold must be between"),
    (["label", "PHOTOS", "--out", "OUT", "--classes", "sofa", "--threshold", "high"], "threshold must be a number"),
    (["label", "PHOTOS", "--out", "OUT", "--tie-margin", "-1"], "tie margin must be between"),
    (["label", "PHOTOS", "--out", "OUT", "--review-below", "5"], "confidence must be between"),
    (["label", "PHOTOS", "--out", "OUT", "--device", "gpu"], "invalid choice"),
    (["label", "PHOTOS", "--out", "OUT", "--preset", "kitchen"], "invalid choice"),
    (["label", "PHOTOS", "--out", "OUT", "--classes", "sofa", "--config", "c.yaml"], "either --classes or --config"),
    (["label", "PHOTOS", "--out", "OUT", "--preset", "room", "--classes", "sofa"], "either --preset or"),
    (["label", "PHOTOS", "--out", "OUT", "--threshold", "0.5"], "--threshold goes with --classes"),
    (["label", "PHOTOS", "--out", "OUT", "--no-cross-check"], "room preset needs OneFormer"),
    (["label", "PHOTOS", "--out", "OUT", "--classes", " , "], "no classes given"),
    (["label", "PHOTOS", "--out", "OUT", "--classes", "sofa, Sofa"], "duplicate class names"),
    (["label", "PHOTOS", "--out", "OUT", "--classes", "ignore"], "reserved class names"),
    (["label", "PHOTOS", "--out", "OUT", "--config", "missing.yaml"], "cannot read the class config"),
    (["label", "NOWHERE", "--out", "OUT", "--device", "cpu"], "no such file or folder"),
    (["label", "EMPTY", "--out", "OUT", "--device", "cpu"], "no photos found"),
    (["review", "NOWHERE"], "not a segsmith output folder"),
    (["review", "PHOTOS", "--port", "99999"], "port must be between"),
    (["export", "NOWHERE"], "not a segsmith output folder"),
    (["export", "PHOTOS"], "not a segsmith output folder"),
    (["clean", "PHOTOS/a.jpg"], "is not a folder"),
    (["clean", "PHOTOS", "--min-side", "0"], "min side must be at least 1"),
    (["clean", "PHOTOS", "--holdout", "NOWHERE"], "no such file or folder"),
    (["classes", "--classes", "sofa", "--threshold", "1.5"], "threshold must be between"),
    (["frobnicate"], "invalid choice"),
])
def test_argument_errors(argv, expect, folder, tmp_path, capsys):
    empty = tmp_path / "empty"
    empty.mkdir()
    swap = {"PHOTOS": str(folder), "PHOTOS/a.jpg": str(folder / "a.jpg"), "OUT": str(tmp_path / "out"),
            "NOWHERE": str(tmp_path / "nowhere"), "EMPTY": str(empty)}
    msg = fails([swap.get(a, a) for a in argv], capsys)
    assert expect in msg, msg
    assert "Traceback" not in msg
    assert not (tmp_path / "out").exists()                         # a refused command writes nothing


def test_bad_config_files(folder, tmp_path, capsys):
    cases = {
        "classes: [sofa\n": "is not valid YAML",
        "threshold: 0.4\n": "expected a 'classes:' list",
        "classes: sofa\n": "expected a 'classes:' list",
        "classes:\n  - prompts: [sofa]\n": "needs a 'name:'",
        "classes:\n  - name: sofa\n    colour: [1, 2, 3]\n": "unknown keys",
        "classes:\n  - name: sofa\n    color: red\n": "color of 'sofa' must be",
        "classes:\n  - name: sofa\n    prompts: {a: b}\n": "prompts of 'sofa' must be a list",
        "classes:\n  - name: sofa\n    threshold: 1.5\n": "threshold must be between 0 and 1",
        "classes:\n  - name: sofa\n    kind: object\n": "kind must be 'thing' or 'stuff'",
        "classes:\n  - name: sofa\n    ade20k: [spaceship]\n": "unknown ADE20K class name",
    }
    for text, expect in cases.items():
        cfg = tmp_path / "c.yaml"
        cfg.write_text(text)
        msg = fails(["label", str(folder), "--out", str(tmp_path / "out"), "--config", str(cfg)], capsys)
        assert expect in msg and "Traceback" not in msg, (text, msg)


def test_version_help_and_module_entry(capsys):
    with pytest.raises(SystemExit) as e:
        main(["--version"])
    assert e.value.code == 0 and capsys.readouterr().out.strip() == f"segsmith {__version__}"
    for cmd in ("label", "review", "clean", "export", "classes", "check"):
        with pytest.raises(SystemExit) as e:
            main([cmd, "--help"])
        assert e.value.code == 0 and "usage: segsmith " + cmd in capsys.readouterr().out
    r = subprocess.run([sys.executable, "-m", "segsmith", "--version"], capture_output=True, text=True)
    assert r.returncode == 0 and r.stdout.strip() == f"segsmith {__version__}"


def test_every_flag_in_the_readme_and_docs_exists():
    import re
    from pathlib import Path

    root = Path(__file__).parents[1]
    pages = [root / "README.md", *sorted((root / "docs").glob("*.md"))]
    assert len(pages) > 1
    known = set()
    ap = build()
    for sub in ap._subparsers._group_actions[0].choices.values():
        known |= {o for a in sub._actions for o in a.option_strings}
    for page in pages:
        used = set(re.findall(r"(?<![\w-])--[a-z][a-z0-9-]+", page.read_text(encoding="utf-8")))
        assert used - known - {"--version", "--index-url"} == set(), page.name


def test_docs_links_resolve():
    import re
    from pathlib import Path

    root = Path(__file__).parents[1]
    for page in [root / "README.md", *sorted((root / "docs").glob("*.md"))]:
        text = page.read_text(encoding="utf-8")
        for target in re.findall(r"\]\(([^)#\s]+)(?:#[^)]*)?\)", text) + re.findall(r'<img src="([^"]+)"', text):
            if not target.startswith(("http://", "https://", "mailto:")):
                assert (page.parent / target).exists(), f"{page.name}: {target}"


def test_classes_command(capsys):
    main(["classes"])
    out = capsys.readouterr().out
    assert "floor" in out and "prompts: floor, rug, carpet" in out and "other" in out
    main(["classes", "--classes", "sofa|couch, vases, power socket"])
    out = capsys.readouterr().out
    assert "prompts: sofa, couch" in out and "ADE20K check: vase" in out and "SAM 3 alone" in out
    main(["classes", "--ade20k"])
    assert len(capsys.readouterr().out.strip().splitlines()) == 150


def test_label_export_and_exit_codes(folder, tmp_path, custom, capsys, monkeypatch):
    from segsmith.pipeline import Labeler

    made = {}
    fakes = custom().models
    real_init = Labeler.__init__

    def init(self, *a, **kw):
        real_init(self, *a, **kw)
        self.models = fakes
        made["labeler"] = self

    monkeypatch.setattr(Labeler, "__init__", init)
    out = tmp_path / "out"
    main(["label", str(folder), "--out", str(out), "--classes", "wall, sofa, mug", "--device", "cpu", "--label-size", "64",
          "--yolo", "--label-studio", "--sheets", "--half"])
    err = capsys.readouterr().err
    assert "ignored on the CPU" in err and made["labeler"].half is False
    assert "Done: 1 labelled" in err and "coco.json (1 images" in err and "yolo/" in err
    for f in ("coco.json", "yolo/data.yaml", "labelstudio/tasks.json", "sheets/sheet-000.jpg", "summary.json"):
        assert (out / f).exists(), f
    run_info = json.loads((out / "classes.json").read_text())
    assert run_info["half"] is False and run_info["tidy"] is True and made["labeler"].tidy is True
    main(["export", str(out), "--format", "coco, yolo"])
    assert "coco.json (1 images" in capsys.readouterr().out
    assert "unknown export format" in fails(["export", str(out), "--format", "pascal"], capsys)

    def interrupted(*a, **kw):
        raise KeyboardInterrupt

    noise_photo(3).save(folder / "b.jpg")
    made["labeler"] = None
    monkeypatch.setattr(Labeler, "__call__", interrupted)
    with pytest.raises(SystemExit) as e:
        main(["label", str(folder), "--out", str(out), "--classes", "wall, sofa, mug", "--device", "cpu", "--label-size", "64"])
    assert e.value.code == 130
    assert "run the same command to continue" in capsys.readouterr().err
    with pytest.raises(SystemExit):                    # still interrupted: only the option is checked here
        main(["label", str(folder), "--out", str(tmp_path / "o2"), "--classes", "sofa", "--device", "cpu", "--no-tidy"])
    assert made["labeler"].tidy is False


def test_model_errors_are_one_message_and_exit_2(folder, tmp_path, capsys, monkeypatch):
    from segsmith.models import SAM3_HELP, AccessError
    from segsmith.pipeline import Labeler

    def no_access(self):
        raise AccessError(SAM3_HELP.format(detail="GatedRepoError"))

    monkeypatch.setattr(Labeler, "load", no_access)
    with pytest.raises(SystemExit) as e:
        main(["label", str(folder), "--out", str(tmp_path / "out"), "--device", "cpu"])
    err = capsys.readouterr().err
    assert e.value.code == 2 and "huggingface.co/facebook/sam3" in err and "hf auth login" in err
    assert "Traceback" not in err
    monkeypatch.setenv("SEGSMITH_DEBUG", "1")                      # the full error on request
    with pytest.raises(AccessError):
        main(["label", str(folder), "--out", str(tmp_path / "out"), "--device", "cpu"])


def test_cuda_asked_for_but_missing(folder, tmp_path, capsys):
    torch = pytest.importorskip("torch")
    if torch.cuda.is_available():
        pytest.skip("this machine has CUDA")
    assert "no CUDA GPU" in fails(["label", str(folder), "--out", str(tmp_path / "out"), "--device", "cuda"], capsys)
    assert not os.path.exists(tmp_path / "out")
