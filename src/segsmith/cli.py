"""segsmith command line."""
from __future__ import annotations

import argparse
import os
import sys
import warnings

os.environ.setdefault("PYTORCH_ENABLE_MPS_FALLBACK", "1")  # a few SAM 3 ops have no Metal kernel yet
os.environ.setdefault("XFORMERS_DISABLED", "1")
os.environ.setdefault("TRANSFORMERS_VERBOSITY", "error")
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

from . import __version__  # noqa: E402

EXAMPLES = """examples:
  segsmith label ./photos --out ./labels                       # room preset: floor / wall / ceiling / other
  segsmith label ./photos --out ./labels --classes "sofa|couch, rug, lamp, plant"
  segsmith label ./photos --out ./labels --config classes.yaml --yolo --label-studio
  segsmith label ./photos --out ./labels --depth               # + depth, normals and m² per class
  segsmith review ./labels                                     # fix the least confident photos first
  segsmith clean ./photos --holdout ./eval                     # dedupe, drop B&W / tiny / graphics, leak check
"""


def _classes(args):
    from .classes import load_config, parse_classes

    given = [x for x in (args.classes, args.config) if x]
    if args.preset and given:
        raise SystemExit("use either --preset or --classes/--config")
    if len(given) > 1:
        raise SystemExit("use either --classes or --config")
    if args.config:
        return load_config(args.config, cross_check=not args.no_cross_check)
    if args.classes:
        return parse_classes(args.classes, args.threshold, cross_check=not args.no_cross_check)
    return None  # room preset


def _size(v: str):
    if v == "full":
        return v
    n = int(v)
    if n < 64:
        raise argparse.ArgumentTypeError("label size must be >= 64 or 'full'")
    return n


def add_class_args(p):
    g = p.add_argument_group("classes (default: --preset room)")
    g.add_argument("--preset", choices=["room"], help="built-in class set: room = floor, wall, ceiling, other")
    g.add_argument("--classes", help='comma-separated classes, "|" adds synonyms: "sofa|couch, rug, lamp"')
    g.add_argument("--config", help="YAML file with classes, prompts, thresholds (see examples/classes.yaml)")
    g.add_argument("--threshold", type=float, default=0.4, help="SAM 3 score threshold for --classes (default 0.4)")
    g.add_argument("--no-cross-check", action="store_true", help="SAM 3 alone, no OneFormer agreement check")


def cmd_label(args):
    from .models import AccessError, pick_device
    from .pipeline import Labeler, run

    specs = _classes(args)
    device = pick_device(args.device)
    exports = ["coco"] + (["yolo"] if args.yolo else []) + (["labelstudio"] if args.label_studio else [])
    lab = Labeler(specs, device, depth=args.depth, size=args.label_size, tie_margin=args.tie_margin,
                  sam3_repo=args.sam3_model, oneformer_repo=args.oneformer_model, moge_repo=args.moge_model)
    try:
        s = run(args.input, args.out, lab, limit=args.limit, overwrite=args.overwrite, sheets=args.sheets,
                exports=exports, review_below=args.review_below, quiet=args.quiet)
    except AccessError as e:
        print(str(e), file=sys.stderr)
        sys.exit(2)
    if s["this_run"]["interrupted"]:
        sys.exit(130)


def cmd_classes(args):
    from . import room
    from .ade20k import ADE20K
    from .classes import table

    if args.ade20k:
        for i, n in enumerate(ADE20K):
            print(f"{i:4d}  {n}")
        return
    specs = _classes(args)
    rows = table(room.SPECS, room.BACKGROUND_NAME) if specs is None else table(specs)
    for r in rows:
        if r["index"] < 2:
            print(f"{r['index']:3d}  {r['name']}")
            continue
        ade = ", ".join(a["name"] for a in r["ade20k"]) or "- (SAM 3 alone)"
        print(f"{r['index']:3d}  {r['name']:<16} {r['kind']:<6} thr {r['threshold']:.2f}  prompts: {', '.join(r['prompts'])}"
              f"   ADE20K check: {ade}")
    if specs is None:
        print("\nroom preset: wall excludes SAM 3 door/wardrobe/cabinet/window/curtain, needs an upright surface "
              "(MoGe-2 normals) and a piece >= 1.5 % of the frame")


def cmd_check(args):
    from .models import AccessError, MoGe, OneFormer, Sam3, pick_device

    device = pick_device(args.device)
    import torch

    print(f"segsmith {__version__}, torch {torch.__version__}, device {device}")
    ok = True
    for name, make in (("SAM 3", lambda: Sam3(device, args.sam3_model)),
                       ("OneFormer ADE20K", lambda: OneFormer(device, args.oneformer_model)),
                       ("MoGe-2", lambda: MoGe(device, args.moge_model))):
        try:
            make()
            print(f"  {name}: ok")
        except AccessError as e:
            ok = False
            print(f"  {name}: no access\n{e}")
        except Exception as e:  # noqa: BLE001
            ok = False
            print(f"  {name}: failed - {type(e).__name__}: {e}")
    sys.exit(0 if ok else 2)


def cmd_export(args):
    from pathlib import Path

    from .export import export_all

    for line in export_all(Path(args.out), args.format.split(",")):
        print(line)


def cmd_review(args):
    from .models import SAM3_REPO
    from .review import serve

    serve(args.out, port=args.port, device=args.device, open_browser=not args.no_browser, sam3_repo=args.sam3_model or SAM3_REPO)


def cmd_clean(args):
    from .clean import clean

    clean(args.input, holdout=args.holdout, dry_run=args.dry_run, min_side=args.min_side, rooms_only=args.rooms_only,
          dup_distance=args.dup_distance, device=args.device)


def add_model_args(p):
    from .models import MOGE_REPO, ONEFORMER_REPO, SAM3_REPO

    g = p.add_argument_group("models (Hugging Face repo id or local folder; env SEGSMITH_SAM3_MODEL etc. set the default)")
    g.add_argument("--sam3-model", default=SAM3_REPO)
    g.add_argument("--oneformer-model", default=ONEFORMER_REPO)
    g.add_argument("--moge-model", default=MOGE_REPO)


def build() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(prog="segsmith", description="Label photos locally with text prompts.",
                                 epilog=EXAMPLES, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--version", action="version", version=f"segsmith {__version__}")
    sub = ap.add_subparsers(dest="cmd", required=True)
    dev = dict(default="auto", choices=["auto", "cuda", "mps", "cpu"], help="compute device (default: auto)")

    p = sub.add_parser("label", help="label a folder of photos", formatter_class=argparse.RawDescriptionHelpFormatter,
                       epilog=EXAMPLES)
    p.add_argument("input", help="folder (searched recursively), single image, or .txt list of paths")
    p.add_argument("--out", required=True, help="output folder (re-running continues where it stopped)")
    add_class_args(p)
    p.add_argument("--device", **dev)
    p.add_argument("--depth", action="store_true", help="also save MoGe-2 depth + normals and area per class (m², ft²)")
    p.add_argument("--sheets", action="store_true", help="contact sheets of the overlays for quick review")
    p.add_argument("--yolo", action="store_true", help="also export YOLO segmentation labels")
    p.add_argument("--label-studio", action="store_true", help="also export Label Studio pre-annotations")
    p.add_argument("--label-size", type=_size, default=1024, help="long side of output masks in px, or 'full' (default 1024)")
    p.add_argument("--tie-margin", type=float, default=0.02, help="score gap below which overlapping classes -> ignore")
    p.add_argument("--review-below", type=float, default=0.6, help="confidence under which a photo goes to review")
    p.add_argument("--limit", type=int, help="only the first N photos")
    p.add_argument("--overwrite", action="store_true", help="redo photos already labelled in --out")
    p.add_argument("--quiet", action="store_true")
    add_model_args(p)
    p.set_defaults(fn=cmd_label)

    p = sub.add_parser("review", help="local web page to check and fix labels, least confident first")
    p.add_argument("out", help="output folder of `segsmith label`")
    p.add_argument("--port", type=int, default=8765)
    p.add_argument("--device", **dev)
    p.add_argument("--no-browser", action="store_true")
    p.add_argument("--sam3-model", default=None, help="for point prompts (default: as for label)")
    p.set_defaults(fn=cmd_review)

    p = sub.add_parser("clean", help="move duplicates, B&W, tiny images and graphics into _rejected/ (never deletes)")
    p.add_argument("input")
    p.add_argument("--holdout", help="folder of evaluation photos: near-duplicates of them are moved out too")
    p.add_argument("--dry-run", action="store_true", help="report only, move nothing")
    p.add_argument("--min-side", type=int, default=480)
    p.add_argument("--dup-distance", type=int, default=10, help="max dHash distance (of 256 bits) for duplicates")
    p.add_argument("--rooms-only", action="store_true", help="also drop photos OneFormer does not see as an indoor room")
    p.add_argument("--device", **dev)
    p.set_defaults(fn=cmd_clean)

    p = sub.add_parser("export", help="(re)build exports from an output folder, e.g. after review")
    p.add_argument("out")
    p.add_argument("--format", default="coco", help="comma-separated: coco,yolo,labelstudio")
    p.set_defaults(fn=cmd_export)

    p = sub.add_parser("classes", help="show how classes resolve (prompts, ADE20K cross-check) without running models")
    add_class_args(p)
    p.add_argument("--ade20k", action="store_true", help="list the 150 ADE20K classes")
    p.set_defaults(fn=cmd_classes)

    p = sub.add_parser("check", help="check the device and model access (downloads the models)")
    p.add_argument("--device", **dev)
    add_model_args(p)
    p.set_defaults(fn=cmd_check)
    return ap


def _quiet_libraries():
    import logging

    warnings.filterwarnings("ignore", message=".*autocast.*")
    warnings.filterwarnings("ignore", message=".*not writable.*")
    warnings.filterwarnings("ignore", message=".*unauthenticated requests.*")
    os.environ.setdefault("HF_HUB_DISABLE_IMPLICIT_TOKEN_WARNING", "1")
    for name in ("torch.distributed.elastic.multiprocessing.redirects", "huggingface_hub", "transformers"):
        logging.getLogger(name).setLevel(logging.ERROR)
    try:
        from transformers.utils import logging as tl

        tl.set_verbosity_error()
        tl.disable_progress_bar()
        from huggingface_hub.utils import logging as hl

        hl.set_verbosity_error()
    except Exception:  # noqa: BLE001
        pass


def main(argv=None):
    _quiet_libraries()
    args = build().parse_args(argv)
    try:
        args.fn(args)
    except ValueError as e:
        raise SystemExit(f"error: {e}") from None
