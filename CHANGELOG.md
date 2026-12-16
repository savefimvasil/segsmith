# Changelog

All notable changes to this project are documented here. The format follows
[Keep a Changelog](https://keepachangelog.com/en/1.1.0/) and the project uses [Semantic Versioning](https://semver.org/).

## [0.1.1] - 2026-12-16

First release on PyPI (0.1.0 was tagged on GitHub only).

### Changed
- Install with `pip install segsmith` (or `pipx install segsmith` / `uv tool install segsmith`); the README,
  CONTRIBUTING and the Colab notebook install from PyPI.

### Added
- Release workflow: pushing a `v*` tag runs the tests, builds the sdist and wheel, checks the wheel holds the
  vendored MoGe code and the review page, and publishes to PyPI with trusted publishing.

## [0.1.0] - 2026-12-15

### Fixed
- YOLO export: where symlinks are not allowed (Windows by default), `yolo/images` holds hard links, and a
  rebuild left the hard link of a photo rejected in review without its label file, so Ultralytics trained on
  it as background. Hard links to the photos are now cleared too; your own copies stay. Thanks @lehuuchinh (#1).

### Changed
- Overlays: classes are drawn with smooth, anti-aliased fills and thin outlines; *ignore* is the photo greyed
  out with fine hairlines instead of a coarse hatch (the review page draws it the same way). New class palette:
  any two of its 16 colours are clearly different (no more blue next to indigo).
- README shortened; output formats, the room preset's rules, review, clean, speed details and the FAQ moved to
  `docs/`. README media re-rendered from the current code as animated WebP.
- Masks: a size rule now runs after the cross-check. A piece of a surface class (stuff, or background) smaller
  than 0.05 % of the photo becomes *ignore*; a hole of *ignore* smaller than 0.02 % that one label encloses on
  every side takes that label, unless either model saw an asked-for thing in it. Things are never dropped
  for being small. `--no-tidy` turns it off.
- Room preset: a fireplace is never wall (its surround was often painted as wall), and what SAM 3 calls a
  mirror is never floor, wall or ceiling: it becomes *ignore*.

### Added
- `segsmith label`: batch labelling with SAM 3 text prompts, OneFormer ADE20K cross-check, resumable runs
  (every file is written whole or not at all; `manifest.jsonl` lists the finished photos), progress with ETA,
  per-photo error log, CUDA / Apple MPS / CPU, `--half` for half precision on GPUs.
- Custom classes from `--classes` or a YAML `--config` (prompts, synonyms, thresholds, thing/stuff, ADE20K mapping).
- `--preset room`: floor / wall / ceiling / other with the main-wall convention; floor is prompted as
  "floor", "rug" and "carpet".
- Outputs: semantic PNG + `classes.json`, instance PNG + per-photo instance JSON, overlay JPG, `manifest.jsonl`,
  COCO (RLE, in the photos' own pixels), YOLO segmentation (holes kept, `images/` links, `data.yaml`),
  Label Studio pre-annotations, contact sheets.
- Per-photo confidence and `segsmith review`: local, keyboard-driven review page, least confident first,
  with class fixes and SAM 3 point prompts for missed objects; the originals of edited photos are kept in `orig/`.
- `--depth`: MoGe-2 depth and normals, and the visible area of every class in m² and ft².
- `segsmith clean`: moves duplicates, black-and-white, tiny and graphic images, and holdout near-duplicates
  into `_rejected/` (never deletes, never overwrites).
- `segsmith classes`, `segsmith check`, `segsmith export`.
- Reads JPEG, PNG, WebP, BMP, TIFF and AVIF, including EXIF-rotated, transparent, CMYK and 16-bit files;
  HEIC/HEIF with the optional `pillow-heif` package (`pip install "segsmith[heic]"`).
