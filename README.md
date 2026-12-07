<div align="center">

# segsmith

**Label thousands of photos locally with text prompts. No cloud, no API keys.**

SAM 3 finds what you name, OneFormer double-checks it, and you get masks ready for training:
PNG, COCO, YOLO and Label Studio.

[![License: MIT](https://img.shields.io/badge/license-MIT-blue.svg)](LICENSE)
[![Python 3.10+](https://img.shields.io/badge/python-3.10%2B-blue.svg)](https://www.python.org/)
[![CI](https://github.com/savefimvasil/segsmith/actions/workflows/ci.yml/badge.svg)](https://github.com/savefimvasil/segsmith/actions/workflows/ci.yml)
[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/savefimvasil/segsmith/blob/main/notebooks/quickstart.ipynb)

<img src="docs/media/hero.gif" width="900" alt="A living room photo; masks for floor, wall, ceiling, sofa, rug, lamp, TV and other classes fade in one by one">

</div>

## Quickstart

```bash
pip install git+https://github.com/savefimvasil/segsmith
hf auth login        # once: SAM 3 is gated, accept its licence first (see below)
segsmith label ./photos --out ./labels --classes "sofa, rug, lamp, plant"
```

That's it: one mask PNG, one overlay and the instances per photo in `./labels`, plus `coco.json` for the whole set.
Run the same command again after a crash or Ctrl-C and it carries on where it stopped.

**First time only:** open [huggingface.co/facebook/sam3](https://huggingface.co/facebook/sam3), log in and accept
Meta's SAM License, then `hf auth login` with a *Read* token. `segsmith check` tells you if access works.
No GPU at hand? Try the [Colab notebook](https://colab.research.google.com/github/savefimvasil/segsmith/blob/main/notebooks/quickstart.ipynb).

<img src="docs/media/terminal.gif" width="800" alt="Terminal: segsmith label runs over 10 photos with a progress bar and prints a summary">

## Features

- **Any classes, in plain words.** `--classes "sofa|couch, rug, lamp"` or a YAML file with prompts, synonyms and
  per-class thresholds. SAM 3's concept prompts do the segmentation.
- **Two models must agree.** Classes that exist in ADE20K (150 everyday classes, matched by name) are checked
  against OneFormer; where the two models disagree the pixel becomes *ignore* instead of a confident mistake.
- **A room preset** with a strict "main wall" convention: floor, wall, ceiling, other.
- **Built for big folders.** 1000+ photos, models loaded once, one photo in memory at a time, resumable,
  a broken file is logged and skipped, progress bar with ETA. CUDA, Apple Silicon (MPS) and CPU.
- **Review the worst first.** Every photo gets a confidence score; `segsmith review` opens a local page sorted
  least-confident first, where you accept, reject or fix with the keyboard and add missed objects with one click.
- **Measure surfaces.** `--depth` adds MoGe-2 metric depth and normals, and the visible area of every class in m²
  and ft².
- **Clean the input.** `segsmith clean` moves duplicates, black-and-white, tiny and graphic images (and anything
  that leaks from your eval set) into `_rejected/`. It never deletes.
- **Standard outputs:** class-index PNG, instance masks, COCO with RLE masks (CVAT imports it as COCO 1.0),
  YOLO segmentation, Label Studio pre-annotations, contact sheets.

## Examples

### Your own classes

```bash
segsmith label ./photos --out ./labels --classes "sofa|couch, rug, lamp, plant, window, door" --yolo
segsmith classes --classes "sofa|couch, rug, lamp"     # how classes resolve, without running anything
```

`|` adds synonyms (each one is a SAM 3 prompt). They matter: SAM 3 reads words literally, so a wall-to-wall
carpet may not be "floor" to it, while `floor|carpet` finds it. For more control use a YAML file, see
[`examples/classes.yaml`](examples/classes.yaml):

```yaml
threshold: 0.4
classes:
  - name: sofa
    prompts: [sofa, couch]
  - name: rug
    prompts: [rug, carpet]
  - name: power socket          # not in ADE20K: SAM 3 alone
    prompts: [power socket, electrical outlet]
    threshold: 0.5
```

```bash
segsmith label ./photos --out ./labels --config classes.yaml
```

<img src="docs/media/custom-classes.gif" width="900" alt="The same room labelled with the room preset and with sofa, rug, lamp, plant">

### Room preset

```bash
segsmith label ./photos --out ./labels              # --preset room is the default
```

| index | class | meaning |
|---|---|---|
| 0 | ignore | the models disagree, or a wall piece failed the main-wall checks |
| 1 | other | everything that is not floor, main wall or ceiling |
| 2 | floor | floor, including rugs and carpets |
| 3 | wall | **main walls only** |
| 4 | ceiling | ceiling |

The **main wall** convention: a wall is the room's own wall surface. Doors, wardrobes, cabinets, windows and
curtains are *other* even when they sit flush in a wall; so are kitchen units, tub fronts and furniture. A wall
pixel also needs an upright surface (MoGe-2 normals) and must belong to a piece of at least 1.5 % of the frame,
so reveals, fascias, slivers and the sides of things end up *ignore*.

<img src="docs/media/rooms-grid.gif" width="900" alt="Nine different rooms with floor, wall and ceiling overlays">

### Surface areas

```bash
segsmith label ./photos --out ./labels --depth
```

<img src="docs/media/surface-areas.gif" width="900" alt="An open-plan kitchen: floor, wall and ceiling light up with their area in square metres">

Each pixel is back-projected with MoGe-2's metric depth and camera intrinsics; its footprint is corrected for
the surface's tilt using MoGe-2's normals. The sum over a class is its **visible** area, written to
`manifest.jsonl` (`area_m2`, `area_ft2`) and shown in the overlay legend for stuff classes. Depth, normals and
intrinsics are saved to `depth/<photo>.npz`. Read the limits below before you trust a number.

### Review the least confident photos

```bash
segsmith review ./labels         # opens http://127.0.0.1:8765, nothing leaves your machine
```

<img src="docs/media/review.gif" width="900" alt="The review page: photos sorted worst first; accepting one, changing an object's class and marking a region ignore with the keyboard">

| key | action |
|---|---|
| `A` / `R` | accept / reject, go to the next photo |
| `←` `→` | previous / next |
| click | select an object (or a connected region) |
| `1`–`9`, `0`, `X` | give the selection that class / background / ignore |
| `Shift`+click | add a missed object at that point (SAM 3 point prompt, active class) |
| `O`, `U` | overlay on/off, undo all edits of the photo |

Edits are written straight to the label files (the first edit keeps a `*.orig` copy), the review status goes
into `manifest.jsonl`, and the exports are rebuilt when you stop the server. Rejected photos are left out of
the exports. The confidence score is `(1 - ignore share) × (1 - disagreement share) × mean SAM 3 score`
(area-weighted); the summary after each run tells you how many photos fall under `--review-below` (0.6).

### Clean a folder first

```bash
segsmith clean ./photos --holdout ./eval-photos --dry-run    # see what would move
segsmith clean ./photos --holdout ./eval-photos              # move it into ./photos/_rejected/<reason>/
```

Duplicates (perceptual hash, the largest copy is kept), black-and-white and sepia, tiny images, screenshots and
drawings (mostly flat colour), and near-copies of your holdout photos. `--rooms-only` also drops photos where
OneFormer sees no floor and wall. Renders (CGI) are not detected. Reasons are in `_rejected/report.jsonl`;
`segsmith label` skips folders that start with `_`.

## Output formats

```
labels/
  classes.json            index table, prompts, thresholds, ADE20K mapping, models used
  labels/<photo>.png      8-bit class index per pixel (0 ignore, 1 background/other, 2.. your classes)
  instances/<photo>.png   16-bit instance id per pixel (0 = none)
  instances/<photo>.json  the instances: class, SAM 3 score, area, bbox, COCO RLE mask
  overlays/<photo>.jpg    colour overlay with legend, for eyeballing
  depth/<photo>.npz       with --depth: depth (m), normals, intrinsics
  manifest.jsonl          one line per photo: size, class shares, instance counts, confidence, timings, areas
  coco.json               COCO instances with RLE masks (also "COCO 1.0" in CVAT)
  yolo/                   with --yolo: YOLO segmentation polygons + data.yaml
  labelstudio/            with --label-studio: tasks.json pre-annotations + config.xml
  sheets/                 with --sheets: contact sheets of the overlays
  errors.jsonl, summary.json
```

Masks are made at `--label-size` (default 1024 px on the long side; `full` = the photo's own size). COCO `width`
and `height` are the mask size; the photo's own size is in `original_width` / `original_height`.
`segsmith export ./labels --format coco,yolo,labelstudio` rebuilds the exports, e.g. after review.

## Speed

Measured on 30 room photos (about 1024 px), models already downloaded, one run at a time:

| device | job | s / photo | 1000 photos | peak memory |
|---|---|---|---|---|
| Apple M4, 16 GB (MPS) | room preset (SAM 3 + OneFormer + MoGe-2) | 6.5 | ~1.8 h | 9.3 GB unified |
| Apple M4, 16 GB (MPS) | 6 custom classes (SAM 3 + OneFormer) | 4.7 | ~1.3 h | 7.8 GB unified |
| Apple M4, 16 GB (CPU only, 3 photos) | room preset | 23.6 | ~6.6 h | 5.9 GB RAM |

SAM 3 takes most of the time (one pass for the image, then a light pass per prompt), so time grows slowly
with the number of prompts. No CUDA numbers yet: contributions welcome.

## How it works

```mermaid
flowchart LR
    P[photo] --> S["SAM 3<br/>one text prompt per class / synonym<br/>→ instances + scores"]
    P --> O["OneFormer ADE20K<br/>(classes that map to ADE20K)"]
    P --> M["MoGe-2<br/>normals, depth<br/>(room preset, --depth)"]
    S --> X{"merge"}
    O --> X
    M --> X
    X --> L["class PNG · instances · COCO / YOLO / Label Studio<br/>confidence · areas"]
```

1. A SAM 3 instance counts for its class when its score is at least the class threshold (default 0.4).
2. **Cross-check:** a class with ADE20K counterparts keeps a pixel only where OneFormer's top class is one of
   them. If SAM 3 says it and OneFormer does not, the class cannot claim the pixel.
3. **Overlaps:** things beat stuff (a sofa in front of a wall is sofa); otherwise the higher score wins; two
   claims within `--tie-margin` (0.02) become *ignore*.
4. **Unclaimed pixels** are *background*, unless a class was rejected there by the cross-check or OneFormer
   sees one of your classes there that SAM 3 missed: then *ignore*.
5. Instances are clipped to their class in the final map, made non-overlapping (best score first), and tiny
   pieces dropped.

The room preset uses its own rule (above): agree-only floor / wall / ceiling, the main-wall checks, and *other*
only where neither model sees a room surface. `--no-cross-check` turns OneFormer off for custom classes.

## Model licences

segsmith's code is MIT. **It does not include any model weights**: on first use they are downloaded from
the official repositories, under their owners' terms, which you accept yourself. Details in
[THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md).

- **SAM 3** ([facebook/sam3](https://huggingface.co/facebook/sam3)), Meta, under the
  [SAM License](https://github.com/facebookresearch/sam3/blob/main/LICENSE). You must accept it on Hugging Face
  and use your own token. Read it in full; among other things it prohibits use for military, warfare, weapons,
  nuclear or espionage purposes and reverse engineering, and asks that research publications using SAM
  materials acknowledge them.
- **MoGe-2** ([Ruicheng/moge-2-vitb-normal](https://huggingface.co/Ruicheng/moge-2-vitb-normal)), Microsoft,
  MIT; its DINOv2 backbone parts are Apache-2.0. segsmith includes a trimmed copy of MoGe's inference code
  (MIT, `src/segsmith/_vendor/moge`).
- **OneFormer ADE20K** ([shi-labs/oneformer_ade20k_swin_tiny](https://huggingface.co/shi-labs/oneformer_ade20k_swin_tiny)):
  the weights are tagged MIT, but they were trained on ADE20K, whose images are provided for non-commercial
  research and educational use. Whether that matters for your use is your call; `--no-cross-check` runs
  custom classes without OneFormer (the room preset needs it).

The labels you produce are yours, but they are model outputs: check them before you rely on them.

## Limitations

- **Pseudo-labels, not ground truth.** Expect mistakes on unusual objects, reflections, glass, clutter, and
  classes SAM 3 reads differently from you (for example, "door" also finds cabinet doors). Use the review page.
- **The room preset prompts for "floor" and "rug"** (the recipe it was validated with), so wall-to-wall carpet
  can end up *ignore*; fix those photos in review (`1`, then Shift+click the carpet) or use custom classes with
  `floor|carpet`.
- **Strict by design:** the cross-check turns disagreement into *ignore*. That costs coverage (about 10 % of
  pixels on typical room photos) but keeps wrong labels out. Train with ignore as "don't care".
- **ADE20K matching is by name.** "lamp" also accepts ADE20K's light, chandelier and sconce; check
  `segsmith classes` and override `ade20k:` in YAML when the mapping is not what you mean.
- **Areas are estimates.** A single photo has no true scale: MoGe-2 predicts metric depth, and its scale error
  (often several percent, sometimes much more for unusual lenses, close-ups or photos of photos) is **squared**
  in an area. Only visible surface is counted: whatever furniture hides is missing, and surfaces seen almost
  edge-on are capped. We have not validated the areas against measured rooms; treat them as a rough guide.
- **Memory:** SAM 3 runs in full precision; plan on ~8–10 GB (unified memory on Macs, VRAM + RAM on GPUs).
- `clean` heuristics are simple: it will miss some screenshots and all photo-realistic renders.

## FAQ

**Does anything leave my machine?** Only the model downloads from Hugging Face on first run. Photos, labels
and the review page stay local.

**Can I use it offline?** Yes, after the first download (or point `--sam3-model`, `--oneformer-model`,
`--moge-model`, or the `SEGSMITH_SAM3_MODEL` etc. environment variables, at local copies of the official weights).

**"SAM 3 weights are gated"?** Accept the licence on [huggingface.co/facebook/sam3](https://huggingface.co/facebook/sam3)
with the same account, then `hf auth login`. Approval can take a while.

**Can I label things that aren't in rooms?** Yes. The room preset is one example; custom classes work on any
photo. Classes without an ADE20K counterpart run on SAM 3 alone.

**Why are some pixels hatched/ignored?** The models disagreed there. Ignore pixels are meant to be excluded
from training losses; or fix them in `segsmith review`.

**Can I change the output resolution?** `--label-size 512` for smaller masks, `--label-size full` for the
photo's own size (more memory per photo).

## Contributing

Issues and pull requests are welcome; see [CONTRIBUTING.md](CONTRIBUTING.md). Unit tests run on CPU in seconds
with no model downloads: `pip install -e ".[dev]" && pytest`.

## License

MIT for segsmith's own code; see [LICENSE](LICENSE). Models are under their own licences (above), and the
example photos in `docs/media` are CC0 ([credits](docs/media/CREDITS.md)).
