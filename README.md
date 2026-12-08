<div align="center">

# segsmith

**Label folders of photos on your own machine with text prompts.**

SAM 3 finds what you name, OneFormer double-checks it, and you get masks ready for training:
PNG, COCO, YOLO and Label Studio. Your photos and labels never leave your computer.

[![License: MIT](https://img.shields.io/badge/license-MIT-blue.svg)](LICENSE)
[![Python 3.10+](https://img.shields.io/badge/python-3.10%2B-blue.svg)](https://www.python.org/)
[![CI](https://github.com/savefimvasil/segsmith/actions/workflows/ci.yml/badge.svg)](https://github.com/savefimvasil/segsmith/actions/workflows/ci.yml)
[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/savefimvasil/segsmith/blob/main/notebooks/quickstart.ipynb)

<img src="docs/media/hero.gif" width="900" alt="A living room photo; masks for floor, wall, ceiling, sofa, rug, lamp, TV and other classes fade in one by one">

</div>

## Quickstart

```bash
pip install git+https://github.com/savefimvasil/segsmith
hf auth login        # once: SAM 3 is gated, get access first (see below)
segsmith label ./photos --out ./labels --classes "sofa, rug, lamp, plant"
```

You get one class-index PNG, one overlay and the instances per photo in `./labels`, plus `coco.json` for the
whole set. Run the same command again after a crash or Ctrl-C and it carries on where it stopped.

**Before the first run**

1. **Python 3.10 or newer**, and room for the models: the first run downloads about 4 GB (SAM 3 3.4 GB,
   MoGe-2 0.4 GB, OneFormer 0.2 GB) into the Hugging Face cache.
2. **SAM 3 access.** Open [huggingface.co/facebook/sam3](https://huggingface.co/facebook/sam3), log in, fill in
   the access form and accept Meta's SAM License. Meta grants access; it can take a while. Then make a *Read*
   token and run `hf auth login`. `segsmith check` tells you whether access works, without labelling anything.
3. **A GPU helps**: NVIDIA (CUDA) or Apple Silicon. A CPU works but is slow ([Speed](#speed)). On Windows, `pip`
   installs a CPU-only PyTorch by default: install the CUDA build from [pytorch.org](https://pytorch.org/get-started/locally/) first.
   If an install from the PyTorch index fails on Python 3.10, upgrade pip first (`python -m pip install -U pip`).

No GPU at hand? Try the [Colab notebook](https://colab.research.google.com/github/savefimvasil/segsmith/blob/main/notebooks/quickstart.ipynb).

<img src="docs/media/terminal.gif" width="800" alt="Terminal: segsmith label runs over 10 photos with a progress bar and prints a summary">

## Features

- **Any classes, in plain words.** `--classes "sofa|couch, rug, lamp"` or a YAML file with prompts, synonyms and
  per-class thresholds. SAM 3's concept prompts do the segmentation.
- **Two models must agree.** Classes that exist in ADE20K (150 everyday classes, matched by name) are checked
  against OneFormer; where the two models disagree the pixel becomes *ignore* instead of a confident mistake.
- **A room preset** with a strict "main wall" convention: floor, wall, ceiling, other.
- **Made for folders, not single photos.** Models are loaded once, one photo is in memory at a time, a broken
  file is logged and skipped, and a stopped run resumes: every output file is written whole or not at all.
  CUDA, Apple Silicon (MPS) and CPU; `--half` halves the model memory on GPUs.
- **Review the worst first.** Every photo gets a confidence score; `segsmith review` opens a local page sorted
  least-confident first, where you accept, reject or fix with the keyboard and add missed objects with one click.
- **Measure surfaces.** `--depth` adds MoGe-2 metric depth and normals, and an estimate of the visible area of
  every class in m² and ft².
- **Clean the input.** `segsmith clean` moves duplicates, black-and-white, tiny and graphic images (and anything
  that leaks from your eval set) into `_rejected/`. It never deletes and never overwrites.
- **Standard outputs:** class-index PNG, instance masks, COCO with RLE masks, YOLO segmentation,
  Label Studio pre-annotations, contact sheets.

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
| 2 | floor | floor, including rugs and wall-to-wall carpet |
| 3 | wall | **main walls only** |
| 4 | ceiling | ceiling |

The **main wall** convention: a wall is the room's own wall surface. Doors, wardrobes, cabinets, windows and
curtains are never wall, even when they sit flush in one: they end up *other* or *ignore*, like kitchen units,
tub fronts and furniture. A wall pixel also needs an upright surface (MoGe-2 normals) and must belong to a
piece of at least 1.5 % of the frame, so reveals, fascias, slivers and the sides of things end up *ignore*.

Floor is asked for as "floor", "rug" and "carpet", because SAM 3 often does not call a fitted carpet "floor".

<img src="docs/media/rooms-grid.gif" width="900" alt="Nine different rooms with floor, wall and ceiling overlays">

### Surface areas

```bash
segsmith label ./photos --out ./labels --depth
```

<img src="docs/media/surface-areas.gif" width="900" alt="An open-plan kitchen: floor, wall and ceiling light up with their area in square metres">

Each pixel is back-projected with MoGe-2's metric depth and camera intrinsics; its footprint is corrected for
the surface's tilt using MoGe-2's normals. The sum over a class is its **visible** area, written to
`manifest.jsonl` (`area_m2`, `area_ft2`) and shown in the overlay legend for stuff classes. Depth, normals and
intrinsics are saved to `depth/<photo>.npz`. Read the [limits](#limitations) before you trust a number.

### Review the least confident photos

```bash
segsmith review ./labels         # opens http://127.0.0.1:8765, nothing leaves your machine
```

<img src="docs/media/review.gif" width="900" alt="The review page: photos sorted worst first; accepting one, changing an object's class and marking a region ignore with the keyboard">

| key | action |
|---|---|
| `A` / `R` | accept / reject, go to the next photo |
| `←` `→` | previous / next |
| click | select an object (or a connected region); `Esc` clears the selection |
| `1`–`9`, `0`, `X` | give the selection that class / background / ignore |
| `Shift`+click | add a missed object at that point (SAM 3 point prompt, active class) |
| `O`, `U` | overlay on/off, undo all edits of the photo |

Edits are written straight to the label files; the first edit of a photo keeps the original files in `orig/`,
and `U` brings them back. A region you give a class becomes an instance, so it is in the exports too. The
review status goes into `manifest.jsonl`, the exports are rebuilt when you stop the server (Ctrl-C), and
rejected photos are left out of them. The confidence score is
`(1 - ignore share) × (1 - disagreement share) × mean SAM 3 score` (area-weighted); the summary after each run
tells you how many photos fall under `--review-below` (0.6).

### Clean a folder first

```bash
segsmith clean ./photos --holdout ./eval-photos --dry-run    # see what would move
segsmith clean ./photos --holdout ./eval-photos              # move it into ./photos/_rejected/<reason>/
```

It moves out duplicates (perceptual hash; the largest copy is kept), black-and-white photos, tiny images,
screenshots and drawings (mostly flat colour), files that do not open, and near-copies of your holdout photos.
`--rooms-only` also drops photos where OneFormer sees no floor and wall, or mostly outdoors or people. Sepia or toned prints and renders
(CGI) are not detected. Reasons are in `_rejected/report.jsonl`; `segsmith label` skips folders that start
with `_`.

## Output formats

```
labels/
  classes.json            index table, prompts, thresholds, ADE20K mapping, models used
  labels/<photo>.png      8-bit class index per pixel (0 ignore, 1 background/other, 2.. your classes)
  instances/<photo>.png   16-bit instance id per pixel (0 = none)
  instances/<photo>.json  the instances: class, SAM 3 score, area, bbox, COCO RLE mask
  overlays/<photo>.jpg    colour overlay with legend, for eyeballing
  depth/<photo>.npz       with --depth: depth (m), normals, intrinsics
  manifest.jsonl          one line per finished photo: size, class shares, instance counts, confidence, timings, areas
  coco.json               COCO instances, RLE masks
  yolo/                   with --yolo: labels/ (polygons), images/ (links to your photos), data.yaml
  labelstudio/            with --label-studio: tasks.json pre-annotations + config.xml
  sheets/                 with --sheets: contact sheets of the overlays
  orig/                   label files as they were before you edited them in review
  errors.jsonl, summary.json
```

`<photo>` is the file's path below the photo folder with `/` written as `__` and the extension dropped
(`kitchen/a.jpg` → `kitchen__a`), so the same file name in two subfolders is two photos.

The PNGs are stored at `--label-size`: 1024 px on the long side by default, never larger than the photo,
`full` for the photo's own size. **The exports are in the photo's own coordinates** whatever the label size:
`coco.json` has `width`/`height` and masks at the photo's size, YOLO and Label Studio use fractions.
`segsmith export ./labels --format coco,yolo,labelstudio` rebuilds them, e.g. after review.

```python
from pycocotools.coco import COCO

coco = COCO("labels/coco.json")
ann = coco.loadAnns(coco.getAnnIds())[0]
mask = coco.annToMask(ann)       # same size as the photo; file_name is its path below the photo folder
```

- **YOLO (Ultralytics):** `yolo segment train data=labels/yolo/data.yaml model=yolo11n-seg.pt`. `train` and
  `val` both point at `images/`: split it before you train for real. Each connected piece of a mask is one
  polygon line, and a hole stays a hole (the outline is joined to it by a zero-width cut, as YOLO polygons
  cannot have holes). `images/` links to your photos where they are now; `segsmith export` rebuilds the links.
- **Label Studio:** paste `labelstudio/config.xml` as the labelling interface and import `labelstudio/tasks.json`.
  The tasks point at your photos through Label Studio's local file serving: start it with
  `LABEL_STUDIO_LOCAL_FILES_SERVING_ENABLED=true` and `LABEL_STUDIO_LOCAL_FILES_DOCUMENT_ROOT=` the folder that
  *contains* your photo folder, and add the photo folder as a *Local files* source storage.
- **CVAT:** `coco.json` is plain COCO with RLE masks, which CVAT lists as "COCO 1.0". We have not tested the
  import ourselves.
- **Semantic segmentation:** `labels/<photo>.png` is at the label size; resize it to the photo with
  nearest-neighbour, or label with `--label-size full`.

Photos with an EXIF rotation are labelled upright, the way viewers show them. OpenCV, Ultralytics and browsers
rotate them too; `PIL.Image.open` does not (use `ImageOps.exif_transpose`).

`classes.json`, `manifest.jsonl` and `errors.jsonl` contain the full paths of your photos. Remove them, or
edit the paths, before you publish an output folder.

## Speed

Measured on the same 10 room photos (about 1024 px), models already downloaded, one run at a time, on an
Apple M4 with 16 GB. Runs vary by about ±10 %.

| device | job | s / photo | 1000 photos | peak memory |
|---|---|---|---|---|
| MPS | room preset (SAM 3 + OneFormer + MoGe-2) | 7.6 | ~2.1 h | 9.2 GB |
| MPS, `--half` | room preset | 6.9 | ~1.9 h | 6.1 GB |
| MPS | 6 custom classes (SAM 3 + OneFormer) | 6.2 | ~1.7 h | 8.6 GB |
| MPS, `--half` | 6 custom classes | 4.5 | ~1.2 h | 4.9 GB |
| CPU only (3 photos) | room preset | 34 | ~10 h | 5.6 GB |

Peak memory is the process's peak footprint (unified memory: RAM and GPU together). SAM 3 takes most of the
time (one pass for the image, then a light pass per prompt), so time grows slowly with the number of prompts.

**`--half`** runs SAM 3 and OneFormer in half precision (float16; MoGe-2 stays in full precision). What it
did on the photos above, against full precision:

- **Memory:** 3 to 3.7 GB less. The GPU's part of the peak went from 8.4 to 4.5 GB (room preset) and from
  8.0 to 3.3 GB (custom classes), so an 8 GB card should have room; we could only measure this on a Mac.
- **Room preset:** the same label on 99.9 % of the pixels, per-class IoU 0.998 or better (0.991 for *ignore*),
  the same 64 instances. About 10 % faster, which is inside the run-to-run noise.
- **Custom classes:** the same label on 98.9 % of the pixels and about 30 % faster. Nine photos changed by
  less than 1 %; on the tenth a detection close to the threshold went the other way and a tenth of that photo
  turned from *background* into *ignore*.

The labels are close but not identical, so `--half` is off by default. Turn it on when memory is tight.

**We have no CUDA numbers.** The code paths for NVIDIA GPUs, including `--half`, are the standard PyTorch
ones but were not run by us; neither was Windows. Reports and numbers are welcome.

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

segsmith's code is MIT. **It does not include any model weights**: on first use they are downloaded from the
repositories below, under their owners' terms, which you accept yourself. What follows is our reading, to help
you find the terms; it is not legal advice. Read the originals. More in
[THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md).

- **SAM 3** ([facebook/sam3](https://huggingface.co/facebook/sam3)), Meta, under the
  [SAM License](https://github.com/facebookresearch/sam3/blob/main/LICENSE). You request access on Hugging Face
  and use your own token. Among its terms: use must comply with the law and with trade controls, and the
  materials may not be used for activities subject to ITAR or for end uses that trade controls prohibit, where
  the licence names military or warfare purposes, nuclear industries or applications, espionage, and the
  development or use of guns or illegal weapons; no reverse engineering; research you publish with the SAM
  materials must acknowledge them; passing the SAM materials on is allowed only under the same licence.
- **MoGe-2** ([Ruicheng/moge-2-vitb-normal](https://huggingface.co/Ruicheng/moge-2-vitb-normal), the checkpoint
  the [MoGe repository](https://github.com/microsoft/MoGe) points to): tagged MIT. segsmith includes a trimmed
  copy of MoGe's inference code (MIT, Microsoft; its DINOv2 parts are Apache-2.0, Meta) in
  `src/segsmith/_vendor/moge`.
- **OneFormer ADE20K** ([shi-labs/oneformer_ade20k_swin_tiny](https://huggingface.co/shi-labs/oneformer_ade20k_swin_tiny)):
  the weights are tagged MIT. They were trained on ADE20K, whose
  [terms of use](https://ade20k.csail.mit.edu/terms/) offer the images for non-commercial research and
  educational purposes and say nothing about trained models. Whether that matters for your use is your call;
  `--no-cross-check` runs custom classes without OneFormer (the room preset needs it).

The labels are model outputs. Check them before you rely on them, and check that the terms above and the
rights in your photos allow what you plan to do with them.

## Limitations

- **Pseudo-labels, not ground truth.** Expect mistakes on unusual objects, reflections, glass, clutter, and
  classes SAM 3 reads differently from you (for example, "door" also finds cabinet doors). Use the review page.
- **Strict by design:** the cross-check turns disagreement into *ignore*. That costs coverage (10–15 % of the
  pixels on our sample rooms) but keeps wrong labels out. Train with ignore as "don't care".
- **ADE20K matching is by name.** "lamp" also accepts ADE20K's light, chandelier and sconce; check
  `segsmith classes` and override `ade20k:` in YAML when the mapping is not what you mean.
- **Areas are estimates.** A single photo has no true scale: MoGe-2 predicts metric depth, and its scale error
  (often several percent, sometimes much more for unusual lenses, close-ups or photos of photos) is **squared**
  in an area. Only visible surface is counted: whatever furniture hides is missing, and surfaces seen almost
  edge-on are capped. We have not validated the areas against measured rooms; treat them as a rough guide.
- **Tested small.** We have run it on tens of photos on an Apple M4, not on thousands, and not on CUDA or
  Windows (see [Speed](#speed)).
- **Memory:** about 9.2 GB in full precision on a Mac, about 6.1 GB with `--half`.
  `--label-size full` on very large photos needs more.
- **File types:** JPEG, PNG, WebP, BMP, TIFF and AVIF. HEIC/HEIF photos (iPhone) need
  `pip install pillow-heif`; without it they are skipped with a notice. RAW files are not read.
- `clean` heuristics are simple: it will miss some screenshots, sepia prints and all photo-realistic renders.

## FAQ

**Does anything leave my machine?** No photos or labels. The only network use is the model download from
Hugging Face on the first run. The review page is served on 127.0.0.1 and answers only to your own browser.

**Can I use it offline?** Yes, after the first download. To use copies of the official weights kept elsewhere,
point `--sam3-model`, `--oneformer-model`, `--moge-model` (or the `SEGSMITH_SAM3_MODEL`,
`SEGSMITH_ONEFORMER_MODEL`, `SEGSMITH_MOGE_MODEL` environment variables) at the folders.

**"SAM 3 weights are gated"?** Request access on [huggingface.co/facebook/sam3](https://huggingface.co/facebook/sam3)
with the same account, wait until it is granted, then `hf auth login`.

**It stopped with "out of memory".** Try `--half`, close other programs that use the GPU, or use a smaller
`--label-size`. `--device cpu` always works, slowly.

**Can I label things that aren't in rooms?** Yes. The room preset is one example; custom classes work on any
photo. Classes without an ADE20K counterpart run on SAM 3 alone.

**Why are some pixels hatched/ignored?** The models disagreed there. Ignore pixels are meant to be excluded
from training losses; or fix them in `segsmith review`.

**Can I change the output resolution?** `--label-size 512` for smaller masks, `--label-size full` for the
photo's own size (more memory per photo). The exports are in photo coordinates either way.

**I moved my photos.** Label them again from the new place with the same `--out`: finished photos are not
redone, and review and the exports find them again.

## Contributing

Issues and pull requests are welcome; see [CONTRIBUTING.md](CONTRIBUTING.md). Unit tests run on CPU in seconds
with no model downloads: `pip install -e ".[dev]" && pytest`.

## License

MIT for segsmith's own code; see [LICENSE](LICENSE). Models are under their own licences (above), and the
example photos in `docs/media` are CC0 ([credits](docs/media/CREDITS.md)).
