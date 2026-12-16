# segsmith

**Label folders of photos on your own machine with text prompts.**

SAM 3 finds what you name, OneFormer double-checks it, and you get masks ready for training:
PNG, COCO, YOLO and Label Studio. Your photos and labels never leave your computer.

[![PyPI](https://img.shields.io/pypi/v/segsmith.svg)](https://pypi.org/project/segsmith/)
[![License: MIT](https://img.shields.io/badge/license-MIT-blue.svg)](LICENSE)
[![Python 3.10+](https://img.shields.io/badge/python-3.10%2B-blue.svg)](https://www.python.org/)
[![CI](https://github.com/savefimvasil/segsmith/actions/workflows/ci.yml/badge.svg)](https://github.com/savefimvasil/segsmith/actions/workflows/ci.yml)
[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/savefimvasil/segsmith/blob/main/notebooks/quickstart.ipynb)

<img src="docs/media/hero.webp" width="900" alt="A hotel living room; masks for floor, wall, ceiling, sofa, chair, table, lamp, picture and curtain fade in one by one">

</div>

## Quickstart

```bash
pip install segsmith  # or: pipx install segsmith / uv tool install segsmith
hf auth login        # once: SAM 3 is gated, get access first (see below)
segsmith label ./photos --out ./labels --classes "sofa, rug, lamp, plant"
```

Install the PyPI release as above for normal use. For the latest main from GitHub, with changes not released yet:
`pip install git+https://github.com/savefimvasil/segsmith.git`.

You get a class-index PNG, an overlay and the instances per photo, plus `coco.json` for the whole set. Run the
same command again after a crash or Ctrl-C and it carries on where it stopped.

<img src="docs/media/terminal.webp" width="800" alt="Terminal: segsmith label runs over 10 photos with a progress bar and prints a summary">

**Before the first run**

1. **Python 3.10+** and about 4 GB for the models (SAM 3 3.4 GB, MoGe-2 0.4 GB, OneFormer 0.2 GB), downloaded
   into the Hugging Face cache on the first run.
2. **SAM 3 access:** on [huggingface.co/facebook/sam3](https://huggingface.co/facebook/sam3) fill in the access
   form and accept Meta's SAM License (granting can take a while), then make a *Read* token and run
   `hf auth login`. `segsmith check` tells you whether access works.
3. **A GPU helps:** NVIDIA (CUDA) or Apple Silicon. A CPU works but is slow. On Windows install the CUDA build
   of PyTorch first ([FAQ](docs/faq.md)). No GPU at hand? Try the [Colab notebook](https://colab.research.google.com/github/savefimvasil/segsmith/blob/main/notebooks/quickstart.ipynb).

## Features

- **Any classes, in plain words**, or a YAML file with prompts, synonyms and per-class thresholds.
- **Two models must agree.** Classes that exist in ADE20K are checked against OneFormer; where the two models
  disagree the pixel becomes *ignore* instead of a confident mistake.
- **Made for folders:** models load once, a broken file is skipped, a stopped run resumes. CUDA, Apple Silicon
  and CPU; `--half` halves the model memory on GPUs.
- **Review the worst first:** every photo gets a confidence score, and `segsmith review` opens a local page,
  least confident first, to accept, reject or fix with the keyboard ([review](docs/review.md)).
- **Standard outputs:** class PNG, instance masks, COCO (RLE), YOLO segmentation, Label Studio
  ([formats](docs/outputs.md)). Plus a room preset, surface areas in m² with `--depth`, and `segsmith clean`
  for messy folders ([clean](docs/clean.md)).

## Your own classes

```bash
segsmith label ./photos --out ./labels --classes "sofa|couch, rug, lamp, plant" --yolo
segsmith classes --classes "sofa|couch, rug, lamp"     # how classes resolve, without running anything
```

`|` adds synonyms; each one is a SAM 3 prompt. SAM 3 reads words literally, so a fitted carpet may not be
"floor" to it, while `floor|carpet` finds it. For prompts, thresholds and the ADE20K mapping per class, use a
YAML file: see [`examples/classes.yaml`](examples/classes.yaml) and `--config`.

<img src="docs/media/custom-classes.webp" width="900" alt="The same lounge labelled with the room preset and with sofa, rug, lamp, plant">

**Room preset** (the default without `--classes`): floor, wall, ceiling and other, with a strict
"main wall" convention ([rules](docs/how-it-works.md#room-preset)).

<img src="docs/media/rooms-grid.webp" width="900" alt="Nine different rooms with floor, wall and ceiling overlays">

## Speed

Apple M4, 16 GB, about 1024 px photos, models downloaded ([details and `--half`](docs/speed.md)):

| job | s / photo | 1000 photos | peak memory |
|---|---|---|---|
| room preset | 6.8 | ~1.9 h | 9.4 GB |
| room preset, `--half` | 5.8 | ~1.6 h | 5.9 GB |
| 6 custom classes, `--half` | 4.5 | ~1.2 h | 4.9 GB |
| room preset, CPU only (3 photos) | 34 | ~10 h | 5.6 GB |

We have no CUDA or Windows numbers yet; reports are welcome.

## Limitations

- **Pseudo-labels, not ground truth.** Expect mistakes on unusual objects, reflections, glass, clutter, thin
  structures, and classes SAM 3 reads differently from you ("door" also finds cabinet doors). Use the review page.
- **Strict by design:** disagreement becomes *ignore*. That costs coverage (11 % of the pixels on average on our 30
  sample rooms, 2–34 % per photo) but keeps wrong labels out. Train with ignore as "don't care".
- **ADE20K matching is by name.** "lamp" also accepts light, chandelier and sconce; check `segsmith classes`.
- **Areas are estimates** from one photo: MoGe-2's scale error is squared in an area, and hidden surface is
  missing. Not validated against measured rooms ([how areas work](docs/how-it-works.md#surface-areas)).
- **Tested small:** tens of photos on an Apple M4, not thousands, not CUDA or Windows.
- **Memory:** about 9.4 GB in full precision on a Mac, 5.9 GB with `--half`.

## Model licences

segsmith's code is MIT. **It includes no model weights:** they are downloaded on first use under their owners'
terms, which you accept yourself. Our reading, not legal advice; details in
[THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md).

- **SAM 3** ([facebook/sam3](https://huggingface.co/facebook/sam3)), Meta, under the
  [SAM License](https://github.com/facebookresearch/sam3/blob/main/LICENSE): gated, you request access with your
  own account. Use must comply with the law and trade controls; no use for ITAR-controlled activities or
  prohibited end uses (the licence names military or warfare purposes, nuclear industries or applications,
  espionage, and the development or use of guns or illegal weapons); no reverse engineering; published research must acknowledge the SAM materials;
  redistribution only under the same licence.
- **MoGe-2** ([Ruicheng/moge-2-vitb-normal](https://huggingface.co/Ruicheng/moge-2-vitb-normal)): tagged MIT.
  segsmith vendors a trimmed copy of [MoGe](https://github.com/microsoft/MoGe)'s inference code (MIT; DINOv2
  parts Apache-2.0) in `src/segsmith/_vendor/moge`.
- **OneFormer ADE20K** ([shi-labs/oneformer_ade20k_swin_tiny](https://huggingface.co/shi-labs/oneformer_ade20k_swin_tiny)):
  weights tagged MIT, trained on ADE20K, whose [terms](https://ade20k.csail.mit.edu/terms/) offer the images for
  non-commercial research and education and say nothing about trained models. `--no-cross-check` runs custom
  classes without OneFormer (the room preset needs it).

The labels are model outputs: check them, and check that these terms and the rights in your photos allow
your use.

## More

[How it works](docs/how-it-works.md) · [Output formats](docs/outputs.md) · [Review](docs/review.md) ·
[Clean](docs/clean.md) · [Speed](docs/speed.md) · [FAQ](docs/faq.md) · [Changelog](CHANGELOG.md)

Issues and pull requests are welcome ([CONTRIBUTING.md](CONTRIBUTING.md)); unit tests run on CPU in seconds:
`pip install -e ".[dev]" && pytest`. MIT for segsmith's own code ([LICENSE](LICENSE)); the example photos are
credited in [docs/media/CREDITS.md](docs/media/CREDITS.md).
