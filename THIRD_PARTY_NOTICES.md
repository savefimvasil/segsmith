# Third-party notices

segsmith's own code is MIT licensed (see `LICENSE`). It includes, or downloads at run time, the parts below.
**No model weights are included in this repository or in the package.** They are downloaded on first use
from the Hugging Face repositories named below, under their owners' terms, which you accept yourself.

This file describes those terms in our own words to help you find them. It is not legal advice and not a
substitute for the licence texts: read the originals, they are linked.

## Included source code

| Path | Origin | Licence |
|---|---|---|
| `src/segsmith/_vendor/moge/` (except `modules/dinov2/`) | [MoGe](https://github.com/microsoft/MoGe) by Microsoft, commit 74fbce0, trimmed to inference | MIT, Copyright (c) Microsoft Corporation (`src/segsmith/_vendor/moge/LICENSE`) |
| `src/segsmith/_vendor/moge/modules/dinov2/` | [DINOv2](https://github.com/facebookresearch/dinov2) by Meta Platforms, Inc., as shipped inside MoGe | Apache License 2.0 (per-file headers kept; text at https://www.apache.org/licenses/LICENSE-2.0) |
| `src/segsmith/ade20k.py` | ADE20K-150 class names (a list of words, in the order the OneFormer ADE20K checkpoint predicts them) | names only, no data |

Changes to the MoGe files: training, ONNX, sparse and refiner code removed; the `utils3d` dependency replaced
by a small depth/intrinsics recovery in `model.py`. The network code itself is unchanged; the recovered focal
length and depth shift come from our own implementation of the same method and may differ slightly from
upstream's.

## Models downloaded at run time (not redistributed)

| Model | Source | Licence | What you must do |
|---|---|---|---|
| SAM 3 | [facebook/sam3](https://huggingface.co/facebook/sam3) (Meta), gated | [SAM License](https://github.com/facebookresearch/sam3/blob/main/LICENSE) (last updated November 19, 2025 when we read it) | Request access on the Hugging Face page (you share your contact details with Meta and agree to the licence) and log in with your own token. Read the licence. In our words, among other terms: use must comply with applicable law and with trade controls, and the materials may not be used for activities subject to ITAR or for end uses prohibited by trade controls, "including those related to military or warfare purposes, nuclear industries or applications, espionage, or the development or use of guns or illegal weapons"; you may not reverse engineer the materials or encourage others to; if you publish research done with the SAM materials you must acknowledge their use; if you pass the SAM materials on, it must be under the same licence with a copy of it; Meta may change the licence. |
| OneFormer Swin-T ADE20K | [shi-labs/oneformer_ade20k_swin_tiny](https://huggingface.co/shi-labs/oneformer_ade20k_swin_tiny) | The weights are tagged MIT on Hugging Face. They were trained on [ADE20K](https://ade20k.csail.mit.edu/) (listed there as `scene_parse_150`), whose [terms of use](https://ade20k.csail.mit.edu/terms/) make the images available for non-commercial research and educational purposes; the terms do not mention models trained on the data. | Decide for yourself whether your use is compatible. `--no-cross-check` runs custom classes without OneFormer (the room preset needs it). |
| MoGe-2 ViT-B (normals) | [Ruicheng/moge-2-vitb-normal](https://huggingface.co/Ruicheng/moge-2-vitb-normal), the checkpoint the [MoGe repository](https://github.com/microsoft/MoGe) points to | Tagged MIT on Hugging Face; the MoGe code is [MIT](https://github.com/microsoft/MoGe/blob/main/LICENSE) with Apache-2.0 DINOv2 parts | - |

## Python dependencies (installed by pip, not included)

PyTorch and torchvision (BSD-3-Clause), Hugging Face Transformers and huggingface_hub (Apache-2.0),
NumPy and SciPy (BSD-3-Clause), Pillow (MIT-CMU), OpenCV (Apache-2.0), tqdm (MPL-2.0 / MIT), PyYAML (MIT).

## Example photos

The photos in `docs/media/` are CC0 / public domain; sources are listed in `docs/media/CREDITS.md`.
