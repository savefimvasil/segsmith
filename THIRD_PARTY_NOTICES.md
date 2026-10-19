# Third-party notices

segsmith's own code is MIT licensed (see `LICENSE`). It includes, or downloads at run time, the parts below.
**No model weights are included in this repository or in the package.** They are downloaded on first use
from the official Hugging Face repositories, under their owners' terms, which you accept yourself.

## Included source code

| Path | Origin | Licence |
|---|---|---|
| `src/segsmith/_vendor/moge/` (except `modules/dinov2/`) | [MoGe](https://github.com/microsoft/MoGe) by Microsoft, commit 74fbce0, trimmed to inference | MIT, Copyright (c) Microsoft Corporation (`src/segsmith/_vendor/moge/LICENSE`) |
| `src/segsmith/_vendor/moge/modules/dinov2/` | [DINOv2](https://github.com/facebookresearch/dinov2) by Meta Platforms, Inc., as shipped inside MoGe | Apache License 2.0 (per-file headers kept; text at https://www.apache.org/licenses/LICENSE-2.0) |
| `src/segsmith/ade20k.py` | ADE20K-150 class names (a list of words, in the order the OneFormer ADE20K checkpoint predicts them) | names only, no data |

Changes to the MoGe files: training, ONNX, sparse and refiner code removed; the `utils3d` dependency replaced
by a small depth/intrinsics recovery in `model.py`. Outputs of the network are identical to upstream.

## Models downloaded at run time (not redistributed)

| Model | Source | Licence | What you must do |
|---|---|---|---|
| SAM 3 | [facebook/sam3](https://huggingface.co/facebook/sam3) (Meta) | [SAM License](https://github.com/facebookresearch/sam3/blob/main/LICENSE) | Accept the licence on the Hugging Face page and log in with your own token. Read the licence: among other terms it prohibits use for military, warfare, weapons, nuclear or espionage purposes and in breach of trade controls, and reverse engineering of the materials; it asks that published research using SAM materials acknowledge them. |
| OneFormer Swin-T ADE20K | [shi-labs/oneformer_ade20k_swin_tiny](https://huggingface.co/shi-labs/oneformer_ade20k_swin_tiny) | Weights tagged MIT on Hugging Face; trained on [ADE20K](https://ade20k.csail.mit.edu/), whose images are provided for non-commercial research and educational purposes | Judge for yourself whether your use is compatible; use `--no-cross-check` to run without it (custom classes only). |
| MoGe-2 ViT-B (normals) | [Ruicheng/moge-2-vitb-normal](https://huggingface.co/Ruicheng/moge-2-vitb-normal) | MIT (the DINOv2 backbone parts are Apache-2.0) | - |

## Python dependencies (installed by pip, not included)

PyTorch and torchvision (BSD-3-Clause), Hugging Face Transformers and huggingface_hub (Apache-2.0),
NumPy and SciPy (BSD-3-Clause), Pillow (MIT-CMU), OpenCV (Apache-2.0), tqdm (MPL-2.0 / MIT), PyYAML (MIT).

## Example photos

The photos in `docs/media/` are CC0 / public domain; sources are listed in `docs/media/CREDITS.md`.
