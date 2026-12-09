# FAQ

**Does anything leave my machine?** No photos or labels. The only network use is the model download from
Hugging Face on the first run. The review page is served on 127.0.0.1 and answers only to your own browser.

**Can I use it offline?** Yes, after the first download. To use copies of the official weights kept elsewhere,
point `--sam3-model`, `--oneformer-model`, `--moge-model` (or the `SEGSMITH_SAM3_MODEL`,
`SEGSMITH_ONEFORMER_MODEL`, `SEGSMITH_MOGE_MODEL` environment variables) at the folders.

**"SAM 3 weights are gated"?** Request access on [huggingface.co/facebook/sam3](https://huggingface.co/facebook/sam3)
with the same account, wait until it is granted, then `hf auth login`. `segsmith check` tells you whether access
works, without labelling anything.

**It stopped with "out of memory".** Try `--half`, close other programs that use the GPU, or use a smaller
`--label-size`. `--device cpu` always works, slowly.

**Windows / CUDA install?** On Windows, `pip` installs a CPU-only PyTorch by default: install the CUDA build from
[pytorch.org](https://pytorch.org/get-started/locally/) first. If an install from the PyTorch index fails on
Python 3.10, upgrade pip first (`python -m pip install -U pip`).

**Can I label things that aren't in rooms?** Yes. The room preset is one example; custom classes work on any
photo. Classes without an ADE20K counterpart run on SAM 3 alone.

**Why are some pixels greyed out with fine lines (ignore)?** The models disagreed there. Ignore pixels are meant
to be excluded from training losses; or fix them in `segsmith review`.

**Can I change the output resolution?** `--label-size 512` for smaller masks, `--label-size full` for the
photo's own size (more memory per photo). The exports are in photo coordinates either way.

**I moved my photos.** Label them again from the new place with the same `--out`: finished photos are not
redone, and review and the exports find them again.

**Which files can it read?** JPEG, PNG, WebP, BMP, TIFF and AVIF. HEIC/HEIF photos (iPhone) need
`pip install pillow-heif`; without it they are skipped with a notice. RAW files are not read.
