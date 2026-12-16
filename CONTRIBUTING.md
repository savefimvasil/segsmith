# Contributing

Thanks for helping. Bug reports, label-quality examples and small focused pull requests are all welcome.

## Set up

To use segsmith, install the release from PyPI: `pip install segsmith` (or `pipx install segsmith` /
`uv tool install segsmith`). To try the latest main before it is released:
`pip install git+https://github.com/savefimvasil/segsmith.git`. To work on it:

```bash
git clone https://github.com/savefimvasil/segsmith && cd segsmith
python -m venv .venv && source .venv/bin/activate
pip install -e ".[dev]"
pytest                 # unit tests: CPU only, no model downloads, a few seconds
ruff check .
```

The end-to-end tests run the real models on a folder of photos (they need SAM 3 access, see the README, and
download about 4 GB the first time). They are not part of a plain `pytest`, skip themselves when the
weights cannot be loaded, and keep one set of models in memory at a time (about 9 GB at the peak on a Mac):

```bash
SEGSMITH_E2E_PHOTOS=docs/media/samples pytest -m e2e
```

## Guidelines

- Keep the CLI simple: a new flag needs a real use case; prefer good defaults.
- Merge and labelling rules live in `merge.py` and `room.py` as plain numpy so they can be unit-tested
  with small synthetic masks. Add a test with every rule change.
- Never commit model weights or photos you do not have the right to share. Test photos in `docs/media/`
  must be CC0 / public domain and listed in `docs/media/CREDITS.md`.
- Label-quality changes: describe what you measured (photos, before/after) in the pull request.

## Reporting label problems

Open an issue with the photo (only if you may share it), the command, `classes.json` and the overlay.
