# Clean a folder first

```bash
segsmith clean ./photos --holdout ./eval-photos --dry-run    # see what would move
segsmith clean ./photos --holdout ./eval-photos              # move it into ./photos/_rejected/<reason>/
```

It moves out duplicates (perceptual hash; the largest copy is kept), black-and-white photos, tiny images,
screenshots and drawings (mostly flat colour), files that do not open, and near-copies of your holdout photos.
`--rooms-only` also drops photos where OneFormer sees no floor and wall, or mostly outdoors or people. Sepia or
toned prints and renders (CGI) are not detected. Reasons are in `_rejected/report.jsonl`; `segsmith label` skips
folders that start with `_`.

It never deletes and never overwrites. The heuristics are simple: it will miss some screenshots, sepia prints
and all photo-realistic renders.
