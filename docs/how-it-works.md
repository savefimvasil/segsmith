# How it works

## What it does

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

## Custom classes

1. A SAM 3 instance counts for its class when its score is at least the class threshold (default 0.4).
2. **Cross-check:** a class with ADE20K counterparts keeps a pixel only where OneFormer's top class is one of
   them. If SAM 3 says it and OneFormer does not, the class cannot claim the pixel.
3. **Overlaps:** things beat stuff (a sofa in front of a wall is sofa); otherwise the higher score wins; two
   claims within `--tie-margin` (0.02) become *ignore*.
4. **Unclaimed pixels** are *background*, unless a class was rejected there by the cross-check or OneFormer
   sees one of your classes there that SAM 3 missed: then *ignore*.
5. **Size rule:** a piece of a stuff class or of background smaller than 0.05 % of the frame becomes *ignore*;
   then a hole of *ignore* smaller than 0.02 % of the frame that is enclosed by one label takes that label,
   unless either model saw one of your thing classes in it (a small lamp the cross-check turned down stays
   *ignore*, it is not painted as the ceiling around it). Things are never removed for being small.
   `--no-tidy` turns the rule off.
6. Instances are clipped to their class in the final map, made non-overlapping (best score first), and tiny
   pieces dropped.

`--no-cross-check` turns OneFormer off for custom classes. Classes without an ADE20K counterpart run on SAM 3
alone. ADE20K matching is by name: check it with `segsmith classes --classes "..."` and override `ade20k:` in
the YAML file when the mapping is not what you mean.

## Room preset

```bash
segsmith label ./photos --out ./labels              # --preset room is the default
```

| index | class | meaning |
|---|---|---|
| 0 | ignore | the models disagree, a wall piece failed the main-wall checks, a mirror, or a speck (size rule) |
| 1 | other | everything that is not floor, main wall or ceiling |
| 2 | floor | floor, including rugs and wall-to-wall carpet |
| 3 | wall | **main walls only** |
| 4 | ceiling | ceiling |

The room preset uses its own rule instead of the one above: floor, wall and ceiling only where SAM 3 and
OneFormer agree, the main-wall checks below, and *other* only where neither model sees a room surface. The
size rule above applies to all four labels; the preset has no thing classes, so its pin-prick holes are filled
whatever the models saw in them (on our hand-labelled rooms the fill matched the hand label on 92 % of the
pixels where OneFormer saw an object, 85 % elsewhere).

The **main wall** convention: a wall is the room's own wall surface. Doors, wardrobes, cabinets, windows,
curtains and fireplaces are never wall, even when they sit flush in one: they end up *other* or *ignore*, like
kitchen units, tub fronts and furniture. A mirror is never floor, wall or ceiling, whatever its reflection
shows: *ignore*. A wall pixel also needs an upright surface (MoGe-2 normals) and must belong to a
piece of at least 1.5 % of the frame, so reveals, fascias, slivers and the sides of things end up *ignore*.

Floor is asked for as "floor", "rug" and "carpet", because SAM 3 often does not call a fitted carpet "floor".

<img src="media/rooms-grid.webp" width="900" alt="Nine different rooms with floor, wall and ceiling overlays">

## Surface areas

```bash
segsmith label ./photos --out ./labels --depth
```

<img src="media/surface-areas.webp" width="900" alt="An open-plan room: floor, wall and ceiling light up with their area in square metres">

Each pixel is back-projected with MoGe-2's metric depth and camera intrinsics; its footprint is corrected for
the surface's tilt using MoGe-2's normals. The sum over a class is its **visible** area, written to
`manifest.jsonl` (`area_m2`, `area_ft2`) and shown in the overlay legend for stuff classes. Depth, normals and
intrinsics are saved to `depth/<photo>.npz`.

**Areas are estimates.** A single photo has no true scale: MoGe-2 predicts metric depth, and its scale error
(often several percent, sometimes much more for unusual lenses, close-ups or photos of photos) is **squared**
in an area. Only visible surface is counted: whatever furniture hides is missing, and surfaces seen almost
edge-on are capped. We have not validated the areas against measured rooms; treat them as a rough guide.

## Confidence

Every photo gets a confidence score,
`(1 - ignore share) × (1 - disagreement share) × mean SAM 3 score` (area-weighted); the summary after each run
tells you how many photos fall under `--review-below` (0.6). `segsmith review` shows the least confident
photos first: see [review.md](review.md).
