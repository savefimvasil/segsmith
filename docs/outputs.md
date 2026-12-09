# Output formats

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

In the overlays each class is a colour tint with a thin outline; *ignore* is the photo greyed out with fine
diagonal lines; *background* / *other* is the photo itself, slightly dimmed.

## Label size and coordinates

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

## Using the exports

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

## Things to know

Photos with an EXIF rotation are labelled upright, the way viewers show them. OpenCV, Ultralytics and browsers
rotate them too; `PIL.Image.open` does not (use `ImageOps.exif_transpose`).

`classes.json`, `manifest.jsonl` and `errors.jsonl` contain the full paths of your photos. Remove them, or
edit the paths, before you publish an output folder.
