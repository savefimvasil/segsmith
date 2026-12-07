"""`segsmith review <out>`: a local page to check labels, least confident photos first, and fix them.

Runs a small HTTP server on 127.0.0.1 (nothing leaves the machine). Edits are written straight back to
labels/, instances/ and overlays/ (the first edit of a photo keeps a *.orig copy), the review status goes into
manifest.jsonl, and the exports are rebuilt when the server stops."""
from __future__ import annotations

import io
import json
import shutil
import threading
import time
import webbrowser
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import unquote

import numpy as np
from PIL import Image

from .classes import BACKGROUND, IGNORE
from .pipeline import load_photo, read_manifest, work_image, write_manifest
from .rle import bbox, encode

PAGE = Path(__file__).with_name("review.html")


class Store:
    def __init__(self, out: Path, device="auto", sam3_repo="facebook/sam3"):
        self.out = Path(out)
        run = json.loads((self.out / "classes.json").read_text())
        self.classes = run["classes"]
        self.rows = read_manifest(self.out)
        if not self.rows:
            raise SystemExit(f"nothing labelled in {out}")
        self.lock = threading.Lock()
        self.device = device
        self.sam3_repo = sam3_repo
        self.tracker = None

    # ---------- reading
    def items(self):
        rows = sorted(self.rows.values(), key=lambda r: (r.get("confidence", 1.0), r["key"]))
        return [{"key": r["key"], "confidence": r.get("confidence"), "review": r.get("review"),
                 "ignore": r.get("ignore"), "instances": r.get("instances", {})} for r in rows]

    def maps(self, key):
        lab = np.array(Image.open(self.out / "labels" / f"{key}.png"))
        ids = np.array(Image.open(self.out / "instances" / f"{key}.png")).astype(np.uint16)
        return lab, ids

    def maps_png(self, key) -> bytes:
        lab, ids = self.maps(key)
        rgb = np.stack([lab, (ids >> 8).astype(np.uint8), (ids & 255).astype(np.uint8)], -1)
        buf = io.BytesIO()
        Image.fromarray(rgb, "RGB").save(buf, "PNG")
        return buf.getvalue()

    def photo(self, key) -> Image.Image:
        row = self.rows[key]
        lab, _ = self.maps(key)
        im = work_image(load_photo(Path(row["file"])))
        h, w = lab.shape
        return im.resize((w, h), Image.BILINEAR) if im.size != (w, h) else im

    def photo_jpg(self, key) -> bytes:
        buf = io.BytesIO()
        self.photo(key).save(buf, "JPEG", quality=90)
        return buf.getvalue()

    # ---------- writing
    def _backup(self, key):
        for sub, ext in (("labels", "png"), ("instances", "png"), ("instances", "json")):
            src = self.out / sub / f"{key}.{ext}"
            dst = self.out / sub / f"{key}.orig.{ext}"
            if src.exists() and not dst.exists():
                shutil.copy2(src, dst)

    def set_review(self, key, status):
        if status not in ("accepted", "rejected", "edited", None):
            raise ValueError("bad status")
        with self.lock:
            self.rows[key]["review"] = status
            self.rows[key]["reviewed_at"] = time.strftime("%Y-%m-%dT%H:%M:%S")
            write_manifest(self.out, self.rows)

    def region(self, lab, ids, x, y):
        """The instance under (x, y), or else the connected piece of the same class."""
        if ids[y, x]:
            return ids == ids[y, x]
        from scipy import ndimage

        comp, _ = ndimage.label(lab == lab[y, x])
        return comp == comp[y, x]

    def edit(self, key, op: dict):
        with self.lock:
            if op["op"] == "revert":
                for sub, ext in (("labels", "png"), ("instances", "png"), ("instances", "json")):
                    o = self.out / sub / f"{key}.orig.{ext}"
                    if o.exists():
                        shutil.copy2(o, self.out / sub / f"{key}.{ext}")
                self._render(key)
                self.rows[key]["review"] = None
                write_manifest(self.out, self.rows)
                return
            lab, ids = self.maps(key)
            frag = json.loads((self.out / "instances" / f"{key}.json").read_text())
            anns = {a["id"]: a for a in frag["annotations"]}
            x, y = int(op["x"]), int(op["y"])
            cls = int(op.get("cls", IGNORE))
            if not any(c["index"] == cls for c in self.classes):
                raise ValueError(f"unknown class index {cls}")
            if op["op"] == "set":
                m = self.region(lab, ids, x, y)
                lab[m] = cls
                for i in np.unique(ids[m]):
                    if i and cls > BACKGROUND:
                        anns[int(i)].update(category_id=cls, category=self._name(cls), source="review")
            elif op["op"] == "point":
                m = self.point_mask(key, x, y, lab.shape)
                if cls <= BACKGROUND:
                    lab[m] = cls
                else:
                    lab[m] = cls
                    new = max([0, *anns]) + 1
                    ids[m] = new
                    anns[new] = {"id": new, "category_id": cls, "category": self._name(cls), "score": 1.0, "source": "review"}
            else:
                raise ValueError(f"unknown op {op['op']!r}")
            self._backup(key)
            out_anns = []
            for i, a in sorted(anns.items()):
                mm = (ids == i) & (lab == a["category_id"])
                if mm.sum() == 0:
                    continue
                a.update(area=int(mm.sum()), bbox=bbox(mm), segmentation=encode(mm))
                out_anns.append(a)
            ids[~np.isin(ids, [a["id"] for a in out_anns])] = 0
            Image.fromarray(lab).save(self.out / "labels" / f"{key}.png")
            Image.fromarray(ids).save(self.out / "instances" / f"{key}.png")
            frag["annotations"] = out_anns
            (self.out / "instances" / f"{key}.json").write_text(json.dumps(frag))
            self._render(key)
            row = self.rows[key]
            n = lab.size
            row["shares"] = {c["name"]: round(float((lab == c["index"]).sum()) / n, 4) for c in self.classes}
            row["ignore"] = row["shares"]["ignore"]
            counts = {}
            for a in out_anns:
                counts[a["category"]] = counts.get(a["category"], 0) + 1
            row["instances"] = counts
            row["review"] = "edited"
            row["reviewed_at"] = time.strftime("%Y-%m-%dT%H:%M:%S")
            write_manifest(self.out, self.rows)

    def _name(self, idx):
        return next(c["name"] for c in self.classes if c["index"] == idx)

    def _render(self, key):
        from .overlay import render

        lab, _ = self.maps(key)
        photo = work_image(load_photo(Path(self.rows[key]["file"])))
        render(photo, lab, self.classes).save(self.out / "overlays" / f"{key}.jpg", quality=88)

    def point_mask(self, key, x, y, shape):
        """SAM 3 point prompt (the interactive 'tracker' head) at (x, y) in label pixels -> bool mask."""
        import torch
        from transformers import Sam3TrackerModel, Sam3TrackerProcessor

        from .models import pick_device

        if self.tracker is None:
            dev = pick_device(self.device)
            self.tracker = (Sam3TrackerProcessor.from_pretrained(self.sam3_repo),
                            Sam3TrackerModel.from_pretrained(self.sam3_repo).eval().to(dev), dev)
        proc, model, dev = self.tracker
        im = work_image(load_photo(Path(self.rows[key]["file"])))
        h, w = shape
        px, py = (x + 0.5) * im.size[0] / w, (y + 0.5) * im.size[1] / h
        inputs = proc(images=im, input_points=[[[[px, py]]]], input_labels=[[[1]]], return_tensors="pt").to(dev)
        with torch.inference_mode():
            o = model(**inputs, multimask_output=True)
        masks = proc.post_process_masks(o.pred_masks.cpu(), inputs["original_sizes"].cpu())[0][0]  # [3, H, W]
        best = int(o.iou_scores[0, 0].float().argmax())
        m = masks[best].numpy().astype(np.uint8) * 255
        return np.array(Image.fromarray(m).resize((w, h), Image.NEAREST)) > 127


def make_handler(store: Store):
    class H(BaseHTTPRequestHandler):
        def log_message(self, *a):
            pass

        def _send(self, body: bytes, ctype="application/json", code=200):
            self.send_response(code)
            self.send_header("Content-Type", ctype)
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(body)

        def _json(self, obj, code=200):
            self._send(json.dumps(obj).encode(), code=code)

        def _key(self, part):
            key = unquote(part)
            if key not in store.rows:
                raise KeyError(key)
            return key

        def do_GET(self):
            try:
                p = self.path.split("?")[0].strip("/").split("/")
                if p == [""]:
                    return self._send(PAGE.read_bytes(), "text/html; charset=utf-8")
                if p == ["api", "items"]:
                    return self._json(store.items())
                if p == ["api", "classes"]:
                    return self._json(store.classes)
                if len(p) == 2 and p[0] == "photo":
                    return self._send(store.photo_jpg(self._key(p[1])), "image/jpeg")
                if len(p) == 2 and p[0] == "maps":
                    return self._send(store.maps_png(self._key(p[1])), "image/png")
                self._json({"error": "not found"}, 404)
            except KeyError:
                self._json({"error": "unknown photo"}, 404)
            except Exception as e:  # noqa: BLE001
                self._json({"error": f"{type(e).__name__}: {e}"}, 500)

        def do_POST(self):
            try:
                p = self.path.strip("/").split("/")
                body = json.loads(self.rfile.read(int(self.headers.get("Content-Length", 0))) or b"{}")
                if len(p) == 3 and p[0] == "api" and p[2] == "review":
                    store.set_review(self._key(p[1]), body.get("status"))
                    return self._json({"ok": True})
                if len(p) == 3 and p[0] == "api" and p[2] == "edit":
                    store.edit(self._key(p[1]), body)
                    return self._json({"ok": True})
                self._json({"error": "not found"}, 404)
            except KeyError:
                self._json({"error": "unknown photo"}, 404)
            except Exception as e:  # noqa: BLE001
                self._json({"error": f"{type(e).__name__}: {e}"}, 500)

    return H


def serve(out, port=8765, device="auto", open_browser=True, sam3_repo="facebook/sam3"):
    store = Store(Path(out), device, sam3_repo)
    srv = None
    for p in range(port, port + 20):  # next free port if this one is taken
        try:
            srv = ThreadingHTTPServer(("127.0.0.1", p), make_handler(store))
            break
        except OSError:
            continue
    if srv is None:
        raise SystemExit(f"no free port in {port}-{port + 19}; pass --port")
    url = f"http://127.0.0.1:{srv.server_address[1]}/"
    print(f"Reviewing {len(store.rows)} photos in {out}, least confident first: {url}  (Ctrl-C to stop)", flush=True)
    import signal

    def _stop(*_):
        raise KeyboardInterrupt

    signal.signal(signal.SIGTERM, _stop)
    if signal.getsignal(signal.SIGINT) is signal.SIG_IGN:  # started in the background
        signal.signal(signal.SIGINT, _stop)
    if open_browser:
        threading.Timer(0.5, lambda: webbrowser.open(url)).start()
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        srv.server_close()
        from .export import export_all

        formats = ["coco"] + [f for f, d in (("yolo", "yolo"), ("labelstudio", "labelstudio")) if (Path(out) / d).exists()]
        for line in export_all(Path(out), formats):
            print("rebuilt", line, flush=True)
