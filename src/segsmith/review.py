"""`segsmith review <out>`: a local page to check labels, least confident photos first, and fix them.

Runs a small HTTP server on 127.0.0.1 (nothing leaves the machine). Edits are written straight back to
labels/, instances/ and overlays/ (the first edit of a photo keeps the original files in orig/), the review
status goes into manifest.jsonl, and the exports are rebuilt when the server stops."""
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
from .pipeline import (
    MIN_INSTANCE,
    atomic,
    find_photo,
    load_photo,
    read_json,
    read_manifest,
    read_run,
    work_image,
    write_manifest,
    write_text,
)
from .rle import bbox, encode

PAGE = Path(__file__).with_name("review.html")
FILES = (("labels", "png"), ("instances", "png"), ("instances", "json"))   # what an edit changes, and orig/ keeps


class Store:
    def __init__(self, out: Path, device="auto", sam3_repo: str | None = None):
        self.out = Path(out)
        self.run = read_run(self.out)
        self.classes = self.run["classes"]
        self.rows = read_manifest(self.out)
        if not self.rows:
            raise SystemExit(f"nothing labelled in {out} yet: run `segsmith label <photos> --out {out}` first")
        self.lock = threading.Lock()
        self.device = device
        # point prompts use the SAM 3 that labelled the folder unless another one is named
        self.sam3_repo = sam3_repo or (self.run.get("models") or {}).get("sam3") or "facebook/sam3"
        self.tracker = None

    # ---------- reading
    def items(self):
        rows = sorted(self.rows.values(), key=lambda r: (r.get("confidence", 1.0), r["key"]))
        return [{"key": r["key"], "confidence": r.get("confidence"), "review": r.get("review"),
                 "ignore": r.get("ignore"), "instances": r.get("instances", {})} for r in rows]

    def maps(self, key):
        with Image.open(self.out / "labels" / f"{key}.png") as im:
            lab = np.array(im)
        with Image.open(self.out / "instances" / f"{key}.png") as im:
            ids = np.array(im).astype(np.uint16)
        return lab, ids

    def maps_png(self, key) -> bytes:
        lab, ids = self.maps(key)
        rgb = np.stack([lab, (ids >> 8).astype(np.uint8), (ids & 255).astype(np.uint8)], -1)
        buf = io.BytesIO()
        Image.fromarray(rgb, "RGB").save(buf, "PNG")
        return buf.getvalue()

    def _work(self, key) -> Image.Image:
        return work_image(load_photo(find_photo(self.rows[key], self.run)))

    def photo(self, key) -> Image.Image:
        lab, _ = self.maps(key)
        im = self._work(key)
        h, w = lab.shape
        return im.resize((w, h), Image.BILINEAR) if im.size != (w, h) else im

    def photo_jpg(self, key) -> bytes:
        buf = io.BytesIO()
        self.photo(key).save(buf, "JPEG", quality=90)
        return buf.getvalue()

    # ---------- writing
    def _orig(self, sub, key, ext) -> Path:
        return self.out / "orig" / sub / f"{key}.{ext}"

    def _backup(self, key):
        for sub, ext in FILES:
            src, dst = self.out / sub / f"{key}.{ext}", self._orig(sub, key, ext)
            if src.exists() and not dst.exists():
                dst.parent.mkdir(parents=True, exist_ok=True)
                atomic(dst, lambda t, src=src: shutil.copy2(src, t))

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
        """op: {"op": "set", x, y, cls}    give the region under (x, y) that class (0 ignore, 1 background)
               {"op": "point", x, y, cls}  SAM 3 point prompt at (x, y): the object found there gets the class
               {"op": "revert"}            back to the labels as they were before any edit"""
        with self.lock:
            kind = op.get("op")
            if kind == "revert":
                for sub, ext in FILES:
                    o = self._orig(sub, key, ext)
                    if o.exists():
                        atomic(self.out / sub / f"{key}.{ext}", lambda t, o=o: shutil.copy2(o, t))
                lab, _ = self.maps(key)
                self._finish(key, lab, read_json(self.out / "instances" / f"{key}.json")["annotations"], None)
                return
            if kind not in ("set", "point"):
                raise ValueError(f"unknown op {kind!r}")
            lab, ids = self.maps(key)
            h, w = lab.shape
            frag = read_json(self.out / "instances" / f"{key}.json")
            anns = {a["id"]: a for a in frag["annotations"]}
            try:
                x, y = int(op["x"]), int(op["y"])
            except (KeyError, TypeError, ValueError):
                raise ValueError("x and y (label pixels) are needed") from None
            if not (0 <= x < w and 0 <= y < h):
                raise ValueError(f"point ({x}, {y}) is outside the {w}x{h} label map")
            cls = int(op.get("cls", IGNORE))
            if not any(c["index"] == cls for c in self.classes):
                raise ValueError(f"unknown class index {cls}")
            fresh = lambda: max([0, *anns]) + 1
            made = lambda i, score: {"id": i, "category_id": cls, "category": self._name(cls), "score": score, "source": "review"}
            if kind == "set":
                m = self.region(lab, ids, x, y)
                if cls > BACKGROUND:
                    for i in (int(v) for v in np.unique(ids[m]) if v):
                        whole = ids == i
                        if (whole & ~m).any():        # only a part of this instance is selected: split it off
                            new = fresh()
                            ids[whole & m] = new
                            anns[new] = made(new, anns[i].get("score", 1.0))
                        else:
                            anns[i].update(category_id=cls, category=self._name(cls), source="review")
                    free = m & (ids == 0)             # pixels that had no instance become one, so exports see them
                    if free.sum() >= max(4, int(MIN_INSTANCE * h * w)):
                        new = fresh()
                        ids[free] = new
                        anns[new] = made(new, 1.0)
                lab[m] = cls
            else:
                m = self.point_mask(key, x, y, lab.shape)
                if not m.any():
                    raise ValueError("SAM 3 found nothing at that point")
                lab[m] = cls
                if cls > BACKGROUND:
                    new = fresh()
                    ids[m] = new
                    anns[new] = made(new, 1.0)
            self._backup(key)
            out_anns = []
            for i, a in sorted(anns.items()):
                mm = (ids == i) & (lab == a["category_id"])
                if mm.sum() == 0:
                    continue
                a.update(area=int(mm.sum()), bbox=bbox(mm), segmentation=encode(mm))
                out_anns.append(a)
            keep = np.zeros(int(ids.max()) + 1, bool)
            keep[np.array([a["id"] for a in out_anns], dtype=int)] = True
            ids[~keep[ids] | (lab <= BACKGROUND)] = 0
            for a in out_anns:                         # an instance never reaches outside its class
                ids[(ids == a["id"]) & (lab != a["category_id"])] = 0
            frag["annotations"] = out_anns
            atomic(self.out / "instances" / f"{key}.png", lambda t: Image.fromarray(ids).save(t))
            write_text(self.out / "instances" / f"{key}.json", json.dumps(frag))
            atomic(self.out / "labels" / f"{key}.png", lambda t: Image.fromarray(lab).save(t, optimize=True))
            self._finish(key, lab, out_anns, "edited")

    def _finish(self, key, lab, anns, status):
        """Overlay, manifest row (shares, instance counts, review status) after the label files changed."""
        self._render(key, lab)
        row = self.rows[key]
        n = lab.size
        row["shares"] = {c["name"]: round(float((lab == c["index"]).sum()) / n, 4) for c in self.classes}
        row["ignore"] = row["shares"]["ignore"]
        counts = {}
        for a in anns:
            counts[a["category"]] = counts.get(a["category"], 0) + 1
        row["instances"] = counts
        row["review"] = status
        row["reviewed_at"] = time.strftime("%Y-%m-%dT%H:%M:%S")
        write_manifest(self.out, self.rows)

    def _name(self, idx):
        return next(c["name"] for c in self.classes if c["index"] == idx)

    def _render(self, key, lab):
        from .overlay import render

        try:
            overlay = render(self._work(key), lab, self.classes)
        except FileNotFoundError:
            return                                     # the photo is gone: the labels are still saved
        atomic(self.out / "overlays" / f"{key}.jpg", lambda t: overlay.save(t, quality=88))

    def point_mask(self, key, x, y, shape):
        """SAM 3 point prompt (the interactive 'tracker' head) at (x, y) in label pixels -> bool mask."""
        import torch

        from .models import _load_error, _transformers, local_or_repo, pick_device

        if self.tracker is None:
            model_cls, proc_cls = _transformers("Sam3TrackerModel", "Sam3TrackerProcessor")
            dev = pick_device(self.device)
            repo = local_or_repo(self.sam3_repo)
            try:
                self.tracker = (proc_cls.from_pretrained(repo), model_cls.from_pretrained(repo).eval().to(dev), dev)
            except Exception as e:  # noqa: BLE001
                err = _load_error("SAM 3", self.sam3_repo, "--sam3-model", e)
                if err is e:
                    raise
                raise err from e
        proc, model, dev = self.tracker
        im = self._work(key)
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
            self.send_header("X-Content-Type-Options", "nosniff")
            self.end_headers()
            self.wfile.write(body)

        def _json(self, obj, code=200):
            self._send(json.dumps(obj).encode(), code=code)

        def _key(self, part):
            key = unquote(part)
            if key not in store.rows:
                raise KeyError(key)
            return key

        def _local(self) -> bool:
            """Only this machine's own browser tab: other sites cannot read photos or post edits through
            the visitor's browser (DNS rebinding, cross-site requests)."""
            port = self.server.server_address[1]
            host = (self.headers.get("Host") or "").lower()
            if host not in (f"127.0.0.1:{port}", f"localhost:{port}"):
                return False
            origin = self.headers.get("Origin")
            return origin is None or origin.lower() in (f"http://127.0.0.1:{port}", f"http://localhost:{port}")

        def do_GET(self):
            try:
                if not self._local():
                    return self._json({"error": "forbidden"}, 403)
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
            except FileNotFoundError as e:
                self._json({"error": str(e)}, 404)
            except Exception as e:  # noqa: BLE001
                self._json({"error": f"{type(e).__name__}: {e}"}, 500)

        def do_POST(self):
            try:
                if not self._local():
                    return self._json({"error": "forbidden"}, 403)
                if not (self.headers.get("Content-Type") or "").lower().startswith("application/json"):
                    return self._json({"error": "send JSON"}, 415)
                p = self.path.split("?")[0].strip("/").split("/")
                body = json.loads(self.rfile.read(int(self.headers.get("Content-Length", 0))) or b"{}")
                if not isinstance(body, dict):
                    raise ValueError("send a JSON object")
                if len(p) == 3 and p[0] == "api" and p[2] == "review":
                    store.set_review(self._key(p[1]), body.get("status"))
                    return self._json({"ok": True})
                if len(p) == 3 and p[0] == "api" and p[2] == "edit":
                    store.edit(self._key(p[1]), body)
                    return self._json({"ok": True})
                self._json({"error": "not found"}, 404)
            except KeyError:
                self._json({"error": "unknown photo"}, 404)
            except FileNotFoundError as e:
                self._json({"error": str(e)}, 404)
            except (ValueError, TypeError) as e:
                self._json({"error": str(e)}, 400)
            except Exception as e:  # noqa: BLE001
                self._json({"error": " ".join(str(e).split()) if type(e).__name__ in ("AccessError", "ModelError")
                            else f"{type(e).__name__}: {e}"}, 500)

    return H


def serve(out, port=8765, device="auto", open_browser=True, sam3_repo: str | None = None):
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
