"""People on a module over time, from the generic pretrained COCO RF-DETR Nano
(runs/weights/rf-detr-nano.pth, never trained on these sites). Used by round 6 only to choose
which seconds the reader is shown; it never places a boundary.

CPU-light on purpose: one model per process, one torch thread, one detection job at a time,
small batches. Results (numbers only, no pictures) are cached under runs/ (git-ignored)."""

import hashlib
import json
import os
import threading
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
CACHE = ROOT / "runs" / "r6_persons"
PERSON = 1            # COCO class id of "person" in rfdetr's output
_lock = threading.Lock()
_model = None


def _get_model():
    global _model
    if _model is None:
        os.environ.setdefault("RF_HOME", str(ROOT / "runs" / "weights"))
        import torch
        torch.set_num_threads(1)
        from rfdetr import RFDETRNano
        _model = RFDETRNano(device="cpu")
    return _model


def people_on(fr, crop, region, secs, width=500, thr=0.5, batch=8):
    """{second index: number of people whose feet (box bottom centre) are inside `region`}.
    crop, region: (l, t, r, b) in full-frame pixels; the crop is what the detector sees."""
    key = hashlib.sha256(json.dumps([fr.video_id, list(map(int, crop)), list(map(int, region)),
                                     [int(s) for s in secs], width, thr]).encode()).hexdigest()[:24]
    path = CACHE / f"{fr.video_id}_{key}.json"
    if path.exists():
        return {int(k): v for k, v in json.loads(path.read_text()).items()}
    l, t, r, b = crop
    sx = (r - l) / width
    out = {}
    with _lock:
        m = _get_model()
        for k in range(0, len(secs), batch):
            ss = secs[k:k + batch]
            ims = [fr.image(s, crop, width) for s in ss]
            dets = m.predict(ims, threshold=thr)
            if not isinstance(dets, list):
                dets = [dets]
            for s, d in zip(ss, dets):
                n = 0
                for (x0, y0, x1, y1), c in zip(d.xyxy, d.class_id):
                    if int(c) != PERSON:
                        continue
                    fx, fy = l + (x0 + x1) / 2 * sx, t + y1 * sx
                    if region[0] <= fx <= region[2] and region[1] <= fy <= region[3]:
                        n += 1
                out[int(s)] = n
    CACHE.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(out))
    return out
