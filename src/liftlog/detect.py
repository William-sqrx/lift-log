"""Run the fine-tuned RF-DETR detector and turn its output into one box per class.

Calls used (rfdetr 1.13.2):
  rfdetr.from_checkpoint(path)              rebuilds the model from our training checkpoint
  model.predict(list_of_rgb_arrays, threshold=..., antialias=True)
                                            -> list of supervision.Detections (xyxy in pixels,
                                               confidence, class_id)
antialias=True because we train without the `rfdetr[augment]` extra (torchvision
resizing during training); the rfdetr docs say to match that at predict time.

There is at most one crane and one module being worked per frame (dataset convention),
so we need no tracker: per second we keep the highest-scoring box of each class if its
score passes a threshold, and the step recogniser's own track cleaning
(features.clean_track) does the smoothing over time.
"""

import csv

import numpy as np

CLASSES = {0: "crane", 1: "module"}
NAME_TO_ID = {v: k for k, v in CLASSES.items()}


class Detector:
    def __init__(self, checkpoint, low_threshold=0.05):
        import rfdetr
        self.model = rfdetr.from_checkpoint(checkpoint)
        self.low = low_threshold

    def __call__(self, images_rgb):
        """images_rgb: list of HxWx3 uint8 RGB arrays. Returns one list of rows per image:
        (class_id, score, cx, cy, w, h) with coordinates normalised by image size."""
        dets = self.model.predict(list(images_rgb), threshold=self.low, antialias=True)
        if not isinstance(dets, list):
            dets = [dets]
        out = []
        for img, d in zip(images_rgb, dets):
            h, w = img.shape[:2]
            rows = []
            names = d.data.get("class_name", [None] * len(d))
            for (x0, y0, x1, y1), s, c, name in zip(d.xyxy, d.confidence, d.class_id, names):
                # map by class name (checked: the fine-tuned model names its classes)
                cls = NAME_TO_ID.get(str(name), int(c)) if name is not None else int(c)
                rows.append((cls, float(s), (x0 + x1) / 2 / w, (y0 + y1) / 2 / h, (x1 - x0) / w, (y1 - y0) / h))
            out.append(rows)
        return out


def read_detections(path):
    """CSV written by scripts/detect_frames.py -> {frame_id: [(class, score, cx, cy, w, h), ...]}"""
    out = {}
    with open(path, newline="") as f:
        for r in csv.DictReader(f):
            out.setdefault(int(r["frame_id"]), []).append(
                (int(r["class_id"]), float(r["score"]), float(r["cx"]), float(r["cy"]), float(r["w"]), float(r["h"])))
    return out


def best_boxes(dets, frame_ids, cls, threshold):
    """(N, 4) array: per frame, the highest-scoring box of `cls` scoring >= threshold, else NaN."""
    out = np.full((len(frame_ids), 4), np.nan)
    for i, f in enumerate(frame_ids):
        cands = [d for d in dets.get(int(f), []) if d[0] == cls and d[1] >= threshold]
        if cands:
            out[i] = max(cands, key=lambda d: d[1])[2:]
    return out
