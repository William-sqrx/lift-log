"""YOLO-format label lines for one frame: 'class cx cy w h' per box, normalised, clamped.

The detector is RF-DETR, not YOLO. "YOLO format" is only the plain-text dataset layout
(one .txt of boxes per image), which the rfdetr package reads directly."""

import numpy as np

CLASS_NAMES = ["crane", "module"]


def clamp_box(b):
    """Clip a (cx, cy, w, h) box to the image ([0, 1]) and return it as (cx, cy, w, h)."""
    x0, y0 = max(b[0] - b[2] / 2, 0.0), max(b[1] - b[3] / 2, 0.0)
    x1, y1 = min(b[0] + b[2] / 2, 1.0), min(b[1] + b[3] / 2, 1.0)
    return ((x0 + x1) / 2, (y0 + y1) / 2, x1 - x0, y1 - y0)


def yolo_lines(crane, module):
    """crane, module: (cx, cy, w, h) arrays, NaN when there is no box."""
    lines = []
    for cls, b in ((0, crane), (1, module)):
        if b is None or np.isnan(b[0]):
            continue
        cx, cy, w, h = clamp_box(b)
        if w > 0 and h > 0:
            lines.append(f"{cls} {cx:.6f} {cy:.6f} {w:.6f} {h:.6f}")
    return "\n".join(lines) + ("\n" if lines else "")
