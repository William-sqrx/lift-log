"""Full-size zoom design: one detector used twice on the original 3840 x 2160 frames.

STATUS: experiment, NOT in the main path (site A run, docs/RESULTS.md section 4: worse
than the 960 design on its 4 test lifts). Kept for its idle-module rejection finding.

  stage 1: the whole frame (resized to 1280 x 720; the detector resizes to 384 anyway)
           -> crane box and a rough module box
  stage 2: a 1280 x 720 window of ORIGINAL pixels around where the module is
           -> the module box in full detail (3x more pixels per side than stage 1)

Window placement, per second, past only: centred on stage 1's best module box if its score
is at least PLACE_SCORE; otherwise on the last such stage-1 position of the past
REMEMBER_S seconds of the same recording span; otherwise no window this second.
Both constants were fixed before any result.

Also holds the site A split (train / validation / test by time, at lift boundaries).
"""

import numpy as np

FW, FH = 3840, 2160
WW, WH = 1280, 720
PLACE_SCORE = 0.2
REMEMBER_S = 60

# Site A split, fixed before any site-A full-size result (runs/logs/STATUS.md).
SITE_A = {
    "train": [("A1", 1, 21498), ("A2", 1, 7477)],
    "valid": [("A2", 10690, 17358)],
    "test": [("A2", 17359, 23609)],
}


def part_mask(part, video_id, frame_ids):
    frame_ids = np.asarray(frame_ids)
    m = np.zeros(len(frame_ids), bool)
    for v, a, b in SITE_A[part]:
        if v == video_id:
            m |= (frame_ids >= a) & (frame_ids <= b)
    return m


def window_origin(cx, cy):
    """Top-left (x0, y0) in original pixels of the window centred on normalised (cx, cy)."""
    x0 = int(np.clip(round(cx * FW - WW / 2), 0, FW - WW))
    y0 = int(np.clip(round(cy * FH - WH / 2), 0, FH - WH))
    return x0, y0


def to_window(box, x0, y0, min_visible=0.3):
    """Frame-normalised (cx, cy, w, h) -> window-normalised, clipped to the window.
    NaN if absent or if less than min_visible of its area is inside the window."""
    if np.isnan(box[0]):
        return np.full(4, np.nan)
    cx, cy, w, h = box
    a0, b0, a1, b1 = (cx - w / 2) * FW - x0, (cy - h / 2) * FH - y0, (cx + w / 2) * FW - x0, (cy + h / 2) * FH - y0
    c0, d0, c1, d1 = max(a0, 0), max(b0, 0), min(a1, WW), min(b1, WH)
    if c1 <= c0 or d1 <= d0:
        return np.full(4, np.nan)
    if (c1 - c0) * (d1 - d0) < min_visible * (a1 - a0) * (b1 - b0):
        return np.full(4, np.nan)
    return np.array([(c0 + c1) / 2 / WW, (d0 + d1) / 2 / WH, (c1 - c0) / WW, (d1 - d0) / WH])


def from_window(box, x0, y0):
    """Window-normalised box -> frame-normalised box."""
    cx, cy, w, h = box
    return np.array([(x0 + cx * WW) / FW, (y0 + cy * WH) / FH, w * WW / FW, h * WH / FH])


class Placer:
    """Decides each second's window centre from stage 1, looking only at the past."""

    def __init__(self):
        self.last, self.last_f = None, None

    def place(self, frame_id, module_box, module_score, new_span=False):
        if new_span:
            self.last, self.last_f = None, None
        if module_box is not None and module_score >= PLACE_SCORE:
            self.last, self.last_f = (module_box[0], module_box[1]), frame_id
            return window_origin(*self.last)
        if self.last is not None and frame_id - self.last_f <= REMEMBER_S:
            return window_origin(*self.last)
        return None
