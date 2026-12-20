"""Per-second features computed only from the crane box and the module box.

Every feature looks only at the current second and the past (never the future), so
the same features work for a live screen. Windows never reach across a span boundary
(a jump in frame_id): at the start of a span they are simply shorter.

Box inputs are (N, 4) arrays of (cx, cy, w, h) in [0, 1] image units, NaN when absent.
They can come from the dataset's annotation (tracks/) or from our detector; both go
through the same clean_track() first, so the step recogniser sees the same kind of
input either way.
"""

import numpy as np

from . import motion as _motion
from .cycles import spans

ALL_FEATURES = [
    "module_now",          # 1 if a module box is present this second, else 0
    "module_share_30s",    # share of the last 30 s with a module box
    "module_age_s",        # seconds since the current module box appeared (0 if none)
    "since_module_s",      # seconds since a module box was last seen (0 if one is now)
    "module_rise",         # how far the module rose since it appeared, in module heights
    "module_dy_10s",       # vertical move over the last 10 s, module heights (+ = up)
    "module_move_10s",     # centre movement over the last 10 s, module heights
    "module_move_30s",     # centre movement over the last 30 s, module heights
    "module_vs_crane_y",   # module centre height inside the crane box: 0 bottom, 1 top
    "module_travel",       # distance from where the module appeared, in module heights
    "module_max_travel",   # largest such distance so far in this appearance
    "crane_change_10s",    # 1 - IoU of the crane box now vs 10 s ago
    "crane_change_30s",    # 1 - IoU of the crane box now vs 30 s ago
] + _motion.MOTION_FEATURES  # picture clues, experiment v4 only (0 unless motion maps given)

CAP_S = 900  # time features are capped at 15 minutes

# Feature sets used by the step recogniser (columns of compute()'s output).
FEATURE_SETS = {
    # v1: frozen on the development folds (A, B, D, E) before site C was first scored.
    "v1": ["module_now", "module_share_30s", "module_age_s", "since_module_s", "module_rise",
           "module_dy_10s", "module_move_10s", "module_move_30s", "module_vs_crane_y",
           "crane_change_10s", "crane_change_30s"],
    # v2: v1 minus the two features that assume "higher in the image = higher in the
    # world" (module_rise, module_vs_crane_y). Tried after site C (one ground-level
    # camera) failed with v1.
    "v2": ["module_now", "module_share_30s", "module_age_s", "since_module_s",
           "module_dy_10s", "module_move_10s", "module_move_30s",
           "crane_change_10s", "crane_change_30s"],
    # v3 (used for all final results): v2 with the clock (module_age_s) replaced by how
    # far the module has travelled from where it appeared, in any direction. Reading the
    # v2 trees showed they mostly timed the module ("Hooking for the first ~190 s");
    # v3 was compared with v2 on the development folds only.
    "v3": ["module_now", "module_share_30s", "since_module_s", "module_travel",
           "module_max_travel", "module_dy_10s", "module_move_10s", "module_move_30s",
           "crane_change_10s", "crane_change_30s"],
}
# v4 (experiment, after the primary detector run): v3 plus picture-change clues
# (src/liftlog/motion.py), computed either on the 960 x 540 copies or on the original
# 3840 x 2160 frames. Chosen over v3 only if it wins on the development sites' detector
# boxes (rule in runs/logs/STATUS.md, fixed before any v4 number existed).
FEATURE_SETS["v4_960"] = FEATURE_SETS["v3"] + _motion.MOTION_FEATURES
FEATURE_SETS["v4_full"] = FEATURE_SETS["v3"] + _motion.MOTION_FEATURES


def motion_source(feature_set):
    """'960' or 'full' for a v4 feature set, None if it uses no picture clues."""
    return feature_set.split("_")[1] if feature_set.startswith("v4_") else None


def clean_track(frame_ids, boxes, fill_gap=5, min_run=3):
    """Make a box track steadier, looking only at the past (same rule for any source).

    * A box counts as "appeared" only once it has been seen `min_run` seconds in a row
      (so a 1-2 s false detection never shows up). The first min_run - 1 seconds of a
      real appearance are therefore missed: a delay of min_run - 1 seconds.
    * Once appeared, the box counts as "gone" only after it has been missing for more
      than `fill_gap` seconds in a row; during a shorter miss the last box is held
      (a detector drops a frame now and then). A real disappearance is therefore
      noticed `fill_gap` seconds late.
    """
    boxes = np.asarray(boxes, dtype=float)
    out = np.full_like(boxes, np.nan)
    for s0, s1 in spans(frame_ids):
        shown, streak, missing, last = False, 0, 0, None
        for i in range(s0, s1):
            seen = not np.isnan(boxes[i, 0])
            if seen:
                streak, missing, last = streak + 1, 0, boxes[i]
            else:
                streak, missing = 0, missing + 1
            if not shown and streak >= min_run:
                shown = True
            elif shown and missing > fill_gap:
                shown = False
            if shown:
                out[i] = boxes[i] if seen else last
    return out


def fill_crane(frame_ids, crane):
    """The crane is always in view: hold the last crane box over missing seconds.
    (Before the first crane box of a span there is nothing to hold; those seconds stay
    empty and their crane features are 0.)"""
    crane = np.array(crane, dtype=float, copy=True)
    for s0, s1 in spans(frame_ids):
        last = None
        for i in range(s0, s1):
            if np.isnan(crane[i, 0]):
                if last is not None:
                    crane[i] = last
            else:
                last = crane[i].copy()
    return crane


def iou(a, b):
    """IoU of (cx, cy, w, h) boxes, row-wise; NaN rows give NaN."""
    ax0, ay0, ax1, ay1 = a[:, 0] - a[:, 2] / 2, a[:, 1] - a[:, 3] / 2, a[:, 0] + a[:, 2] / 2, a[:, 1] + a[:, 3] / 2
    bx0, by0, bx1, by1 = b[:, 0] - b[:, 2] / 2, b[:, 1] - b[:, 3] / 2, b[:, 0] + b[:, 2] / 2, b[:, 1] + b[:, 3] / 2
    iw = np.clip(np.minimum(ax1, bx1) - np.maximum(ax0, bx0), 0, None)
    ih = np.clip(np.minimum(ay1, by1) - np.maximum(ay0, by0), 0, None)
    inter = iw * ih
    union = a[:, 2] * a[:, 3] + b[:, 2] * b[:, 3] - inter
    with np.errstate(invalid="ignore", divide="ignore"):
        return inter / union


def compute(frame_ids, crane, module, fill_gap=5, min_run=3, motion=None):
    """Feature matrix (N, len(ALL_FEATURES)) for one video. Boxes are cleaned here.
    motion: optional (maps, valid) from motion.load(); without it the px_* columns are 0."""
    frame_ids = np.asarray(frame_ids)
    module = clean_track(frame_ids, module, fill_gap, min_run)
    crane = fill_crane(frame_ids, crane)
    n = len(frame_ids)
    X = np.zeros((n, len(ALL_FEATURES)))
    col = {name: k for k, name in enumerate(ALL_FEATURES)}
    present = ~np.isnan(module[:, 0])

    for s0, s1 in spans(frame_ids):
        run_start = None   # index where the current module run began
        last_seen = None   # index of the last second with a module
        csum = np.concatenate([[0], np.cumsum(present[s0:s1])])
        for i in range(s0, s1):
            k = i - s0
            lo30 = max(k - 29, 0)
            X[i, col["module_share_30s"]] = (csum[k + 1] - csum[lo30]) / (k + 1 - lo30)
            if present[i]:
                if run_start is None:
                    run_start = i
                last_seen = i
                m = module[i]
                h = max(m[3], 1e-3)
                X[i, col["module_now"]] = 1
                X[i, col["module_age_s"]] = min(i - run_start + 1, CAP_S)
                X[i, col["module_rise"]] = (module[run_start, 1] - m[1]) / h
                travel = np.hypot(*(module[run_start, :2] - m[:2])) / h
                max_travel = travel if i == run_start else max(max_travel, travel)
                X[i, col["module_travel"]] = travel
                X[i, col["module_max_travel"]] = max_travel
                j10, j30 = max(i - 10, run_start), max(i - 30, run_start)
                X[i, col["module_dy_10s"]] = (module[j10, 1] - m[1]) / h
                X[i, col["module_move_10s"]] = np.hypot(*(module[j10, :2] - m[:2])) / h
                X[i, col["module_move_30s"]] = np.hypot(*(module[j30, :2] - m[:2])) / h
                c = crane[i]
                if not np.isnan(c[0]) and c[3] > 0:
                    X[i, col["module_vs_crane_y"]] = ((c[1] + c[3] / 2) - m[1]) / c[3]
            else:
                run_start = None
                X[i, col["since_module_s"]] = CAP_S if last_seen is None else min(i - last_seen, CAP_S)
        for lag, name in ((10, "crane_change_10s"), (30, "crane_change_30s")):
            idx = np.arange(s0, s1)
            back = np.maximum(idx - lag, s0)
            change = 1 - iou(crane[idx], crane[back])
            X[s0:s1, col[name]] = np.nan_to_num(change, nan=0.0)
    if motion is not None:
        k0 = col[_motion.MOTION_FEATURES[0]]
        X[:, k0:k0 + len(_motion.MOTION_FEATURES)] = _motion.compute(frame_ids, motion[0], motion[1],
                                                                     crane, module)
    return X
