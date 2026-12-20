"""Scores: per-second step accuracy and lift (cycle) matching.

Per-second scores compare the step of every labelled second of a held-out site.

Lift scores compare cycle records (from cycles.find_cycles) with the true records in
metadata/cycles.csv, video by video:
  * A predicted record and a true record are matched one-to-one, highest temporal IoU
    first (IoU of the [start_frame, end_frame] intervals), and only if IoU >= 0.5.
  * Timing errors (start, end, duration, seconds per step) are reported only for matched
    true records that are fully observed (complete, start and end inside the recording);
    for the others the true start or end is not known.
  * Errors are predicted minus true, in seconds (one frame = one second).
"""

import numpy as np

from . import STEPS
from .cycles import fully_observed

N = len(STEPS)


def frame_scores(y_true, y_pred):
    y_true, y_pred = np.asarray(y_true, int), np.asarray(y_pred, int)
    cm = np.zeros((N, N), dtype=int)  # rows = true, columns = predicted
    np.add.at(cm, (y_true, y_pred), 1)
    per = {}
    f1s = []
    for k, name in enumerate(STEPS):
        tp = cm[k, k]
        prec = tp / cm[:, k].sum() if cm[:, k].sum() else 0.0
        rec = tp / cm[k, :].sum() if cm[k, :].sum() else 0.0
        f1 = 2 * prec * rec / (prec + rec) if prec + rec else 0.0
        per[name] = {"precision": prec, "recall": rec, "f1": f1, "true_seconds": int(cm[k, :].sum())}
        if cm[k, :].sum():
            f1s.append(f1)
    return {"seconds": int(len(y_true)), "accuracy": float(np.trace(cm) / max(cm.sum(), 1)),
            "macro_f1": float(np.mean(f1s)) if f1s else 0.0, "per_step": per,
            "confusion": cm.tolist()}


def _iou(a, b):
    inter = min(a["end_frame"], b["end_frame"]) - max(a["start_frame"], b["start_frame"]) + 1
    if inter <= 0:
        return 0.0
    union = max(a["end_frame"], b["end_frame"]) - min(a["start_frame"], b["start_frame"]) + 1
    return inter / union


def match_cycles(true_recs, pred_recs, min_iou=0.5):
    """One-to-one matches within each video. Returns (pairs, missed_true, extra_pred)."""
    pairs, used_t, used_p = [], set(), set()
    cands = []
    for i, t in enumerate(true_recs):
        for j, p in enumerate(pred_recs):
            if t["video_id"] == p["video_id"]:
                o = _iou(t, p)
                if o >= min_iou:
                    cands.append((o, i, j))
    for o, i, j in sorted(cands, key=lambda c: -c[0]):
        if i in used_t or j in used_p:
            continue
        used_t.add(i)
        used_p.add(j)
        pairs.append((true_recs[i], pred_recs[j], o))
    missed = [t for i, t in enumerate(true_recs) if i not in used_t]
    extra = [p for j, p in enumerate(pred_recs) if j not in used_p]
    return pairs, missed, extra


def _stats(errors):
    e = np.asarray(errors, float)
    if len(e) == 0:
        return {"n": 0, "median_abs_s": None, "mean_abs_s": None, "mean_signed_s": None, "max_abs_s": None}
    return {"n": int(len(e)), "median_abs_s": float(np.median(np.abs(e))),
            "mean_abs_s": float(np.mean(np.abs(e))), "mean_signed_s": float(np.mean(e)),
            "max_abs_s": float(np.max(np.abs(e)))}


TIMED_RIGHT_S = 60   # "lift timed right": start AND end within this many seconds (added 20 Dec, after review)


def cycle_scores(true_recs, pred_recs, min_iou=0.5):
    """Lift-level scores. "found" = matched at time overlap >= min_iou (lenient: a lift whose
    start is 17 minutes off can still match a 40-minute lift). "timed right" = found, the
    true lift is seen from start to end, and our start and end are both within
    TIMED_RIGHT_S seconds of the true ones. "invented" = our records matched to nothing."""
    pairs, missed, extra = match_cycles(true_recs, pred_recs, min_iou)
    timed = [(t, p) for t, p, _ in pairs if fully_observed(t)]
    out = {
        "timed_right": sum(abs(p["start_frame"] - t["start_frame"]) <= TIMED_RIGHT_S
                           and abs(p["end_frame"] - t["end_frame"]) <= TIMED_RIGHT_S for t, p in timed),
        "true_records": len(true_recs),
        "true_complete": sum(t["complete"] for t in true_recs),
        "true_fully_observed": sum(fully_observed(t) for t in true_recs),
        "pred_records": len(pred_recs),
        "pred_complete": sum(p["complete"] for p in pred_recs),
        "matched": len(pairs),
        "matched_fully_observed": len(timed),
        "missed_true": len(missed),
        "extra_pred": len(extra),
        # extras the system itself flags as "start not observed" (it began on the first
        # second of a recording span, so the log already marks it as uncertain)
        "extra_pred_flagged": sum(not p["start_observed"] for p in extra),
        "start_error": _stats([p["start_frame"] - t["start_frame"] for t, p in timed]),
        "end_error": _stats([p["end_frame"] - t["end_frame"] for t, p in timed]),
        "duration_error": _stats([p["duration_s"] - t["duration_s"] for t, p in timed]),
    }
    for name in STEPS[1:] + STEPS[:1]:   # Hooking..Returning, then Idling inside the lift
        key = f"{name.lower()}_s"
        out[f"{key}_error"] = _stats([p[key] - t[key] for t, p in timed])
    return out


def transitions(frame_ids, labels):
    """[(frame_id where the new step starts, 'From>To'), ...] inside recording spans."""
    out = []
    for i in range(1, len(labels)):
        if labels[i] != labels[i - 1] and frame_ids[i] == frame_ids[i - 1] + 1:
            out.append((int(frame_ids[i]), f"{STEPS[labels[i - 1]]}>{STEPS[labels[i]]}"))
    return out


def pair_one_to_one(true_times, our_times):
    """Greedy one-to-one pairing, closest pairs first (the same kind of pairing as the
    dataset's human-vs-human check). Returns (offsets of the pairs, number of true unpaired)."""
    cands = sorted((abs(g - f), i, j) for i, f in enumerate(true_times) for j, g in enumerate(our_times))
    used_t, used_o, offsets = set(), set(), []
    for d, i, j in cands:
        if i in used_t or j in used_o:
            continue
        used_t.add(i)
        used_o.add(j)
        offsets.append(d)
    return offsets, len(true_times) - len(used_t)


def boundary_errors(frame_ids, y_true, y_pred, true_recs, pred_recs, min_iou=0.5):
    """Per transition type, |our boundary - labeller's boundary| in seconds, next to the
    dataset's human-vs-human check (validation/activity_boundary_pairs.csv).

    Rule (one for all methods, 20 Dec after review): inside each matched lift (window = the
    union of the true and our lift, plus the boundary just before and after), true and our
    boundaries of the same type are paired one to one, closest first. A true boundary left
    without a partner is "missed"; boundaries of true lifts we did not find at all are
    "in_missed_lifts". Nothing is dropped silently.
    Returns {type: {"offsets": [...], "missed": n, "in_missed_lifts": n}}.
    """
    pairs, missed_lifts, _ = match_cycles(true_recs, pred_recs, min_iou)
    tb, pb = transitions(frame_ids, y_true), transitions(frame_ids, y_pred)
    out = {}

    def slot(k):
        return out.setdefault(k, {"offsets": [], "missed": 0, "in_missed_lifts": 0})

    for t, p, _ in pairs:
        lo = min(t["start_frame"], p["start_frame"]) - 1   # include the boundary into the lift
        hi = max(t["end_frame"], p["end_frame"]) + 1        # and the one just after it
        for k in {kk for f, kk in tb if lo <= f <= hi}:
            offs, miss = pair_one_to_one([f for f, kk in tb if kk == k and lo <= f <= hi],
                                         [g for g, kk in pb if kk == k and lo <= g <= hi])
            slot(k)["offsets"] += offs
            slot(k)["missed"] += miss
    for t in missed_lifts:
        for f, k in tb:
            if t["start_frame"] - 1 <= f <= t["end_frame"] + 1:
                slot(k)["in_missed_lifts"] += 1
    return out


def merge_boundaries(parts):
    out = {}
    for part in parts:
        for k, v in part.items():
            slot = out.setdefault(k, {"offsets": [], "missed": 0, "in_missed_lifts": 0})
            slot["offsets"] += v["offsets"]
            slot["missed"] += v["missed"]
            slot["in_missed_lifts"] += v.get("in_missed_lifts", 0)
    return out


def boundary_summary(b):
    return {k: {"n": len(v["offsets"]), "missed": v["missed"], "in_missed_lifts": v.get("in_missed_lifts", 0),
                "median_abs_s": float(np.median(v["offsets"])) if v["offsets"] else None,
                "mean_abs_s": float(np.mean(v["offsets"])) if v["offsets"] else None,
                "max_abs_s": float(np.max(v["offsets"])) if v["offsets"] else None}
            for k, v in sorted(b.items())}
