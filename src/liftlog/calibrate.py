"""Calibrate the detector output on validation frames (training sites only).

  choose_threshold  score threshold whose box presence agrees best (F1) with the annotation
  measure_noise     second-to-second wobble of the detector's module box, relative to box
                    size, measured where the annotation box is held still; and the miss rate
  add_noise         add that wobble and those misses to annotation boxes (for training)
"""

import numpy as np

from .detect import best_boxes


def presence_f1(det_present, true_present):
    tp = np.sum(det_present & true_present)
    fp = np.sum(det_present & ~true_present)
    fn = np.sum(~det_present & true_present)
    p = tp / max(tp + fp, 1)
    r = tp / max(tp + fn, 1)
    return (2 * p * r / max(p + r, 1e-12)), p, r


def choose_threshold(valid, cls, criterion="f1"):
    """Score threshold (0.05 .. 0.95) with the best presence F1 on validation frames.
    criterion "balanced": best mean of recall on present and on absent seconds instead
    (F1 ignores the absent seconds, so when a box is present in ~95% of validation
    seconds "always present" wins)."""
    best = None
    for thr in np.round(np.arange(0.05, 0.96, 0.05), 2):
        dp, tp = [], []
        for v in valid:
            b = best_boxes(v["dets"], v["frame_ids"], cls, thr)
            dp.append(~np.isnan(b[:, 0]))
            tp.append(~np.isnan(v["true"][cls][:, 0]))
        dp, tp = np.concatenate(dp), np.concatenate(tp)
        f1, p, r = presence_f1(dp, tp)
        score = f1
        if criterion == "balanced":
            score = (np.mean(dp[tp]) if tp.any() else 0.0) / 2 + (np.mean(~dp[~tp]) if (~tp).any() else 0.0) / 2
        if best is None or score > best[-1]:
            best = (float(thr), float(f1), float(p), float(r), float(score))
    return best[:4] if criterion == "f1" else best


def measure_noise(valid, thr):
    """Second-to-second wobble of the detector's module box, relative to box size, on
    stretches where the annotation box is held still; and the miss rate."""
    diffs, missed, present = [], 0, 0
    for v in valid:
        det = best_boxes(v["dets"], v["frame_ids"], 1, thr)
        tru = v["true"][1]
        has_t = ~np.isnan(tru[:, 0])
        has_d = ~np.isnan(det[:, 0])
        present += has_t.sum()
        missed += (has_t & ~has_d).sum()
        consecutive = np.diff(v["frame_ids"]) == 1
        held = np.all(tru[1:] == tru[:-1], axis=1)
        both = has_d[1:] & has_d[:-1] & has_t[1:] & consecutive & held
        size = np.tile(tru[1:, 2:4], (1, 2))          # (w, h, w, h) for (cx, cy, w, h)
        d = (det[1:] - det[:-1]) / size
        diffs.append(d[both])
    d = np.concatenate(diffs)
    # robust spread of the difference of two noisy values, divided by sqrt(2)
    mad = np.median(np.abs(d - np.median(d, axis=0)), axis=0) * 1.4826 / np.sqrt(2)
    return {"sigma_per_coord": mad.tolist(), "sigma": float(np.mean(mad)),
            "miss_rate": float(missed / max(present, 1)), "pairs": int(len(d))}


def add_noise(box, sigma, miss_rate, rng):
    # noise on (cx, cy, w, h) relative to (w, h, w, h) of the same box
    b = box + rng.normal(0, sigma, box.shape) * np.tile(box[:, 2:4], (1, 2))
    b[rng.random(len(b)) < miss_rate] = np.nan
    return b


