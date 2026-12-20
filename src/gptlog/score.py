"""Scoring, exactly as for the main pipeline and scripts/vlm_astra.py: per-second step
accuracy / macro F1 / confusion (liftlog.evaluate.frame_scores), lifts from the step
sequence with the author's rule (liftlog.cycles.find_cycles) matched at IoU >= 0.5
(liftlog.evaluate.cycle_scores), plus boundary offsets paired the way the dataset's
human re-annotation check pairs them (nearest first, one to one, same transition type)."""

import csv
from pathlib import Path

import numpy as np

from liftlog import STEPS, data
from liftlog.cycles import find_cycles, fully_observed
from liftlog.evaluate import cycle_scores, frame_scores, match_cycles


def boundaries(frame_ids, lab):
    out = {}
    for i in range(1, len(lab)):
        if lab[i] != lab[i - 1] and frame_ids[i] == frame_ids[i - 1] + 1:
            out.setdefault(f"{STEPS[lab[i - 1]]}>{STEPS[lab[i]]}", []).append(int(frame_ids[i]))
    return out


def boundary_offsets(frame_ids, lab_true, lab_pred):
    bt, bp = boundaries(frame_ids, lab_true), boundaries(frame_ids, lab_pred)
    res = {}
    for k in sorted(set(bt) | set(bp)):
        t, p = bt.get(k, []), bp.get(k, [])
        cands = sorted((abs(a - b), i, j) for i, a in enumerate(t) for j, b in enumerate(p))
        ut, up, offs = set(), set(), []
        for d, i, j in cands:
            if i in ut or j in up:
                continue
            ut.add(i)
            up.add(j)
            offs.append(p[j] - t[i])
        res[k] = {"abs_offsets_s": sorted(abs(o) for o in offs), "signed_offsets_s": offs,
                  "true_only": len(t) - len(ut), "pred_only": len(p) - len(up)}
    return res


def human_reference(bundle=data.BUNDLE):
    d = {}
    with open(Path(bundle) / "validation" / "activity_boundary_pairs.csv", newline="") as f:
        for r in csv.DictReader(f):
            if r["status"] == "matched":
                d.setdefault(r["transition"], []).append(abs(float(r["offset_sec"])))
    return {k: {"n": len(v), "median_abs_s": float(np.median(v))} for k, v in sorted(d.items())}


def _clean(o):
    if isinstance(o, dict):
        return {k: _clean(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [_clean(v) for v in o]
    if isinstance(o, np.integer):
        return int(o)
    if isinstance(o, np.floating):
        return float(o)
    if isinstance(o, np.bool_):
        return bool(o)
    return o


def score(video_id, pred_labels, frame_ids_disk):
    fid, lab = data.load_actions(video_id)
    assert [int(f) for f in fid] == [int(f) for f in frame_ids_disk], "frames on disk differ from labelled frames"
    pred = np.asarray(pred_labels, int)
    true_recs = find_cycles(fid, lab, video_id)
    pred_recs = find_cycles(fid, pred, video_id)
    pairs, _, _ = match_cycles(true_recs, pred_recs)
    keys = ("cycle_index", "start_frame", "end_frame", "complete", "start_observed", "end_observed", "duration_s")
    return _clean({
        "video_id": video_id,
        "steps": frame_scores(lab, pred),
        "lifts": cycle_scores(true_recs, pred_recs),
        "matched_lifts": [{"true": {k: t[k] for k in keys}, "pred": {k: p[k] for k in keys}, "iou": round(o, 3),
                           "fully_observed": fully_observed(t),
                           "start_err_s": p["start_frame"] - t["start_frame"],
                           "end_err_s": p["end_frame"] - t["end_frame"],
                           "cycle_err_s": p["duration_s"] - t["duration_s"]} for t, p, o in pairs],
        "true_records": true_recs, "pred_records": pred_recs,
        "boundary_offsets": boundary_offsets([int(f) for f in fid], lab, pred),
    })
