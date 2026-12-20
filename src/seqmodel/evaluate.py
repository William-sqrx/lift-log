"""Decoding and scoring with the project's own definitions (liftlog.smooth, liftlog.cycles,
liftlog.evaluate), pooled over several videos."""

import numpy as np

from liftlog import data
from liftlog.cycles import find_cycles, fully_observed
from liftlog.evaluate import cycle_scores, frame_scores, match_cycles
from liftlog.smooth import allowed_transitions, offline


def allowed_from(videos):
    fl, ll = [], []
    for v in videos:
        f, l = data.load_actions(v)
        fl.append(f)
        ll.append(l)
    return allowed_transitions(ll, fl)


def decode(frame_ids, proba, allowed, switch_cost, min_run):
    return offline(frame_ids, proba, allowed, switch_cost, min_run)


def score_videos(preds, truth=None, keep=None):
    """preds: {video: (frame_ids, predicted labels)}. truth: {video: (frame_ids, labels)}
    (default: the dataset labels). keep: optional {video: bool mask} of seconds to score
    (site-adapted mode); lifts are then rebuilt on the kept seconds only, for truth and
    prediction alike. Returns pooled scores plus per-video ones."""
    all_t, all_p, yt, yp, per = [], [], [], [], {}
    for v, (fid, lab) in preds.items():
        tf, tl = truth[v] if truth else data.load_actions(v)
        assert np.array_equal(tf, fid), f"{v}: predicted seconds differ from labelled seconds"
        lab = np.asarray(lab)
        if keep is not None:
            m = keep[v]
            fid, tl, lab = fid[m], tl[m], lab[m]
        tr, pr = find_cycles(fid, tl, v), find_cycles(fid, lab, v)
        all_t += tr
        all_p += pr
        yt.append(tl)
        yp.append(lab)
        per[v] = summary(cycle_scores(tr, pr), frame_scores(tl, lab), tr, pr)
    pooled = summary(cycle_scores(all_t, all_p), frame_scores(np.concatenate(yt), np.concatenate(yp)), all_t, all_p)
    return pooled, per


def summary(cs, fs, true_recs, pred_recs):
    pairs, _, _ = match_cycles(true_recs, pred_recs)
    errs = [{"video": t["video_id"], "true_start": t["start_frame"], "true_end": t["end_frame"],
             "start_err": p["start_frame"] - t["start_frame"], "end_err": p["end_frame"] - t["end_frame"],
             "len_err": p["duration_s"] - t["duration_s"]} for t, p, _ in pairs if fully_observed(t)]
    return {"timed_right": cs["timed_right"], "fully_observed": cs["true_fully_observed"],
            "found": cs["matched"], "true_lifts": cs["true_records"], "invented": cs["extra_pred"],
            "pred_lifts": cs["pred_records"],
            "start_med": cs["start_error"]["median_abs_s"], "end_med": cs["end_error"]["median_abs_s"],
            "len_med": cs["duration_error"]["median_abs_s"],
            "accuracy": fs["accuracy"], "macro_f1": fs["macro_f1"], "seconds": fs["seconds"],
            "lift_errors": errs, "confusion": fs["confusion"]}


def objective(s):
    """Selection score for inner hold-outs (fixed before any test look): lifts timed right,
    plus half a point per lift found, minus half a point per lift invented; per-second
    accuracy breaks ties."""
    return s["timed_right"] + 0.5 * s["found"] - 0.5 * s["invented"] + 0.01 * s["accuracy"]
