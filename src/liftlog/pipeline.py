"""Glue: boxes -> features -> step recogniser -> smoothing -> lift records -> scores.

All settings live in SETTINGS so they are written once and saved next to every result.
They were fixed while looking only at the development folds (test sites A, B, D, E on
the dataset's boxes). Site C was then scored once with feature set v1, it failed, and
the feature set was changed to v2 after that look (README explains). So the site C
numbers for v2 are not from an untouched test site.
"""

import numpy as np

from . import data, evaluate, features, motion, recognise, smooth
from .cycles import find_cycles

SETTINGS = {
    "tree_max_depth": 4,
    "tree_min_leaf": 200,       # seconds of training data per leaf, at least
    "tree_balanced": True,      # weight steps equally (Positioning is half the data)
    "feature_set": "v3",        # see features.FEATURE_SETS
    "track_fill_gap_s": 5,      # hold a box over gaps up to this long
    "track_min_run_s": 3,       # drop module boxes seen for less than this
    "switch_cost": 20.0,        # cost of one change of step, in the same units as -log(p)
    "min_step_s": 20,           # every step lasts at least this long (cleaner rule)
    "live_lag_s": 30,           # "live_30s" decides each second 30 s late
}

MODELS = ["always_positioning", "hand_rules", "decision_tree"]
SMOOTHINGS = ["raw", "offline", "live_now", "live_30s"]


def load_video(video_id):
    fid, lab = data.load_actions(video_id)
    crane, module = data.load_tracks(video_id, fid)
    return {"video_id": video_id, "frame_ids": fid, "labels": lab,
            "crane": crane, "module": module,
            "true_cycles": find_cycles(fid, lab, video_id)}


def video_features(v, crane=None, module=None, s=SETTINGS):
    """Features from the given boxes (default: the dataset's boxes)."""
    crane = v["crane"] if crane is None else crane
    module = v["module"] if module is None else module
    src = features.motion_source(s["feature_set"])
    maps = motion.load(v["video_id"], src, v["frame_ids"]) if src else None
    return features.compute(v["frame_ids"], crane, module,
                            fill_gap=s["track_fill_gap_s"], min_run=s["track_min_run_s"], motion=maps)


def make_model(name, s=SETTINGS):
    if name == "decision_tree":
        return recognise.DecisionTree(s["tree_max_depth"], s["tree_min_leaf"], s["tree_balanced"],
                                      features.FEATURE_SETS[s["feature_set"]])
    return recognise.make(name)


def predict_proba(model, X):
    if hasattr(model, "predict_proba"):
        return model.predict_proba(X)
    return smooth.hard_to_proba(model.predict(X))


def allowed_from(videos):
    return smooth.allowed_transitions([v["labels"] for v in videos], [v["frame_ids"] for v in videos])


def apply_smoothing(kind, frame_ids, proba, allowed, s=SETTINGS):
    if kind == "raw":
        return np.argmax(proba, axis=1)
    if kind == "offline":
        return smooth.offline(frame_ids, proba, allowed, s["switch_cost"], s["min_step_s"])
    if kind == "live_now":
        return smooth.live(frame_ids, proba, allowed, s["switch_cost"], s["min_step_s"], 0)
    if kind == "live_30s":
        return smooth.live(frame_ids, proba, allowed, s["switch_cost"], s["min_step_s"], s["live_lag_s"])
    raise ValueError(kind)


def score_site(videos, proba_by_video, kind, allowed, s=SETTINGS, post=None):
    """Score one smoothing kind over the given test videos.

    proba_by_video: video_id -> (N, 5) per-second step probabilities.
    Returns (frame_scores, cycle_scores, per-video predicted steps, predicted cycles).
    """
    y_true, y_pred, true_c, pred_c, steps, bounds = [], [], [], [], {}, []
    for v in videos:
        p = apply_smoothing(kind, v["frame_ids"], proba_by_video[v["video_id"]], allowed, s)
        steps[v["video_id"]] = p
        y_true.append(v["labels"])
        y_pred.append(p)
        pc = find_cycles(v["frame_ids"], p, v["video_id"])
        if post is not None:          # optional lift-level post-step, post(video, cycles) -> cycles
            pc = post(v, pc)
        true_c += v["true_cycles"]
        pred_c += pc
        bounds.append(evaluate.boundary_errors(v["frame_ids"], v["labels"], p, v["true_cycles"], pc))
    fs = evaluate.frame_scores(np.concatenate(y_true), np.concatenate(y_pred))
    cs = evaluate.cycle_scores(true_c, pred_c)
    cs["boundaries"] = evaluate.merge_boundaries(bounds)
    return fs, cs, steps, pred_c
