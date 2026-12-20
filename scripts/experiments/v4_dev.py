"""Experiment v4 (pixel motion) vs v3 (boxes only), decided on DEVELOPMENT data only.

Compares v3 (boxes only) with v4_960 and v4_full (boxes + picture-change clues from the
960 copies / the originals), whichever change maps exist.
Rule (fixed in runs/logs/STATUS.md before any v4 number existed):
  * Development sites A, B, D, E; site C is never used here.
  * For each development site S: train the decision tree on the other three development
    sites' annotation boxes with the box noise measured in the primary detector run
    (same seed and procedure as scripts/detector_fold.py), then run it on our DETECTOR's
    boxes for the validation part (last 20 %) of S's videos, offline cleaner.
  * Metric: per-second macro F1 pooled over the four sites. A v4 variant replaces v3 only
    if it is at least 0.01 higher; full size "helps" only if v4_full >= v4_960 + 0.01.
Caveat: the site C detector was trained on the first 80 % of these same videos, so these
detector boxes come from known camera views (easier than site C). The same holds for v3
and v4, so the comparison is fair; the absolute numbers are optimistic.

Usage:  python -I scripts/experiments/v4_dev.py
"""

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

import numpy as np  # noqa: E402

from liftlog import data, evaluate, motion, pipeline  # noqa: E402
from liftlog.calibrate import add_noise  # noqa: E402
from liftlog.cycles import find_cycles  # noqa: E402
from liftlog.detect import best_boxes, read_detections  # noqa: E402

DEV = "ABDE"
VALID_FRACTION = 0.2
SEED = 0
MARGIN = 0.01


def tail(V):
    """The validation part (last 20 %) of a video, as its own video dict."""
    n0 = int(len(V["frame_ids"]) * (1 - VALID_FRACTION))
    fid, lab = V["frame_ids"][n0:], V["labels"][n0:]
    return {"video_id": V["video_id"], "frame_ids": fid, "labels": lab,
            "crane": V["crane"][n0:], "module": V["module"][n0:],
            "true_cycles": find_cycles(fid, lab, V["video_id"])}


def det_boxes(T, thr):
    return (best_boxes(T["dets"], T["frame_ids"], 0, thr[0]), best_boxes(T["dets"], T["frame_ids"], 1, thr[1]))


def run(feature_set, vids, val, thr, noise, train_on="annotation"):
    """train_on: "annotation" = the other dev sites' annotation boxes + measured noise (as
    in the primary run); "detector" = the detector's own boxes on the other dev sites'
    validation parts (frames the detector did not train on), which include modules
    nobody is working on."""
    s = dict(pipeline.SETTINGS, feature_set=feature_set)
    out = {"folds": {}}
    y_t, y_p, y_raw, tc, pc = [], [], [], [], []
    for S in DEV:
        train = [v for v in vids if data.site_of(v) in DEV and data.site_of(v) != S]
        rng = np.random.default_rng(SEED)
        X, y = [], []
        for v in train:
            V = vids[v]
            if train_on == "detector":
                X.append(pipeline.video_features(val[v], *det_boxes(val[v], thr), s))
                y.append(val[v]["labels"])
                continue
            X.append(pipeline.video_features(V, add_noise(V["crane"], noise["sigma"], 0.0, rng),
                                             add_noise(V["module"], noise["sigma"], noise["miss_rate"], rng), s))
            y.append(V["labels"])
        model = pipeline.make_model("decision_tree", s).fit(np.concatenate(X), np.concatenate(y))
        allowed = pipeline.allowed_from([vids[v] for v in train])
        ft, fp = [], []
        for v in [v for v in vids if data.site_of(v) == S]:
            T = val[v]
            crane, module = det_boxes(T, thr)
            proba = pipeline.predict_proba(model, pipeline.video_features(T, crane, module, s))
            p = pipeline.apply_smoothing("offline", T["frame_ids"], proba, allowed, s)
            ft.append(T["labels"])
            fp.append(p)
            y_raw.append(np.argmax(proba, axis=1))
            tc += T["true_cycles"]
            pc += find_cycles(T["frame_ids"], p, v)
        out["folds"][S] = evaluate.frame_scores(np.concatenate(ft), np.concatenate(fp))
        out["folds"][S]["rules"] = model.rules()
        y_t += ft
        y_p += fp
    out["pooled_offline"] = evaluate.frame_scores(np.concatenate(y_t), np.concatenate(y_p))
    out["pooled_raw"] = evaluate.frame_scores(np.concatenate(y_t), np.concatenate(y_raw))
    out["lifts_offline"] = evaluate.cycle_scores(tc, pc)
    return out


def main():
    det = json.load(open(ROOT / "results" / "detector_fold_C_960" / "details.json"))["validation"]
    thr = (det["crane_threshold"][0], det["module_threshold"][0])
    noise = det["noise"]
    train_ids, _ = data.load_split("C")
    vids = {v: pipeline.load_video(v) for v in train_ids}
    val = {}
    for v in train_ids:
        T = tail(vids[v])
        T["dets"] = read_detections(ROOT / "runs" / "detections_C" / "valid" / f"{v}.csv")
        val[v] = T
    sets = ["v3"] + [fs for fs in ("v4_960", "v4_full")
                     if all((motion.motion_dir(fs[3:]) / f"{v}.npy").exists() for v in train_ids)]
    res = {fs: run(fs, vids, val, thr, noise) for fs in sets}
    # Added after the site C 960 result (designed after looking at C; decided here, on
    # development data only): the same feature sets with the tree trained on detector boxes.
    for fs in list(sets):
        res[f"{fs}_detboxes"] = run(fs, vids, val, thr, noise, train_on="detector")
        sets.append(f"{fs}_detboxes")
    f1 = {fs: res[fs]["pooled_offline"]["macro_f1"] for fs in sets}
    best = max(sets, key=lambda fs: f1[fs])
    res["decision_detboxes"] = {"rule": "train on detector boxes replaces annotation+noise only if "
                                        "its best variant is >= 0.01 higher",
                                "annotation_best": max(f1[k] for k in sets if not k.endswith("_detboxes")),
                                "detector_best": max(f1[k] for k in sets if k.endswith("_detboxes"))}
    pick = best if best != "v3" and f1[best] >= f1["v3"] + MARGIN else "v3"
    res["decision"] = {"metric": "pooled per-second macro F1, offline, detector boxes, dev sites ABDE",
                       "macro_f1": f1, "margin": MARGIN, "chosen": pick,
                       "full_size_helps": (bool(f1["v4_full"] >= f1["v4_960"] + MARGIN)
                                           if {"v4_960", "v4_full"} <= set(sets) else None)}
    out = ROOT / "results" / "v4_dev"
    out.mkdir(parents=True, exist_ok=True)
    (out / "details.json").write_text(json.dumps(res, indent=1))
    for fs in sets:
        r = res[fs]
        print(fs, "offline acc %.3f macroF1 %.3f | raw macroF1 %.3f | per site macroF1 %s | lifts true %d ours %d matched %d" % (
            r["pooled_offline"]["accuracy"], r["pooled_offline"]["macro_f1"], r["pooled_raw"]["macro_f1"],
            {S: round(r["folds"][S]["macro_f1"], 3) for S in DEV},
            r["lifts_offline"]["true_records"], r["lifts_offline"]["pred_records"], r["lifts_offline"]["matched"]))
        print("   per-step F1:", {k: round(v["f1"], 2) for k, v in r["pooled_offline"]["per_step"].items()})
    print("decision:", res["decision"])


if __name__ == "__main__":
    main()
