"""Detector boxes -> step recogniser -> cleaner -> lift log, scored on the held-out site.

Needs the raw detections written by scripts/detect_frames.py for
  * the validation part (last 20 %) of every training video  -> runs/detections_<site>/valid/
  * every labelled second of the held-out site's videos       -> runs/detections_<site>/test/

Steps (nothing below looks at the held-out site's labels until the final scoring):
  1. On the validation frames (training sites, frames the detector did not train on),
     pick the score threshold per class that best matches the annotation's presence
     (highest F1), and measure how the detector's boxes differ from the annotation:
     second-to-second wobble, and how often a present module is missed.
  2. Train the step recogniser on the training sites' annotation boxes with that much
     wobble and that many misses added (fixed random seed), so that it does not learn
     "exactly zero movement", which only keyframe-held annotation boxes have.
  3. Run it on the held-out site's detector boxes, clean, build lift records, score.
     Same scorer, same settings as the dataset-box run.

Usage:  python -I scripts/detector_fold.py --test-site C
"""

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import numpy as np  # noqa: E402

from liftlog import data, evaluate, pipeline  # noqa: E402
from liftlog.report import summary_row, write_csv, write_log  # noqa: E402
from liftlog.calibrate import add_noise, choose_threshold, measure_noise, presence_f1  # noqa: E402
from liftlog.detect import best_boxes, read_detections  # noqa: E402
from liftlog.features import iou  # noqa: E402

VALID_FRACTION = 0.2
SEED = 0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--test-site", default="C")
    ap.add_argument("--detections", default=None)
    ap.add_argument("--out", default=None)
    ap.add_argument("--steps", default=None, help="where to save per-second steps (.npz)")
    ap.add_argument("--feature-set", default=pipeline.SETTINGS["feature_set"],
                    help="v3 = primary result; v4 = pixel-motion experiment")
    args = ap.parse_args()
    pipeline.SETTINGS["feature_set"] = args.feature_set
    # v3 = boxes only (the detector ran on the 960 x 540 copies): "960" baseline
    tag = "_960" if args.feature_set == "v3" else f"_{args.feature_set}"
    site = args.test_site
    det_dir = Path(args.detections or ROOT / "runs" / f"detections_{site}")
    out = Path(args.out or ROOT / "results" / f"detector_fold_{site}{tag}")
    out.mkdir(parents=True, exist_ok=True)

    train_ids, test_ids = data.load_split(site)
    vids = {v: pipeline.load_video(v) for v in train_ids + test_ids}

    # 1. thresholds and noise from validation frames of the training sites
    valid = []
    for v in train_ids:
        V = vids[v]
        n0 = int(len(V["frame_ids"]) * (1 - VALID_FRACTION))
        valid.append({"video_id": v, "labels": V["labels"][n0:], "frame_ids": V["frame_ids"][n0:],
                      "true": {0: V["crane"][n0:], 1: V["module"][n0:]},
                      "dets": read_detections(det_dir / "valid" / f"{v}.csv")})
    crane_thr = choose_threshold(valid, 0)
    module_thr = choose_threshold(valid, 1)
    noise = measure_noise(valid, module_thr[0])
    report = {"test_site": site, "train_videos": train_ids, "test_videos": test_ids,
              "settings": pipeline.SETTINGS,
              "validation": {"crane_threshold": crane_thr, "module_threshold": module_thr,
                             "noise": noise,
                             "note": "threshold = (score, F1, precision, recall) of box presence "
                                     "against the annotation, on the last 20% of each training video"}}
    print(json.dumps(report["validation"], indent=1))

    # 2. recogniser trained on annotation boxes with measured noise (and, for reference,
    #    without noise)
    rng = np.random.default_rng(SEED)
    Xtr_noisy, Xtr_clean, ytr = [], [], []
    for v in train_ids:
        V = vids[v]
        Xtr_noisy.append(pipeline.video_features(
            V, add_noise(V["crane"], noise["sigma"], 0.0, rng),
            add_noise(V["module"], noise["sigma"], noise["miss_rate"], rng)))
        Xtr_clean.append(pipeline.video_features(V))
        ytr.append(V["labels"])
    ytr = np.concatenate(ytr)
    # Added after the first site C result, chosen on development data (scripts/experiments/v4_dev.py):
    # the tree trained on the detector's own boxes on the validation parts (frames the
    # detector did not train on), so it sees modules nobody is working on.
    Xdet = [pipeline.video_features(w, best_boxes(w["dets"], w["frame_ids"], 0, crane_thr[0]),
                                    best_boxes(w["dets"], w["frame_ids"], 1, module_thr[0])) for w in valid]
    ydet = np.concatenate([w["labels"] for w in valid])
    allowed = pipeline.allowed_from([vids[v] for v in train_ids])
    models = {
        "decision_tree_noise": pipeline.make_model("decision_tree").fit(np.concatenate(Xtr_noisy), ytr),
        "decision_tree_clean": pipeline.make_model("decision_tree").fit(np.concatenate(Xtr_clean), ytr),
        "decision_tree_detboxes": pipeline.make_model("decision_tree").fit(np.concatenate(Xdet), ydet),
        "hand_rules": pipeline.make_model("hand_rules"),
        "always_positioning": pipeline.make_model("always_positioning"),
    }
    (out / "tree_rules_noise.txt").write_text(models["decision_tree_noise"].rules() + "\n")
    (out / "tree_rules_detboxes.txt").write_text(models["decision_tree_detboxes"].rules() + "\n")

    # 3. held-out site: detector boxes -> features -> steps -> cycles
    test = [vids[v] for v in test_ids]
    det_feats, det_boxes, presence = {}, {}, {}
    for V in test:
        dets = read_detections(det_dir / "test" / f"{V['video_id']}.csv")
        crane = best_boxes(dets, V["frame_ids"], 0, crane_thr[0])
        module = best_boxes(dets, V["frame_ids"], 1, module_thr[0])
        det_boxes[V["video_id"]] = (crane, module)
        det_feats[V["video_id"]] = pipeline.video_features(V, crane, module)
        f1, p, r = presence_f1(~np.isnan(module[:, 0]), ~np.isnan(V["module"][:, 0]))
        ious = iou(module, V["module"])
        cious = iou(crane, V["crane"])
        presence[V["video_id"]] = {
            "seconds": int(len(V["frame_ids"])),
            "module_presence_f1": float(f1), "module_presence_precision": float(p),
            "module_presence_recall": float(r),
            "module_median_iou_when_both": float(np.nanmedian(ious)),
            "crane_found_share": float(np.mean(~np.isnan(crane[:, 0]))),
            "crane_median_iou": float(np.nanmedian(cious))}
    report["test_box_agreement"] = presence

    rows, steps_out = [], {}
    report["results"] = {}
    for name, model in models.items():
        proba = {V["video_id"]: pipeline.predict_proba(model, det_feats[V["video_id"]]) for V in test}
        for kind in pipeline.SMOOTHINGS:
            fs, cs, steps, pc = pipeline.score_site(test, proba, kind, allowed)
            cs["boundary_summary"] = evaluate.boundary_summary(cs["boundaries"])
            report["results"][f"{name}/{kind}"] = {"frames": fs, "cycles": cs}
            rows.append(summary_row(site, "detector", name, kind, fs, cs))
            if name == "decision_tree_detboxes":
                write_log(out / f"lift_log_detboxes_{kind}.csv", pc)
                steps_out[f"detboxes_{kind}"] = {k: v.tolist() for k, v in steps.items()}
            if name == "decision_tree_noise":
                steps_out[kind] = {k: v.tolist() for k, v in steps.items()}
                write_log(out / f"lift_log_{kind}.csv", pc)
    write_log(out / "lift_log_true.csv", [c for V in test for c in V["true_cycles"]])
    write_csv(out / "summary.csv", rows)
    (out / "details.json").write_text(json.dumps(report, indent=1))
    np.savez_compressed(args.steps or ROOT / "runs" / f"detector_fold_{site}{tag}_steps.npz",
                        **{f"{k}/{v}": np.array(s) for k, d in steps_out.items() for v, s in d.items()},
                        **{f"boxes/{v}/crane": b[0] for v, b in det_boxes.items()},
                        **{f"boxes/{v}/module": b[1] for v, b in det_boxes.items()})
    for r in rows:
        print({k: r[k] for k in ("model", "smoothing", "accuracy", "macro_f1", "true_records",
                                  "pred_records", "matched", "start_med_abs_s", "end_med_abs_s",
                                  "duration_med_abs_s")})


if __name__ == "__main__":
    main()
