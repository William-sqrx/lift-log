"""Site A, one-site complete loop on the original frames (train / validation / test by time).

Inputs: zoom detections for A2 10690-23609 (scripts/experiments/zoom_detect.py) and, for the v4_full
variants, change maps of A1 and A2 from the originals (scripts/motion_maps.py --source full).

1. On the VALIDATION part: score thresholds (box presence F1 vs the annotation) and the
   detector's box wobble and miss rate, for two module-box sources:
     stage1 = whole frame only (what the detector sees at 384 px of the full picture)
     stage2 = module box from the full-resolution window
2. Train the decision tree on the TRAIN part's annotation boxes plus that wobble, for
   feature sets v3 (boxes only), v4_960 and v4_full (boxes + picture-change clues computed
   from the 960 copies / from the original pixels).
3. Run on A2 10690-23609 as one continuous recording (the test part's features may use
   the seconds before it, as a live system would; never labels), clean, build lifts.
4. Choose the variant with the best per-second macro F1 (offline) on the VALIDATION part.
   The test part is scored once, for all variants, in the same run; the headline is the
   variant chosen on validation.

Usage:  python -I scripts/experiments/site_a.py
"""

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

import csv  # noqa: E402

import numpy as np  # noqa: E402

from liftlog import evaluate, pipeline, zoom  # noqa: E402
from liftlog.calibrate import add_noise, choose_threshold, measure_noise, presence_f1  # noqa: E402
from liftlog.cycles import find_cycles  # noqa: E402
from liftlog.detect import best_boxes  # noqa: E402
from liftlog.features import iou  # noqa: E402
from liftlog.report import summary_row, write_csv, write_log  # noqa: E402

SEED = 0
SEG = ("A2", 10690, 23609)
DET = ROOT / "runs" / "zoom_A_detections"
OUT = ROOT / "results" / "site_A_full"


def read_stage_dets(path):
    """{stage: {frame_id: [(class, score, cx, cy, w, h), ...]}}"""
    out = {1: {}, 2: {}}
    with open(path, newline="") as f:
        for r in csv.DictReader(f):
            out[int(r["stage"])].setdefault(int(r["frame_id"]), []).append(
                (int(r["class_id"]), float(r["score"]), float(r["cx"]), float(r["cy"]), float(r["w"]), float(r["h"])))
    return out


def sub(V, mask):
    fid, lab = V["frame_ids"][mask], V["labels"][mask]
    return {"video_id": V["video_id"], "frame_ids": fid, "labels": lab,
            "crane": V["crane"][mask], "module": V["module"][mask],
            "true_cycles": find_cycles(fid, lab, V["video_id"])}


def score_part(S, pred, part):
    """Per-second and lift scores on one part of the segment S (cycles by midpoint)."""
    m = zoom.part_mask(part, S["video_id"], S["frame_ids"])
    lo, hi = S["frame_ids"][m][0], S["frame_ids"][m][-1]
    inside = lambda c: lo <= (c["start_frame"] + c["end_frame"]) / 2 <= hi  # noqa: E731
    tc = [c for c in S["true_cycles"] if inside(c)]
    pc = [c for c in find_cycles(S["frame_ids"], pred, S["video_id"]) if inside(c)]
    fs = evaluate.frame_scores(S["labels"][m], pred[m])
    cs = evaluate.cycle_scores(tc, pc)
    cs["boundary_summary"] = evaluate.boundary_summary(
        evaluate.boundary_errors(S["frame_ids"], S["labels"], pred, tc, pc))
    return fs, cs, tc, pc


def main():
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--det", default=str(DET))
    ap.add_argument("--out", default=str(OUT))
    ap.add_argument("--steps", default=str(ROOT / "runs" / "site_A_full_steps.npz"))
    ap.add_argument("--threshold-rule", default="f1", choices=["f1", "balanced"],
                    help="balanced = added after the first test result (see README)")
    args = ap.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    A1, A2 = pipeline.load_video("A1"), pipeline.load_video("A2")
    train = [A1, sub(A2, zoom.part_mask("train", "A2", A2["frame_ids"]))]
    seg_mask = (A2["frame_ids"] >= SEG[1]) & (A2["frame_ids"] <= SEG[2])
    S = sub(A2, seg_mask)
    vmask = zoom.part_mask("valid", "A2", S["frame_ids"])
    dets = read_stage_dets(Path(args.det) / "A2.csv")
    # crane always from stage 1; module from stage 1 or stage 2
    valid_v = {st: [{"frame_ids": S["frame_ids"][vmask],
                     "true": {0: S["crane"][vmask], 1: S["module"][vmask]}, "dets": dets[st]}]
               for st in (1, 2)}
    crane_thr = choose_threshold(valid_v[1], 0)
    report = {"threshold_rule": args.threshold_rule, "split": zoom.SITE_A, "settings": pipeline.SETTINGS, "validation": {"crane_threshold": crane_thr}}
    boxes = {}
    for st in (1, 2):
        thr = choose_threshold(valid_v[st], 1, args.threshold_rule)
        noise = measure_noise(valid_v[st], thr[0])
        report["validation"][f"stage{st}"] = {"module_threshold": thr, "noise": noise}
        crane = best_boxes(dets[1], S["frame_ids"], 0, crane_thr[0])
        module = best_boxes(dets[st], S["frame_ids"], 1, thr[0])
        boxes[st] = (crane, module, noise)
        agree = {}
        for part in ("valid", "test"):
            m = zoom.part_mask(part, "A2", S["frame_ids"])
            f1, p, r = presence_f1(~np.isnan(module[m, 0]), ~np.isnan(S["module"][m, 0]))
            agree[part] = {"module_presence_f1": float(f1), "precision": float(p), "recall": float(r),
                           "module_median_iou_when_both": float(np.nanmedian(iou(module[m], S["module"][m]))),
                           "crane_median_iou": float(np.nanmedian(iou(crane[m], S["crane"][m])))}
        report["validation"][f"stage{st}"]["box_agreement"] = agree
    print(json.dumps(report["validation"], indent=1))

    allowed = pipeline.allowed_from(train)
    rows, results, preds = [], {}, {}
    for st in (1, 2):
        crane, module, noise = boxes[st]
        for fs_name in ("v3", "v4_960", "v4_full"):
            s = dict(pipeline.SETTINGS, feature_set=fs_name)
            rng = np.random.default_rng(SEED)
            X, y = [], []
            for V in train:
                X.append(pipeline.video_features(V, add_noise(V["crane"], noise["sigma"], 0.0, rng),
                                                 add_noise(V["module"], noise["sigma"], noise["miss_rate"], rng), s))
                y.append(V["labels"])
            model = pipeline.make_model("decision_tree", s).fit(np.concatenate(X), np.concatenate(y))
            name = f"stage{st}_{fs_name}"
            (out / f"tree_rules_{name}.txt").write_text(model.rules() + "\n")
            proba = pipeline.predict_proba(model, pipeline.video_features(S, crane, module, s))
            for kind in ("raw", "offline", "live_30s"):
                pred = pipeline.apply_smoothing(kind, S["frame_ids"], proba, allowed, s)
                preds[f"{name}/{kind}"] = pred
                for part in ("valid", "test"):
                    fsc, cs, tc, pc = score_part(S, pred, part)
                    results[f"{name}/{kind}/{part}"] = {"frames": fsc, "cycles": cs}
                    rows.append(summary_row(f"A {part}", name, "decision_tree", kind, fsc, cs))
                    if kind == "offline" and part == "test":
                        write_log(out / f"lift_log_test_{name}.csv", pc)
                        write_log(out / "lift_log_test_true.csv", tc)
    chosen = max((k.split("/")[0] for k in results if k.endswith("/offline/valid")),
                 key=lambda n: results[f"{n}/offline/valid"]["frames"]["macro_f1"])
    report["chosen_on_validation"] = {"variant": chosen, "rule": "best per-second macro F1, offline cleaner, validation part",
                                      "validation_macro_f1": {k.split("/")[0]: v["frames"]["macro_f1"]
                                                              for k, v in results.items() if k.endswith("/offline/valid")}}
    report["results"] = results
    write_csv(out / "summary.csv", rows)
    (out / "details.json").write_text(json.dumps(report, indent=1))
    np.savez_compressed(args.steps, frame_ids=S["frame_ids"], labels=S["labels"],
                        **{k: v for k, v in preds.items()},
                        **{f"boxes/stage{st}/crane": boxes[st][0] for st in (1, 2)},
                        **{f"boxes/stage{st}/module": boxes[st][1] for st in (1, 2)})
    print("chosen on validation:", report["chosen_on_validation"])
    for r in rows:
        if r["smoothing"] == "offline":
            print({k: r[k] for k in ("test_site", "boxes", "accuracy", "macro_f1", "true_records", "pred_records",
                                     "matched", "start_med_abs_s", "end_med_abs_s", "duration_med_abs_s")})


if __name__ == "__main__":
    main()
