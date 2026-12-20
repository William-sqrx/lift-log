"""The "detector + rules" pipeline on site B, with a detector that never saw site B.

Detector: det_final, trained on the first 80% of A, C, D, E (results/datasets/det_final.txt).
Its out-of-sample seconds on those sites (the last 20% of each video) are used for
everything that is fitted: score thresholds (box-presence F1, as in round 0) and the step
recogniser (round-1 choice: v5 features, load rule 0.5 module heights, trained on the
detector's own boxes). Nothing here reads site B's labels, boxes or frames except in
--run-b.

  python -I scripts/final_exam.py --prepare     fit and freeze -> results/final_frozen/
                                                (also a practice LOSO check on A, C, D, E)
  python -I scripts/final_exam.py --run-b       score site B once -> results/final_exam_B/
                                                (refuses if that folder exists or the frozen
                                                files changed since --prepare)

Site B is not untouched for the trained pipeline as a whole (it was a test fold and a
tuning site in round 0); it is unseen by this detector and by this recogniser.
"""

import argparse
import hashlib
import json
import pickle
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

import numpy as np  # noqa: E402

import dev_round  # noqa: E402
from liftlog import data, evaluate, pipeline, recognise, track  # noqa: E402
from liftlog.calibrate import choose_threshold  # noqa: E402
from liftlog.cycles import find_cycles  # noqa: E402
from liftlog.detect import read_detections  # noqa: E402
from liftlog.report import summary_row, write_csv, write_log  # noqa: E402

DET = ROOT / "results" / "detections" / "detections_final"
FROZEN = ROOT / "results" / "final_frozen"
EXAM = ROOT / "results" / "final_exam_B"
TRAIN_SITES = "ACDE"
VARIANT = "v5tL"
FEATURES = dev_round.VARIANTS[VARIANT]
POST = dev_round.POST[VARIANT]
LIFT_TRAVEL = 0.5
TRACK_SCORE = 0.3
CODE = ["src/liftlog/track.py", "src/liftlog/evaluate.py", "src/liftlog/features.py", "src/liftlog/recognise.py",
        "src/liftlog/smooth.py", "src/liftlog/cycles.py", "src/liftlog/detect.py",
        "src/liftlog/pipeline.py", "scripts/dev_round.py", "scripts/final_exam.py"]


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def valid_units():
    """Last 20% of each A, C, D, E video, with labels, annotation boxes and det_final detections."""
    out = []
    for v in [x["video_id"] for x in data.videos() if x["site"] in TRAIN_SITES]:
        fid, lab = data.load_actions(v)
        n0 = int(len(fid) * (1 - dev_round.VALID_FRACTION))
        crane, module = data.load_tracks(v, fid)
        out.append({"video_id": v, "labels": lab[n0:], "frame_ids": fid[n0:],
                    "true": {0: crane[n0:], 1: module[n0:]},
                    "dets": read_detections(DET / "valid" / f"{v}.csv"), "first": n0})
    return out


def prepare():
    if FROZEN.exists():
        sys.exit(f"{FROZEN} exists; frozen once")
    V = valid_units()
    tc = choose_threshold(V, 0)
    tm = choose_threshold(V, 1)
    U = [dev_round.make_unit(w["video_id"], w["dets"], w["first"], tc[0], tm[0], TRACK_SCORE) for w in V]
    feats = {}
    for u in U:
        feats[u["video_id"]], names = dev_round.build(u, lift_travel=LIFT_TRAVEL)
    s = pipeline.SETTINGS

    def tree():
        return recognise.DecisionTree(s["tree_max_depth"], s["tree_min_leaf"], s["tree_balanced"], FEATURES, names)

    # practice check (A, C, D, E are not test sites; reported as development numbers)
    rows = []
    for kind in ("offline", "live_30s"):
        yt, yp, tcy, pcy = [], [], [], []
        for S in TRAIN_SITES:
            tr = [u for u in U if u["site"] != S]
            te = [u for u in U if u["site"] == S]
            m = tree().fit(np.concatenate([feats[u["video_id"]] for u in tr]),
                           np.concatenate([u["labels"] for u in tr]))
            proba = {u["video_id"]: m.predict_proba(feats[u["video_id"]]) for u in te}
            fs, cs, steps, pcs = pipeline.score_site(te, proba, kind, pipeline.allowed_from(tr), post=POST)
            rows.append(summary_row(S, "det_final", VARIANT, kind, fs, cs))
            yt += [u["labels"] for u in te]
            yp += [steps[u["video_id"]] for u in te]
            tcy += [c for u in te for c in u["true_cycles"]]
            pcy += pcs
        rows.append(summary_row("pooled:" + TRAIN_SITES, "det_final", VARIANT, kind,
                                evaluate.frame_scores(np.concatenate(yt), np.concatenate(yp)),
                                evaluate.cycle_scores(tcy, pcy)))

    # the frozen model: trained on all four sites
    model = tree().fit(np.concatenate([feats[u["video_id"]] for u in U]),
                       np.concatenate([u["labels"] for u in U]))
    allowed = pipeline.allowed_from(U)
    FROZEN.mkdir(parents=True)
    write_csv(FROZEN / "practice_loso_summary.csv", rows)
    (FROZEN / "tree_rules.txt").write_text(model.rules() + "\n")
    with open(FROZEN / "model.pkl", "wb") as f:
        pickle.dump({"model": model, "allowed": allowed, "names": names}, f)
    meta = {"detector": "det_final (trained on first 80% of A, C, D, E)",
            "crane_threshold": tc, "module_threshold": tm, "lift_travel": LIFT_TRAVEL,
            "track_score": TRACK_SCORE, "variant": VARIANT,
            "features": FEATURES, "settings": s, "trained_on_seconds": int(sum(len(u["labels"]) for u in U)),
            "code_sha256": {c: sha(ROOT / c) for c in CODE},
            "model_sha256": sha(FROZEN / "model.pkl")}
    (FROZEN / "frozen.json").write_text(json.dumps(meta, indent=1))
    print(json.dumps({k: meta[k] for k in ("crane_threshold", "module_threshold", "trained_on_seconds")}))
    for r in rows:
        if r["test_site"].startswith("pooled"):
            print(r["smoothing"], "timed right", r["timed_right"], "of", r["true_fully_observed"],
                  "found", r["matched"], "of", r["true_records"], "invented", r["extra_pred"],
                  "acc", r["accuracy"], "macroF1", r["macro_f1"])


def run_b():
    if EXAM.exists():
        sys.exit(f"{EXAM} exists; site B is run once")
    meta = json.load(open(FROZEN / "frozen.json"))
    changed = [c for c, h in meta["code_sha256"].items() if sha(ROOT / c) != h]
    if changed or sha(FROZEN / "model.pkl") != meta["model_sha256"]:
        sys.exit(f"frozen files changed since --prepare: {changed}")
    with open(FROZEN / "model.pkl", "rb") as f:
        fz = pickle.load(f)
    tc, tm = meta["crane_threshold"][0], meta["module_threshold"][0]
    U = []
    for v in ("B1", "B2"):
        u = dev_round.make_unit(v, read_detections(DET / "B" / f"{v}.csv"), 0, tc, tm, meta["track_score"])
        u["X"], _ = dev_round.build(u, lift_travel=meta["lift_travel"])
        U.append(u)
    EXAM.mkdir(parents=True)
    rows = []
    for kind in ("offline", "live_30s"):
        proba = {u["video_id"]: fz["model"].predict_proba(u["X"]) for u in U}
        fs, cs, steps, pcs = pipeline.score_site(U, proba, kind, fz["allowed"], post=POST)
        rows.append(summary_row("B", "det_final", VARIANT, kind, fs, cs))
        cs["boundary_summary"] = evaluate.boundary_summary(cs["boundaries"])
        cs.pop("boundaries")
        (EXAM / f"details_{kind}.json").write_text(json.dumps({"frames": fs, "cycles": cs}, indent=1, default=str))
        write_log(EXAM / f"lift_log_{kind}.csv", pcs)
        np.savez_compressed(EXAM / f"steps_{kind}.npz", **{k: v for k, v in steps.items()})
    write_csv(EXAM / "summary.csv", rows)
    write_log(EXAM / "lift_log_true.csv", [c for u in U for c in find_cycles(u["frame_ids"], u["labels"], u["video_id"])])
    print(f"written {EXAM}")


def main():
    ap = argparse.ArgumentParser()
    g = ap.add_mutually_exclusive_group(required=True)
    g.add_argument("--prepare", action="store_true")
    g.add_argument("--run-b", action="store_true")
    args = ap.parse_args()
    prepare() if args.prepare else run_b()


if __name__ == "__main__":
    main()
