"""Development rounds on the PRACTICE sites A, C, D, E (site B is sealed and never read).

Detector outputs: det_C (trained on the first 80% of A, B, D, E). Its out-of-sample
seconds, the only ones used here: all of C1, C2 and the last 20% of A1, A2, D1, E1.
Leave-one-site-out over A, C, D, E: the step recogniser is trained on the detector's
outputs of three sites and scored on the fourth; pooled over the four.

Variants (feature sets built from the same detections):
  v3     boxes only, best box per second (round-0 "detboxes" baseline)
  v5     v3 + load tracking (src/liftlog/track.py)
  v5m    v5 + picture-change clues read at the (held) load box, from the originals
  v5L    v5 + rule R2 on the lift records: a record with no pick-up in it is merged into
         the one before (round 2)

Writes results/<out>/ (default results/round1_dev). Never overwrites: refuses an existing folder.

Usage:  python -I scripts/dev_round.py --out round1_dev
"""

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import numpy as np  # noqa: E402

from liftlog import data, evaluate, features, motion, pipeline, recognise, track  # noqa: E402
from liftlog.cycles import find_cycles  # noqa: E402
from liftlog.detect import best_boxes, read_detections  # noqa: E402
from liftlog.report import summary_row, write_csv  # noqa: E402

PRACTICE = "ACDE"
DET = ROOT / "runs" / "detections_C"
VALID_FRACTION = 0.2
V3 = features.FEATURE_SETS["v3"]
LOAD_PX = ["load_" + f for f in motion.MOTION_FEATURES[1:4]]   # module / above / near, at the load box


def make_unit(v, dets, first, tc, tm, track_score=None):
    """One video from second index `first` on, with detector boxes at thresholds tc / tm;
    tracking candidates at track_score (default tm)."""
    fid, lab = data.load_actions(v)
    fid, lab = fid[first:], lab[first:]
    return {"video_id": v, "site": data.site_of(v), "frame_ids": fid, "labels": lab,
            "true_cycles": find_cycles(fid, lab, v),
            "crane": best_boxes(dets, fid, 0, tc), "module": best_boxes(dets, fid, 1, tm),
            "cands": track.candidates_from(dets, fid, tm if track_score is None else track_score)}


def units(track_score=None):
    """Out-of-sample seconds of det_C on the practice sites, one dict per video."""
    thr = json.load(open(ROOT / "results" / "detector_fold_C_960" / "details.json"))["validation"]
    tc, tm = thr["crane_threshold"][0], thr["module_threshold"][0]
    out = []
    for v in [x["video_id"] for x in data.videos() if x["site"] in PRACTICE]:
        n = len(data.load_actions(v)[0])
        if data.site_of(v) == "C":
            out.append(make_unit(v, read_detections(DET / "test" / f"{v}.csv"), 0, tc, tm, track_score))
        else:
            out.append(make_unit(v, read_detections(DET / "valid" / f"{v}.csv"),
                                 int(n * (1 - VALID_FRACTION)), tc, tm, track_score))
    return out


def build(u, s=pipeline.SETTINGS, lift_travel=track.LIFT_TRAVEL, with_motion=False, sustain_s=0):
    """All feature columns for one unit: (X, names). Picture-change columns (experiment)
    are read from the full-size change maps only when asked, else left at 0."""
    X3 = features.compute(u["frame_ids"], u["crane"], u["module"], s["track_fill_gap_s"], s["track_min_run_s"])
    load, XL, u["load_events"] = track.follow(u["frame_ids"], u["cands"], lift_travel, return_events=True,
                                              sustain_s=sustain_s)
    XP = np.zeros((len(u["frame_ids"]), len(LOAD_PX)))
    if with_motion:
        maps, valid = motion.load(u["video_id"], "full", u["frame_ids"])
        crane = features.fill_crane(u["frame_ids"], u["crane"])
        XP = motion.compute(u["frame_ids"], maps, valid, crane, load)[:, 1:4]
    names = list(features.ALL_FEATURES) + track.LOAD_FEATURES + LOAD_PX
    return np.hstack([X3, XL, XP]), names


VARIANTS = {"v3": V3, "v5": V3 + track.LOAD_FEATURES, "v5m": V3 + track.LOAD_FEATURES + LOAD_PX,
            "v5L": V3 + track.LOAD_FEATURES}
# lift-level post-steps (round 2): v5L = v5 + rule R2 "a new lift needs a new load"
POST = {"v5L": lambda u, pc: track.merge_without_new_load(pc, u["load_events"], u["frame_ids"])}
POST["v5tL"] = POST["v5L"]
VARIANTS["v5t"] = VARIANTS["v5tL"] = VARIANTS["v5"]
# round 4: v6 = v5tL without "still modules in view" (a count that depends on the site's yard)
VARIANTS["v6"] = [f for f in VARIANTS["v5"] if f != "static_modules_now"]
POST["v6"] = POST["v5L"]
# round 5: v7 = v5tL with a sustained pick-up (10 s in a row away from the start)
VARIANTS["v7"] = VARIANTS["v5"]
POST["v7"] = POST["v5L"]
# (run v7 with --sustain-s 10; the setting applies to the whole run)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="round1_dev")
    ap.add_argument("--variants", nargs="*", default=list(VARIANTS))
    ap.add_argument("--lift-travel", type=float, default=track.LIFT_TRAVEL,
                    help="module heights a module must travel to become the load")
    ap.add_argument("--sustain-s", type=int, default=0,
                    help="pick-up needs this many seconds in a row away from the start (round 5)")
    ap.add_argument("--track-score", type=float, default=None,
                    help="score threshold for tracking candidates (default: the presence threshold)")
    args = ap.parse_args()
    out = ROOT / "results" / args.out
    if out.exists():
        sys.exit(f"{out} exists; results are never overwritten")
    s = pipeline.SETTINGS
    U = units(args.track_score)
    assert not any(u["site"] == "B" for u in U)
    feats = {}
    for u in U:
        feats[u["video_id"]], names = build(u, lift_travel=args.lift_travel,
                                           with_motion="v5m" in args.variants, sustain_s=args.sustain_s)
    rows, report = [], {"protocol": __doc__, "settings": s, "lift_travel": args.lift_travel,
                         "track_score": args.track_score, "sustain_s": args.sustain_s, "variants": {}}
    for var in args.variants:
        cols = VARIANTS[var]
        res = {"folds": {}}
        for kind in ("offline", "live_30s"):
            yt, yp, tc, pc, bnd = [], [], [], [], []
            for S in PRACTICE:
                tr = [u for u in U if u["site"] != S]
                te = [u for u in U if u["site"] == S]
                model = recognise.DecisionTree(s["tree_max_depth"], s["tree_min_leaf"], s["tree_balanced"],
                                               cols, names)
                model.fit(np.concatenate([feats[u["video_id"]] for u in tr]),
                          np.concatenate([u["labels"] for u in tr]))
                allowed = pipeline.allowed_from(tr)
                proba = {u["video_id"]: model.predict_proba(feats[u["video_id"]]) for u in te}
                fs, cs, steps, pcs = pipeline.score_site(te, proba, kind, allowed, post=POST.get(var))
                res["folds"][f"{S}/{kind}"] = {"frames": fs, "cycles": cs}
                rows.append(summary_row(S, "det_C", var, kind, fs, cs))
                if kind == "offline":
                    (out.parent / "_tmp").mkdir(exist_ok=True)
                    res.setdefault("rules", {})[S] = model.rules()
                for u in te:
                    yt.append(u["labels"])
                    yp.append(steps[u["video_id"]])
                tc += [c for u in te for c in u["true_cycles"]]
                pc += pcs
                bnd.append(cs["boundaries"])
            fs = evaluate.frame_scores(np.concatenate(yt), np.concatenate(yp))
            cs = evaluate.cycle_scores(tc, pc)
            cs["boundary_summary"] = evaluate.boundary_summary(evaluate.merge_boundaries(bnd))
            res[f"pooled/{kind}"] = {"frames": fs, "cycles": cs}
            rows.append(summary_row("pooled:" + PRACTICE, "det_C", var, kind, fs, cs))
        report["variants"][var] = res
        r = res["pooled/offline"]
        print(var, "acc %.3f macroF1 %.3f lifts %d/%d matched %d dur_med %s" % (
            r["frames"]["accuracy"], r["frames"]["macro_f1"], r["cycles"]["true_records"],
            r["cycles"]["pred_records"], r["cycles"]["matched"], r["cycles"]["duration_error"]["median_abs_s"]),
            {S: round(res["folds"][f"{S}/offline"]["frames"]["macro_f1"], 3) for S in PRACTICE}, flush=True)
    out.mkdir(parents=True)
    write_csv(out / "summary.csv", rows)
    (out / "details.json").write_text(json.dumps(report, indent=1, default=str))
    (out.parent / "_tmp").rmdir() if (out.parent / "_tmp").exists() else None


if __name__ == "__main__":
    main()
