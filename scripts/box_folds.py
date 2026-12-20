"""Leave-one-site-out evaluation of the step recognisers on the DATASET'S boxes.

No images needed: features come from annotations/tracks/ (keyframe-held annotation
boxes). Caution: the module box was drawn only while the annotator saw a module being
worked, so "module present" partly encodes the answer. The detector run
(scripts/detector_fold.py) is the honest test.

Usage:  python -I scripts/box_folds.py [--sites A B D E] [--out results/box_folds]
        python -I scripts/box_folds.py --feature-set v1 --out results/box_folds_v1
        python -I scripts/box_folds.py --feature-set v2 --out results/box_folds_v2
"""

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import numpy as np  # noqa: E402

from liftlog import SITES, data, evaluate, pipeline  # noqa: E402
from liftlog.features import FEATURE_SETS  # noqa: E402
from liftlog.report import summary_row, write_csv  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--sites", nargs="+", default=SITES, help="test sites (folds) to run")
    ap.add_argument("--out", default=str(ROOT / "results" / "box_folds"))
    ap.add_argument("--feature-set", default=pipeline.SETTINGS["feature_set"],
                    help="v3 (default), v2, or v1 (the set frozen before site C was scored)")
    args = ap.parse_args()
    pipeline.SETTINGS["feature_set"] = args.feature_set
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    vids = {r["video_id"]: pipeline.load_video(r["video_id"]) for r in data.videos()}
    feats = {k: pipeline.video_features(v) for k, v in vids.items()}

    rows, details = [], {"settings": pipeline.SETTINGS, "features": FEATURE_SETS[pipeline.SETTINGS["feature_set"]], "folds": {}}
    pooled = {(m, s): {"true": [], "pred": [], "tc": [], "pc": [], "b": []}
              for m in pipeline.MODELS for s in pipeline.SMOOTHINGS}
    for site in args.sites:
        train_ids, test_ids = data.load_split(site)
        assert all(data.site_of(v) != site for v in train_ids)
        assert all(data.site_of(v) == site for v in test_ids)
        Xtr = np.concatenate([feats[v] for v in train_ids])
        ytr = np.concatenate([vids[v]["labels"] for v in train_ids])
        test = [vids[v] for v in test_ids]
        allowed = pipeline.allowed_from([vids[v] for v in train_ids])
        details["folds"][site] = {"train_videos": train_ids, "test_videos": test_ids}
        for m in pipeline.MODELS:
            model = pipeline.make_model(m).fit(Xtr, ytr)
            if m == "decision_tree":
                (out / f"tree_rules_test{site}.txt").write_text(
                    f"# decision tree trained on {', '.join(train_ids)} (test site {site})\n"
                    + model.rules() + "\n")
            proba = {v["video_id"]: pipeline.predict_proba(model, feats[v["video_id"]]) for v in test}
            for s in pipeline.SMOOTHINGS:
                fs, cs, steps, pc = pipeline.score_site(test, proba, s, allowed)
                details["folds"][site][f"{m}/{s}"] = {"frames": fs, "cycles": cs}
                rows.append(summary_row(site, "dataset", m, s, fs, cs))
                P = pooled[(m, s)]
                for v in test:
                    P["true"].append(v["labels"])
                    P["pred"].append(steps[v["video_id"]])
                    P["tc"] += v["true_cycles"]
                P["pc"] += pc
                P["b"].append(cs["boundaries"])

    details["pooled"] = {}
    for (m, s), P in pooled.items():
        fs = evaluate.frame_scores(np.concatenate(P["true"]), np.concatenate(P["pred"]))
        cs = evaluate.cycle_scores(P["tc"], P["pc"])
        cs["boundaries"] = evaluate.merge_boundaries(P["b"])
        cs["boundary_summary"] = evaluate.boundary_summary(cs["boundaries"])
        details["pooled"][f"{m}/{s}"] = {"frames": fs, "cycles": cs}
        rows.append(summary_row("pooled:" + "".join(args.sites), "dataset", m, s, fs, cs))

    write_csv(out / "summary.csv", rows)
    (out / "details.json").write_text(json.dumps(details, indent=1))
    for r in rows:
        if r["model"] == "decision_tree" or r["test_site"].startswith("pooled"):
            print({k: r[k] for k in ("test_site", "model", "smoothing", "accuracy", "macro_f1",
                                      "true_records", "pred_records", "matched",
                                      "start_med_abs_s", "end_med_abs_s", "duration_med_abs_s")})


if __name__ == "__main__":
    main()
