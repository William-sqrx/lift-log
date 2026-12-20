"""Lift by lift: every true lift and every invented one, for one development variant.

Re-runs the same leave-one-site-out as scripts/dev_round.py (deterministic) and writes
results/<out>.csv with, per true lift: our matching record, start / end / length errors and
whether it is timed right (start and end within 60 s); then our invented records.

  python -I scripts/lift_by_lift.py --variant v5tL --lift-travel 0.5 --track-score 0.3 --out round3_lifts_v5tL
"""

import argparse
import csv
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

import numpy as np  # noqa: E402

import dev_round  # noqa: E402
from liftlog import evaluate, pipeline, recognise  # noqa: E402
from liftlog.cycles import find_cycles, fully_observed  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--variant", default="v5tL")
    ap.add_argument("--lift-travel", type=float, default=0.5)
    ap.add_argument("--track-score", type=float, default=None)
    ap.add_argument("--sustain-s", type=int, default=0)
    ap.add_argument("--kind", default="offline")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    path = ROOT / "results" / f"{args.out}.csv"
    if path.exists():
        sys.exit(f"{path} exists; results are never overwritten")
    s = pipeline.SETTINGS
    U = dev_round.units(args.track_score)
    feats = {}
    for u in U:
        feats[u["video_id"]], names = dev_round.build(u, lift_travel=args.lift_travel, sustain_s=args.sustain_s)
    post = dev_round.POST.get(args.variant)
    rows = []
    for S in dev_round.PRACTICE:
        tr = [u for u in U if u["site"] != S]
        te = [u for u in U if u["site"] == S]
        m = recognise.DecisionTree(s["tree_max_depth"], s["tree_min_leaf"], s["tree_balanced"],
                                   dev_round.VARIANTS[args.variant], names)
        m.fit(np.concatenate([feats[u["video_id"]] for u in tr]), np.concatenate([u["labels"] for u in tr]))
        allowed = pipeline.allowed_from(tr)
        for u in te:
            steps = pipeline.apply_smoothing(args.kind, u["frame_ids"], m.predict_proba(feats[u["video_id"]]), allowed)
            pc = find_cycles(u["frame_ids"], steps, u["video_id"])
            if post:
                pc = post(u, pc)
            pairs, missed, extra = evaluate.match_cycles(u["true_cycles"], pc)
            got = {id(t): p for t, p, _ in pairs}
            for t in u["true_cycles"]:
                p = got.get(id(t))
                fo = fully_observed(t)
                r = {"video_id": u["video_id"], "kind": "true lift", "true_start": t["start_frame"],
                     "true_end": t["end_frame"], "seen_start_to_end": int(fo),
                     "our_start": p["start_frame"] if p else "", "our_end": p["end_frame"] if p else "",
                     "found": int(p is not None)}
                if p:
                    r.update(start_error_s=p["start_frame"] - t["start_frame"], end_error_s=p["end_frame"] - t["end_frame"],
                             length_error_s=p["duration_s"] - t["duration_s"])
                    r["timed_right"] = int(fo and abs(r["start_error_s"]) <= evaluate.TIMED_RIGHT_S
                                           and abs(r["end_error_s"]) <= evaluate.TIMED_RIGHT_S) if fo else ""
                rows.append(r)
            for p in extra:
                rows.append({"video_id": u["video_id"], "kind": "invented", "our_start": p["start_frame"],
                             "our_end": p["end_frame"]})
    keys = ["video_id", "kind", "true_start", "true_end", "seen_start_to_end", "our_start", "our_end", "found",
            "start_error_s", "end_error_s", "length_error_s", "timed_right"]
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=keys)
        w.writeheader()
        w.writerows(rows)
    t = [r for r in rows if r["kind"] == "true lift" and r["seen_start_to_end"]]
    print(f"{path.relative_to(ROOT)}: timed right {sum(r.get('timed_right') == 1 for r in t)} of {len(t)}, "
          f"invented {sum(r['kind'] == 'invented' for r in rows)}")


if __name__ == "__main__":
    main()
