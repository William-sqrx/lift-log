"""Per-video and per-lift breakdown of the frozen site B run (results/final_frozen/exam_B/),
from its saved outputs only (lift logs and per-second steps). Nothing is re-fitted.

  python -I scripts/exam_report.py
"""

import csv
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import numpy as np  # noqa: E402

from liftlog import data, evaluate  # noqa: E402
from liftlog.cycles import fully_observed  # noqa: E402
from liftlog.report import summary_row, write_csv  # noqa: E402

EXAM = ROOT / "results" / "final_frozen" / "exam_B"
INT = ["cycle_index", "start_frame", "end_frame", "duration_s", "hooking_s", "lifting_s",
       "positioning_s", "returning_s", "idling_s"]


def read_log(path):
    out = []
    for r in csv.DictReader(open(path)):
        for k in INT:
            r[k] = int(r[k])
        for k in ("complete", "start_observed", "end_observed"):
            r[k] = r[k] == "True"
        out.append(r)
    return out


def main():
    true = read_log(EXAM / "lift_log_true.csv")
    rows, lifts = [], []
    for kind in ("offline", "live_30s"):
        pred = read_log(EXAM / f"lift_log_{kind}.csv")
        steps = np.load(EXAM / f"steps_{kind}.npz")
        for v in ("B1", "B2"):
            t = [c for c in true if c["video_id"] == v]
            p = [c for c in pred if c["video_id"] == v]
            fid, lab = data.load_actions(v)
            fs = evaluate.frame_scores(lab, steps[v])
            cs = evaluate.cycle_scores(t, p)
            rows.append(summary_row(v, "det_final", "v5tL", kind, fs, cs))
            pairs, missed, extra = evaluate.match_cycles(t, p)
            got = {(a["start_frame"], a["end_frame"]): b for a, b, _ in pairs}
            for a in t:
                b = got.get((a["start_frame"], a["end_frame"]))
                r = {"kind": kind, "video_id": v, "record": "true lift", "true_start": a["start_frame"],
                     "true_end": a["end_frame"], "seen_start_to_end": int(fully_observed(a)),
                     "our_start": b["start_frame"] if b else "", "our_end": b["end_frame"] if b else ""}
                if b:
                    r["start_error_s"] = b["start_frame"] - a["start_frame"]
                    r["end_error_s"] = b["end_frame"] - a["end_frame"]
                    r["length_error_s"] = b["duration_s"] - a["duration_s"]
                lifts.append(r)
            for b in extra:
                lifts.append({"kind": kind, "video_id": v, "record": "invented",
                              "our_start": b["start_frame"], "our_end": b["end_frame"]})
    write_csv(EXAM / "per_video.csv", rows)
    keys = ["kind", "video_id", "record", "true_start", "true_end", "seen_start_to_end", "our_start",
            "our_end", "start_error_s", "end_error_s", "length_error_s"]
    with open(EXAM / "per_lift.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=keys)
        w.writeheader()
        w.writerows(lifts)


if __name__ == "__main__":
    main()
