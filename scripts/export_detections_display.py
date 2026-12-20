"""Per-second "what the system sees" files for the dashboard: results/detections_display/<video>.csv

Columns (boxes in normalised image coordinates, centre x / y, width, height):
  second        index in the video's frame list (0, 1, 2, ...)
  frame_id      the dataset's frame id (1 frame per second)
  crane_*       best crane box at the presence threshold, and its score (empty if none)
  load_*        the module the pipeline treats as the load (src/liftlog/track.py, the
                adopted round-3 settings: candidates at score >= 0.3, load once carried 0.5
                of its height); load_seen = 1 if detected this second, 0 if held from
                its last position; load_score empty when held; load_track_id counts up
                within the file
  module_count  module boxes at score >= 0.3 this second (load included)

  python -I scripts/export_detections_display.py --video C1 --detections results/detections/detections_C/test/C1.csv \
      --model det_C --saw-site no

Thresholds: the crane presence threshold chosen on the detector's validation frames
(results/detector_fold_C_960/details.json for det_C, results/final_frozen/frozen.json for
det_final). No labels are read and nothing is scored.
"""

import argparse
import csv
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import numpy as np  # noqa: E402

from liftlog import data, track  # noqa: E402
from liftlog.detect import best_boxes, read_detections  # noqa: E402

OUT = ROOT / "results" / "detections_display"
TRACK_SCORE = 0.3
LIFT_TRAVEL = 0.5


def crane_threshold(model):
    if model == "det_C":
        return json.load(open(ROOT / "results" / "detector_fold_C_960" / "details.json"))["validation"]["crane_threshold"][0]
    return json.load(open(ROOT / "results" / "final_frozen" / "frozen.json"))["crane_threshold"][0]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--video", required=True)
    ap.add_argument("--detections", required=True)
    ap.add_argument("--model", required=True, choices=["det_C", "det_final"])
    ap.add_argument("--saw-site", required=True, help="did the model train on this site: yes / no / partly ...")
    args = ap.parse_args()

    all_fid = data.load_actions(args.video)[0]          # frame list only; labels unused
    dets = read_detections(args.detections)
    keep = np.isin(all_fid, np.array(sorted(dets)))            # seconds the detector was run on
    first, last = np.argmax(keep), len(keep) - np.argmax(keep[::-1])
    fid = all_fid[first:last]                                    # one contiguous covered range
    crane = best_boxes(dets, fid, 0, crane_threshold(args.model))
    cscore = [max([d[1] for d in dets.get(int(f), []) if d[0] == 0] or [np.nan]) for f in fid]
    cands = track.candidates_from(dets, fid, TRACK_SCORE)
    load, X, ids = track.follow(fid, cands, LIFT_TRAVEL, return_ids=True)
    seen = X[:, track.LOAD_FEATURES.index("load_seen_now")]

    OUT.mkdir(parents=True, exist_ok=True)
    path = OUT / f"{args.video}.csv"
    with open(path, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["second", "frame_id", "crane_cx", "crane_cy", "crane_w", "crane_h", "crane_score",
                    "load_cx", "load_cy", "load_w", "load_h", "load_score", "load_seen", "load_track_id",
                    "module_count"])
        for k, f_ in enumerate(fid):
            lscore = ""
            if ids[k] and seen[k]:
                m = [d[1] for d in dets.get(int(f_), []) if d[0] == 1 and np.allclose(d[2:], load[k], atol=1e-6)]
                lscore = f"{max(m):.4f}" if m else ""
            box = lambda b: ["" if np.isnan(x) else f"{x:.6f}" for x in b]  # noqa: E731
            w.writerow([first + k, int(f_)] + box(crane[k])
                       + ["" if np.isnan(cscore[k]) or np.isnan(crane[k, 0]) else f"{cscore[k]:.4f}"]
                       + (box(load[k]) if ids[k] else [""] * 4)
                       + [lscore, int(seen[k]) if ids[k] else "", int(ids[k]) or "", len(cands[k])])
    note = OUT / "_sources.json"
    src = json.loads(note.read_text()) if note.exists() else {}
    src[args.video] = {"model": args.model, "saw_this_site_in_training": args.saw_site,
                       "detections": str(Path(args.detections).resolve().relative_to(ROOT)),
                       "seconds": [int(first), int(last - 1)], "frames": [int(fid[0]), int(fid[-1])]}
    note.write_text(json.dumps(src, indent=1, sort_keys=True))
    print(f"{path.relative_to(ROOT)}: seconds {first}-{last - 1} of {len(all_fid)}, "
          f"load present {np.mean(ids > 0):.0%} of them")


if __name__ == "__main__":
    main()
