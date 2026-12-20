"""How far does a module travel in the picture during Lifting, in module heights?
(Checks the load rule of src/liftlog/track.py.) Annotation boxes, practice sites A, C, D, E
only (site B is sealed). Writes results/round1_lift_travel.csv.

  python -I scripts/lift_travel.py
"""

import csv
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import numpy as np  # noqa: E402

from liftlog import data  # noqa: E402
from liftlog.cycles import find_cycles  # noqa: E402

LIFTING = 2


def main():
    rows = []
    for v in [x["video_id"] for x in data.videos() if x["site"] in "ACDE"]:
        fid, lab = data.load_actions(v)
        _, mod = data.load_tracks(v, fid)
        for c in find_cycles(fid, lab, v):
            m = (fid >= c["start_frame"]) & (fid <= c["end_frame"]) & (lab == LIFTING) & ~np.isnan(mod[:, 0])
            if m.sum() < 2:
                continue
            a = mod[m]
            far = np.hypot(a[:, 0] - a[0, 0], a[:, 1] - a[0, 1]).max() / a[0, 3]
            rows.append({"video_id": v, "cycle_index": c["cycle_index"], "lifting_s": int(m.sum()),
                         "max_travel_heights": round(float(far), 2)})
    out = ROOT / "results" / "round1_lift_travel.csv"
    with open(out, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    t = np.array([r["max_travel_heights"] for r in rows])
    print(f"{len(t)} lifts: max travel during Lifting, module heights: min {t.min():.2f}, "
          f"median {np.median(t):.2f}, max {t.max():.2f}; under 1.0: {(t < 1).sum()}, under 0.5: {(t < 0.5).sum()}")


if __name__ == "__main__":
    main()
