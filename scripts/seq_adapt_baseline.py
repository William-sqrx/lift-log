"""Method 3: the leave-one-site-out predictions scored on the same seconds as the
site-adapted mode (after each video's first complete lift), so the two can be compared.
Uses the predictions already stored by `seq_run.py test`; a re-scoring, not a new model.

  python -I scripts/seq_adapt_baseline.py --variant v2_dino
"""

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

import numpy as np  # noqa: E402

import seq_run as R  # noqa: E402
from seqmodel import evaluate as E  # noqa: E402

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--variant", default="v2_dino")
    name = ap.parse_args().variant
    preds, keep = {}, {}
    for v in R.folds.VIDEOS:
        fit_m, rest = R.adapt_mask(v)
        if fit_m is None or not rest.any():
            continue
        preds[v] = (R.labelled(v)[0], np.load(R.RUNS / "members" / f"{name}_{v}_decoded.npy"))
        keep[v] = rest
    pooled, per = E.score_videos(preds, keep=keep)
    out = {"variant": name, "mode": "leave-one-site-out, scored only after the adaptation lift",
           "pooled": pooled, "per_video": per}
    json.dump(out, open(R.RES / f"{name}_adapt_baseline.json", "w"), indent=1, default=float)
    print("pooled:", R.fmt(pooled))
    for v, p in per.items():
        print(f"  {v}:", R.fmt(p))
