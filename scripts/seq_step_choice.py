"""Method 3 with its settings chosen by the step score instead of the lift score. No retraining.

  python -I scripts/seq_step_choice.py      writes results/seq/step_choice_test.json (once)

For each outer fold: the (variant, decoder) pair with the most inner hold-out seconds right, from the
saved inner predictions only; then the held-out site is decoded once with it. Plan:
docs/SEQUENCE_MODEL.md, last addendum.
"""

import json
import sys
import time
from multiprocessing import Pool
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

import numpy as np  # noqa: E402

import seq_run as S  # noqa: E402
from seqmodel import folds  # noqa: E402

VARIANTS = ["v1_motion", "v2_dino", "v3_people", "v5_all", "v6_vjepa", "v7_both"]
OUT = S.RES / "step_choice_test.json"


def right(job):
    """Seconds right on one video of one pair model, for every decoder of one variant."""
    name, key, v = job
    pair = next(p for p in folds.pair_models() if "".join(sorted(p)) == key)
    st = S.structure(folds.pair_train(pair))
    p = S.ensemble(S.VARIANTS[name], lambda m: np.load(S.RUNS / "members" / m / f"{key}_{v}.npy"))
    lab = S.labelled(v)[1]
    return job, [int((np.asarray(S.decode(v, p, d, st)) == lab).sum()) for d in S.DECODERS], len(lab)


def main():
    assert not OUT.exists(), "one look only"
    jobs = [(n, "".join(sorted(p)), v) for n in VARIANTS for p in folds.pair_models() for v in folds.videos_of(p)]
    with Pool(3) as pool:
        got = {j: (r, n) for j, r, n in pool.imap_unordered(right, jobs)}
    choice, inner, preds = {}, {}, {}
    for s in folds.SITES:
        best = None
        for name in VARIANTS:
            cells = [got[name, "".join(sorted({s, x})), v] for x, _, val in folds.inner(s) for v in val]
            n = sum(c[1] for c in cells)
            for k, d in enumerate(S.DECODERS):
                share = sum(c[0][k] for c in cells) / n
                if best is None or share > best[0]:
                    best = (share, name, d)
        inner[s], choice[s] = best[0], {"variant": best[1], **best[2]}
        print(f"fold {s}: {best[1]} {best[2]}, inner {best[0]:.1%}", flush=True)
        tr, te = folds.outer(s)
        st = S.structure(tr)
        for v in te:
            files = [S.RUNS / "members" / m / f"outer_{v}.npy" for m in S.VARIANTS[best[1]]]
            assert all(f.exists() for f in files), "saved predictions only, no retraining here"
            preds[v] = (S.labelled(v)[0], S.decode(v, sum(np.load(f) for f in files) / len(files), best[2], st))
    pooled, per = S.E.score_videos(preds)
    per_site = {s: S.E.score_videos({v: preds[v] for v in folds.videos_of([s])})[0] for s in folds.SITES}
    OUT.write_text(json.dumps({"what": "settings chosen by seconds right on the inner hold-outs; no retraining",
                               "mode": "leave-one-site-out", "time": time.strftime("%Y-%m-%d %H:%M:%S"), "choice": choice,
                               "inner_share_right": inner, "pooled": pooled, "per_site": per_site, "per_video": per},
                              indent=1, default=float))
    print("pooled:", S.fmt(pooled))
    for s, p in per_site.items():
        print(f"site {s}:", S.fmt(p))


if __name__ == "__main__":
    main()
