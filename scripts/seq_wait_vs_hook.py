"""Method 3: how well waiting (Idling) and hooking are told apart on sites the model was not
trained on. Re-scores stored predictions; trains nothing.

  python -I scripts/seq_wait_vs_hook.py --variants v2_dino v6_vjepa v7_both

Per variant: share of true Idling seconds called Hooking and of true Hooking seconds called
Idling (decoded output), on the inner hold-outs and, where a test look exists, on the test
folds (from the stored confusion matrix). Plus, inner hold-outs only, the AUC of
p(Hooking) / (p(Idling) + p(Hooking)) over those seconds, averaged over (fold pair, video).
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


def auc(score, positive):
    """Chance that a random positive scores above a random negative (ties count half)."""
    _, inv, cnt = np.unique(score, return_inverse=True, return_counts=True)
    rank = (np.cumsum(cnt) - (cnt - 1) / 2)[inv]
    n1, n0 = positive.sum(), (~positive).sum()
    return float((rank[positive].sum() - n1 * (n1 + 1) / 2) / (n1 * n0))


def probas(members, key, v):
    return R.ensemble(members, lambda m: np.load(R.RUNS / "members" / m / f"{key}_{v}.npy"))


def mean_auc(members):
    per = {}
    for pair in R.folds.pair_models():
        key = "".join(sorted(pair))
        for v in R.folds.videos_of(pair):
            p, lab = probas(members, key, v), R.labelled(v)[1]
            m = (lab == 0) | (lab == 1)
            per.setdefault(v, []).append(auc(p[m, 1] / (p[m, 0] + p[m, 1] + 1e-9), lab[m] == 1))
    per = {v: float(np.mean(a)) for v, a in per.items()}
    return float(np.mean(list(per.values()))), per


def rates(cm):
    cm = np.asarray(cm, float)
    return {"idling_called_hooking": cm[0, 1] / cm[0].sum(), "hooking_called_idling": cm[1, 0] / cm[1].sum(),
            "idling_right": cm[0, 0] / cm[0].sum(), "hooking_right": cm[1, 1] / cm[1].sum()}


def inner_confusion(name):
    choice = json.load(open(R.RES / f"{name}_inner.json"))["choice"]
    cm = np.zeros((5, 5))
    for s in R.folds.SITES:
        for x, tr, val in R.folds.inner(s):
            key, st = "".join(sorted({s, x})), R.structure(tr)
            for v in val:
                d = R.decode(v, probas(R.VARIANTS[name], key, v), choice[s], st)
                np.add.at(cm, (R.labelled(v)[1], d), 1)
    return cm


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--variants", nargs="+", default=["v2_dino"])
    ap.add_argument("--members", nargs="*", default=[])
    args = ap.parse_args()
    out = {}
    for name in args.variants:
        a, per = mean_auc(R.VARIANTS[name])
        out[name] = {"inner": rates(inner_confusion(name)), "inner_auc": a, "inner_auc_per_video": per}
        f = R.RES / f"{name}_test.json"
        if f.exists():
            out[name]["test"] = rates(json.load(open(f))["pooled"]["confusion"])
    for m in args.members:
        a, per = mean_auc([m])
        out[m] = {"inner_auc": a, "inner_auc_per_video": per}
    for k, v in out.items():
        print(k, json.dumps(v, default=lambda x: round(float(x), 3)))
    json.dump(out, open(R.RES / "wait_vs_hook.json", "w"), indent=1, default=float)
