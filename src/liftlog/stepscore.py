"""The step score: for how many seconds does a method give the same step as the person.

This is the main score since 20 Dec 2026 (chosen after the results were seen; before that the
main score was lift timing, which is still reported). liftlog.evaluate.frame_scores gives the
same numbers but has no room for "not sure", and that file is locked by the frozen runs' hashes.
A second where the method says "not sure" counts as different, never as right.
"""

import numpy as np

from . import STEPS

NOT_SURE = len(STEPS)          # label 5, after the five steps


def step_scores(y_true, y_pred):
    t, p = np.asarray(y_true, int), np.asarray(y_pred, int)
    assert len(t) == len(p) and len(t), "one label per second on both sides"
    cm = np.zeros((len(STEPS), len(STEPS) + 1), int)     # rows = person, columns = method
    np.add.at(cm, (t, p), 1)
    per, f1s = {}, []
    for k, name in enumerate(STEPS):
        tp, said, true = int(cm[k, k]), int(cm[:, k].sum()), int(cm[k].sum())
        rest = [(int(cm[k, j]), j) for j in range(len(STEPS) + 1) if j != k and cm[k, j]]
        per[name] = {"true_seconds": true, "said_seconds": said, "same_seconds": tp,
                     "same": tp / true if true else None, "right_when_said": tp / said if said else None,
                     "mostly_mixed_with": max(rest)[1] if rest else None}
        if true:
            f1s.append(2 * tp / (true + said))
    return {"seconds": len(t), "share_right": float((t == p).mean()), "macro_f1": float(np.mean(f1s)),
            "not_sure_seconds": int((p == NOT_SURE).sum()), "per_step": per, "confusion": cm.tolist()}
