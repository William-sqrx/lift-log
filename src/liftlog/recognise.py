"""Step recognisers: features of one second -> one of the five steps.

Three of them, from dumb to learned:
  * AlwaysPositioning: says Positioning every second (the most common step, about half
    of all frames). Any real method must beat it.
  * HandRules: a few if/else rules written by hand from how the work looks
    (module there or not, moving or not, risen or not). Thresholds were set by hand,
    not fitted.
  * DecisionTree: a small CART tree (numpy only) fitted on the training sites. Depth 4
    means at most 16 leaves, so the whole model prints as a page of if/else rules.
"""

import numpy as np

from . import HOOKING, IDLING, LIFTING, POSITIONING, RETURNING, STEPS
from .features import ALL_FEATURES

N_STEPS = len(STEPS)


class AlwaysPositioning:
    name = "always_positioning"

    def fit(self, X, y):
        return self

    def predict(self, X):
        return np.full(len(X), POSITIONING)


class HandRules:
    """Written before looking at any results; units are explained in features.py."""
    name = "hand_rules"

    def fit(self, X, y):
        return self

    def predict(self, X):
        f = {name: X[:, k] for k, name in enumerate(ALL_FEATURES)}
        out = np.full(len(X), POSITIONING)
        absent = f["module_now"] == 0
        crane_moving = f["crane_change_30s"] > 0.05
        out[absent & crane_moving & (f["since_module_s"] < 300)] = RETURNING
        out[absent & ~(crane_moving & (f["since_module_s"] < 300))] = IDLING
        present = ~absent
        moving = f["module_move_10s"] > 0.5            # half its own height in 10 s
        not_risen = f["module_rise"] < 0.5
        out[present & moving] = LIFTING
        out[present & ~moving & not_risen] = HOOKING
        out[present & ~moving & ~not_risen] = POSITIONING
        return out


class DecisionTree:
    """CART with Gini impurity, exact threshold search, optional balanced class weights.

    X has the columns named in `columns` (default: features.ALL_FEATURES); `features`
    picks the ones the tree may use."""
    name = "decision_tree"

    def __init__(self, max_depth=4, min_leaf=200, balanced=True, features=ALL_FEATURES, columns=ALL_FEATURES):
        self.max_depth, self.min_leaf, self.balanced = max_depth, min_leaf, balanced
        self.features = list(features)
        self.cols = [list(columns).index(f) for f in self.features]

    def fit(self, X, y):
        X, y = np.asarray(X, float)[:, self.cols], np.asarray(y, int)
        counts = np.bincount(y, minlength=N_STEPS).astype(float)
        if self.balanced:
            cw = np.where(counts > 0, len(y) / (N_STEPS * np.maximum(counts, 1)), 0.0)
        else:
            cw = np.ones(N_STEPS)
        w = cw[y]
        self.tree_ = self._grow(X, y, w, depth=0)
        return self

    def _leaf(self, y, w):
        dist = np.bincount(y, weights=w, minlength=N_STEPS)
        return {"leaf": True, "dist": dist / max(dist.sum(), 1e-12), "n": len(y)}

    def _grow(self, X, y, w, depth):
        if depth >= self.max_depth or len(y) < 2 * self.min_leaf or len(np.unique(y)) == 1:
            return self._leaf(y, w)
        best = self._best_split(X, y, w)
        if best is None:
            return self._leaf(y, w)
        f, thr = best
        left = X[:, f] <= thr
        return {"leaf": False, "feature": f, "threshold": thr, "n": len(y),
                "left": self._grow(X[left], y[left], w[left], depth + 1),
                "right": self._grow(X[~left], y[~left], w[~left], depth + 1)}

    def _best_split(self, X, y, w):
        onehot = np.zeros((len(y), N_STEPS))
        onehot[np.arange(len(y)), y] = w
        total = onehot.sum(0)
        parent = 1 - np.sum((total / total.sum()) ** 2)
        best, best_gain = None, 1e-9
        for f in range(X.shape[1]):
            order = np.argsort(X[:, f], kind="stable")
            xs = X[order, f]
            cum = np.cumsum(onehot[order], axis=0)          # weighted counts left of cut
            pos = np.arange(self.min_leaf - 1, len(y) - self.min_leaf)
            pos = pos[xs[pos] < xs[pos + 1]]                 # cut only between distinct values
            if len(pos) == 0:
                continue
            L = cum[pos]
            R = total - L
            wl, wr = L.sum(1), R.sum(1)
            gl = 1 - np.sum((L / wl[:, None]) ** 2, 1)
            gr = 1 - np.sum((R / wr[:, None]) ** 2, 1)
            gain = parent - (wl * gl + wr * gr) / total.sum()
            k = int(np.argmax(gain))
            if gain[k] > best_gain:
                best_gain = gain[k]
                best = (f, (xs[pos[k]] + xs[pos[k] + 1]) / 2)
        return best

    def predict_proba(self, X):
        X = np.asarray(X, float)[:, self.cols]
        out = np.zeros((len(X), N_STEPS))
        for i, x in enumerate(X):
            node = self.tree_
            while not node["leaf"]:
                node = node["left"] if x[node["feature"]] <= node["threshold"] else node["right"]
            out[i] = node["dist"]
        return out

    def predict(self, X):
        return np.argmax(self.predict_proba(X), axis=1)

    def rules(self):
        """The fitted tree as indented if/else text."""
        names = self.features
        lines = []

        def walk(node, indent):
            pad = "    " * indent
            if node["leaf"]:
                k = int(np.argmax(node["dist"]))
                lines.append(f"{pad}-> {STEPS[k]}  ({node['n']} training seconds, "
                             f"{node['dist'][k]:.0%} of weighted votes)")
                return
            lines.append(f"{pad}if {names[node['feature']]} <= {node['threshold']:.3g}:")
            walk(node["left"], indent + 1)
            lines.append(f"{pad}else:  # {names[node['feature']]} > {node['threshold']:.3g}")
            walk(node["right"], indent + 1)

        walk(self.tree_, 0)
        return "\n".join(lines)


def make(name, **kw):
    return {"always_positioning": AlwaysPositioning, "hand_rules": HandRules,
            "decision_tree": DecisionTree}[name](**kw)
