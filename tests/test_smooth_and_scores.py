"""The step cleaner (grammar + Viterbi), the scores, and the decision tree."""

import numpy as np

from liftlog import evaluate, smooth
from liftlog.cycles import runs
from liftlog.recognise import DecisionTree, HandRules
from liftlog.features import ALL_FEATURES

I, H, L, P, R = 0, 1, 2, 3, 4
ORDER = [I, H, L, P, R]


def seq(*parts):
    out = []
    for step, n in parts:
        out += [step] * n
    return np.array(out)


def grammar():
    """Allowed transitions read from one clean training sequence."""
    lab = seq((I, 5), (H, 5), (L, 5), (P, 5), (R, 5), (H, 5), (L, 5), (P, 5), (R, 5), (I, 5), (R, 5), (I, 5))
    return smooth.allowed_transitions([lab], [np.arange(len(lab))])


def test_allowed_transitions_only_what_was_seen():
    A = grammar()
    assert A[I, H] and A[H, L] and A[L, P] and A[P, R] and A[R, H] and A[R, I] and A[I, R]
    assert not A[L, H] and not A[P, L] and not A[H, P] and not A[P, I]
    assert all(A[k, k] for k in range(5))


def noisy_proba(truth, flip_every=7, seed=0):
    """Mostly right, with a wrong confident second every `flip_every` seconds."""
    rng = np.random.default_rng(seed)
    p = smooth.hard_to_proba(truth)
    for t in range(0, len(truth), flip_every):
        wrong = rng.choice([k for k in range(5) if k != truth[t]])
        p[t] = smooth.hard_to_proba([wrong])[0]
    return p


def test_offline_removes_flicker_and_obeys_grammar():
    A = grammar()
    truth = seq((I, 40), (H, 60), (L, 50), (P, 120), (R, 40), (I, 30), (H, 60), (L, 40))
    fid = np.arange(1, len(truth) + 1)
    raw = np.argmax(noisy_proba(truth), axis=1)
    out = smooth.offline(fid, noisy_proba(truth), A, switch_cost=20, min_run=20)
    assert (raw != truth).sum() > 30
    assert (out == truth).mean() > 0.97
    rs = runs(out)
    for (a, _, _), (b, _, _) in zip(rs[:-1], rs[1:]):
        assert A[a, b], (a, b)
    assert all(i1 - i0 >= 20 for _, i0, i1 in rs[1:-1])     # minimum step length


def test_offline_works_span_by_span():
    A = grammar()
    truth = seq((H, 30), (L, 30)) .tolist() + seq((P, 30), (R, 30)).tolist()
    fid = np.r_[np.arange(1, 61), np.arange(500, 560)]
    out = smooth.offline(fid, smooth.hard_to_proba(truth), A, 20, 20)
    # the second span may open in Positioning (a recording can start mid-lift)
    assert (out == np.array(truth)).all()


def test_live_never_uses_seconds_after_t_plus_lag():
    A = grammar()
    truth = seq((I, 40), (H, 60), (L, 50), (P, 120), (R, 40))
    fid = np.arange(1, len(truth) + 1)
    p = noisy_proba(truth)
    for lag in (0, 30):
        base = smooth.live(fid, p, A, 20, 20, lag)
        for t in (45, 100, 160, 250):
            q = p.copy()
            q[t + lag + 1:] = smooth.hard_to_proba(np.full(len(q) - t - lag - 1, I))
            again = smooth.live(fid, q, A, 20, 20, lag)
            assert (base[:t + 1] == again[:t + 1]).all(), (lag, t)


def test_live_is_late_offline_is_not():
    A = grammar()
    truth = seq((I, 40), (H, 60), (L, 60))
    fid = np.arange(1, len(truth) + 1)
    p = smooth.hard_to_proba(truth)
    off = smooth.offline(fid, p, A, 20, 20)
    now = smooth.live(fid, p, A, 20, 20, 0)
    assert (off == truth).all()
    first_h = int(np.argmax(now == H))
    assert first_h > 40                                   # the change shows up late


def test_frame_scores_confusion_orientation():
    s = evaluate.frame_scores([H, H, L, P], [H, L, L, P])
    assert s["confusion"][H][L] == 1                     # row = true, column = predicted
    assert np.isclose(s["accuracy"], 0.75)
    assert np.isclose(s["per_step"]["Lifting"]["precision"], 0.5)
    assert np.isclose(s["per_step"]["Hooking"]["recall"], 0.5)


def rec(v, a, b, complete=True, so=True, eo=True, **steps):
    r = {"video_id": v, "start_frame": a, "end_frame": b, "duration_s": b - a + 1,
         "complete": complete, "start_observed": so, "end_observed": eo}
    for name in ("idling", "hooking", "lifting", "positioning", "returning"):
        r[f"{name}_s"] = steps.get(name, 0)
    return r


def test_cycle_matching_is_one_to_one_with_iou_threshold():
    true = [rec("A1", 100, 199), rec("A1", 300, 399)]
    pred = [rec("A1", 105, 199), rec("A1", 110, 200), rec("A1", 300, 330), rec("B1", 300, 399)]
    pairs, missed, extra = evaluate.match_cycles(true, pred)
    assert len(pairs) == 1 and pairs[0][1]["start_frame"] == 105  # best IoU wins
    assert [m["start_frame"] for m in missed] == [300]             # IoU 0.31 < 0.5
    assert len(extra) == 3                                         # incl. other video
    s = evaluate.cycle_scores(true, pred)
    assert s["start_error"]["median_abs_s"] == 5 and s["duration_error"]["mean_signed_s"] == -5


def test_timing_only_on_fully_observed_true_cycles():
    true = [rec("A1", 1, 100, so=False), rec("A1", 200, 300)]
    pred = [rec("A1", 1, 100), rec("A1", 210, 300)]
    s = evaluate.cycle_scores(true, pred)
    assert s["matched"] == 2 and s["matched_fully_observed"] == 1
    assert s["start_error"]["n"] == 1 and s["start_error"]["mean_signed_s"] == 10


def test_decision_tree_learns_a_threshold_and_prints_it():
    rng = np.random.default_rng(0)
    X = np.zeros((2000, len(ALL_FEATURES)))
    X[:, ALL_FEATURES.index("module_move_10s")] = rng.random(2000)
    y = np.where(X[:, ALL_FEATURES.index("module_move_10s")] > 0.6, L, P)
    tree = DecisionTree(max_depth=2, min_leaf=50).fit(X, y)
    assert (tree.predict(X) == y).mean() > 0.99
    assert "module_move_10s <= 0.6" in tree.rules()
    assert np.allclose(tree.predict_proba(X).sum(1), 1)


def test_hand_rules_basic_cases():
    X = np.zeros((3, len(ALL_FEATURES)))
    c = {n: k for k, n in enumerate(ALL_FEATURES)}
    X[0, c["since_module_s"]] = 900                      # no module for ages, crane still
    X[1, c["module_now"]] = 1; X[1, c["module_move_10s"]] = 2.0
    X[2, c["module_now"]] = 1; X[2, c["module_rise"]] = 3.0
    assert HandRules().predict(X).tolist() == [I, L, P]
