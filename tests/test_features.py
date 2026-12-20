"""Box features: track cleaning, simple known values, and 'never looks at the future'."""

import numpy as np

from liftlog.features import ALL_FEATURES, CAP_S, clean_track, compute, fill_crane, iou

NAN = [np.nan] * 4
COL = {n: k for k, n in enumerate(ALL_FEATURES)}


def box(cx, cy, w=0.1, h=0.1):
    return [cx, cy, w, h]


def test_iou_known_values():
    a = np.array([box(0.5, 0.5, 0.2, 0.2)])
    assert np.isclose(iou(a, a)[0], 1.0)
    b = np.array([box(0.6, 0.5, 0.2, 0.2)])        # shifted by half a width
    assert np.isclose(iou(a, b)[0], 0.02 / 0.06)   # overlap 0.1 x 0.2, union 0.06
    c = np.array([box(0.9, 0.9, 0.1, 0.1)])
    assert iou(a, c)[0] == 0.0


def test_clean_track_holds_over_short_gaps_only():
    fid = list(range(1, 15))
    b = np.array([box(0.5, 0.5)] * 3 + [NAN] * 2 + [box(0.6, 0.5)] * 3 + [NAN] * 6, float)
    out = clean_track(fid, b, fill_gap=2, min_run=1)
    assert out[3, 0] == 0.5 and out[4, 0] == 0.5          # 2-s miss: last box held
    assert out[8, 0] == 0.6 and out[9, 0] == 0.6           # disappearance noticed 2 s late
    assert np.isnan(out[10:]).all()
    out = clean_track(fid, b, fill_gap=1, min_run=1)
    assert out[3, 0] == 0.5 and np.isnan(out[4, 0])        # gone after more than 1 s missing


def test_clean_track_needs_min_run_seconds_to_appear():
    fid = list(range(1, 11))
    b = np.array([NAN, box(0.5, 0.5), NAN, NAN, NAN, box(0.4, 0.4), box(0.4, 0.4), box(0.4, 0.4), box(0.4, 0.4), NAN], float)
    out = clean_track(fid, b, fill_gap=0, min_run=3)
    assert np.isnan(out[:7, 0]).all()                      # the 1-s blip never shows; real run shows from its 3rd second
    assert out[7, 0] == 0.4 and out[8, 0] == 0.4 and np.isnan(out[9, 0])


def test_clean_track_resets_at_span_breaks():
    fid = [1, 2, 3, 50, 51]
    b = np.array([box(0.5, 0.5)] * 3 + [NAN, NAN], float)
    out = clean_track(fid, b, fill_gap=5, min_run=1)
    assert np.isnan(out[3:]).all()                          # nothing held across the jump


def test_fill_crane_holds_last_box_only():
    fid = [1, 2, 3, 4]
    c = np.array([NAN, box(0.3, 0.3), NAN, box(0.4, 0.4)], float)
    out = fill_crane(fid, c)
    assert np.isnan(out[0, 0]) and out[2, 0] == 0.3 and out[3, 0] == 0.4


def _scene(n=200):
    """Module appears at t=50, rises for 40 s, stays still, disappears at t=150."""
    fid = np.arange(1, n + 1)
    crane = np.array([box(0.5, 0.5, 0.2, 0.6)] * n, float)
    module = np.full((n, 4), np.nan)
    for t in range(50, 150):
        y = 0.8 - 0.01 * min(t - 50, 40)
        module[t] = box(0.4, y, 0.1, 0.1)
    return fid, crane, module


def test_known_feature_values():
    fid, crane, module = _scene()
    X = compute(fid, crane, module, fill_gap=5, min_run=3)
    # appears at index 50, shown from its 3rd second (min_run=3): index 52
    assert X[51, COL["module_now"]] == 0 and X[52, COL["module_now"]] == 1
    assert X[52, COL["module_age_s"]] == 1 and X[61, COL["module_age_s"]] == 10
    # rising 0.01 per second = 0.1 module heights per second
    assert np.isclose(X[70, COL["module_dy_10s"]], 1.0)
    assert np.isclose(X[70, COL["module_move_10s"]], 1.0)
    assert np.isclose(X[62, COL["module_move_10s"]], 1.0)      # window starts where it appeared
    assert np.isclose(X[120, COL["module_move_10s"]], 0.0)     # still by then
    # last real box at index 149; held 5 s (fill_gap), so gone from index 155
    assert X[154, COL["module_now"]] == 1 and X[155, COL["module_now"]] == 0
    assert X[160, COL["since_module_s"]] == 6
    assert X[10, COL["since_module_s"]] == CAP_S                 # never seen yet
    assert np.allclose(X[:, COL["crane_change_30s"]], 0.0)       # crane never moved
    assert np.isclose(X[81, COL["module_share_30s"]], 1.0)
    assert np.isclose(X[66, COL["module_share_30s"]], 15 / 30)


def test_crane_change_sees_a_moving_crane():
    fid, crane, module = _scene()
    crane[100:] = box(0.6, 0.5, 0.2, 0.6)
    X = compute(fid, crane, module)
    assert X[99, COL["crane_change_10s"]] == 0
    assert X[100, COL["crane_change_10s"]] > 0.3
    assert X[115, COL["crane_change_10s"]] == 0                   # 10 s after the move


def test_features_never_use_the_future():
    fid, crane, module = _scene()
    X = compute(fid, crane, module)
    rng = np.random.default_rng(0)
    for t in (30, 55, 100, 149, 170):
        c2, m2 = crane.copy(), module.copy()
        c2[t + 1:] = rng.random((len(fid) - t - 1, 4)) * 0.5 + 0.1
        m2[t + 1:] = rng.random((len(fid) - t - 1, 4)) * 0.5 + 0.1
        X2 = compute(fid, c2, m2)   # default track cleaning, which must be causal too
        X1 = compute(fid, crane, module)
        assert np.allclose(X1[:t + 1], X2[:t + 1]), t
