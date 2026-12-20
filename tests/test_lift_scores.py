import numpy as np

from liftlog import evaluate


def rec(start, end, vid="X1"):
    return {"video_id": vid, "start_frame": start, "end_frame": end, "duration_s": end - start + 1,
            "complete": True, "start_observed": True, "end_observed": True,
            **{f"{s}_s": 0 for s in ("hooking", "lifting", "positioning", "returning", "idling")}}


def test_found_is_lenient_timed_right_is_not():
    true = [rec(1000, 3000), rec(5000, 7000)]
    ours = [rec(1030, 2980), rec(6000, 7000), rec(9000, 9500)]   # second starts 1000 s late
    cs = evaluate.cycle_scores(true, ours)
    assert cs["matched"] == 2              # both "found" at overlap >= 0.5
    assert cs["timed_right"] == 1          # only the first is within 60 s at both ends
    assert cs["extra_pred"] == 1           # one invented


def test_one_to_one_boundaries_count_misses():
    # two true Hooking>Lifting boundaries, we have one: one pair, one missed
    offs, miss = evaluate.pair_one_to_one([100, 200], [105])
    assert offs == [5] and miss == 1
    # one of our boundaries cannot serve two true ones
    offs, miss = evaluate.pair_one_to_one([100, 110], [104])
    assert offs == [4] and miss == 1


def test_boundaries_of_missed_lifts_are_counted():
    fid = np.arange(1, 101)
    y_true = np.array([0] * 20 + [1] * 20 + [2] * 20 + [3] * 20 + [4] * 20)
    y_pred = np.zeros(100, int)                    # we never see the lift
    true = [rec(21, 100)]
    b = evaluate.boundary_errors(fid, y_true, y_pred, true, [])
    assert sum(v["in_missed_lifts"] for v in b.values()) == 4
    assert all(not v["offsets"] for v in b.values())
