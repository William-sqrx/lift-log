import numpy as np

from liftlog import track
from liftlog.track import LOAD_FEATURES

YARD = np.array([0.2, 0.8, 0.1, 0.1])


def col(name):
    return LOAD_FEATURES.index(name)


def scene():
    """Second 0-19: the module waits next to a yard module; 20-39: it is lifted 3 heights;
    40-59: the detector loses it (seated against the building); yard module always seen."""
    cands = []
    for i in range(60):
        boxes = [YARD]
        if i < 20:
            boxes.append([0.5, 0.8, 0.1, 0.1])
        elif i < 40:
            boxes.append([0.5, 0.8 - 0.3 * (i - 19) / 20, 0.1, 0.1])
        cands.append(np.array(boxes))
    return np.arange(1, 61), cands


def test_load_is_the_module_that_was_carried_and_is_held_when_lost():
    fid, cands = scene()
    boxes, X = track.follow(fid, cands)
    assert np.all(X[:20, col("load_active")] == 0)            # nothing carried yet
    assert X[45, col("load_active")] == 1 and X[45, col("load_seen_now")] == 0
    assert np.isclose(boxes[45, 1], 0.5)                       # held at its last position
    assert X[45, col("load_since_seen_s")] == 6
    assert X[45, col("load_travel")] > 2.5
    assert np.all(X[:, col("static_modules_now")] >= 1)       # the yard module, every second


def test_only_the_past_is_used_and_a_new_span_forgets():
    fid, cands = scene()
    _, X = track.follow(fid, cands)
    later = cands[:30] + [np.zeros((0, 4))] * 30
    _, X2 = track.follow(fid, later)
    assert np.array_equal(X[:30], X2[:30])
    fid2 = np.concatenate([fid[:45], fid[45:] + 100])        # a gap after second 45
    _, X3 = track.follow(fid2, cands)
    assert X3[45, col("load_active")] == 0


def test_static_modules_never_become_the_load():
    fid = np.arange(1, 101)
    _, X = track.follow(fid, [np.array([YARD])] * 100)
    assert np.all(X[:, col("load_active")] == 0)


def _rec(a, b):
    return {"video_id": "X1", "cycle_index": 0, "start_frame": a, "end_frame": b, "duration_s": b - a + 1,
            "complete": True, "start_observed": True, "end_observed": True,
            "hooking_s": 10, "lifting_s": 10, "positioning_s": 10, "returning_s": 10, "idling_s": 0}


def test_r2_merges_a_piece_without_a_pick_up():
    fid = np.arange(1, 1001)
    cyc = [_rec(100, 300), _rec(320, 500), _rec(600, 800)]
    out = track.merge_without_new_load(cyc, events=[150, 650], frame_ids=fid)
    assert [(c["start_frame"], c["end_frame"]) for c in out] == [(100, 500), (600, 800)]
    assert out[0]["idling_s"] == 19                      # the 19-second gap counted as Idling
    # a piece without a pick-up but more than 60 s after the previous record is kept
    out = track.merge_without_new_load([_rec(100, 300), _rec(400, 500)], events=[150], frame_ids=fid)
    assert len(out) == 2


def test_r2_never_merges_across_a_recording_gap():
    fid = np.concatenate([np.arange(1, 401), np.arange(410, 801)])
    out = track.merge_without_new_load([_rec(100, 400), _rec(410, 500)], events=[150], frame_ids=fid)
    assert len(out) == 2
