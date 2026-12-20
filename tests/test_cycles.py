"""Cycle logic: synthetic cases for each rule, then the answer-key check on real labels."""

import pytest

from liftlog import data
from liftlog.cycles import find_cycles, fully_observed, runs, spans

I, H, L, P, R = 0, 1, 2, 3, 4


def seq(*parts):
    """seq((H, 3), (L, 2)) -> [1, 1, 1, 2, 2]"""
    out = []
    for step, n in parts:
        out += [step] * n
    return out


def test_spans_split_on_frame_id_jumps():
    assert spans([1, 2, 3, 7, 8, 20]) == [(0, 3), (3, 5), (5, 6)]
    assert spans([5]) == [(0, 1)]
    assert spans([]) == []


def test_runs():
    assert runs([1, 1, 2, 2, 2, 1]) == [(1, 0, 2), (2, 2, 5), (1, 5, 6)]


def test_two_cycles_complete_then_cut_by_span_end():
    lab = seq((I, 2), (H, 3), (L, 2), (P, 4), (R, 2), (I, 3), (H, 2), (L, 2))
    fid = list(range(1, len(lab) + 1))
    c = find_cycles(fid, lab, "X")
    assert len(c) == 2
    a, b = c
    assert (a["start_frame"], a["end_frame"]) == (3, 13)    # Hooking start .. last Returning
    assert a["complete"] and a["start_observed"] and a["end_observed"]
    assert a["duration_s"] == 11                             # inclusive
    assert (a["hooking_s"], a["lifting_s"], a["positioning_s"], a["returning_s"], a["idling_s"]) == (3, 2, 4, 2, 0)
    assert (b["start_frame"], b["end_frame"]) == (17, 20)    # runs to the span end
    assert not b["complete"] and b["start_observed"] and not b["end_observed"]


def test_frames_before_first_hooking_belong_to_no_cycle():
    lab = seq((P, 5), (R, 2), (I, 2), (H, 2), (L, 1), (P, 1), (R, 1))
    c = find_cycles(list(range(1, len(lab) + 1)), lab)
    assert len(c) == 1 and c[0]["start_frame"] == 10


def test_cycle_never_crosses_a_gap():
    # Hooking just before a recording gap, Lifting just after (like D1 2127-2213)
    lab = seq((H, 3), (L, 2)) + seq((L, 2), (P, 2), (R, 2))
    fid = [1, 2, 3, 4, 5] + [100, 101, 102, 103, 104, 105]
    c = find_cycles(fid, lab)
    assert len(c) == 1                       # the second span has no Hooking start
    assert c[0]["end_frame"] == 5 and not c[0]["complete"] and not c[0]["end_observed"]


def test_cycle_starting_on_first_frame_of_span_is_not_start_observed():
    lab = seq((H, 2), (L, 2), (P, 2), (R, 2), (I, 2))
    c = find_cycles(list(range(50, 60)), lab)
    assert c[0]["start_frame"] == 50 and not c[0]["start_observed"]
    assert c[0]["end_frame"] == 57 and c[0]["end_observed"] and c[0]["complete"]
    assert not fully_observed(c[0])


def test_complete_cycle_ending_on_last_frame_is_not_end_observed():
    lab = seq((I, 1), (H, 2), (L, 2), (P, 2), (R, 2))
    c = find_cycles(list(range(1, 10)), lab)
    assert c[0]["complete"] and not c[0]["end_observed"]


def test_idling_inside_cycle_and_return_after_idle():
    # Returning, a long stop, then the hook moves again: the cycle ends at the last Returning
    lab = seq((H, 2), (L, 2), (P, 2), (R, 1), (I, 5), (R, 2), (I, 3), (H, 1))
    c = find_cycles(list(range(1, len(lab) + 1)), lab)
    assert c[0]["end_frame"] == 14
    assert c[0]["idling_s"] == 5 and c[0]["returning_s"] == 3
    assert c[0]["duration_s"] == sum(c[0][f"{s}_s"] for s in ("idling", "hooking", "lifting", "positioning", "returning"))


def test_missing_step_makes_cycle_incomplete():
    lab = seq((H, 2), (L, 2), (R, 2), (I, 2), (H, 2), (L, 1), (P, 1), (R, 1), (I, 1))
    c = find_cycles(list(range(1, len(lab) + 1)), lab)
    assert not c[0]["complete"] and c[0]["end_frame"] == 8   # frame before the next Hooking
    assert c[0]["end_observed"]                                # not cut by the span end
    assert c[1]["complete"]


@pytest.mark.skipif(not (data.BUNDLE / "metadata" / "cycles.csv").exists(), reason="bundle not on disk")
def test_answer_key_reproduces_dataset_cycles():
    truth = data.load_cycles()
    ours = []
    for v in data.videos():
        fid, lab = data.load_actions(v["video_id"])
        ours += find_cycles(fid, lab, v["video_id"])
    keys = ["video_id", "cycle_index", "start_frame", "end_frame", "complete", "start_observed", "end_observed"]
    assert len(ours) == len(truth) == 41
    assert [[r[k] for k in keys] for r in ours] == [[r[k] for k in keys] for r in truth]
    assert sum(fully_observed(r) for r in ours) == 28
