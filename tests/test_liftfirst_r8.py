"""Offline checks for round 8 (src/gptlog/liftfirst_r8.py): fake reader, no pictures."""

import threading

import pytest

from gptlog.liftfirst_r8 import R8_DEFAULTS, LiftFirst8, even


def make(frame_from, worker_from, n=5000, unsure_worker=()):
    lf = LiftFirst8.__new__(LiftFirst8)
    lf.cfg, lf.real, lf.asked = dict(R8_DEFAULTS), list(range(n)), []
    lf._lock, lf.seen, lf.record, lf.scans = threading.Lock(), set(), {}, {}
    lf.crops8 = lambda mb: ((0, 0, 1, 1), (0, 0, 1, 1))

    def ask8(which, bx, pts, tag):
        lf.asked.append((which, list(pts)))
        t0 = frame_from if which == "frame" else worker_from
        return ["unsure" if which == "worker" and p in unsure_worker else ("yes" if p >= t0 else "no") for p in pts], ""
    lf.ask8 = ask8
    return lf


@pytest.mark.parametrize("frame, worker, want, how", [(1500, 1200, 1500, "frame settled"), (1300, 1700, 1700, "worker arrived"),
                                                      (1015, 1990, 1990, "worker arrived"), (1900, 1900, 1900, "frame settled")])
def test_the_later_fact_decides(frame, worker, want, how):
    lf = make(frame, worker)
    r = lf.start8(2000, 1000, (0, 5000), {}, "t")
    assert r["found"] and r["how"] == how and 0 <= r["index"] - want <= 3
    assert len(lf.asked) <= 10


def test_frame_there_all_along_lets_the_worker_decide():
    r = make(0, 1700).start8(2000, 1000, (0, 5000), {}, "t")
    assert r["found"] and r["how"] == "worker arrived" and 1700 <= r["index"] <= 1703


def test_both_true_at_the_limit_is_not_a_time():
    r = make(0, 0).start8(2000, 1000, (0, 5000), {}, "t")
    assert not r["found"] and r["both_true_at_limit"] and "before_recording" not in r and "index" not in r
    assert make(0, 0).start8(300, 0, (0, 5000), {}, "t")["before_recording"]


def test_nobody_seen_is_not_placed():
    r = make(1500, 9999).start8(2000, 1000, (0, 5000), {}, "t")
    assert not r["found"] and "nobody" in r["why"]


def lift(start, anchor, end):
    return {"start": start, "liftoff_anchor": anchor, "back": {"found": True, "index": end, "second": end} if end else {"found": False}}


def test_settle_unplaced():
    lf = make(0, 0)
    lim = {"found": False, "both_true_at_limit": True, "why": "both"}
    lf.timed = [((0, 5000), [lift(dict(lim, before_recording=True), 300, 900), lift(dict(lim), 1500, None), lift(dict(lim), 2500, 3000),
                             lift({"found": False, "why": "worker: nobody"}, 4000, 4500)])]
    lf.settle_unplaced()
    L = lf.timed[0][1]
    assert L[0]["start"] is None and L[0]["start_how"] == "before the recording"
    assert L[1]["start"]["index"] == 901 and L[1]["start_how"] == "previous lift's end + 1 s"
    assert not L[2]["start"]["found"] and L[2]["start_how"].startswith("not placed")      # previous end not placed
    assert not L[3]["start"]["found"]                                                      # nobody seen: no silent filling


def test_opening_return_counts_as_a_previous_end():
    lf = make(0, 0)
    S = [{"i": i, "H": "no", "place": p} for i, p in ((0, "install"), (30, "between"), (60, "pickup"))]
    lf.scans = {(0, 5000): S}
    lf.narrow = lambda kind, lo, hi, span, tag: {"found": True, "index": 58}
    lf.timed = [((0, 5000), [lift({"found": False, "why": "frame: unsure in every picture"}, 225, 500)])]
    lf.settle_unplaced()
    assert lf.timed[0][1][0]["start"]["index"] == 59
    S[0]["place"] = "pickup"
    assert lf.opening_return((0, 5000)) is None


def G(clear, att):
    return [{"i": 15 * k, "t": 15 * k, "clear": {"y": "yes", "n": "no", "u": "unsure"}[c], "att": {"y": "yes", "n": "no", "u": "unsure"}[a]}
            for k, (c, a) in enumerate(zip(clear, att))]


def test_lifts_from_the_close_up_scan():
    f = LiftFirst8.lifts_from_gap
    L, d = f(G("nnnyyuynnnn", "nyyyyyyyynn"), False, False, 2)
    assert len(L) == 1 and L[0]["liftoff"] == [30, 45] and L[0]["release"] == [120, 135] and not d
    assert f(G("nnnynnn", "nnnynnn"), False, False, 2)[0] == []                 # one picture only
    assert f(G("yyynnn", "yyynnn"), False, False, 2)[0] == []                   # never seen standing before it
    assert f(G("yyynnn", "yyynnn"), True, False, 2)[0][0]["open_at_stretch_start"]
    assert f(G("nnnyyy", "nnyyyy"), False, False, 2)[0] == []                   # it is the next lift
    assert f(G("nnnyyy", "nnyyyy"), False, True, 2)[0][0]["release"] is None    # still hanging when the recording ends
    assert len(f(G("nyynyynn", "yyyyyynn"), False, False, 2)[0]) == 1           # put down, never let go


def test_even():
    assert even(10, 13, 4) == [11, 12]
    assert even(0, 100, 4) == [20, 40, 60, 80]


def test_choice_rule_and_marks():
    import sys
    from pathlib import Path
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
    import r8_liftlog as C
    p = {"timed_right": 20, "invented": 2, "found": 30, "median_start": 10}
    assert C.choose(dict(p, timed_right=21, invented=9), p) == "round 8"
    assert C.choose(p, p) == "round 7" and C.choose(dict(p, invented=1), p) == "round 8"
    assert C.match_marks([(0, 100), (200, 300)], [(210, 310), (0, 30)]) == {1: 0}
