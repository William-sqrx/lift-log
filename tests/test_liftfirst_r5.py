"""Offline checks for round 5 (src/gptlog/liftfirst_r5.py): bracket-then-narrow with a fake
reader. No pictures, no network."""

import threading

from gptlog.liftfirst_r5 import LiftFirst5, R5_DEFAULTS, motion_points, widen_up


def make(n, change, kind="start5", unsure=()):
    lf = LiftFirst5.__new__(LiftFirst5)
    lf.cfg = dict(R5_DEFAULTS)
    lf.real = list(range(n))
    lf.asked = []
    lf._lock, lf.seen, lf.pairs = threading.Lock(), set(), 0
    lf.change_signal = lambda k, a, b: {t: (5.0 if t == change else 1.0) for t in range(a + 1, b + 1)}

    def ask_fact(k, pts, tag, repeat=False):
        lf.asked.append(list(pts))
        vals = ["unsure" if p in unsure else ("yes" if p >= change else "no") for p in pts]
        return {"vals": vals, "evidence": ""}

    def box(k):
        return (0, 0, 100, 100)

    lf.ask_fact, lf.box = ask_fact, box
    return lf


def test_start_bracket_then_narrow_reaches_2s():
    lf = make(3000, change=1700)
    r = lf.place("start5", 2000, 0, lf.cfg["start_offsets"], lf.cfg["start_far_offsets"], -1, (0, 3000), "t", 0)
    assert r["found"] and r["second"] == 1700
    assert lf.asked[0] == sorted(2000 - o for o in lf.cfg["start_offsets"])


def test_start_far_back_goes_past_640s():
    lf = make(5000, change=1000)
    r = lf.place("start5", 4000, 0, lf.cfg["start_offsets"], lf.cfg["start_far_offsets"], -1, (0, 5000), "t", 0)
    assert r["found"] and r["second"] == 1000
    assert len(r["bracket_tries"]) == 2


def test_start_never_before_bound_and_not_placed_without_no():
    lf = make(3000, change=100)           # began before the previous lift's release (bound 1500)
    r = lf.place("start5", 2000, 1500, lf.cfg["start_offsets"], lf.cfg["start_far_offsets"], -1, (0, 3000), "t", 1500)
    assert not r["found"] and "no bracket" in r["why"]
    assert min(min(p) for p in lf.asked) >= 1500


def test_end_bracket_forward():
    lf = make(3000, change=1333, kind="back")
    r = lf.place("back5", 1200, 2900, lf.cfg["end_offsets"], lf.cfg["end_far_offsets"], +1, (0, 3000), "t", 2900)
    assert r["found"] and r["second"] == 1333


def test_unsure_everywhere_is_not_placed():
    lf = make(3000, change=1700, unsure=set(range(3000)))
    r = lf.place("start5", 2000, 0, lf.cfg["start_offsets"], lf.cfg["start_far_offsets"], -1, (0, 3000), "t", 0)
    assert not r["found"]


def test_widen_up_stays_in_frame():
    bx = widen_up((100, 100, 900, 900), 3840, 2160, 0.15, 0.6)
    assert bx[0] >= 0 and bx[1] >= 0 and bx[2] <= 3840 and bx[3] <= 2160 and bx[1] < 100


def test_dense_strip_is_consecutive_and_last():
    lf = make(3000, change=1700)
    lf.place("start5", 2000, 0, lf.cfg["start_offsets"], lf.cfg["start_far_offsets"], -1, (0, 3000), "t", 0)
    last = lf.asked[-1]
    assert all(b - a == 1 for a, b in zip(last, last[1:])) and 1699 in last and 1700 in last


def test_motion_points_favour_change_and_stay_inside():
    diffs = {t: (20.0 if 150 <= t <= 160 else 1.0) for t in range(101, 400)}
    pts = motion_points(100, 400, diffs, 6, 0.5)
    assert len(pts) == 6 and all(100 < p < 400 for p in pts)
    assert any(150 <= p <= 160 for p in pts)


def test_contradicting_dense_strip_keeps_narrowing():
    lf = make(3000, change=1700)
    calls = {"n": 0}
    base = lf.ask_fact

    def flaky(k, pts, tag, repeat=False):     # first dense strip says "yes" everywhere
        calls["n"] += 1
        if all(b - a == 1 for a, b in zip(pts, pts[1:])) and calls["n"] < 99 and not calls.get("done"):
            calls["done"] = True
            return {"vals": ["yes"] * len(pts), "evidence": ""}
        return base(k, pts, tag, repeat)

    lf.ask_fact = flaky
    r = lf.place("start5", 2000, 0, lf.cfg["start_offsets"], lf.cfg["start_far_offsets"], -1, (0, 3000), "t", 0)
    assert r["found"] and r["second"] < 1700
