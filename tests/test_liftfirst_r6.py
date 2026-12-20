"""Offline checks for round 6 (src/gptlog/liftfirst_r6.py): guide from a fake person count,
bracket and narrow with a fake reader. No pictures, no model, no network."""

import threading

from gptlog.liftfirst_r6 import LiftFirst6, R6_DEFAULTS


def make(n, change, people_from=None, unsure=()):
    lf = LiftFirst6.__new__(LiftFirst6)
    lf.cfg = dict(R6_DEFAULTS)
    lf.real = list(range(n))
    lf.asked = []
    lf._lock, lf.seen, lf.pairs, lf.shrunk = threading.Lock(), set(), 0, 0
    lf._tl = threading.local()
    lf._tl.crop = (0, 0, 100, 100)
    pf = change if people_from is None else people_from

    class FR:
        video_id = "X"
    lf.fr = FR()
    lf.people = lambda fr, crop, region, secs: {t: (2 if t >= pf else 0) for t in secs}

    def ask_fact(k, pts, tag, repeat=False):
        lf.asked.append(list(pts))
        return {"vals": ["unsure" if p in unsure else ("yes" if p >= change else "no") for p in pts], "evidence": ""}

    lf.ask_fact = ask_fact
    return lf


def test_guide_finds_last_stretch_with_people():
    lf = make(3000, change=1700)
    cand, diffs, cnt = lf.guide((0, 0, 1, 1), (0, 0, 1, 1), 1000, 2000)
    assert cand == 1700 and diffs[1700] == 2.0 and min(cnt) == 1100


def test_guided_start_found_in_few_questions():
    lf = make(3000, change=1700)
    cand, diffs, _ = lf.guide((0, 0, 1, 1), (0, 0, 1, 1), 1000, 2000)
    r = lf.place6(2000, 1000, (0, 3000), "t", cand, diffs)
    assert r["found"] and r["second"] == 1700
    assert r["bracket_tries"][0]["strip"] == "guide" and len(lf.asked) <= 3


def test_wrong_guide_falls_back_to_ladder_and_still_finds_it():
    lf = make(3000, change=1700, people_from=1950)        # detector sees people far too late
    cand, diffs, _ = lf.guide((0, 0, 1, 1), (0, 0, 1, 1), 1000, 2000)
    r = lf.place6(2000, 1000, (0, 3000), "t", cand, diffs)
    assert r["found"] and r["second"] == 1700


def test_no_guide_and_no_no_is_not_placed():
    lf = make(3000, change=0)                               # "yes" everywhere back to the bound
    r = lf.place6(2000, 1500, (0, 3000), "t", None, {})
    assert not r["found"] and "no bracket" in r["why"]
    assert min(min(p) for p in lf.asked) >= 1500
