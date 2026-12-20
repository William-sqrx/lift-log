"""Round 7: one offline rule on round 6's saved answers. No picture is read.

After the fact, not a test: the rule was written after round 6 was scored on these videos and
after the gap between lifts was looked at in the labels.

Rule. One crane does one lift at a time, so a lift cannot start before the previous lift has
ended. When the reader's start was not placed because every definite answer was "yes" (workers
already on the module) all the way back to its search limit (the previous lift's release), the
start goes at the first second after the previous lift's end as the reader placed it (end
index + 1). Placed starts stay. If the previous end was not placed or not observed, the start
stays not placed. With no previous lift in the video the rule does not apply.

Baseline (what does the reader's start answer add?): same lifts and ends, every start at the
previous lift's end + 1, the reader's start answers ignored. First lift of a video: the
reader's start is kept. Previous end not placed or not observed: the start is not placed.

Known before scoring (from the saved answers, no scores looked at): the rule changes 10 starts, 3 in
C2 and 7 in A2. In each, the earliest picture answered "yes" is before the previous end or at most
4 s after it. One A2 start stays not placed because the previous lift's end fell in a recording
gap. In the baseline, a start that would fall before a recording gap is clipped to the first
second after the gap by the label builder (D1's second lift).

Everything else, including how an unplaced start appears in the labels (1 s before the
lift-off) and how overlaps are cut, is round 5/6's own code (LiftFirst5.labels)."""

import copy
from types import SimpleNamespace

from .frames import Frames
from .liftfirst_r5 import LiftFirst5


def workers_all_the_way_back(start):
    """True when the start is unplaced and the reader answered 'yes', never 'no', back to the limit."""
    if start is None or start.get("found") or not start.get("why", "").startswith("no bracket"):
        return False
    vals = [v for t in start.get("bracket_tries", []) for v in t["answers"] if v != "unsure"]
    return bool(vals) and all(v == "yes" for v in vals)


def previous_end(prev):
    b = (prev or {}).get("back")
    return b["index"] if b and b.get("found") else None


def apply(stage_lifts, mode):
    """mode 'rule' or 'baseline'. Returns a changed copy of the record's stages.lifts."""
    assert mode in ("rule", "baseline", "unchanged")
    out, prev = copy.deepcopy(stage_lifts), None
    for sp in out:
        for T in sp["lifts"]:
            st, how = T.get("start"), "as in round 6"
            lo = T.get("liftoff") or {}
            if prev is not None and (mode == "baseline" or (mode == "rule" and workers_all_the_way_back(st))):
                e = previous_end(prev)
                lift_i = lo["index"] if lo.get("found") else None
                if e is None:
                    new, how = {"found": False}, "not placed: previous end not placed"
                elif lift_i is not None and e + 1 >= lift_i:
                    new, how = {"found": False}, "not placed: previous end is not before the lift-off"
                else:
                    new, how = {"found": True, "index": e + 1}, "previous lift's end + 1 s"
                T["start_round6"] = st
                T["start"] = dict(new, kind="start7", why=how)
            T["start_how"] = how
            prev = T
    return out


def labels_of(video, stage_lifts):
    """Round 5/6's label builder on a (changed) record. Returns (labels, counts)."""
    fr = Frames(video)
    lf = LiftFirst5.__new__(LiftFirst5)
    lf.fr, lf.real, lf.record = fr, [f - 1 for f in fr.frame_ids], {}
    lf.ll = SimpleNamespace(idx_of={t: i for i, t in enumerate(lf.real)})
    lf.timed = [(tuple(s["span"]), s["lifts"]) for s in stage_lifts]
    lab = lf.labels()
    return [int(x) for x in lab], lf.record["counts"]
