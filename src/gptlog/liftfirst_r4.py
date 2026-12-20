"""Round 4, offline only (after the site B exam; all eight videos seen; not a test).

Round 3 (liftfirst_r3.py, unchanged) with two rules for the lift start, chosen from the
flaw site B1 exposed (four lifts with a placed lift-off and end were dropped because the
start fallback gave Hooking zero length):
1. Reader edge: when the start search ends with the reader saying the frame is already
   down at the first picture of its earliest window ("already true at the window start"),
   the start is at or before that first second, so the labels use it. Likewise, still "no"
   at the last picture: the latest second it saw. (This is round 3's start_edge_fill.)
2. A lift with a lift-off is always a lift: a start from any fallback is kept at least
   1 s before the lift-off, so Hooking never has zero length.
Uses only saved answers: CacheOnlyClient refuses any question that was not asked before.
"""

from .liftfirst_r3 import LiftFirst3, R3_DEFAULTS
from .packs import PackClient

R4_DEFAULTS = dict(R3_DEFAULTS, start_edge_fill=True, min_hooking_s=1)


class CacheOnlyClient(PackClient):
    def create(self, body, tag=""):
        import hashlib
        import json
        key = hashlib.sha256(json.dumps(body).encode()).hexdigest()
        if not (self.answers_dir / f"{key}.json").exists():
            raise RuntimeError(f"round 4 is offline: question {tag!r} was never asked")
        return super().create(body, tag)


class LiftFirst4(LiftFirst3):
    def __init__(self, video_id, client, cfg=None, log=print, hint_csv=None):
        super().__init__(video_id, client, dict(R4_DEFAULTS, **(cfg or {})), log=log, hint_csv=hint_csv)
        self.record["method"] = "round4_offline_after_exam"

    def time_lift(self, span, L, n):
        out = super().time_lift(span, L, n)
        h = out.get("start_hint")
        if h and out.get("start_fill"):
            lift_i = h["liftoff_index_used"]
            f = out["start_fill"]
            if f["index"] > lift_i - self.cfg["min_hooking_s"]:
                f["index"] = lift_i - self.cfg["min_hooking_s"]
                f["kept_before_liftoff"] = True
        st = out.get("start")
        if st and st.get("edge") and st.get("bracket") and h:
            # the edge itself must also stay before the lift-off
            lo = self.ll.idx_of[st["bracket"][0]]
            if lo > h["liftoff_index_used"] - self.cfg["min_hooking_s"]:
                st["bracket"][0] = self.real[h["liftoff_index_used"] - self.cfg["min_hooking_s"]]
        return out
