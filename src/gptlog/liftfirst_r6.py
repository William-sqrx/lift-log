"""Round 6: round 5 (liftfirst_r5.py, frozen, unchanged) with one change, the start question.

After the fact, not a blind test: the start question was changed after round 5 was scored on
these videos and after the coordinator looked at one B1 start.

Start (Idling>Hooking), anchored on the reader's lift-off as in round 5:
1. Module box: one question per lift shows the pick-up area at lift-off - 20 s and + 25 s
   and asks for the box around the module that is lifted (as it sits before the lift).
2. Close-up: that box, widened 20% each side, 60% of its height above (people standing on the
   roof) and 25% below (people at the corners), at camera resolution (tiles at most 760 px
   wide; a crop wider than that is shrunk and counted).
3. Fact: "a worker is on top of the module being picked up, or at its corners attaching
   slings" (prompts_r6.START_FACT). No reference strips.
4. Guide, no reads: the generic COCO RF-DETR Nano counts people with their feet on or at the
   module box, every second over the last guide_back_s before the lift-off (never before the
   previous lift's release). The first second of the last stretch with people (gaps under
   guide_gap_s) is where the first strip looks; half of each narrowing strip goes where the
   count changes. It never places a boundary.
5. Bracket and narrow as round 5: the first strip is around the guide (if any) plus lift-off
   - 20 s; if it does not hold a "no" before a "yes", round 5's ladder (lift-off - 20 ... -640,
   then 1280 ...) back to the previous release. Narrow with 6 pictures, then every second
   once the bracket is 8 s or less. No fallback: a start without a bracket is not placed and
   counted; a lift with a lift-off stays a lift.
End: as round 5 (round 3's placed end kept; otherwise round 5's forward bracket).
"""

import threading

import numpy as np

from . import prompts_r5 as P5
from . import prompts_r6 as P6
from . import prompts_r2 as P
from .frames import clamp_box
from .liftfirst import LiftFirst
from .liftfirst_r5 import LiftFirst5, R5_DEFAULTS, widen_up

R6_DEFAULTS = dict(R5_DEFAULTS, **{
    "box_before_s": 20, "box_after_s": 25, "box_width": 1100,
    "module_pad": {"side": 0.20, "up": 0.60, "down": 0.25},
    "feet_pad": {"side": 0.10, "up": 0.0, "down": 0.20},
    "start6_width": 760, "start6_max_h": 690, "start6_max_zoom": 2.0,
    "guide_back_s": 900, "guide_gap_s": 30, "guide_offsets": [-45, -20, -6, 6, 20],
    "guide_width": 500, "guide_thr": 0.5,
})


class LiftFirst6(LiftFirst5):
    def __init__(self, video_id, client, cfg=None, log=print, hint_csv=None, people=None):
        super().__init__(video_id, client, dict(R6_DEFAULTS, **(cfg or {})), log=log, hint_csv=hint_csv)
        self.record["method"] = "round6_worker_on_module"
        self._boxes = {}               # lift-off index -> module crop (full-frame pixels)
        self._tl = threading.local()
        self.people = people           # injectable for tests: f(frames, crop, region, secs) -> {sec: n}
        self.shrunk = 0

    # ------------------------------------------------------------------ module box
    def module_box(self, lift_i, span):
        c = self.cfg
        s0, s1 = span
        base = widen_up(self.ll.zones["pickup_zone"], self.fr.w, self.fr.h, *c["start_crop"].values())
        a, b = max(s0, lift_i - c["box_before_s"]), min(s1 - 1, lift_i + c["box_after_s"])
        bw, bh = base[2] - base[0], base[3] - base[1]     # one picture per sheet, never shrunk on the sheet
        ow = int(min(c["box_width"], bw, (1_080_000 * bw / bh) ** 0.5, 1500 * bw / bh))
        im = self.fr.image(a, base, ow)
        text = P6.BOX_PROMPT.format(site=self.ll.site_text, t1=self.real[a], t2=self.real[b], w=im.width, h=im.height)
        content = [{"type": "input_text", "text": text},
                   {"type": "input_text", "text": f"picture 1: t = {self.real[a]} s"}, self.ll.img(a, base, ow),
                   {"type": "input_text", "text": f"picture 2: t = {self.real[b]} s"}, self.ll.img(b, base, ow)]
        ans = self.ask(content, P6.BOX_SCHEMA, "module_box", f"box {self.real[lift_i]}")
        sc = (base[2] - base[0]) / im.width
        x0, x1 = sorted((ans["x0"], ans["x1"]))
        y0, y1 = sorted((ans["y0"], ans["y1"]))
        ok = ans["module_visible"] != "no" and x1 - x0 >= 8 and y1 - y0 >= 8
        rec = {"answer": ans, "seconds": [self.real[a], self.real[b]], "used": ok}
        if not ok:
            rec["crop"] = list(base)
            rec["why"] = "module box not given: round-5 pick-up crop used"
            rec["region"] = list(base)
            return rec
        mb = [base[0] + x0 * sc, base[1] + y0 * sc, base[0] + x1 * sc, base[1] + y1 * sc]
        w, h = mb[2] - mb[0], mb[3] - mb[1]
        p, f = c["module_pad"], c["feet_pad"]
        rec["module_px"] = [round(v) for v in mb]
        rec["crop"] = list(clamp_box([mb[0] - p["side"] * w, mb[1] - p["up"] * h, mb[2] + p["side"] * w,
                                      mb[3] + p["down"] * h], self.fr.w, self.fr.h, 400, 300))
        rec["region"] = [mb[0] - f["side"] * w, mb[1] - f["up"] * h, mb[2] + f["side"] * w, mb[3] + f["down"] * h]
        return rec

    # ------------------------------------------------------------------ crops and questions
    def box(self, kind):
        if kind == "start6":
            return self._tl.crop
        return super().box(kind)

    def ask_fact(self, kind, pts, tag, repeat=False):
        if kind != "start6":
            return super().ask_fact(kind, pts, tag, repeat)
        bx = self.box(kind)
        bw, bh = bx[2] - bx[0], bx[3] - bx[1]
        # fill the tile (760 x 690 at most): small, far modules are enlarged up to start6_max_zoom
        # times so a worker a few dozen camera pixels tall is easier to see; nothing is added
        ow = int(min(self.cfg["start6_width"], self.cfg["start6_max_h"] * bw / bh, self.cfg["start6_max_zoom"] * bw))
        if ow < bw:
            with self._lock:
                self.shrunk += 1
        text = P5.STRIP_PROMPT.format(site=self.ll.site_text, reference="",
                                      t0=self.real[pts[0]], t1=self.real[pts[-1]],
                                      consecutive=P5.CONSECUTIVE if all(b - a == 1 for a, b in zip(pts, pts[1:])) else "",
                                      where=P6.START_WHERE, fact=P6.START_FACT)
        content = [{"type": "input_text", "text": text}, {"type": "input_text", "text": "This recording:"}]
        for i in pts:
            content += [{"type": "input_text", "text": f"t = {self.real[i]} s"}, self.ll.img(i, bx, ow)]
        ans = self.ask(content, P.NARROW_SCHEMA, "narrow", tag)
        with self._lock:
            self.seen.update(pts)
        got = {int(a["t"]): a["fact"] for a in ans["answers"]}
        return {"vals": [got.get(self.real[i], "unsure") for i in pts], "evidence": ans.get("evidence", "")}

    # ------------------------------------------------------------------ guide
    def guide(self, crop, region, lo, hi):
        secs = list(range(max(lo, hi - self.cfg["guide_back_s"]), hi + 1))
        if self.people is not None:
            cnt = self.people(self.fr, crop, region, secs)
        else:
            from .persons import people_on
            cnt = people_on(self.fr, crop, region, secs, self.cfg["guide_width"], self.cfg["guide_thr"])
        with self._lock:
            self.pairs += max(0, len(secs) - 1)
            self.guide_seconds = getattr(self, "guide_seconds", 0) + len(secs)
        cand, gap = None, 0
        for t in range(hi, secs[0] - 1, -1):      # last stretch with people, walking back from the lift-off
            if cnt.get(t, 0) > 0:
                cand, gap = t, 0
            elif cand is not None:
                gap += 1
                if gap > self.cfg["guide_gap_s"]:
                    break
        diffs = {t: float(abs(cnt.get(t, 0) - cnt.get(t - 1, 0))) for t in secs[1:]}
        return cand, diffs, cnt

    # ------------------------------------------------------------------ bracket then narrow
    def place6(self, lift_i, bound, span, tag, cand, diffs):
        c = self.cfg
        known, tries = {lift_i: "yes"}, []
        strips = []
        if cand is not None:
            g = sorted({min(max(cand + o, bound), lift_i) for o in c["guide_offsets"]} | {max(bound, lift_i - 20)})
            strips.append(("guide", g))
        strips.append(("ladder", sorted({max(bound, lift_i - o) for o in c["start_offsets"]})))
        strips.append(("far", sorted({max(bound, lift_i - o) for o in c["start_far_offsets"]})))
        lo = hi = None
        for name, pts in strips:
            if name == "far":
                pts = [p for p in pts if p < min(known)]
            pts = [p for p in pts if p not in known and p < lift_i]
            if not pts:
                continue
            a = self.ask_fact("start6", pts, f"{tag} bracket-{name}")
            tries.append({"strip": name, "pts": pts, "window": [self.real[pts[0]], self.real[pts[-1]]],
                          "answers": a["vals"], "evidence": a["evidence"]})
            known.update({p: v for p, v in zip(pts, a["vals"]) if v != "unsure"})
            known[lift_i] = "yes"
            lo, hi = self.split(known)
            if lo is not None:
                break
        res = {"kind": "start6", "bracket_tries": tries}
        if lo is None:
            res.update(found=False, why="no bracket: never a 'no' before a 'yes'")
            return res
        r = self.narrow5("start6", known, diffs, f"{tag} narrow")
        r["bracket_tries"] = tries
        r["bracket_from_strip"] = [self.real[lo], self.real[hi]]
        return r

    # ------------------------------------------------------------------ per lift
    def time_lift(self, span, L, n):
        s0, s1 = span
        tag = f"lift{n}"
        # lift-off, release and round 3's end, exactly as in rounds 3-5 (saved answers reused)
        out = LiftFirst.time_lift(self, span, dict(L, start=None), n)
        out["scan"] = L
        lo_ = out.get("liftoff")
        if L.get("open_at_stretch_start") or not lo_:
            out["start"] = None
        else:
            lift_i = lo_["index"] if lo_.get("found") else self.ll.idx_of.get(lo_["bracket"][1], L["liftoff"][1])
            out["liftoff_anchor"] = lift_i
            bound = max(L["min_start"], s0)
            try:
                mb = self.module_box(lift_i, span)
                out["module_box"] = mb
                self._tl.crop = tuple(mb["crop"])
                cand, diffs, cnt = self.guide(tuple(mb["crop"]), tuple(mb["region"]), bound, lift_i)
                out["guide"] = {"first_second_of_last_stretch_with_people": self.real[cand] if cand is not None else None,
                                "seconds_checked": len(cnt), "seconds_with_people": sum(1 for v in cnt.values() if v)}
                out["start"] = self.place6(lift_i, bound, span, f"{tag} start", cand, diffs)
            except (IndexError, ValueError, KeyError, TypeError) as e:
                out["start"] = {"kind": "start6", "found": False, "why": f"error:{type(e).__name__}:{e}"}
        b, rel = out.get("back"), out.get("release")
        c = self.cfg
        if b is not None and not b.get("found") and rel is not None:
            a = rel["index"] if rel.get("found") else self.ll.idx_of.get(rel["bracket"][1], L["release"][1])
            bnd = min(L.get("max_end", s1 - 1), s1 - 1)
            try:
                nb = self.place("back5", a, bnd, c["end_offsets"], c["end_far_offsets"], +1, span, f"{tag} end",
                                signal_from=bnd)
            except (IndexError, ValueError, KeyError, TypeError) as e:
                nb = {"kind": "back5", "found": False, "why": f"error:{type(e).__name__}"}
            nb["round3_answer"] = b
            out["back"] = nb
        return out

    def run(self):
        rec = super().run()
        rec["method"] = "round6_worker_on_module"
        rec["frames_seen"]["close_ups_shrunk_to_760px"] = self.shrunk
        rec["frames_seen"]["guide_seconds_person_detector"] = getattr(self, "guide_seconds", 0)
        rec["frames_seen"]["change_signal_pairs_note"] = ("pairs = consecutive seconds covered by the person guide "
                                                          "(start) and the grey-difference signal (ends)")
        return rec
