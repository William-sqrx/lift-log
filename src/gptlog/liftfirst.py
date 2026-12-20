"""Round 2: "lift first". Find the lifts, then time their start and end precisely.

1. Site: 6 reduced whole frames -> pick-up and installation zones (same prompt as round 1).
2. Scan: reduced whole frames every 30 s; per picture three visible facts: is a module
   hanging from the crane, where is the hook, is the lifting frame down on a module.
3. Lifts: each run of "module hanging" pictures is the carrying part of a lift. Two runs
   belong to the same lift unless, between them, a picture shows the frame free (no
   module hanging and the frame not on a module): a pause never ends a lift, only
   positive evidence that the frame came free does.
4. Narrowing: for each lift, four moments are located by asking one yes/no fact over
   6 close-ups spread across a window, then over the smaller window between the last
   "no" and the first "yes", until the pictures are 1 s apart (lift start and end) or
   10 s apart (liftoff, release). The moment the module reaches its place (Positioning
   begins) is soft even for people (29 s between two people) and is taken from the scan
   (middle of the 30 s bracket) to save pictures. The lift-start and lift-end questions are
   asked a second time at the finest spacing (independent second reading); the result
   is the mean, and the spread is reported.
   Moments: start (frame onto the module = first second of Hooking), liftoff (Lifting
   begins), placed (Positioning begins), release (frame free = Returning begins), back
   (empty hook has finished coming back = the lift has ended).
5. Labels: Hooking [start, liftoff), Lifting [liftoff, placed), Positioning [placed,
   release), Returning [release, back), Idling everywhere else.

Nothing overrides the reader silently: a moment the reader cannot place (all "unsure",
or still "no" after the window has been moved twice) is marked not_found, counted, and
filled from its scan bracket for the per-second labels only.
"""

import statistics
import time
from concurrent.futures import ThreadPoolExecutor

import numpy as np

from . import prompts_r2 as P
from .frames import clamp_box
from .pipeline import LiftLog, DEFAULTS, spans_of  # noqa: F401

STEP_ID = {"Idling": 0, "Hooking": 1, "Lifting": 2, "Positioning": 3, "Returning": 4}

R2_DEFAULTS = {
    "site_frames": 6, "site_width": 768,
    "scan_step": 30, "scan_width": 512, "scan_chunk": 36,
    "narrow_n": 6, "narrow_width": 760,          # 760 px: two close-ups fit on one sheet without shrinking
    "target_s": {"start": 1, "back": 1, "liftoff": 10, "placed": 10, "release": 10},
    "narrow_placed": False,                       # placed is soft even for people (29 s): taken from the scan
    "repeat_final": ["start", "back"],
    "max_rounds": 9, "max_moves": {"start": 4, "liftoff": 2, "placed": 2, "release": 4, "back": 3},
    "move_min_s": 60, "back_window": 90,
}
ZONE_OF = {"start": "pickup_zone", "liftoff": "pickup_zone", "placed": "install_zone",
           "release": "install_zone", "back": "both"}


class LiftFirst:
    def __init__(self, video_id, client, cfg=None, log=print):
        self.cfg = dict(R2_DEFAULTS, **(cfg or {}))
        base = dict(DEFAULTS, site_frames=self.cfg["site_frames"], site_width=self.cfg["site_width"])
        self.ll = LiftLog(video_id, client, base, log=log)
        self.v, self.fr, self.real, self.log = video_id, self.ll.fr, self.ll.real, log
        self.record = {"video": video_id, "method": "round2_lift_first", "cfg": self.cfg, "stages": {}}

    # ---------------------------------------------------------------- helpers
    def ask(self, content, schema, name, tag):
        ans, _ = self.ll.ask(content, schema, name, tag)
        return ans

    def box(self, kind):
        z = self.ll.zones
        if ZONE_OF[kind] == "both":
            a, b = z["pickup_zone"], z["install_zone"]
            bx = [min(a[0], b[0]), min(a[1], b[1]), max(a[2], b[2]), max(a[3], b[3])]
            return clamp_box(bx, self.fr.w, self.fr.h, 640, 360)
        return z[ZONE_OF[kind]]

    # ---------------------------------------------------------------- 1 + 2
    def scan(self):
        c = self.cfg
        jobs = []
        for s0, s1 in self.ll.spans:
            idx = list(range(s0, s1, c["scan_step"]))
            if idx[-1] != s1 - 1:
                idx.append(s1 - 1)
            for k in range(0, len(idx), c["scan_chunk"]):
                jobs.append(((s0, s1), idx[k:k + c["scan_chunk"]]))

        def run(job):
            span, idxs = job
            text = P.SCAN_PROMPT.format(site=self.ll.site_text, t0=self.real[idxs[0]], t1=self.real[idxs[-1]],
                                        step=c["scan_step"])
            content = [{"type": "input_text", "text": text}]
            for i in idxs:
                content += [{"type": "input_text", "text": f"t = {self.real[i]} s"}, self.ll.img(i, None, c["scan_width"])]
            ans = self.ask(content, P.SCAN_SCHEMA, "scan", f"scan {self.real[idxs[0]]}-{self.real[idxs[-1]]}")
            got = {int(f["t"]): f for f in ans["frames"]}
            out = []
            for i in idxs:
                f = got.get(self.real[i], {})
                out.append({"i": i, "t": self.real[i], "H": f.get("module_hanging", "unsure"),
                            "place": f.get("hook_place", "unsure"), "FOM": f.get("frame_on_module", "unsure")})
            return span, out

        with ThreadPoolExecutor(8) as ex:
            res = list(ex.map(run, jobs))
        self.scans = {}
        for span, out in res:
            self.scans.setdefault(span, []).extend(out)
        for span in self.scans:
            self.scans[span].sort(key=lambda r: r["i"])
        self.record["stages"]["scan"] = {f"{s0}-{s1}": v for (s0, s1), v in self.scans.items()}

    # ---------------------------------------------------------------- 3
    def lifts_from_scan(self, span, S):
        """Lifts in one unbroken stretch, with the scan brackets of each moment (indices)."""
        s0, s1 = span
        hang = [r["H"] == "yes" for r in S]
        # a hook that goes from the pick-up area to the installation area carries a module even
        # when the small scan pictures missed the module itself
        last_place = None
        for m, r in enumerate(S):
            if r["place"] == "install" and last_place == "pickup" and not hang[m]:
                hang[m] = True
                r["inferred_hang"] = True
            if r["place"] in ("pickup", "install"):
                last_place = r["place"]
        runs, k = [], 0
        while k < len(S):
            if hang[k]:
                j = k
                while j + 1 < len(S) and (hang[j + 1] or S[j + 1]["H"] == "unsure"):
                    j += 1
                while not hang[j]:
                    j -= 1
                runs.append([k, j])
                k = j + 1
            else:
                k += 1
        # merge runs unless, in between, the hook was seen at the installation area and then away
        # from it (positive evidence the load was set and the frame came free). When runs are
        # merged before the hook reached the installation area, the module was put back or never
        # left: lift-off is searched before the last of those runs (r[2]).
        merged = []
        for r in runs:
            if merged:
                a0, a = merged[-1][0], merged[-1][1]
                reached = [m for m in range(a0, r[0]) if S[m]["place"] == "install"]
                free = bool(reached) and any(self.free(S[m]) for m in range(reached[0] + 1, r[0]))
                if not free:
                    if not reached:
                        merged[-1][2] = r[0]
                    merged[-1][1] = r[1]
                    continue
            merged.append([r[0], r[1], r[0]])
        lifts = []
        prev_end = 0
        for n, (k1, k2, kl) in enumerate(merged):
            nxt = merged[n + 1][0] if n + 1 < len(merged) else len(S)
            L = {"scan_hang": [S[k1]["t"], S[k2]["t"]]}
            # start: first picture from prev_end..k1 with the frame on a module (or hanging)
            b = next((m for m in range(prev_end, k1 + 1) if S[m]["FOM"] == "yes" or hang[m]), k1)
            # step back over "frame on module" (or unsure) pictures at the pick-up area to the last free one
            while b > prev_end and S[b - 1]["FOM"] in ("yes", "unsure") and S[b - 1]["place"] in ("pickup", "unsure"):
                b -= 1
            L["start"] = None if b == 0 and (S[0]["FOM"] == "yes" or hang[0]) else [S[b - 1]["i"], S[b]["i"]]
            L["liftoff"] = None if kl == 0 else [S[kl - 1]["i"], S[kl]["i"]]
            kp = next((m for m in range(kl, k2 + 1) if S[m]["place"] == "install"), None)
            L["placed"] = [S[kp - 1]["i"], S[kp]["i"]] if kp and kp > kl else (
                [S[k2]["i"], S[min(k2 + 1, len(S) - 1)]["i"]] if k2 + 1 < len(S) else None)
            # release: the frame is free once the scan shows the hook away from the installation
            # area (positive evidence); bracket = last picture before that .. that picture
            m = next((m for m in range(k2 + 1, nxt) if self.free(S[m])), None)
            if m is None and nxt < len(S):
                m = nxt
            L["release"] = [S[m - 1]["i"], S[m]["i"]] if m is not None else None
            lifts.append(L)
            prev_end = (m if m is not None else k2) + 1
        return lifts

    @staticmethod
    def free(r):
        """Positive scan evidence that the frame has come free of an installed module."""
        return r["H"] == "no" and r["place"] in ("between", "pickup")

    # ---------------------------------------------------------------- 4
    def narrow(self, kind, lo, hi, span, tag):
        """Locate the first second at which FACTS[kind] is true, between indices lo (no) and hi (yes)."""
        c = self.cfg
        s0, s1 = span
        tgt = c["target_s"][kind]
        bx = self.box(kind)
        ow = min(c["narrow_width"], int(bx[2] - bx[0]))
        rounds, moves = [], 0
        lo, hi = max(lo, s0), min(hi, s1 - 1)
        final_pts = None
        known = {}            # second -> a definite answer from an earlier round of this search
        filled = 0
        for _ in range(c["max_rounds"]):
            n = c["narrow_n"]
            if hi <= lo:      # crash fix 20 Dec 02:12: an empty window (at the recording edge) is not found
                return {"kind": kind, "found": False, "why": "empty window at the recording edge", "rounds": rounds,
                        "filled_from_earlier": filled, "bracket": [self.real[min(lo, s1 - 1)], self.real[min(hi, s1 - 1)]],
                        "edge": "after" if lo >= s1 - 1 else "before"}
            if hi - lo <= (n - 1) * tgt:
                pts = list(range(lo, hi + 1, tgt))
                if pts[-1] != hi:
                    pts.append(hi)
            else:
                pts = sorted({int(round(lo + k * (hi - lo) / (n - 1))) for k in range(n)})
            ans = self.ask_fact(kind, pts, f"{tag} r{len(rounds)}")
            rounds.append({"window": [self.real[pts[0]], self.real[pts[-1]]], "answers": ans["vals"],
                           "evidence": ans["evidence"]})
            v = list(ans["vals"])
            # an "unsure" at a second already answered yes/no in an earlier round keeps that answer
            # (a definite answer is never replaced); counted in filled_from_earlier
            for p_, i in enumerate(pts):
                if v[p_] == "unsure" and i in known:
                    v[p_] = known[i]
                    filled += 1
            for p_, i in enumerate(pts):
                if v[p_] != "unsure":
                    known[i] = v[p_]
            if all(x == "unsure" for x in v):
                return {"kind": kind, "found": False, "why": "all unsure", "rounds": rounds,
                        "bracket": [self.real[lo], self.real[hi]]}
            last_no = max((p for p, x in enumerate(v) if x == "no"), default=-1)
            first_yes = next((p for p in range(last_no + 1, len(v)) if v[p] == "yes"), None)
            mm = c["max_moves"][kind] if isinstance(c["max_moves"], dict) else c["max_moves"]
            if first_yes is None:                       # still "no" at the end: move later
                if moves >= mm or hi >= s1 - 1:
                    return {"kind": kind, "found": False, "why": "not true by the window end", "rounds": rounds,
                            "bracket": [self.real[lo], self.real[hi]], "edge": "after"}
                moves += 1
                w = hi - lo
                lo, hi = pts[last_no] if last_no >= 0 else hi, min(s1 - 1, hi + max(w, c["move_min_s"]))
                continue
            if last_no == -1 and first_yes == 0:        # already true at the first picture: move earlier
                if moves >= mm or lo <= s0:
                    return {"kind": kind, "found": False, "why": "already true at the window start",
                            "rounds": rounds, "bracket": [self.real[lo], self.real[hi]], "edge": "before"}
                moves += 1
                w = hi - lo
                lo, hi = max(s0, lo - max(w, c["move_min_s"])), lo
                continue
            a = pts[last_no] if last_no >= 0 else lo
            b = pts[first_yes]
            at_finest = all(q - p <= tgt for p, q in zip(pts, pts[1:]))
            if b - a <= tgt or at_finest:
                # at the finest spacing an "unsure" between the last no and the first yes cannot be
                # narrowed further: the moment is the first yes, and the gap is recorded
                final_pts = pts
                res = {"kind": kind, "found": True, "index": b, "second": self.real[b], "rounds": rounds,
                       "filled_from_earlier": filled,
                       "unsure_gap_s": self.real[b] - self.real[a] - tgt if b - a > tgt else 0}
                break
            lo, hi = a, b
        else:
            return {"kind": kind, "found": False, "why": "too many rounds", "rounds": rounds, "filled_from_earlier": filled,
                    "bracket": [self.real[lo], self.real[hi]]}
        if kind in c["repeat_final"] and final_pts:
            ans2 = self.ask_fact(kind, final_pts, f"{tag} repeat", repeat=True)
            v = ans2["vals"]
            last_no = max((p for p, x in enumerate(v) if x == "no"), default=-1)
            first_yes = next((p for p in range(last_no + 1, len(v)) if v[p] == "yes"), None)
            res["repeat"] = {"answers": v, "evidence": ans2["evidence"]}
            if first_yes is not None and not (last_no == -1 and first_yes == 0):
                b2 = final_pts[first_yes]
                res["repeat"]["second"] = self.real[b2]
                res["spread_s"] = abs(self.real[b2] - res["second"])
                bm = int(round((b2 + res["index"]) / 2))
                res["index"], res["second"] = bm, self.real[bm]
            else:
                res["repeat"]["second"] = None
        return res

    def ask_fact(self, kind, pts, tag, repeat=False):
        c = self.cfg
        bx = self.box(kind)
        ow = min(c["narrow_width"], int(bx[2] - bx[0]))
        step = (self.real[pts[-1]] - self.real[pts[0]]) / max(1, len(pts) - 1)
        text = P.NARROW_PROMPT.format(site=self.ll.site_text, t0=self.real[pts[0]], t1=self.real[pts[-1]],
                                      step=f"{step:.0f}" if step >= 1 else "1", wide_note="",
                                      fact=P.FACTS[kind], repeat_note=P.REPEAT_NOTE if repeat else "")
        content = [{"type": "input_text", "text": text}]
        for i in pts:
            content += [{"type": "input_text", "text": f"t = {self.real[i]} s"}, self.ll.img(i, bx, ow)]
        ans = self.ask(content, P.NARROW_SCHEMA, "narrow", tag)
        got = {int(a["t"]): a["fact"] for a in ans["answers"]}
        return {"vals": [got.get(self.real[i], "unsure") for i in pts], "evidence": ans.get("evidence", "")}

    # ---------------------------------------------------------------- per lift
    def time_lift(self, span, L, n):
        tag = f"lift{n}"
        out = {"scan": L}
        kinds = ("start", "liftoff", "placed", "release") if self.cfg["narrow_placed"] else ("start", "liftoff", "release")
        jobs = {k: L[k] for k in kinds if L.get(k)}
        if L.get("release"):        # the end is searched from the same scan bracket, at the same time
            jobs["back"] = [L["release"][0], L["release"][1] + self.cfg["back_window"]]
        if not self.cfg["narrow_placed"] and L.get("placed"):
            a, b = L["placed"]
            out["placed"] = {"kind": "placed", "found": True, "index": (a + b) // 2,
                             "second": self.real[(a + b) // 2], "from_scan": True}
        with ThreadPoolExecutor(4) as ex:
            futs = {k: ex.submit(self.narrow, k, b[0], b[1], span, f"{tag} {k}") for k, b in jobs.items()}
            for k, f in futs.items():
                try:
                    out[k] = f.result()
                except (IndexError, ValueError, KeyError, TypeError) as e:   # crash fix 20 Dec 02:12
                    lo, hi = jobs[k]
                    out[k] = {"kind": k, "found": False, "why": f"error:{type(e).__name__}",
                              "bracket": [self.real[min(lo, self.fr.n - 1)], self.real[min(hi, self.fr.n - 1)]]}
        return out

    # ---------------------------------------------------------------- 5
    def labels(self):
        lab = np.zeros(self.fr.n, dtype=int)
        counts = {"moments": 0, "not_found": 0, "unobserved": 0}
        for (s0, s1), lifts in self.timed:
            for T in lifts:
                pos = {}
                for k in ("start", "liftoff", "placed", "release", "back"):
                    r = T.get(k)
                    counts["moments"] += 1
                    if r is None:
                        # cut by the recording edge (start side) or no bracket (end side)
                        pos[k] = s0 if k in ("start", "liftoff") else s1
                        counts["unobserved"] += 1
                    elif r.get("found"):
                        pos[k] = r["index"]
                    else:
                        counts["not_found"] += 1
                        lo, hi = (self.ll.idx_of[r["bracket"][0]], self.ll.idx_of[r["bracket"][1]])
                        pos[k] = hi if r.get("edge") == "after" else (lo if r.get("edge") == "before" else (lo + hi) // 2)
                        r["filled_index_for_labels"] = pos[k]
                seq = [pos["start"], pos["liftoff"], pos["placed"], pos["release"], pos["back"]]
                for j in range(1, 5):                     # keep the order; zero length allowed
                    seq[j] = max(seq[j], seq[j - 1])
                seq = [min(max(x, s0), s1) for x in seq]
                for name, a, b in (("Hooking", seq[0], seq[1]), ("Lifting", seq[1], seq[2]),
                                   ("Positioning", seq[2], seq[3]), ("Returning", seq[3], seq[4])):
                    if b > a:
                        lab[a:b] = STEP_ID[name]
                T["seconds"] = [self.real[min(x, self.fr.n - 1)] for x in seq]
        self.record["counts"] = counts
        return lab

    def run(self):
        t0 = time.time()
        self.ll.site()
        self.log(f"  site: {self.ll.zones}")
        self.scan()
        self.timed = []
        jobs = []
        for span, S in self.scans.items():
            lifts = self.lifts_from_scan(span, S)
            self.log(f"  span {span}: {len(lifts)} lifts from the scan")
            jobs += [(span, L, n) for n, L in enumerate(lifts)]
        with ThreadPoolExecutor(16) as ex:
            res = list(ex.map(lambda j: (j[0], self.time_lift(*j)), jobs))
        by_span = {}
        for span, T in res:
            by_span.setdefault(span, []).append(T)
        self.timed = list(by_span.items())
        self.labels_ = self.labels()
        self.record["stages"]["site"] = self.ll.record["stages"]["site"]
        self.record["stages"]["lifts"] = [{"span": list(sp), "lifts": L} for sp, L in self.timed]
        spreads = [T[k]["spread_s"] for _, Ls in self.timed for T in Ls for k in ("start", "back")
                   if T.get(k) and "spread_s" in T[k]]
        self.record["repeat_spread_s"] = {"n": len(spreads), "values": spreads,
                                          "median": statistics.median(spreads) if spreads else None}
        self.record["wall_s"] = round(time.time() - t0, 1)
        return self.record
