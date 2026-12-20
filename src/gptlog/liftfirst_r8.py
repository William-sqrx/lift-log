"""Round 8: rounds 3-7 with a new start and a second, close-up scan.

After the fact, not a test: designed after these videos were scored and after their labels and
frames were looked at. Frozen files of earlier rounds are imported, never changed.

Unchanged: site, the 30 s scan, lifts from the scan, lift-off, release, end, module box (same
questions as round 6; on the eight labelled videos their saved answers are reused).

Second scan. In every stretch longer than gap_min_s in which the scan found no lift (recording
start, release of one lift, lift-off of the next, recording end), close-ups of the pick-up area
every gap_step s. Two or more pictures in a row (unsure ones between allowed) with a module
clear of the ground are a lift of its own, if a picture before them says "no" (or the recording
stretch starts there) and they do not run into the next lift. Its lift-off, release and end are
asked over the same close-up.

Start = the first second at which both hold:
  (a) the lifting frame is back over the module and has come to rest (later lowering does not
      undo this);
  (b) a worker is on the module, at its corners or at roof level in a lift basket beside it, or
      the slings are already attached.
(a) is bracketed backwards from the lift-off (20, 40 ... 640 s, then further) to the previous
lift's release, then narrowed to stop_s. (b) is then asked from (a)'s moment forwards: already
true there means (a) decides; otherwise (b) is bracketed (15, 45, 120 s later, then 260 ... 10 s before the lift-off),
narrowed, and decides. A (b)
that was true before (a) can never be the later one, so it is not searched further back.
A "yes" to (b) must be seen before the lift-off; if none is, the start is not placed.

Where the pictures give no "before" for (a):
  - (a) true back to the search limit, (b) only later: (b) decides.
  - both true back to the limit, limit = previous lift's release: round 7's rule, 1 s after the
    previous lift's end as the reader placed it; not placed if that end was not placed.
  - both true at the first second of a recording stretch: the lift was already under way; its
    start is not in the recording ("before the recording"), as in earlier rounds.
  - any other unplaced start of the first lift of a recording stretch that opens with the empty
    hook still coming back from an unfilmed lift: the end of that return counts as a previous
    lift's end (asked as for any lift), and the start goes 1 s after it.
Otherwise the start is "not placed": null in the output table, counted, never timed right. (The
per-second labels need a Hooking second to count the lift at all; they carry one, flagged.)
"""

import threading
import time
from concurrent.futures import ThreadPoolExecutor

from . import prompts_r2 as P
from . import prompts_r5 as P5
from . import prompts_r8 as P8
from .frames import clamp_box
from .liftfirst import LiftFirst
from .liftfirst_r5 import LiftFirst5, widen_up
from .liftfirst_r6 import LiftFirst6, R6_DEFAULTS

ERR = (IndexError, ValueError, KeyError, TypeError)

R8_DEFAULTS = dict(R6_DEFAULTS, **{
    "gap_min_s": 600, "gap_step": 20, "gap_chunk": 24, "gap_w": 710, "gap_h": 366,   # four or more pictures on one sheet
    "gap_min_yes": 2,
    "tile_w": 510, "tile_h": 335,                       # six pictures on one sheet
    "frame_pad": {"side": 0.35, "up_h": 1.6, "up_w": 0.9, "down": 0.2},
    "worker_w": 760, "worker_h": 560, "worker_zoom": 2.0,
    "a_offsets": [20, 40, 80, 160, 320, 640], "a_far": [1280, 2560, 5120, 10240],
    "b_offsets": [0, 15, 45, 120], "b_late_offsets": [10, 40, 110, 260], "stop_s": 4, "rounds8": 8,
    "target_s": dict(R6_DEFAULTS["target_s"], g_liftoff=5, g_release=5, g_back=3),
    "max_moves": dict(R6_DEFAULTS["max_moves"], g_liftoff=2, g_release=4, g_back=3),
})


def even(lo, hi, n):
    """up to n distinct seconds strictly between lo and hi"""
    inner = range(lo + 1, hi)
    if len(inner) <= n:
        return list(inner)
    return sorted({lo + round((k + 1) * (hi - lo) / (n + 1)) for k in range(n)} - {lo, hi})


class LiftFirst8(LiftFirst6):
    def __init__(self, video_id, client, cfg=None, log=print):
        super().__init__(video_id, client, dict(R8_DEFAULTS, **(cfg or {})), log=log)
        self.record["method"] = "round8_frame_settled_and_worker"
        self.facts = dict(self.facts, **P8.GAP_FACTS)

    # ------------------------------------------------------------------ crops
    def gap_crop(self):
        """The pick-up area as the reader marked it on the site pictures (no extra margin)."""
        return tuple(self.ll.zones["pickup_zone"])

    def wide_crop(self):
        c = self.cfg["start_crop"]
        bx = widen_up(self.ll.zones["pickup_zone"], self.fr.w, self.fr.h, c["widen"], c["up"])
        return clamp_box(bx, self.fr.w, self.fr.h, aspect=self.cfg["tile_w"] / self.cfg["tile_h"])

    def box(self, kind):
        if kind in ("g_liftoff", "g_release"):
            return self.gap_crop()
        if kind == "g_back":
            a, b = self.gap_crop(), super().box("back")
            return (min(a[0], b[0]), min(a[1], b[1]), max(a[2], b[2]), max(a[3], b[3]))
        return super().box(kind)

    def crops8(self, mb):
        c = self.cfg
        if not mb.get("used"):
            return self.wide_crop(), tuple(mb["crop"])
        x0, y0, x1, y1 = mb["module_px"]
        w, h, p = x1 - x0, y1 - y0, c["frame_pad"]
        a = clamp_box([x0 - p["side"] * w, y0 - max(p["up_h"] * h, p["up_w"] * w), x1 + p["side"] * w, y1 + p["down"] * h],
                      self.fr.w, self.fr.h, c["tile_w"], c["tile_h"], aspect=c["tile_w"] / c["tile_h"])
        return a, tuple(mb["crop"])

    def out_w(self, bx, mw, mh, zoom=1.0):
        bw, bh = bx[2] - bx[0], bx[3] - bx[1]
        return int(max(16, min(mw, mh * bw / bh, zoom * bw)))

    # ------------------------------------------------------------------ the two facts
    def ask8(self, which, bx, pts, tag):
        c = self.cfg
        frame = which == "frame"
        ow = self.out_w(bx, c["tile_w"], c["tile_h"]) if frame else self.out_w(bx, c["worker_w"], c["worker_h"], c["worker_zoom"])
        text = P5.STRIP_PROMPT.format(site=self.ll.site_text, reference="", t0=self.real[pts[0]], t1=self.real[pts[-1]],
                                      consecutive=P5.CONSECUTIVE if len(pts) > 1 and all(b - a == 1 for a, b in zip(pts, pts[1:])) else "",
                                      where=P8.FRAME_WHERE if frame else P8.WORKER_WHERE,
                                      fact=P8.FRAME_FACT if frame else P8.WORKER_FACT)
        content = [{"type": "input_text", "text": text}, {"type": "input_text", "text": "This recording:"}]
        for i in pts:
            content += [{"type": "input_text", "text": f"t = {self.real[i]} s"}, self.ll.img(i, bx, ow)]
        ans = self.ask(content, P.NARROW_SCHEMA, "narrow", tag)
        with self._lock:
            self.seen.update(pts)
        got = {int(a["t"]): a["fact"] for a in ans["answers"]}
        return [got.get(self.real[i], "unsure") for i in pts], ans.get("evidence", "")

    def step8(self, which, bx, pts, known, log, tag):
        v, ev = self.ask8(which, bx, pts, tag)
        log.append({"seconds": [self.real[p] for p in pts], "answers": v, "evidence": ev})
        known.update({p: x for p, x in zip(pts, v) if x != "unsure"})

    def narrow8(self, which, bx, known, log, tag):
        """latest 'no' .. first 'yes' after it, down to stop_s. Returns (index or None, unsure gap)."""
        n = 4
        for r in range(self.cfg["rounds8"]):
            lo, hi = self.split(known)
            if lo is None:
                return None, 0
            if hi - lo <= self.cfg["stop_s"]:
                return hi, hi - lo - 1
            inner = even(lo, hi, n)
            pts = [lo] + inner + [hi] if which == "frame" else inner     # the frame's rest is judged against both ends
            before = dict(known)
            self.step8(which, bx, pts, known, log, f"{tag} n{r}")
            if all(known.get(p) is None for p in inner):
                return hi, hi - lo - 1                                     # nothing inside can be told: first 'yes'
            if known == before:
                return None, 0
        return None, 0

    def frame_moment(self, bx, lift_i, bound, tag):
        c, known, log = self.cfg, {lift_i: "yes"}, []
        for k, offs in enumerate((c["a_offsets"], c["a_far"])):
            pts = [p for p in sorted({max(bound, lift_i - o) for o in offs}) if p < min(known)]
            if not pts:
                continue
            self.step8("frame", bx, pts, known, log, f"{tag} frame b{k}")
            known[lift_i] = "yes"
            if self.split(known)[0] is not None:
                break
        res = {"questions": log}
        if self.split(known)[0] is None:
            back = [p for p in known if p != lift_i]
            res.update(found=False, yes_to_limit=bool(back) and min(back) - bound <= 5,
                       why="yes back to the search limit" if back else "unsure in every picture")
            return res
        i, gap = self.narrow8("frame", bx, known, log, f"{tag} frame")
        res.update({"found": True, "index": i, "second": self.real[i], "gap_s": gap} if i is not None
                   else {"found": False, "yes_to_limit": False, "why": "answers contradict each other"})
        return res

    def worker_moment(self, bx, frm, lift_i, tag):
        c, known, log = self.cfg, {}, []
        pts = sorted({min(frm + o, max(frm, lift_i - 1)) for o in c["b_offsets"]})
        self.step8("worker", bx, pts, known, log, f"{tag} worker b0")
        res = {"questions": log}

        def yes_after():
            no = max((p for p, v in known.items() if v == "no"), default=None)
            return min((p for p, v in known.items() if v == "yes" and (no is None or p > no)), default=None), no
        if known.get(frm) == "yes":
            res.update(found=True, at_start=True, index=frm, second=self.real[frm])
            return res
        y, no = yes_after()
        if y is None and lift_i - 1 > pts[-1]:
            self.step8("worker", bx, [p for p in sorted(lift_i - o for o in c["b_late_offsets"]) if p > pts[-1]] or [lift_i - 1], known, log, f"{tag} worker b1")
            y, no = yes_after()
        if y is None:
            res.update(found=False, why="nobody seen at the module before the lift-off")
            return res
        if no is not None:
            y, gap = self.narrow8("worker", bx, known, log, f"{tag} worker")
            if y is None:
                res.update(found=False, why="worker answers contradict each other")
                return res
        else:
            gap = y - frm - 1
        res.update(found=True, at_start=False, index=y, second=self.real[y], gap_s=gap)
        return res

    def start8(self, lift_i, bound, span, mb, tag):
        bxa, bxb = self.crops8(mb)
        res = {"kind": "start8", "crops": {"frame": list(bxa), "worker": list(bxb)}, "found": False}
        a = res["frame"] = self.frame_moment(bxa, lift_i, bound, tag)
        if not a["found"] and not a.get("yes_to_limit"):
            res["why"] = f"frame: {a['why']}"
            return res
        frm = a["index"] if a["found"] else bound
        b = res["worker"] = self.worker_moment(bxb, frm, lift_i, tag)
        if not b["found"]:
            res["why"] = f"worker: {b['why']}"
        elif a["found"] or not b["at_start"]:
            i = b["index"]
            res.update(found=True, index=i, second=self.real[i], how="frame settled" if b["at_start"] else "worker arrived")
        else:
            res["both_true_at_limit"] = True
            res["why"] = "both true back to the search limit"
            if bound == span[0]:
                res["before_recording"] = True
        return res

    # ------------------------------------------------------------------ second scan
    def gap_scan(self, span, lifts):
        c, (s0, s1) = self.cfg, span
        edges, p = [], (s0, True)
        for L in lifts:
            if L.get("liftoff"):
                edges.append((p[0], L["liftoff"][0], p[1], False))
            p = (L["release"][1], False) if L.get("release") else None
            if p is None:
                break
        if p is not None:
            edges.append((p[0], s1 - 1, p[1], True))
        new = []
        for a, b, at_start, at_end in edges:
            if b - a <= c["gap_min_s"]:
                continue
            idx = list(range(a, b + 1, c["gap_step"]))
            bx = self.gap_crop()
            ow = self.out_w(bx, c["gap_w"], c["gap_h"])

            def run(pts):
                text = P8.GAP_PROMPT.format(site=self.ll.site_text, t0=self.real[pts[0]], t1=self.real[pts[-1]], step=c["gap_step"])
                content = [{"type": "input_text", "text": text}]
                for i in pts:
                    content += [{"type": "input_text", "text": f"t = {self.real[i]} s"}, self.ll.img(i, bx, ow)]
                ans = self.ask(content, P8.GAP_SCHEMA, "narrow", f"gap {self.real[pts[0]]}-{self.real[pts[-1]]}")
                got = {int(f["t"]): f for f in ans["frames"]}
                return [{"i": i, "t": self.real[i], "clear": got.get(self.real[i], {}).get("module_clear", "unsure"),
                         "att": got.get(self.real[i], {}).get("frame_attached", "unsure")} for i in pts], ans["notes"]

            with ThreadPoolExecutor(4) as ex:
                out = list(ex.map(run, [idx[k:k + c["gap_chunk"]] for k in range(0, len(idx), c["gap_chunk"])]))
            G = [r for o, _ in out for r in o]
            with self._lock:
                self.gap_pictures = getattr(self, "gap_pictures", 0) + len(G)
                self.seen.update(idx)
            found, dropped = self.lifts_from_gap(G, at_start, at_end, c["gap_min_yes"])
            for L in found:
                L["min_start"] = a
            self.gaps.append({"from": self.real[a], "to": self.real[b], "pictures": G, "notes": [n for _, n in out],
                              "lifts": len(found), "dropped_runs": dropped})
            new += found
        merged = sorted(lifts + new, key=lambda L: L["liftoff"][1] if L.get("liftoff") else s0)
        for k in range(1, len(merged)):          # a start is never searched before the previous release
            if (merged[k].get("gap") or merged[k - 1].get("gap")) and merged[k - 1].get("release"):
                merged[k]["min_start"] = merged[k - 1]["release"][1]
        return merged

    @staticmethod
    def lifts_from_gap(G, at_start, at_end, min_yes):
        runs, k = [], 0
        while k < len(G):
            if G[k]["clear"] == "yes":
                j = k
                while j + 1 < len(G) and G[j + 1]["clear"] != "no":
                    j += 1
                while G[j]["clear"] != "yes":
                    j -= 1
                runs.append((k, j))
                k = j + 1
            else:
                k += 1
        joined = []                              # put down for a moment but never let go: one lift
        for r in runs:
            if joined and not any(G[m]["att"] == "no" for m in range(joined[-1][1] + 1, r[0])):
                joined[-1] = (joined[-1][0], r[1])
            else:
                joined.append(r)
        found, dropped = [], []
        for n, (k1, k2) in enumerate(joined):
            why = None
            no_before = any(G[m]["clear"] == "no" for m in range(0, k1))
            if sum(G[m]["clear"] == "yes" for m in range(k1, k2 + 1)) < min_yes:
                why = "one picture only"
            elif not no_before and not at_start:
                why = "no picture before it with the module standing"
            elif not at_end and k2 == len(G) - 1:
                why = "runs into the next lift"
            if why:
                dropped.append({"from": G[k1]["t"], "to": G[k2]["t"], "why": why})
                continue
            nxt = joined[n + 1][0] if n + 1 < len(joined) else len(G)
            m = next((q for q in range(k2 + 1, nxt) if G[q]["att"] == "no" and G[q]["clear"] != "yes"), None)
            if m is None and not (at_end and nxt == len(G)):
                m = min(nxt, len(G) - 1)
            found.append({"gap": True, "scan_hang": [G[k1]["t"], G[k2]["t"]],
                          "open_at_stretch_start": not no_before,
                          "liftoff": [G[k1 - 1]["i"], G[k1]["i"]] if no_before and k1 > 0 else None,
                          "placed": [G[k2]["i"], G[min(k2 + 1, len(G) - 1)]["i"]],
                          "release": [G[m - 1]["i"], G[m]["i"]] if m is not None else None})
        return found, dropped

    # ------------------------------------------------------------------ per lift
    def moment(self, kind, lo, hi, span, tag):
        try:
            return self.narrow(kind, lo, hi, span, tag)
        except ERR as e:
            return {"kind": kind, "found": False, "why": f"error:{type(e).__name__}",
                    "bracket": [self.real[min(lo, self.fr.n - 1)], self.real[min(hi, self.fr.n - 1)]]}

    def time_lift(self, span, L, n):
        s0, s1 = span
        tag = f"lift{n}"
        if L.get("gap"):
            out = {"scan": L}
            if L["liftoff"]:
                out["liftoff"] = self.moment("g_liftoff", *L["liftoff"], span, f"{tag} g_liftoff")
            a, b = L["placed"]
            out["placed"] = {"kind": "placed", "found": True, "index": (a + b) // 2, "second": self.real[(a + b) // 2], "from_scan": True}
            if L["release"]:
                out["release"] = self.moment("g_release", *L["release"], span, f"{tag} g_release")
                r = out["release"]
                r0 = r["index"] if r.get("found") else L["release"][0]
                out["back"] = self.moment("g_back", r0, min(max(L["release"][1], r0) + self.cfg["back_window"], s1 - 1), span, f"{tag} g_back")
        else:
            out = LiftFirst.time_lift(self, span, dict(L, start=None), n)
            out["scan"] = L
        lo_ = out.get("liftoff")
        if L.get("open_at_stretch_start") or not lo_:
            out["start"] = None
        else:
            lift_i = lo_["index"] if lo_.get("found") else self.ll.idx_of.get(lo_["bracket"][1], L["liftoff"][1])
            out["liftoff_anchor"] = lift_i
            try:
                mb = out["module_box"] = self.module_box(lift_i, span)
                out["start"] = self.start8(lift_i, max(L["min_start"], s0), span, mb, f"{tag} start")
            except ERR as e:
                out["start"] = {"kind": "start8", "found": False, "why": f"error:{type(e).__name__}:{e}"}
        b, rel, c = out.get("back"), out.get("release"), self.cfg
        if not L.get("gap") and b is not None and not b.get("found") and rel is not None:     # as rounds 5 and 6
            a = rel["index"] if rel.get("found") else self.ll.idx_of.get(rel["bracket"][1], L["release"][1])
            bnd = min(L.get("max_end", s1 - 1), s1 - 1)
            try:
                nb = self.place("back5", a, bnd, c["end_offsets"], c["end_far_offsets"], +1, span, f"{tag} end", signal_from=bnd)
            except ERR as e:
                nb = {"kind": "back5", "found": False, "why": f"error:{type(e).__name__}"}
            nb["round3_answer"] = b
            out["back"] = nb
        return out

    # ------------------------------------------------------------------ starts with no "before"
    def opening_return(self, span):
        """Index at which an unfilmed lift's return ends, if this stretch opens with one."""
        S = self.scans.get(span) or []
        if not S or S[0]["H"] == "yes" or S[0]["place"] not in ("install", "between"):
            return None
        m = next((k for k, r in enumerate(S) if r["place"] == "pickup" or r["H"] == "yes"), None)
        if not m or S[m]["H"] == "yes":
            return None
        r = self.moment("back", S[0]["i"], S[m]["i"], span, "opening return")
        self.record.setdefault("opening_returns", []).append(r)
        return r["index"] if r.get("found") else None

    def settle_unplaced(self):
        for span, lifts in self.timed:
            prev = None
            for T in lifts:
                st = T.get("start")
                if st is None:
                    T["start_how"] = "before the recording"
                elif st.get("found"):
                    T["start_how"] = st["how"]
                elif st.get("before_recording") and prev is None:
                    T["start_read"], T["start"], T["start_how"] = st, None, "before the recording"
                else:
                    e, how = None, None
                    if prev is not None and st.get("both_true_at_limit"):
                        b = prev.get("back") or {}
                        e, how = (b["index"] if b.get("found") else None), "previous lift's end + 1 s"
                    elif prev is None:
                        e, how = self.opening_return(span), "end of the opening return + 1 s"
                    if e is not None and e + 1 < T["liftoff_anchor"]:
                        T["start_read"] = st
                        T["start"] = {"kind": "start8", "found": True, "index": e + 1, "second": self.real[e + 1], "how": how}
                        T["start_how"] = how
                    else:
                        T["start_how"] = "not placed: " + st.get("why", "")
                prev = T

    def table(self):
        """One row per lift; a moment that was not placed is null, never a filled-in time."""
        rows = []
        for _, lifts in self.timed:
            for T in lifts:
                def sec(k):
                    r = T.get(k)
                    return r["second"] if r and r.get("found") else None
                rows.append({"start_s": sec("start"), "start_status": T["start_how"], "liftoff_s": sec("liftoff"),
                             "end_s": sec("back"), "end_status": "after the recording" if T.get("back") is None
                             else ("placed" if T["back"].get("found") else "not placed"),
                             "found_by": "close-up scan" if T["scan"].get("gap") else "scan"})
                if rows[-1]["start_s"] is None:
                    T["seconds"][0] = None
        return rows

    # ------------------------------------------------------------------ run
    def run(self):
        t0 = time.time()
        self.gaps = []
        self.ll.site()
        self.scan()
        spans = list(self.scans.items())
        with ThreadPoolExecutor(4) as ex:
            per = list(ex.map(lambda x: (x[0], self.gap_scan(x[0], self.lifts_from_scan(x[0], x[1]))), spans))
        jobs = []
        for span, lifts in per:
            for k, L in enumerate(lifts):
                nxt = lifts[k + 1].get("liftoff") if k + 1 < len(lifts) else None
                L["max_end"] = nxt[0] if nxt else span[1] - 1
            self.log(f"  span {span}: {len(lifts)} lifts, {sum(bool(L.get('gap')) for L in lifts)} of them from the close-up scan")
            jobs += [(span, L, n) for n, L in enumerate(lifts)]
        with ThreadPoolExecutor(16) as ex:
            res = list(ex.map(lambda j: (j[0], self.time_lift(*j)), jobs))
        by = {}
        for span, T in res:
            by.setdefault(span, []).append(T)
        self.timed = list(by.items())
        self.settle_unplaced()
        self.labels_ = LiftFirst5.labels(self)
        st = self.record["stages"]
        self.record["lift_table"] = self.table()
        st["site"] = self.ll.record["stages"]["site"]
        st["close_up_scan"] = self.gaps
        st["lifts"] = [{"span": list(sp), "lifts": L} for sp, L in self.timed]
        scan_seen = {r["i"] for S in self.scans.values() for r in S}
        self.record["frames_seen"] = {"total_seconds": self.fr.n, "scan_pictures": len(scan_seen),
                                      "close_up_scan_pictures": getattr(self, "gap_pictures", 0),
                                      "any_picture": len(scan_seen | self.seen)}
        self.record["wall_s"] = round(time.time() - t0, 1)
        return self.record
