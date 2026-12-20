"""Round 5: the reader always decides the lift start and end; every boundary is bracketed by
a positive "before" and a positive "after" answer, then narrowed, ending on a strip of
consecutive 1-second frames so movement is seen.

Built on round 3 (liftfirst_r3.py, unchanged): site, scan, lifts from the scan, lift-off,
release and the round-3 search for the end are the same questions (their saved answers are
reused). What is new:

Start (Idling>Hooking), anchored on the reader's lift-off:
1. Crop: the pick-up area, widened and extended upwards so the lifting frame can be seen
   arriving and the workers on the module (fixed per video).
2. Bracket: one strip of that crop at lift-off minus 20, 40, 80, 160, 320, 640 s (never
   before the previous lift's release or the stretch start). If no picture says "not begun",
   the next strip looks further back (1280, 2560, ... s) until that bound. The lift-off
   itself counts as "begun". The hint from the detector is not used and nothing limits how
   far back the search goes except the previous lift.
3. Change signal (offline, no reads): the mean absolute difference between every pair of
   consecutive 1-second frames of the same crop (grey, 192 px wide), over the whole gap
   from the previous lift's release to the lift-off. It never decides anything: it only
   chooses which seconds the reader sees while narrowing (half of the 6 pictures spread
   evenly, half placed where the picture changes most), so seconds where the frame or the
   workers move are shown more often.
4. Narrow: between the latest "not begun" and the first "begun" after it, 6 pictures per
   question; once the bracket is at most dense_max_s wide, one strip of every second in it
   (consecutive frames, nothing skipped) and the first "begun" after the last "not begun"
   is the start.
5. Each start question first shows 3 short reference strips from practice videos (E1, C1,
   D1; never the video being read) with the labelled start of hook-up.
End (Returning>Idling): round 3's answer is kept when it was placed. Otherwise a strip at
release plus 0, 20, 40, 80, 160, 320, 640 s (never past the next lift's lift-off) brackets
it, then it is narrowed the same way (change signal on the round-3 end crop, dense strip).
No fallback: a boundary without a bracket is "not placed" and counted. A lift with a lift-off
is always a lift: an unplaced start is put 1 s before the lift-off (counted); an unplaced end
at the release (counted).
"""

import json
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

from . import prompts_r2 as P
from . import prompts_r5 as P5
from .frames import Frames, clamp_box
from .liftfirst import LiftFirst, STEP_ID
from .liftfirst_r3 import LiftFirst3, R3_DEFAULTS

ROOT = Path(__file__).resolve().parents[2]
_SIGNAL_SLOTS = threading.Semaphore(2)      # keep CPU use low: at most 2 change signals at once

R5_DEFAULTS = dict(R3_DEFAULTS, **{
    "start_offsets": [20, 40, 80, 160, 320, 640],
    "start_far_offsets": [1280, 2560, 5120, 10240],
    "end_offsets": [0, 20, 40, 80, 160, 320, 640],
    "end_far_offsets": [1280, 2560, 5120],
    "narrow5_n": 6, "narrow5_rounds": 8, "dense_max_s": 8, "motion_share": 0.5, "signal_width": 192,
    "start_crop": {"widen": 0.15, "up": 0.6},
    # tile sizes: a strip of 6 fits on 2 sheets (3 in a row), the 9 reference pictures on 1 sheet
    "strip_width": 518, "strip_max_h": 690, "ref_width": 330, "ref_max_h": 330,
    # reference strips (practice videos; times = frame-list index): labelled start of hook-up
    "references": [
        {"video": "E1", "start": 593, "offsets": [-25, 5, 30],
         "zones_from": "results/r3_claude/r3_practice3/E1_answer.json"},
        {"video": "C1", "start": 2721, "offsets": [-25, 5, 30],
         "zones_from": "results/r3_claude/r3_practice3/C1_answer.json"},
        {"video": "D1", "start": 854, "offsets": [-25, 5, 30],
         "zones_from": "results/r3_claude/r3_practice3/D1_answer.json"},
    ],
})


def widen_up(box, w, h, widen, up):
    x0, y0, x1, y1 = box
    bw, bh = x1 - x0, y1 - y0
    return clamp_box([x0 - widen * bw, y0 - up * bh, x1 + widen * bw, y1], w, h, 640, 360)


def motion_points(lo, hi, diffs, n, share):
    """n distinct seconds strictly between lo and hi: (1 - share) of the weight spread evenly,
    share placed by the change signal (diffs[t] = change between t-1 and t, above its median)."""
    inner = list(range(lo + 1, hi))
    if len(inner) <= n:
        return inner
    w = np.array([max(0.0, diffs.get(t, 0.0)) for t in inner])
    w = w - np.median(w)
    w[w < 0] = 0
    even = np.full(len(inner), 1.0 / len(inner))
    wt = (1 - share) * even + (share * w / w.sum() if w.sum() > 0 else share * even)
    cum = np.cumsum(wt)
    cum /= cum[-1]
    pts = []
    for k in range(n):
        q = (k + 0.5) / n
        j = int(np.searchsorted(cum, q))
        pts.append(inner[min(j, len(inner) - 1)])
    pts = sorted(set(pts))
    for t in inner:                       # fill up to n distinct seconds, evenly
        if len(pts) >= n:
            break
        if t not in pts and all(abs(t - p) >= (hi - lo) / (2 * n) for p in pts):
            pts.append(t)
    return sorted(pts)[:n]


class LiftFirst5(LiftFirst3):
    def __init__(self, video_id, client, cfg=None, log=print, hint_csv=None):
        super().__init__(video_id, client, dict(R5_DEFAULTS, **(cfg or {})), log=log, hint_csv=hint_csv)
        self.record["method"] = "round5_bracket_then_dense"
        self._refs = None
        self._lock = threading.Lock()
        self.seen = set()            # seconds of this recording shown to the reader by round-5 questions
        self.pairs = 0               # consecutive frame pairs covered by the change signal

    # ------------------------------------------------------------------ crops and references
    def box(self, kind):
        if kind == "back5":
            return super().box("back")
        if kind == "start5":
            c = self.cfg["start_crop"]
            return widen_up(self.ll.zones["pickup_zone"], self.fr.w, self.fr.h, c["widen"], c["up"])
        return super().box(kind)

    @staticmethod
    def tile_width(bx, max_w, max_h):
        w, h = bx[2] - bx[0], bx[3] - bx[1]
        return int(min(max_w, w, max_h * w / h))

    def references(self):
        if self._refs is None:
            out = []
            for r in self.cfg["references"]:
                if r["video"] == self.v:
                    continue          # never show a video its own labels
                z = json.loads((ROOT / r["zones_from"]).read_text())["stages"]["site"]["zones_px"]
                fr = Frames(r["video"])
                c = self.cfg["start_crop"]
                bx = widen_up(z["pickup_zone"], fr.w, fr.h, c["widen"], c["up"])
                ow = self.tile_width(bx, self.cfg["ref_width"], self.cfg["ref_max_h"])
                for o in r["offsets"]:
                    lab = "no" if o < 0 else "yes"
                    out.append({"type": "input_text", "text": f"REF {r['video']}: {lab} ({o:+d} s)"})
                    out.append({"type": "input_image", "image_url": fr.data_url(r["start"] + o, bx, ow),
                                "detail": "high"})
            self._refs = out
        return self._refs

    def ask_fact(self, kind, pts, tag, repeat=False):
        if kind not in ("start5", "back5"):
            with self._lock:
                self.seen.update(pts)
            return super().ask_fact(kind, pts, tag, repeat)
        bx = self.box(kind)
        ow = self.tile_width(bx, self.cfg["strip_width"], self.cfg["strip_max_h"])
        start = kind == "start5"
        refs = list(self.references()) if start else []
        text = P5.STRIP_PROMPT.format(site=self.ll.site_text, reference=P5.REFERENCE_INTRO if refs else "",
                                      t0=self.real[pts[0]], t1=self.real[pts[-1]],
                                      consecutive=P5.CONSECUTIVE if all(b - a == 1 for a, b in zip(pts, pts[1:])) else "",
                                      where=P5.START_WHERE if start else P5.END_WHERE,
                                      fact=P5.START_FACT if start else P.FACTS["back"])
        content = [{"type": "input_text", "text": text}] + refs
        content.append({"type": "input_text", "text": "This recording:"})
        for i in pts:
            content += [{"type": "input_text", "text": f"t = {self.real[i]} s"}, self.ll.img(i, bx, ow)]
        ans = self.ask(content, P.NARROW_SCHEMA, "narrow", tag)
        with self._lock:
            self.seen.update(pts)
        got = {int(a["t"]): a["fact"] for a in ans["answers"]}
        return {"vals": [got.get(self.real[i], "unsure") for i in pts], "evidence": ans.get("evidence", "")}

    # ------------------------------------------------------------------ change signal
    def change_signal(self, kind, a, b):
        """{t: mean abs grey difference between seconds t-1 and t} over a..b, same crop as asked."""
        bx = self.box(kind)
        w = self.cfg["signal_width"]
        out, prev = {}, None
        with _SIGNAL_SLOTS:
            for t in range(a, b + 1):
                g = np.asarray(self.fr.image(t, bx, w).convert("L"), dtype=np.float32)
                if prev is not None:
                    out[t] = float(np.abs(g - prev).mean())
                prev = g
        with self._lock:
            self.pairs += max(0, b - a)
        return out

    # ------------------------------------------------------------------ bracket then narrow
    def bracket(self, kind, anchor, bound, offsets, far, direction, tag):
        """Positive 'no' (before) and 'yes' (after) around the moment. direction -1: look back from
        an anchor that is 'yes' (start); +1: look forward from an anchor that is 'no' (end)."""
        tries, known = [], {}
        for k, offs in enumerate((offsets, far)):
            pts = sorted({min(max(anchor + direction * o, min(anchor, bound)), max(anchor, bound)) for o in offs})
            if direction < 0 and tries:
                pts = [p for p in pts if p < tries[-1]["pts"][0]]
            if direction > 0 and tries:
                pts = [p for p in pts if p > tries[-1]["pts"][-1]]
            if not pts:
                break
            a = self.ask_fact(kind, pts, f"{tag} bracket{k}")
            tries.append({"pts": pts, "window": [self.real[pts[0]], self.real[pts[-1]]], "answers": a["vals"],
                          "evidence": a["evidence"]})
            known.update({p: v for p, v in zip(pts, a["vals"]) if v != "unsure"})
            if direction < 0:
                known[anchor] = "yes"          # at the lift-off hook-up has begun
            else:
                known.setdefault(anchor, "no")  # at the release the hook is not back yet
            lo, hi = self.split(known)
            if lo is not None:
                return {"lo": lo, "hi": hi, "tries": tries, "known": known}
        return {"lo": None, "hi": None, "tries": tries, "known": known}

    @staticmethod
    def split(known):
        """(latest 'no', first 'yes' after it) or (None, None)."""
        seq = sorted(known.items())
        last_no = max((i for i, (p, v) in enumerate(seq) if v == "no"), default=None)
        if last_no is None:
            return None, None
        yes_after = next((p for p, v in seq[last_no + 1:] if v == "yes"), None)
        return (seq[last_no][0], yes_after) if yes_after is not None else (None, None)

    def narrow5(self, kind, known, diffs, tag):
        c = self.cfg
        rounds = []
        lo, hi = self.split(known)
        for r in range(c["narrow5_rounds"]):
            if hi - lo <= 1:
                break
            dense = hi - lo <= c["dense_max_s"]
            pts = list(range(lo, hi + 1)) if dense else motion_points(lo, hi, diffs, c["narrow5_n"], c["motion_share"])
            a = self.ask_fact(kind, pts, f"{tag} n{r}{' dense' if dense else ''}")
            rounds.append({"window": [self.real[pts[0]], self.real[pts[-1]]], "dense": dense,
                           "seconds": [self.real[p] for p in pts], "answers": a["vals"], "evidence": a["evidence"]})
            if all(v == "unsure" for v in a["vals"]):
                return {"kind": kind, "found": False, "why": "all unsure", "rounds": rounds,
                        "bracket": [self.real[lo], self.real[hi]]}
            if dense:          # the consecutive strip is the closest look: its answers replace earlier ones
                for p, v in zip(pts, a["vals"]):
                    if v != "unsure":
                        known[p] = v
                    else:
                        known.pop(p, None)
            else:
                known.update({p: v for p, v in zip(pts, a["vals"]) if v != "unsure"})
            nlo, nhi = self.split(known)
            if nlo is None:
                return {"kind": kind, "found": False, "why": "no 'no' before a 'yes' left after narrowing",
                        "rounds": rounds, "bracket": [self.real[lo], self.real[hi]]}
            inside = lo <= nlo and nhi <= hi
            lo, hi = nlo, nhi
            if dense and inside:
                break       # settled inside the consecutive strip (an unsure gap there cannot be narrowed)
            # otherwise the dense strip contradicted the bracket: keep narrowing the new bracket
        else:
            return {"kind": kind, "found": False, "why": "too many rounds", "rounds": rounds,
                    "bracket": [self.real[lo], self.real[hi]]}
        return {"kind": kind, "found": True, "index": hi, "second": self.real[hi], "rounds": rounds,
                "unsure_gap_s": self.real[hi] - self.real[lo] - 1}

    def place(self, kind, anchor, bound, offsets, far, direction, span, tag, signal_from):
        br = self.bracket(kind, anchor, bound, offsets, far, direction, tag)
        res = {"kind": kind, "bracket_tries": br["tries"]}
        if br["lo"] is None:
            res.update(found=False, why="no bracket: never a positive answer on both sides")
            return res
        a, b = sorted((signal_from, anchor))
        diffs = self.change_signal(kind, max(a, span[0]), min(b, span[1] - 1))
        r = self.narrow5(kind, br["known"], diffs, f"{tag} narrow")
        r["bracket_tries"] = br["tries"]
        r["bracket_from_strip"] = [self.real[br["lo"]], self.real[br["hi"]]]
        r["signal_pairs"] = len(diffs)
        return r

    # ------------------------------------------------------------------ per lift
    def time_lift(self, span, L, n):
        s0, s1 = span
        tag = f"lift{n}"
        out = LiftFirst.time_lift(self, span, dict(L, start=None), n)     # lift-off, release, end (round 3 questions)
        out["scan"] = L
        lo_ = out.get("liftoff")
        c = self.cfg
        # ---- start
        if L.get("open_at_stretch_start") or not lo_:
            out["start"] = None
        else:
            lift_i = lo_["index"] if lo_.get("found") else self.ll.idx_of.get(lo_["bracket"][1], L["liftoff"][1])
            out["liftoff_anchor"] = lift_i
            bound = max(L["min_start"], s0)
            try:
                out["start"] = self.place("start5", lift_i, bound, c["start_offsets"], c["start_far_offsets"], -1,
                                          span, f"{tag} start", signal_from=bound)
            except (IndexError, ValueError, KeyError, TypeError) as e:
                out["start"] = {"kind": "start5", "found": False, "why": f"error:{type(e).__name__}"}
        # ---- end: keep round 3's placed end, otherwise bracket forward from the release
        b = out.get("back")
        rel = out.get("release")
        if b is not None and not b.get("found") and rel is not None:
            a = rel["index"] if rel.get("found") else self.ll.idx_of.get(rel["bracket"][1], L["release"][1])
            bound = min(L.get("max_end", s1 - 1), s1 - 1)
            try:
                nb = self.place("back5", a, bound, c["end_offsets"], c["end_far_offsets"], +1, span, f"{tag} end",
                                signal_from=bound)
            except (IndexError, ValueError, KeyError, TypeError) as e:
                nb = {"kind": "back5", "found": False, "why": f"error:{type(e).__name__}"}
            nb["round3_answer"] = b
            out["back"] = nb
        return out

    # ------------------------------------------------------------------ labels
    def labels(self):
        lab = np.zeros(self.fr.n, dtype=int)
        counts = {"lifts": 0, "start_placed": 0, "start_not_placed": 0, "start_unobserved": 0,
                  "liftoff_placed": 0, "liftoff_not_placed": 0, "end_placed": 0, "end_not_placed": 0,
                  "end_unobserved": 0, "continued_across_gap": 0}
        last_open = None
        for (s0, s1), lifts in self.timed:
            seqs = []
            for T in lifts:
                counts["lifts"] += 1
                lo_ = T.get("liftoff")
                if lo_ is None:
                    li = s0
                elif lo_.get("found"):
                    li = lo_["index"]
                    counts["liftoff_placed"] += 1
                else:
                    li = self.ll.idx_of.get(lo_["bracket"][1], s0)
                    counts["liftoff_not_placed"] += 1
                st = T.get("start")
                if st is None:
                    si = s0
                    counts["start_unobserved"] += 1
                elif st.get("found"):
                    si = st["index"]
                    counts["start_placed"] += 1
                else:
                    si = max(s0, li - 1)
                    st["label_position_if_not_placed"] = si
                    counts["start_not_placed"] += 1
                si = min(si, max(s0, li - 1)) if li > s0 else si
                pl = T.get("placed")
                pi = pl["index"] if pl else li
                rl = T.get("release")
                if rl is None:
                    ri = s1
                elif rl.get("found"):
                    ri = rl["index"]
                else:
                    a, b = self.ll.idx_of[rl["bracket"][0]], self.ll.idx_of[rl["bracket"][1]]
                    ri = b if rl.get("edge") == "after" else (a if rl.get("edge") == "before" else (a + b) // 2)
                bk = T.get("back")
                if bk is None:
                    ei = s1
                    counts["end_unobserved"] += 1
                elif bk.get("found"):
                    ei = bk["index"]
                    counts["end_placed"] += 1
                else:
                    ei = ri
                    bk["label_position_if_not_placed"] = ei
                    counts["end_not_placed"] += 1
                seq = [si, li, pi, ri, ei]
                for j in range(1, 5):
                    seq[j] = max(seq[j], seq[j - 1])
                seqs.append([min(max(x, s0), s1) for x in seq])
            for n in range(len(seqs) - 1):      # overlap: this lift ends where the next one starts
                if seqs[n + 1][0] < seqs[n][4]:
                    seqs[n][4] = max(seqs[n][3], seqs[n + 1][0])
            for n, (T, seq) in enumerate(zip(lifts, seqs)):
                first = ("Hooking", seq[0], seq[1])
                if n == 0 and T.get("start") is None and last_open is not None and s0 > 0:
                    first = (last_open, seq[0], seq[1])
                    counts["continued_across_gap"] += 1
                for name, a, b in (first, ("Lifting", seq[1], seq[2]),
                                   ("Positioning", seq[2], seq[3]), ("Returning", seq[3], seq[4])):
                    if b > a:
                        lab[a:b] = STEP_ID[name]
                T["seconds"] = [self.real[min(x, self.fr.n - 1)] for x in seq]
            last_open = None
            if lifts and seqs[-1][4] >= s1 and lab[s1 - 1] != 0:
                last_open = {v: k for k, v in STEP_ID.items()}[int(lab[s1 - 1])]
        self.record["counts"] = counts
        return lab

    # ------------------------------------------------------------------ run
    def run(self):
        t0 = time.time()
        self.ll.site()
        self.scan()
        jobs = []
        for span, S in self.scans.items():
            lifts = self.lifts_from_scan(span, S)
            for k, L in enumerate(lifts):        # the end search never goes past the next lift-off
                nxt = lifts[k + 1].get("liftoff") if k + 1 < len(lifts) else None
                L["max_end"] = nxt[0] if nxt else span[1] - 1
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
        self.record["hint_source"] = self.hint_source + " (not used by round 5)"
        scan_seen = {r["i"] for S in self.scans.values() for r in S}
        self.record["frames_seen"] = {"total_seconds": self.fr.n, "scan_pictures": len(scan_seen),
                                      "close_up_seconds_round5_and_reused": len(self.seen),
                                      "any_picture": len(scan_seen | self.seen),
                                      "change_signal_pairs": self.pairs}
        self.record["wall_s"] = round(time.time() - t0, 1)
        return self.record
