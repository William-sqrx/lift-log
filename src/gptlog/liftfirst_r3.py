"""Round 3 of the lift-first method: round 2 (liftfirst.py, unchanged) with these changes,
all chosen on practice videos (E1, D1, C1, C2, A1, A2) and listed in docs/GPT_ONLY.md:

1. Lift start is searched in a window set by a detector hint and the reader's lift-off,
   not from the scan's "frame on module" pictures (which the small pictures could not
   show). Hint: the last second, before the reader's lift-off, at which the detector's crane
   box was still moving (the crane stops slewing over the next module). Window: hint - 30 s
   .. lift-off - 20 s (no hint: lift-off - 300 s .. lift-off - 20 s), never before the
   previous lift's release. The start question is reworded: a frame hanging just above the
   module while workers attach it counts as "come down" (readers said that was what made
   them answer "no" too long).
2. If the reader cannot place the start, the labels use hint + 30 s, or lift-off - 187 s
   when there is no hint (start_from_hint / start_from_prior), counted, never silent.
   (Tried on practice and switched off: 4 window moves for the start and taking the edge the
   reader points to; one lift more found on C2, one fewer timed right on A2.)
3. Release needs the hook seen going back to the pick-up area (a run of "between" pictures
   ending at "pick-up"), not one "between" picture: the hook also swings while a module is
   positioned.
4. A lift cut by a recording gap continues across the gap: the first lift of a later
   stretch with no visible start does not open a new lift.
5. Back-to-back lifts: code allows Returning to run straight into the next Hooking when the
   next lift starts within back_to_back_s of the hook being back; tried at 60 s on practice
   (no lift gained, ends slightly worse), so it is off (0).
6. Bug fix: a lift whose first scan picture already shows the frame on a module no longer
   wraps round to the last picture of the video.
"""

import csv
import statistics
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

from . import prompts_r3 as P3
from . import prompts_r2 as P
from .liftfirst import LiftFirst, R2_DEFAULTS, STEP_ID

ROOT = Path(__file__).resolve().parents[2]

R3_DEFAULTS = dict(R2_DEFAULTS, **{
    "hint_csv": "results/detections_display/{v}.csv",
    "hint_lag_s": 10, "hint_thr": 0.01, "hint_guard_s": 20, "hint_back_s": 600,
    "start_before_hint_s": 30, "start_after_liftoff_s": 20, "start_no_hint_s": 300,
    "fill_hint_offset_s": 30, "fill_prior_hooking_s": 187,
    "back_to_back_s": 0,              # tried 60 s on practice: no lift gained, ends slightly worse; off
    "max_moves": {"start": 2, "liftoff": 2, "placed": 2, "release": 4, "back": 3},
    "start_edge_fill": False,         # tried on practice (with start moves 4): C2 +1 lift found, A2 -1 timed right; off
    "start_mode": "reader",           # "reader": reader first, hint as fill; "hint": hint only (no start reads)
})


class LiftFirst3(LiftFirst):
    def __init__(self, video_id, client, cfg=None, log=print, hint_csv=None):
        super().__init__(video_id, client, dict(R3_DEFAULTS, **(cfg or {})), log=log)
        self.record["method"] = "round3_lift_first"
        self.facts = dict(P.FACTS, start=P3.START_FACT)
        path = hint_csv or (ROOT / self.cfg["hint_csv"].format(v=video_id))
        self.hint_source = str(path)
        self.crane = self.load_crane(path)

    # ------------------------------------------------------------------ detector hint
    def load_crane(self, path):
        n = self.fr.n
        cx, cw = np.full(n, np.nan), np.full(n, np.nan)
        if not Path(path).exists():
            return None
        with open(path) as f:
            for r in csv.DictReader(f):
                i = int(r["second"])
                if i < n and r["crane_cx"]:
                    cx[i], cw[i] = float(r["crane_cx"]), float(r["crane_w"])
        return cx, cw

    def crane_stop(self, liftoff, lo_bound):
        """Last second before lift-off (minus a guard) at which the crane box still moved."""
        if self.crane is None:
            return None
        c = self.cfg
        cx, cw = self.crane
        lag = c["hint_lag_s"]
        for t in range(liftoff - c["hint_guard_s"], max(lag, liftoff - c["hint_back_s"], lo_bound + lag), -1):
            a, b = (cx[t], cw[t]), (cx[t - lag], cw[t - lag])
            if np.isnan(a).any() or np.isnan(b).any():
                continue
            if abs(a[0] - b[0]) > c["hint_thr"] or abs(a[1] - b[1]) > c["hint_thr"]:
                return t
        return None

    # ------------------------------------------------------------------ prompts
    def ask_fact(self, kind, pts, tag, repeat=False):
        """As in round 2, with the round-3 wording of the start fact (self.facts)."""
        c = self.cfg
        bx = self.box(kind)
        ow = min(c["narrow_width"], int(bx[2] - bx[0]))
        step = (self.real[pts[-1]] - self.real[pts[0]]) / max(1, len(pts) - 1)
        text = P.NARROW_PROMPT.format(site=self.ll.site_text, t0=self.real[pts[0]], t1=self.real[pts[-1]],
                                      step=f"{step:.0f}" if step >= 1 else "1", wide_note="",
                                      fact=self.facts[kind], repeat_note=P.REPEAT_NOTE if repeat else "")
        content = [{"type": "input_text", "text": text}]
        for i in pts:
            content += [{"type": "input_text", "text": f"t = {self.real[i]} s"}, self.ll.img(i, bx, ow)]
        ans = self.ask(content, P.NARROW_SCHEMA, "narrow", tag)
        got = {int(a["t"]): a["fact"] for a in ans["answers"]}
        return {"vals": [got.get(self.real[i], "unsure") for i in pts], "evidence": ans.get("evidence", "")}

    # ------------------------------------------------------------------ scan -> lifts
    @staticmethod
    def back_to_pickup(S, a, b):
        """First picture of the run of 'between' pictures that ends with the hook at the pick-up
        area, searched in S[a:b]; None if the hook is not seen going back."""
        for p in range(a, b):
            if S[p]["place"] == "pickup" and S[p]["H"] != "yes":
                m = p
                while m - 1 >= a and S[m - 1]["place"] == "between" and S[m - 1]["H"] != "yes":
                    m -= 1
                return m
        return None

    def lifts_from_scan(self, span, S):
        s0, s1 = span
        hang = [r["H"] == "yes" for r in S]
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
        merged = []
        for r in runs:
            if merged:
                a0, a = merged[-1][0], merged[-1][1]
                reached = [m for m in range(a0, r[0]) if S[m]["place"] == "install"]
                free = bool(reached) and self.back_to_pickup(S, reached[0] + 1, r[0]) is not None
                if not free:
                    if not reached:
                        merged[-1][2] = r[0]
                    merged[-1][1] = r[1]
                    continue
            merged.append([r[0], r[1], r[0]])
        lifts, prev_rel = [], None
        for n, (k1, k2, kl) in enumerate(merged):
            nxt = merged[n + 1][0] if n + 1 < len(merged) else len(S)
            L = {"scan_hang": [S[k1]["t"], S[k2]["t"]]}
            L["min_start"] = prev_rel if prev_rel is not None else s0
            # a lift already under way at the first scan picture of this stretch
            L["open_at_stretch_start"] = n == 0 and (kl == 0 or S[0]["FOM"] == "yes")
            L["liftoff"] = None if kl == 0 else [S[kl - 1]["i"], S[kl]["i"]]
            kp = next((m for m in range(kl, k2 + 1) if S[m]["place"] == "install"), None)
            L["placed"] = [S[kp - 1]["i"], S[kp]["i"]] if kp and kp > kl else (
                [S[k2]["i"], S[min(k2 + 1, len(S) - 1)]["i"]] if k2 + 1 < len(S) else None)
            m = self.back_to_pickup(S, k2 + 1, nxt)
            if m is None and nxt < len(S):
                m = next((q for q in range(k2 + 1, nxt) if self.free(S[q])), nxt)
            L["release"] = [S[m - 1]["i"], S[m]["i"]] if m is not None else None
            prev_rel = S[m]["i"] if m is not None else None
            lifts.append(L)
        return lifts

    # ------------------------------------------------------------------ per lift
    def time_lift(self, span, L, n):
        tag = f"lift{n}"
        s0, s1 = span
        L2 = dict(L, start=None)            # start is searched afterwards, from the lift-off
        out = super().time_lift(span, L2, n)
        out["scan"] = L
        lo_ = out.get("liftoff")
        if L.get("open_at_stretch_start") or not lo_:
            out["start"] = None
            return out
        if lo_.get("found"):
            lift_i = lo_["index"]
        else:
            lift_i = self.ll.idx_of.get(lo_["bracket"][1], L["liftoff"][1])
        c = self.cfg
        hint = self.crane_stop(lift_i, L["min_start"])
        out["start_hint"] = {"crane_stop_index": hint, "crane_stop_second": self.real[hint] if hint is not None else None,
                             "liftoff_index_used": lift_i, "source": self.hint_source}
        hi = lift_i - c["start_after_liftoff_s"]
        lo = (hint - c["start_before_hint_s"]) if hint is not None else lift_i - c["start_no_hint_s"]
        lo = max(lo, L["min_start"], s0)
        fill = (hint + c["fill_hint_offset_s"]) if hint is not None else lift_i - c["fill_prior_hooking_s"]
        fill = min(max(fill, L["min_start"], s0), lift_i)
        out["start_fill"] = {"index": fill, "how": "start_from_hint" if hint is not None else "start_from_prior"}
        if c["start_mode"] == "hint" or hi <= lo:
            out["start"] = {"kind": "start", "found": False, "why": "not asked (hint only)" if c["start_mode"] == "hint"
                            else "empty window", "bracket": [self.real[min(lo, s1 - 1)], self.real[min(max(hi, lo), s1 - 1)]]}
            return out
        try:
            out["start"] = self.narrow("start", lo, hi, span, f"{tag} start")
        except (IndexError, ValueError, KeyError, TypeError) as e:
            out["start"] = {"kind": "start", "found": False, "why": f"error:{type(e).__name__}",
                            "bracket": [self.real[min(lo, s1 - 1)], self.real[min(hi, s1 - 1)]]}
        return out

    # ------------------------------------------------------------------ labels
    def labels(self):
        lab = np.zeros(self.fr.n, dtype=int)
        counts = {"moments": 0, "not_found": 0, "unobserved": 0, "start_from_hint": 0, "start_from_prior": 0,
                  "start_by_reader": 0, "start_from_reader_edge": 0, "back_to_back_joined": 0, "continued_across_gap": 0}
        last_open = None          # label at the end of the previous stretch if a lift was still open
        for (s0, s1), lifts in self.timed:
            seqs = []
            for n, T in enumerate(lifts):
                pos = {}
                for k in ("start", "liftoff", "placed", "release", "back"):
                    r = T.get(k)
                    counts["moments"] += 1
                    if k == "start" and self.cfg["start_edge_fill"] and r is not None and not r.get("found") \
                            and r.get("edge") in ("before", "after") and r.get("bracket"):
                        # the reader answered, but the moment lies outside every window it saw: take the
                        # edge it points to (earliest "yes" seen, or latest "no" seen)
                        lo, hi = (self.ll.idx_of[r["bracket"][0]], self.ll.idx_of[r["bracket"][1]])
                        pos[k] = lo if r["edge"] == "before" else hi
                        counts["start_from_reader_edge"] += 1
                        counts["not_found"] += 1
                        r["filled_index_for_labels"] = pos[k]
                        r["filled_how"] = "start_from_reader_edge"
                    elif k == "start" and r is not None and not r.get("found") and T.get("start_fill"):
                        pos[k] = T["start_fill"]["index"]
                        counts[T["start_fill"]["how"]] += 1
                        counts["not_found"] += 1
                        r["filled_index_for_labels"] = pos[k]
                        r["filled_how"] = T["start_fill"]["how"]
                    elif r is None:
                        pos[k] = s0 if k in ("start", "liftoff") else s1
                        counts["unobserved"] += 1
                    elif r.get("found"):
                        pos[k] = r["index"]
                        if k == "start":
                            counts["start_by_reader"] += 1
                    else:
                        counts["not_found"] += 1
                        lo, hi = (self.ll.idx_of[r["bracket"][0]], self.ll.idx_of[r["bracket"][1]])
                        pos[k] = hi if r.get("edge") == "after" else (lo if r.get("edge") == "before" else (lo + hi) // 2)
                        r["filled_index_for_labels"] = pos[k]
                seq = [pos["start"], pos["liftoff"], pos["placed"], pos["release"], pos["back"]]
                for j in range(1, 5):
                    seq[j] = max(seq[j], seq[j - 1])
                seqs.append([min(max(x, s0), s1) for x in seq])
            # back-to-back: Returning straight into the next Hooking
            for n in range(len(seqs) - 1):
                gap = seqs[n + 1][0] - seqs[n][4]
                if 0 < gap <= self.cfg["back_to_back_s"]:
                    seqs[n][4] = seqs[n + 1][0]
                    counts["back_to_back_joined"] += 1
                elif gap < 0:          # overlap: the next lift starts where this one ends
                    seqs[n + 1][0] = max(seqs[n + 1][0], seqs[n][4])
                    for j in range(1, 5):
                        seqs[n + 1][j] = max(seqs[n + 1][j], seqs[n + 1][j - 1])
            for n, (T, seq) in enumerate(zip(lifts, seqs)):
                first = ("Hooking", seq[0], seq[1])
                if n == 0 and T.get("start") is None and last_open is not None and s0 > 0:
                    first = (last_open, seq[0], seq[1])      # the lift goes on across the recording gap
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

    def run(self):
        rec = super().run()
        sp = [T["start"]["spread_s"] for _, Ls in self.timed for T in Ls
              if T.get("start") and "spread_s" in T["start"]]
        rec["start_repeat_spread_s"] = sp
        rec["hint_source"] = self.hint_source
        return rec
