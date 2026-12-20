"""Step times: a layer on top of the round 8 lift log. It never changes a lift's start or end.

After the fact, not a test: designed after these videos were scored and their errors looked at.

1. For each lift of round 8, three moments are read closely, each as one visible first movement:
   lift-off (the module begins to go up), placed (the big movements are over; only fine work is
   left) and release (the empty frame begins to leave). Each is bracketed and then narrowed until the last
   "no" and the first "yes" are 1 s apart. No fixed number of seconds is added or taken away.
2. Every stretch outside the lifts that is longer than 2 minutes or touches a recording edge is
   looked at again, every check_step s (wider in very long stretches), with one question: which
   step is under way? Changes are narrowed. This covers recording starts and ends, and restarts
   after a cut. "not sure" stays its own answer (label 5) and is never counted as waiting.
3. Work at a recording edge that belongs to no lift of round 8 is listed as "partly filmed".
"""

import json
import threading
import time
from concurrent.futures import ThreadPoolExecutor

import numpy as np

from . import prompts_r2 as P
from . import prompts_r5 as P5
from . import prompts_steptimes as PS
from .frames import clamp_box
from .liftfirst_r5 import widen_up
from .liftfirst_r8 import ERR, LiftFirst8, even

IDLE, HOOK, LIFT, POS, RET, UNSURE = range(6)
CODE = {"idle": IDLE, "hooking": HOOK, "lifting": LIFT, "positioning": POS, "returning": RET, "not_sure": UNSURE}

ST_DEFAULTS = {
    "tile_w": 510, "tile_h": 335,
    "liftoff_back": [40, 20, 10, 5, 2, 0], "liftoff_far": [80, 160, 320],
    "placed_after": [40, 80, 160, 320, 640, 1280], "placed_ref_before_release": 30,
    "release_back": [60, 30, 15, 7, 3, 0], "release_fwd": [20, 60, 150, 400, 900],
    "spot_pad": {"side": 0.8, "up": 1.0, "down": 0.25}, "spot_min_w": 640,
    "box_w": 1500, "inner": 4, "rounds": 8, "stop_s": 1,
    "check_min_s": 120, "edge_min_s": 5, "check_step": 40, "check_max_n": 36, "check_chunk": 12,
    "change_stop_s": 5, "change_rounds": 2,
}


class StepTimes:
    def __init__(self, video, client, base, cfg=None, log=print):
        self.c = dict(ST_DEFAULTS, **(cfg or {}))
        self.lf = LiftFirst8(video, client, log=lambda s: None)
        self.ll, self.fr, self.real = self.lf.ll, self.lf.fr, self.lf.real
        self.base, self.log, self.v = base, log, video
        self.ll.site()                              # saved answer of round 8, word for word
        self.lock, self.pictures = threading.Lock(), 0

    # ------------------------------------------------------------------ crops
    def spot_wide(self):
        bx = widen_up(self.ll.zones["install_zone"], self.fr.w, self.fr.h, 0.25, 0.9)
        return clamp_box(bx, self.fr.w, self.fr.h, aspect=self.c["tile_w"] / self.c["tile_h"])

    def spot_crop(self, i, tag):
        c, wide = self.c, self.spot_wide()
        ow = min(c["box_w"], wide[2] - wide[0])
        k = (wide[2] - wide[0]) / ow
        h = round((wide[3] - wide[1]) / k)
        text = PS.BOX_PROMPT.format(site=self.ll.site_text, t=self.real[i], w=int(ow), h=h)
        a = self.lf.ask([{"type": "input_text", "text": text}, {"type": "input_text", "text": f"t = {self.real[i]} s"},
                         self.ll.img(i, wide, int(ow))], PS.BOX_SCHEMA, "narrow", f"{tag} spot box")
        x0, x1 = sorted((a["x0"], a["x1"]))
        y0, y1 = sorted((a["y0"], a["y1"]))
        res = {"asked_at": self.real[i], "answer": a, "wide": list(wide)}
        if a["visible"] != "yes" or x1 - x0 < 10 or y1 - y0 < 10:
            return dict(res, used=False, crop=list(wide))
        p, w, hh = c["spot_pad"], x1 - x0, y1 - y0
        b = [wide[0] + k * (x0 - p["side"] * w), wide[1] + k * (y0 - p["up"] * hh),
             wide[0] + k * (x1 + p["side"] * w), wide[1] + k * (y1 + p["down"] * hh)]
        asp = c["tile_w"] / c["tile_h"]
        return dict(res, used=True, crop=list(clamp_box(b, self.fr.w, self.fr.h, c["spot_min_w"], c["spot_min_w"] / asp, aspect=asp)))

    # ------------------------------------------------------------------ one fact, 1 s
    def ask_fact(self, bx, where, fact, pts, tag):
        ow = self.lf.out_w(bx, self.c["tile_w"], self.c["tile_h"], 2.0)
        seq = len(pts) > 1 and all(b - a == 1 for a, b in zip(pts, pts[1:]))
        text = P5.STRIP_PROMPT.format(site=self.ll.site_text, reference="", t0=self.real[pts[0]], t1=self.real[pts[-1]],
                                      consecutive=P5.CONSECUTIVE if seq else "", where=where, fact=fact)
        content = [{"type": "input_text", "text": text}, {"type": "input_text", "text": "This recording:"}]
        for i in pts:
            content += [{"type": "input_text", "text": f"t = {self.real[i]} s"}, self.ll.img(i, bx, ow)]
        ans = self.lf.ask(content, P.NARROW_SCHEMA, "narrow", tag)
        with self.lock:
            self.pictures += len(pts)
        got = {int(a["t"]): a["fact"] for a in ans["answers"]}
        return {i: got.get(self.real[i], "unsure") for i in pts}, ans.get("evidence", "")

    def search(self, kind, bx, where, fact, brackets, tag, ref=None):
        """brackets: lists of seconds asked in turn until a 'no' is followed by a 'yes'. A later
        answer about the same second, seen at closer spacing, replaces the earlier one."""
        known, log = {}, []

        def ask(pts, t):
            pts = sorted(set(pts) | ({ref} if ref is not None else set()))
            v, ev = self.ask_fact(bx, where, fact, pts, t)
            log.append({"seconds": [self.real[p] for p in pts], "answers": [v[p] for p in pts], "evidence": ev})
            known.update({p: x for p, x in v.items() if x != "unsure"})
        res = {"kind": kind, "found": False, "questions": log}
        for k, pts in enumerate(brackets):
            direction = pts and known and (max(pts) < min(known) and self.split(known)[0] is None and "yes" in known.values()
                                           or min(pts) > max(known) and "yes" not in known.values())
            if pts and (k == 0 or direction):
                ask(pts, f"{tag} b{k}")
        for r in range(self.c["rounds"]):
            lo, hi = self.split(known)
            if lo is None or hi is None:
                res["why"] = "no picture before it" if hi is not None else ("not seen by the last picture" if known else "unsure in every picture")
                res["always"] = "yes" if hi is not None else ("no" if known else None)
                return res
            if hi - lo <= self.c["stop_s"]:
                break
            inner = even(lo, hi, self.c["inner"] - (ref is not None and ref != hi))     # six pictures, one sheet
            had = dict(known)
            ask([lo] + inner + [hi], f"{tag} n{r}")
            if all(p not in known for p in inner) or known == had:
                break
        lo, hi = self.split(known)
        if lo is None or hi is None:
            res["why"] = "answers contradict each other"
            return res
        res.update(found=True, index=hi, second=self.real[hi], gap_s=hi - lo - 1)
        return res

    @staticmethod
    def split(known):
        no = max((p for p, v in known.items() if v == "no"), default=None)
        return no, min((p for p, v in known.items() if v == "yes" and (no is None or p > no)), default=None)

    # ------------------------------------------------------------------ per lift
    def idx(self, r, side=1):
        if not r:
            return None
        return r["index"] if r.get("found") else self.ll.idx_of.get((r.get("bracket") or [None, None])[side])

    def lift(self, span, T, nxt_start, n):
        c, (s0, s1), out = self.c, span, {"n": n, "span": list(span)}
        tag = f"lift{n}"
        start = self.idx(T.get("start")) if T.get("start") else None
        lo8, rel8, end8 = self.idx(T.get("liftoff")), self.idx(T.get("release")), T["back"]["index"] if (T.get("back") or {}).get("found") else None
        floor = start if start is not None else s0
        limit = end8 if end8 is not None else (nxt_start if nxt_start is not None else s1 - 1)
        # lift-off
        if lo8 is not None:
            bx = tuple((T.get("module_box") or {}).get("crop") or self.lf.wide_crop())
            near = sorted({max(floor, lo8 - o) for o in c["liftoff_back"]})
            far = sorted({max(floor, lo8 - o) for o in c["liftoff_far"]} - set(near))
            later = sorted({min(limit, lo8 + o) for o in (5, 15, 40)} - {lo8})
            out["liftoff"] = self.guard(self.search, "liftoff", bx, PS.MODULE_WHERE, PS.LIFTOFF_FACT, [near, far, later], f"{tag} liftoff")
        lo = out["liftoff"]["index"] if (out.get("liftoff") or {}).get("found") else (lo8 if lo8 is not None else s0)
        # the spot where the module was set down: one box, shortly before the release
        anchor = rel8 if rel8 is not None else limit
        at = max(lo + 1, anchor - c["placed_ref_before_release"])
        at = min(at, s1 - 1)
        box = out["spot_box"] = self.guard(self.spot_crop, at, tag)
        bx = tuple(box.get("crop") or self.spot_wide())
        # release, then placed (its last picture is the load at its spot)
        if rel8 is not None:
            near = sorted({min(max(lo + 1, rel8 - o), limit) for o in c["release_back"]})
            fwd = sorted({min(rel8 + o, limit) for o in c["release_fwd"]} - set(near))
            fwd = [p for p in fwd if p > rel8]
            back = sorted({max(lo + 1, rel8 - o) for o in (120, 300)} - set(near))
            br = [near, back, fwd]
        else:
            br = [even(at, s1 - 1, 4) + [s1 - 1] if s1 - 1 > at else [s1 - 1]]
        out["release"] = self.guard(self.search, "release", bx, PS.SPOT_WHERE, PS.RELEASE_FACT, br, f"{tag} release")
        rel = out["release"]["index"] if out["release"].get("found") else None
        ref = at if rel is None else max(lo + 1, min(at, rel - 1))
        pts = sorted({lo + o for o in c["placed_after"] if lo + o < ref} | {lo})
        if ref > lo:
            out["placed"] = self.guard(self.search, "placed", bx, PS.SPOT_WHERE, PS.PLACED_FACT, [pts], f"{tag} placed", ref=ref)
        out["bounds"] = {"start": start, "end": end8, "floor": floor, "limit": limit, "ref": ref, "start_before_recording": T.get("start") is None}
        # round 8 placed no start and the module never went up: the rest of the lift before it
        out["no_liftoff_seen"] = bool(T.get("start")) and start is None and (out.get("liftoff") or {}).get("always") == "no"
        return out

    def extent(self, r, cur):
        """(first second of the lift, first second after it) for painting; cur = where the last one stopped."""
        def at(k):
            return r[k]["index"] if (r.get(k) or {}).get("found") else None
        b, (s0, s1) = r["bounds"], r["span"]
        lo, rel = at("liftoff"), at("release")
        a = cur if r["no_liftoff_seen"] else b["start"] if b["start"] is not None else (lo if lo is not None else cur)
        z = b["end"] if b["end"] is not None else rel if rel is not None else (s1 if b["limit"] >= s1 - 1 else b["limit"])
        return a, max(a, z)

    def guard(self, f, *a, **k):
        try:
            return f(*a, **k)
        except ERR as e:
            return {"found": False, "why": f"error:{type(e).__name__}:{e}"}

    # ------------------------------------------------------------------ which step is under way
    def views(self):
        z = self.ll.zones
        a, b = z["pickup_zone"], z["install_zone"]
        u = [min(a[0], b[0]), min(a[1], b[1]), max(a[2], b[2]), max(a[3], b[3])]
        asp = self.c["tile_w"] / self.c["tile_h"]
        return (clamp_box(widen_up(u, self.fr.w, self.fr.h, 0.1, 0.5), self.fr.w, self.fr.h, aspect=asp),
                clamp_box(widen_up(a, self.fr.w, self.fr.h, 0.05, 0.3), self.fr.w, self.fr.h, aspect=asp))

    def ask_steps(self, pts, span, tag):
        s0, s1 = span
        edge = (PS.EDGE_FIRST if pts[0] == s0 else "") + (PS.EDGE_LAST if pts[-1] == s1 - 1 else "")
        text = PS.ACTIVITY_PROMPT.format(site=self.ll.site_text, t0=self.real[pts[0]], t1=self.real[pts[-1]], edge=edge)
        content, (wide, near) = [{"type": "input_text", "text": text}], self.views()
        for i in pts:
            content.append({"type": "input_text", "text": f"t = {self.real[i]} s"})
            content += [self.ll.img(i, b, self.lf.out_w(b, self.c["tile_w"], self.c["tile_h"])) for b in (wide, near)]
        a = self.lf.ask(content, PS.ACTIVITY_SCHEMA, "narrow", tag)
        with self.lock:
            self.pictures += 2 * len(pts)
        got = {int(x["t"]): x for x in a["times"]}
        return {i: (got.get(self.real[i], {}).get("step", "not_sure"), got.get(self.real[i], {}).get("worker_on_module", "unsure"))
                for i in pts}, a["notes"]

    def stretch(self, a, b, span):
        """Which step is under way at each second of [a, b)."""
        c = self.c
        n = min(c["check_max_n"], max(2, round((b - 1 - a) / c["check_step"]) + 1))
        idx = sorted({a + round(k * (b - 1 - a) / (n - 1)) for k in range(n)})
        tag, S, notes = f"check {self.real[a]}-{self.real[b - 1]}", {}, []
        for k in range(0, len(idx), c["check_chunk"]):
            v, nt = self.ask_steps(idx[k:k + c["check_chunk"]], span, f"{tag} c{k}")
            S.update(v)
            notes.append(nt)
        for r in range(c["change_rounds"]):
            K = sorted(S)
            pairs = [(p, q) for p, q in zip(K, K[1:]) if S[p][0] != S[q][0] and q - p > c["change_stop_s"]]
            for p, q in pairs:
                v, nt = self.ask_steps([p] + even(p, q, 4) + [q], span, f"{tag} r{r} {self.real[p]}")
                S.update({i: x for i, x in v.items() if i not in (p, q)})
                notes.append(nt)
        K = sorted(S)
        lab = np.full(b - a, UNSURE)
        for k, p in enumerate(K):
            lab[p - a:(K[k + 1] if k + 1 < len(K) else b) - a] = CODE[S[p][0]]
        return {"a": a, "b": b, "from": self.real[a], "to": self.real[b - 1], "steps": [[self.real[i], *S[i]] for i in K],
                "notes": notes, "_lab": lab}

    # ------------------------------------------------------------------ run
    def stretches(self, rows):
        out = []
        for span in self.ll.spans:
            cur = span[0]
            for r in (r for r in rows if tuple(r["span"]) == tuple(span)):
                a, z = self.extent(r, cur)
                out.append((cur, a, span))
                cur = z
            out.append((cur, span[1], span))
        c = self.c
        return [(a, b, sp) for a, b, sp in out if b - a > c["check_min_s"] or (b - a >= c["edge_min_s"] and (a == sp[0] or b == sp[1]))]

    def paint(self, rows, checks):
        lab, cur, sp = np.array(self.base["labels"]).copy(), 0, None
        for r in rows:
            if r["span"] != sp:
                sp, cur = r["span"], r["span"][0]

            def at(k):
                return r[k]["index"] if (r.get(k) or {}).get("found") else None
            a, z = self.extent(r, cur)
            cur = z
            lo = a if at("liftoff") is None else min(max(a, at("liftoff")), z)
            rel = z if at("release") is None else min(max(lo, at("release")), z)
            lab[a:lo], lab[rel:z] = HOOK, RET
            if r["no_liftoff_seen"]:
                lab[a:rel] = POS
            elif at("placed") is not None:
                pl = min(max(at("placed"), lo), rel)
                lab[lo:pl], lab[pl:rel] = LIFT, POS
            else:                                   # the same answer in every picture, or no answer
                lab[lo:rel] = {"yes": POS, "no": LIFT}.get((r.get("placed") or {}).get("always"), UNSURE)
        for ch in checks:
            lab[ch["a"]:ch["b"]] = ch.pop("_lab")
        return lab

    def run(self):
        t0, jobs = time.time(), []
        for s in self.base["stages"]["lifts"]:
            L = s["lifts"]
            for k, T in enumerate(L):
                nx = self.idx((L[k + 1].get("start") if L[k + 1].get("start") else L[k + 1].get("liftoff")), 0) if k + 1 < len(L) else None
                jobs.append((tuple(s["span"]), T, nx, len(jobs)))
        with ThreadPoolExecutor(12) as ex:
            rows = list(ex.map(lambda j: self.lift(*j), jobs))
            checks = list(ex.map(lambda x: self.stretch(*x), self.stretches(rows)))
        lab = self.paint(rows, checks)
        return {"video": self.v, "layer": "step times on round 8", "cfg": self.c, "lifts": rows, "checks": checks,
                "labels": [int(x) for x in lab], "partly_filmed": self.partly(rows, checks), "pictures": self.pictures,
                "base_lift_table": self.base["lift_table"], "wall_s": round(time.time() - t0)}

    def partly(self, rows, checks):
        """Hook-up, lifting or positioning seen at a recording edge outside every lift of round 8."""
        out = []
        for ch in checks:
            sp = next(s for s in self.ll.spans if s[0] <= ch["a"] < s[1])
            S, R = ch["steps"], [r for r in rows if tuple(r["span"]) == tuple(sp)]
            opens = bool(R) and R[0]["bounds"]["start"] is None and R[0]["bounds"]["start_before_recording"]
            closes = bool(R) and R[-1]["bounds"]["end"] is None
            work = ("hooking", "lifting", "positioning")
            if ch["a"] == sp[0] and S[0][1] in work and not opens:
                e = next((s[0] for s in S if s[1] not in work), S[-1][0])
                out.append({"edge": "recording start", "from": S[0][0], "to": e, "first_step": S[0][1]})
            if ch["b"] == sp[1] and S[-1][1] in work and (len(S) > 1 and S[0][1] not in work or not R) and not (closes and S[-1][1] == "positioning"):
                k = len(S) - 1
                while k and S[k - 1][1] in work:
                    k -= 1
                out.append({"edge": "recording end", "from": S[k][0], "to": S[-1][0], "first_step": S[k][1]})
        return out


def save(rec, path):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(rec, indent=1))
