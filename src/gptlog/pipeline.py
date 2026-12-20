"""The GPT-only lift log, stage by stage.

  1 site      8 reduced whole frames -> where modules are picked up and installed (boxes)
  2 coarse    reduced whole frames every COARSE_STEP s, in overlapping chunks -> one step
              label per sampled second
  3 clean     runs shorter than MIN_RUN samples are merged into a neighbour
  4 boundary  for every change between two runs: one narrow question over a short window,
              full-resolution close-ups of the relevant zone every REFINE_STEP s -> the second
              the new step begins (optionally asked REPEATS times; median)
  5 stitch    per-second steps from the refined boundaries; lifts from the dataset
              author's rule (liftlog.cycles.find_cycles)

Times shown to the model are real seconds from the start of the recording (frame id - 1),
so a recording gap appears as a jump in time; windows and chunks never cross a gap.
"""

import json
import statistics
import time
from concurrent.futures import ThreadPoolExecutor

import numpy as np

from . import prompts as P
from .api import MODEL, Client, output_text
from .frames import Frames, clamp_box, to_data_url

STEP_ID = {s: i for i, s in enumerate(P.STEP_NAMES)}
MAX_IMAGES = 48

DEFAULTS = {
    "site_frames": 8, "site_width": 1280,
    "coarse_step": 10, "coarse_core": 24, "coarse_ctx": 6, "coarse_width": 768,
    "min_run": 2,
    "refine_step": 2, "refine_margin": 20, "refine_wide_every": 5, "refine_wide_width": 640,
    "zone_pad": 0.10, "zone_min": (640, 400), "zone_max_w": 1600,
    "focus_frames": 3, "focus_width": 1280, "focus_pad": 0.15, "focus_min": (768, 480), "focus_max_w": 1024,
    "repeats": 1, "reasoning": None, "few_shot": False, "max_shifts": 2,
    "reference": False, "repeat_types": None, "grammar": True, "idle_probe": False,
}


def spans_of(frame_ids):
    out, s = [], 0
    for i in range(1, len(frame_ids) + 1):
        if i == len(frame_ids) or frame_ids[i] != frame_ids[i - 1] + 1:
            out.append((s, i))
            s = i
    return out


# Order of work. Allowed changes: the cycle Idling > Hooking > Lifting > Positioning >
# Returning > Idling, plus Returning > Hooking (next lift without a wait) and
# Idling > Returning (the crane moves the empty hook again after a stop). These are the
# changes in the development videos' labels (E1, D1); no test-site label was used.
CYCLE = ["Idling", "Hooking", "Lifting", "Positioning", "Returning"]
ALLOWED = {("Idling", "Hooking"), ("Hooking", "Lifting"), ("Lifting", "Positioning"),
           ("Positioning", "Returning"), ("Returning", "Idling"), ("Returning", "Hooking"),
           ("Idling", "Returning")}


def apply_grammar(runs):
    """Insert the missing steps where the coarse labels skip ahead in the order of work
    (e.g. Hooking > Positioning gets an empty Lifting run between them, whose two
    boundaries are then asked about in the same window). Changes that go backwards are
    left alone (the boundary questions decide them). Returns (runs, number of insertions)."""
    out, n = [runs[0]], 0
    for r in runs[1:]:
        a, b = out[-1][0], r[0]
        if (a, b) not in ALLOWED and a in CYCLE and b in CYCLE:
            i, j = CYCLE.index(a), CYCLE.index(b)
            path = []
            k = i
            while len(path) < 3:
                k = (k + 1) % len(CYCLE)
                if CYCLE[k] == b:
                    break
                path.append(CYCLE[k])
            if len(path) < 3 and CYCLE[k] == b and not (a == "Returning" and path == ["Idling"]):
                for mid in path:
                    out.append((mid, r[1], out[-1][2]))   # empty run between the two samples
                    n += 1
        out.append(r)
    return out, n


class LiftLog:
    def __init__(self, video_id, client: Client, cfg=None, log=print, examples=None):
        self.v = video_id
        self.fr = Frames(video_id)
        self.cl = client
        self.cfg = dict(DEFAULTS, **(cfg or {}))
        self.log = log
        self.examples = examples or []        # few-shot strips from OTHER videos (see fewshot.py)
        self.real = [f - 1 for f in self.fr.frame_ids]   # real second of each index
        self.idx_of = {t: i for i, t in enumerate(self.real)}
        self.spans = spans_of(self.fr.frame_ids)
        self.record = {"video": video_id, "model": MODEL, "cfg": self.cfg, "stages": {}}

    # ------------------------------------------------------------ helpers
    def ask(self, content, schema, name, tag):
        body = {"model": MODEL, "store": False, "input": [{"role": "user", "content": content}],
                "text": {"format": {"type": "json_schema", "name": name, "schema": schema, "strict": True}}}
        if self.cfg["reasoning"]:
            body["reasoning"] = {"effort": self.cfg["reasoning"]}
        for attempt in range(2):
            resp = self.cl.create(body, tag=tag)
            txt = output_text(resp)
            try:
                return json.loads(txt), resp.get("usage", {})
            except json.JSONDecodeError:
                self.log(f"  unparseable answer for {tag}, asking again")
        raise RuntimeError(f"no parseable answer for {tag}")

    def img(self, idx, crop=None, out_w=None):
        return {"type": "input_image", "image_url": self.fr.data_url(idx, crop, out_w), "detail": "high"}

    # ------------------------------------------------------------ 1 site
    def site(self):
        c = self.cfg
        n = self.fr.n
        picks = [int(round((k + 0.5) * n / c["site_frames"])) for k in range(c["site_frames"])]
        content = [{"type": "input_text", "text": P.SITE_PROMPT.format(n=len(picks))}]
        for i in picks:
            content += [{"type": "input_text", "text": f"t = {self.real[i]} s"}, self.img(i, None, c["site_width"])]
        ans, _ = self.ask(content, P.SITE_SCHEMA, "site", "site")
        W, H = self.fr.w, self.fr.h
        zones = {}
        for z in ("pickup_zone", "install_zone"):
            b = ans[z]["box"]
            if len(b) != 4:
                b = [0, 0, 1000, 1000]
            x0, y0, x1, y1 = (float(v) for v in b)
            x0, x1 = sorted((x0, x1))
            y0, y1 = sorted((y0, y1))
            box = [x0 / 1000 * W, y0 / 1000 * H, x1 / 1000 * W, y1 / 1000 * H]
            pw, ph = (box[2] - box[0]) * c["zone_pad"], (box[3] - box[1]) * c["zone_pad"]
            box = [box[0] - pw, box[1] - ph, box[2] + pw, box[3] + ph]
            zones[z] = clamp_box(box, W, H, *c["zone_min"])
        self.site_ans, self.zones = ans, zones
        self.site_text = ("What the camera shows (from an earlier look at this recording): "
                          f"{ans['camera_view']} Crane: {ans['crane']} "
                          f"Modules are picked up at: {ans['pickup_zone']['description']} "
                          f"Modules are installed at: {ans['install_zone']['description']}")
        self.record["stages"]["site"] = {"frames": [self.real[i] for i in picks], "answer": ans,
                                         "zones_px": zones}
        self.log(f"  site: pickup {zones['pickup_zone']}, install {zones['install_zone']}")
        return ans

    def zone_out_w(self, box):
        w = box[2] - box[0]
        return None if w <= self.cfg["zone_max_w"] else self.cfg["zone_max_w"]

    # ------------------------------------------------------------ 2 coarse
    def coarse(self):
        c = self.cfg
        jobs = []
        for s0, s1 in self.spans:
            samples = list(range(s0, s1, c["coarse_step"]))
            core, ctx = c["coarse_core"], c["coarse_ctx"]
            for k in range(0, len(samples), core):
                lo, hi = max(0, k - ctx), min(len(samples), k + core + ctx)
                jobs.append((samples[lo:hi], set(samples[k:k + core]), (s0, s1)))

        def run(job):
            idxs, core_set, (s0, s1) = job
            t0, t1 = self.real[idxs[0]], self.real[idxs[-1]]
            gap = ""
            text = P.COARSE_PROMPT.format(site=self.site_text, t0=t0, t1=t1, step=c["coarse_step"], gap_note=gap)
            content = [{"type": "input_text", "text": text}]
            for i in idxs:
                content += [{"type": "input_text", "text": f"t = {self.real[i]} s"}, self.img(i, None, c["coarse_width"])]
            ans, _ = self.ask(content, P.COARSE_SCHEMA, "coarse", f"coarse {t0}-{t1}")
            got = {int(r["t"]): r["step"] for r in ans["labels"]}
            out = {}
            for i in idxs:
                if i in core_set:
                    t = self.real[i]
                    if t in got:
                        out[i] = got[t]
                    else:  # missing: nearest answered time
                        near = min(got, key=lambda x: abs(x - t)) if got else None
                        out[i] = got[near] if near is not None else "Idling"
            return out, {"t0": t0, "t1": t1, "notes": ans.get("notes", ""), "missing": sum(
                1 for i in idxs if self.real[i] not in got)}

        with ThreadPoolExecutor(3) as ex:
            res = list(ex.map(run, jobs))
        labels, info = {}, []
        for out, inf in res:
            labels.update(out)
            info.append(inf)
        self.coarse_labels = dict(sorted(labels.items()))
        self.record["stages"]["coarse"] = {"labels": {str(self.real[i]): s for i, s in self.coarse_labels.items()},
                                           "chunks": info}
        self.log(f"  coarse: {len(self.coarse_labels)} samples in {len(jobs)} requests")
        return self.coarse_labels

    # ------------------------------------------------------------ 3 clean
    def clean(self):
        self.optional = set()
        """Runs (label, first sample idx, last sample idx) per span after merging runs
        shorter than min_run samples (not the first or last run of a span) into the
        longer neighbour."""
        out = []
        for s0, s1 in self.spans:
            samp = [(i, l) for i, l in self.coarse_labels.items() if s0 <= i < s1]
            runs = []
            for i, l in samp:
                if runs and runs[-1][0] == l:
                    runs[-1][2] = i
                    runs[-1][3] += 1
                else:
                    runs.append([l, i, i, 1])
            changed = True
            while changed:
                changed = False
                cand = [(r[3], k) for k, r in enumerate(runs) if 0 < k < len(runs) - 1 and r[3] < self.cfg["min_run"]]
                if cand:
                    _, k = min(cand)
                    prev, nxt = runs[k - 1], runs[k + 1]
                    tgt = k - 1 if prev[3] >= nxt[3] else k + 1
                    if tgt == k - 1:
                        prev[2], prev[3] = runs[k][2], prev[3] + runs[k][3]
                    else:
                        nxt[1], nxt[3] = runs[k][1], nxt[3] + runs[k][3]
                    del runs[k]
                    # merge equal neighbours
                    merged = []
                    for r in runs:
                        if merged and merged[-1][0] == r[0]:
                            merged[-1][2], merged[-1][3] = r[2], merged[-1][3] + r[3]
                        else:
                            merged.append(r)
                    runs = merged
                    changed = True
            rr = [(r[0], r[1], r[2]) for r in runs]
            if self.cfg.get("grammar", True):
                rr, nfix = apply_grammar(rr)
                self.grammar_fixes = getattr(self, "grammar_fixes", 0) + nfix
            if self.cfg.get("idle_probe"):
                # a wait between bringing the hook back and the next Hooking is easy to miss at
                # 10 s: ask for it explicitly; it stays empty unless the model finds the stop
                probed = [rr[0]]
                for r in rr[1:]:
                    if probed[-1][0] == "Returning" and r[0] == "Hooking":
                        probed.append(("Idling", r[1], probed[-1][2]))
                        self.optional.add((s0, len(probed) - 1))
                    probed.append(r)
                rr = probed
            out.append(((s0, s1), rr))
        self.runs = out
        self.record["stages"]["grammar_insertions"] = getattr(self, "grammar_fixes", 0)
        self.record["stages"]["clean"] = [{"span_s": [self.real[s0], self.real[s1 - 1]],
                                           "runs": [[l, self.real[a], self.real[b]] for l, a, b in rr]}
                                          for (s0, s1), rr in out]
        return out

    # ------------------------------------------------------------ 4 boundaries
    def zone_for(self, a, b):
        if b in ("Hooking", "Lifting"):
            return "pickup_zone"
        if b in ("Positioning", "Returning"):
            return "install_zone"
        return "install_zone" if a == "Positioning" else "pickup_zone"

    def focus(self, a, b, lo, hi, span):
        """Box (full-size pixels) where the change a>b can be seen, from a few reduced whole
        frames of the window. Falls back to the site zone if the answer is unusable."""
        c = self.cfg
        s0, s1 = span
        lo, hi = max(lo, s0), min(hi, s1 - 1)
        idxs = sorted({int(round(lo + k * (hi - lo) / max(1, c["focus_frames"] - 1))) for k in range(c["focus_frames"])})
        text = P.FOCUS_PROMPT.format(site=self.site_text, n=len(idxs), t0=self.real[idxs[0]], t1=self.real[idxs[-1]],
                                     a=a, b=b, event=P.EVENTS[b])
        content = [{"type": "input_text", "text": text}]
        for i in idxs:
            content += [{"type": "input_text", "text": f"t = {self.real[i]} s"}, self.img(i, None, c["focus_width"])]
        W, H = self.fr.w, self.fr.h
        try:
            ans, _ = self.ask(content, P.FOCUS_SCHEMA, "focus", f"focus {a}>{b} {self.real[idxs[0]]}-{self.real[idxs[-1]]}")
            x0, y0, x1, y1 = (float(v) for v in ans["box"][:4])
            x0, x1 = sorted((x0, x1))
            y0, y1 = sorted((y0, y1))
            if x1 - x0 < 5 or y1 - y0 < 5:
                raise ValueError("empty box")
            box = [x0 / 1000 * W, y0 / 1000 * H, x1 / 1000 * W, y1 / 1000 * H]
            pw, ph = (box[2] - box[0]) * c["focus_pad"], (box[3] - box[1]) * c["focus_pad"]
            box = clamp_box([box[0] - pw, box[1] - ph, box[2] + pw, box[3] + ph], W, H, *c["focus_min"])
            return box, ans.get("what", ""), "model"
        except (ValueError, TypeError, KeyError, IndexError, RuntimeError):
            return self.zones[self.zone_for(a, b)], "", "site_zone"

    def boundary_question(self, a, b, lo, hi, span, rep, box, ref=None):
        """One question over video indices [lo, hi] (inclusive). Returns the answer dict.
        ref: index of a reference picture from earlier in step a (same close-up), shown
        first so the model can compare before and after (variant "reference")."""
        c = self.cfg
        s0, s1 = span
        lo, hi = max(lo, s0), min(hi, s1 - 1)
        ex = self.example_for(a, b)
        n_fixed = (sum(1 for x in ex if x.get("type") == "input_image") if ex else 0) + (2 if ref is not None and ref < lo else 0)
        step = c["refine_step"]
        n_img = lambda st: len(range(lo, hi + 1, st)) + len(range(0, len(range(lo, hi + 1, st)), c["refine_wide_every"]))
        while n_fixed + n_img(step) > MAX_IMAGES:   # the API takes at most 50 images per request
            step += 1
        idxs = list(range(lo, hi + 1, step))
        text = P.BOUNDARY_PROMPT.format(site=self.site_text, t0=self.real[idxs[0]], t1=self.real[idxs[-1]],
                                        step=step, zone_name="the place where this change happens",
                                        gap_note="", a=a, b=b, event=P.EVENTS[b])
        content = []
        if ex:
            content += ex
        content.append({"type": "input_text", "text": ("Now the question. " if ex else "") + text})
        ow = None if box[2] - box[0] <= c["focus_max_w"] else c["focus_max_w"]
        if ref is not None and ref < lo:
            content += [{"type": "input_text", "text": P.REFERENCE_TEXT.format(t=self.real[ref], a=a)},
                        self.img(ref, None, c["refine_wide_width"]), self.img(ref, box, ow),
                        {"type": "input_text", "text": "The pictures for the question follow."}]
        for k, i in enumerate(idxs):
            content.append({"type": "input_text", "text": f"t = {self.real[i]} s"})
            if k % c["refine_wide_every"] == 0:
                content.append(self.img(i, None, c["refine_wide_width"]))
            content.append(self.img(i, box, ow))
        ans, _ = self.ask(content, P.BOUNDARY_SCHEMA, "boundary",
                          f"boundary {a}>{b} {self.real[idxs[0]]}-{self.real[idxs[-1]]} r{rep}")
        ans["window"] = [self.real[idxs[0]], self.real[idxs[-1]]]
        ans["step_s"] = step
        return ans

    def example_for(self, a, b):
        if not self.cfg["few_shot"]:
            return None
        for ex in self.examples:
            if ex["b"] == b and ex["a"] == a:
                break
        else:
            cands = [ex for ex in self.examples if ex["b"] == b]
            if not cands:
                return None
            ex = cands[0]
        content = [{"type": "input_text", "text": P.EXAMPLE_INTRO.format(a=ex["a"], b=ex["b"], answer=ex["answer"])}]
        for t, wide_url, crop_url in ex["frames"]:
            content.append({"type": "input_text", "text": f"example t = {t} s"})
            if wide_url:
                content.append({"type": "input_image", "image_url": wide_url, "detail": "high"})
            content.append({"type": "input_image", "image_url": crop_url, "detail": "high"})
        return content

    def refine_one(self, a, b, ia, ib, span, fa=None):
        """Boundary between the last sample of run a (index ia) and the first of run b (ib).
        fa = first sample of run a (for the reference picture)."""
        c = self.cfg
        ref = None
        if c.get("reference") and fa is not None:
            ref = fa + min(20, max(0, (ia - fa) // 3))
            if ref >= ia - c["refine_margin"] - 4:
                ref = None
        n_rep = c["repeats"] if (not c.get("repeat_types") or b in c["repeat_types"]) else 1
        m = c["refine_margin"]
        lo, hi = ia - m, ib + m
        box, what, box_src = self.focus(a, b, lo, hi, span)
        tries, answers = [], []
        for rep in range(n_rep):
            ans = self.boundary_question(a, b, lo, hi, span, rep, box, ref)
            tries.append(ans)
            # shift the window (up to max_shifts times) if the model says the change is outside it
            clo, chi = lo, hi
            for _ in range(c.get("max_shifts", 2)):
                if ans["answer"] not in ("before_window", "after_window"):
                    break
                w = chi - clo
                nlo, nhi = (clo - w, clo + m // 2) if ans["answer"] == "before_window" else (chi - m // 2, chi + w)
                if min(nhi, span[1] - 1) - max(nlo, span[0]) < 2 * c["refine_step"]:
                    # the window cannot move further: the recording starts / ends there.
                    # Take the model's answer at face value: the change is at that edge.
                    edge = span[0] if ans["answer"] == "before_window" else span[1] - 1
                    ans = dict(ans, answer="in_window", second=self.real[edge], at_recording_edge=True)
                    tries.append(ans)
                    break
                clo, chi = nlo, nhi
                ans = self.boundary_question(a, b, clo, chi, span, rep, box, ref)
                ans["shifted"] = True
                tries.append(ans)
            if ans["answer"] == "in_window":
                t = ans["second"]
                near = t if t in self.idx_of else min(self.real, key=lambda x: abs(x - t))
                answers.append(self.idx_of[near])
        if answers:
            idx = int(round(statistics.median(answers)))
            how = "model"
        else:
            idx = (ia + ib + 1) // 2
            how = "fallback_midpoint"
        return {"a": a, "b": b, "coarse": [self.real[ia], self.real[ib]], "index": idx,
                "second": self.real[idx], "how": how, "answers_s": [self.real[x] for x in answers],
                "focus_box_px": list(box), "focus_what": what, "focus_source": box_src,
                "reference_s": None if ref is None else self.real[ref], "tries": tries}

    def refine(self):
        jobs = []
        for span, runs in self.runs:
            for k in range(1, len(runs)):
                (a, fa, ia), (b, ib, _) = runs[k - 1], runs[k]
                jobs.append((a, b, ia, ib, span, fa))
        def safe(j):
            # one failing question must not lose the whole video: fall back to the coarse midpoint
            try:
                return self.refine_one(*j)
            except (IndexError, ValueError, KeyError, TypeError, RuntimeError) as e:
                a, b, ia, ib = j[:4]
                self.log(f"  boundary {a}>{b} at {self.real[ia]}-{self.real[ib]} failed: {type(e).__name__}: {e}")
                idx = (ia + ib + 1) // 2
                return {"a": a, "b": b, "coarse": [self.real[ia], self.real[ib]], "index": idx,
                        "second": self.real[idx], "how": f"error_midpoint:{type(e).__name__}", "answers_s": [],
                        "tries": []}
        with ThreadPoolExecutor(3) as ex:
            res = list(ex.map(safe, jobs))
        self.bounds = res
        self.record["stages"]["boundaries"] = res
        self.log(f"  boundaries: {len(res)} ({sum(r['how'] != 'model' for r in res)} fell back to midpoint)")
        return res

    # ------------------------------------------------------------ 5 stitch
    def stitch(self):
        lab = np.zeros(self.fr.n, dtype=int)
        bi = 0
        fixes = 0
        for (s0, s1), runs in self.runs:
            raw, hows = [s0], ["span"]
            for k in range(1, len(runs)):
                b = self.bounds[bi]
                bi += 1
                raw.append(b["index"])
                hows.append(b.get("how", "model"))
            raw.append(s1)
            for k in range(1, len(runs)):      # optional (probed) runs: empty unless found before the next change
                if (s0, k) in getattr(self, "optional", set()):
                    if hows[k] != "model" or raw[k] > raw[k + 1]:
                        raw[k] = raw[k + 1]
            starts = [s0]
            for k in range(1, len(runs)):
                x = min(max(raw[k], starts[-1] + (0 if (s0, k) in getattr(self, "optional", set()) or
                                                   (s0, k - 1) in getattr(self, "optional", set()) else 1)), s1 - 1)
                if x != raw[k]:
                    fixes += 1
                starts.append(x)
            starts.append(s1)
            for k, (l, _, _) in enumerate(runs):
                lab[starts[k]:max(starts[k], starts[k + 1])] = STEP_ID[l]
        self.labels = lab
        segs = []
        for i in range(self.fr.n):
            if segs and segs[-1]["step"] == P.STEP_NAMES[lab[i]] and segs[-1]["end"] == i:
                segs[-1]["end"] = i + 1
            else:
                segs.append({"start": i, "end": i + 1, "step": P.STEP_NAMES[lab[i]]})
        self.record["stages"]["stitch"] = {"order_fixes": fixes}
        # timeline in video seconds (index order, as in scripts/vlm_astra.py) and real seconds
        self.record["timeline"] = segs
        self.record["timeline_real_s"] = [{"start": self.real[s["start"]], "end": self.real[s["end"] - 1] + 1,
                                           "step": s["step"]} for s in segs]
        return lab

    def reuse(self, prev):
        """Take the site answer and the coarse labels from an earlier run of this video
        (so a later variant changes only the boundary stage)."""
        st = prev["stages"]
        self.site_ans = st["site"]["answer"]
        self.zones = {k: tuple(v) for k, v in st["site"]["zones_px"].items()}
        ans = self.site_ans
        self.site_text = ("What the camera shows (from an earlier look at this recording): "
                          f"{ans['camera_view']} Crane: {ans['crane']} "
                          f"Modules are picked up at: {ans['pickup_zone']['description']} "
                          f"Modules are installed at: {ans['install_zone']['description']}")
        self.coarse_labels = {self.idx_of[int(t)]: l for t, l in st["coarse"]["labels"].items()}
        self.record["stages"]["site"] = st["site"]
        self.record["stages"]["coarse"] = st["coarse"]
        self.record["reused_from"] = prev.get("run_name", "")

    def run(self, coarse_only=False, prev=None):
        t0 = time.time()
        if prev:
            self.reuse(prev)
        else:
            self.site()
            self.coarse()
        self.clean()
        if coarse_only:
            self.bounds = []
            for span, runs in self.runs:
                for k in range(1, len(runs)):
                    (a, _, ia), (b, ib, _) = runs[k - 1], runs[k]
                    self.bounds.append({"a": a, "b": b, "index": (ia + ib + 1) // 2, "how": "coarse_midpoint"})
        else:
            self.refine()
        self.stitch()
        self.record["wall_s"] = round(time.time() - t0, 1)
        return self.record
