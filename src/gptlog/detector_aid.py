"""Variant "detector + GPT-6.3": the frozen GPT-only method, with a trained box detector's
per-second boxes (crane, module) used in three ways at the boundary questions:

  1. where to look: GPT-6.3 still chooses the place (same request as GPT-only); when the
     detected module boxes agree with it, the close-up is cut tighter around them;
  2. the reduced whole frames for orientation get the detected boxes drawn on them;
  3. each close-up gets a text line with the measured module box (centre, height, how far
     it moved since the reference picture, in module heights), or "no module box".

Everything else (site, coarse pass, prompts, order of work, stitching) is the frozen
GPT-only method. Detections are read from the CSV files written by the other agent's
detector runs (read-only): runs/detections_C/{valid,test}/<video>.csv. The dataset's own
boxes are never used (its module box exists only for the module being worked on, which
would give the answer away).
"""

from pathlib import Path

import numpy as np
from PIL import ImageDraw

from liftlog.detect import read_detections

from . import prompts as P
from .frames import clamp_box, to_data_url
from .pipeline import LiftLog, MAX_IMAGES

ROOT = Path(__file__).resolve().parents[2]
DET_DIRS = [ROOT / "runs" / "detections_C" / "test", ROOT / "runs" / "detections_C" / "valid"]
# score thresholds chosen by the detector's own validation (results/detector_fold_C_960/details.json)
CRANE_T, MODULE_T = 0.05, 0.6

DETECTOR_NOTE = (
    "Hints, not facts: a separate box detector (a trained model) looked at each close-up picture. "
    "Its boxes are drawn on the reduced whole frames (red = crane, green = module). Next to each close-up "
    "you get where it thinks the module is, with its confidence, on a 0-1000 scale of the whole camera "
    "picture, and how far that box moved since the reference picture, in module heights. The detector can "
    "be wrong: it often loses a module that sits against the building, and it sometimes boxes a module "
    "nobody is working on (for example one waiting in the yard). Look at the pictures yourself and decide; "
    "use the hints only to check where to look and whether something is moving.")


def best_with_score(dets, frame_ids, cls, threshold):
    """(N, 5) array: per frame the highest-scoring box of `cls` >= threshold as (cx, cy, w, h, score), else NaN."""
    out = np.full((len(frame_ids), 5), np.nan)
    for i, f in enumerate(frame_ids):
        cands = [d for d in dets.get(int(f), []) if d[0] == cls and d[1] >= threshold]
        if cands:
            d = max(cands, key=lambda d: d[1])
            out[i] = [d[2], d[3], d[4], d[5], d[1]]
    return out


def load_boxes(video_id, frame_ids):
    for d in DET_DIRS:
        p = d / f"{video_id}.csv"
        if p.exists():
            dets = read_detections(p)
            covered = np.array([int(f) in dets for f in frame_ids])
            return (best_with_score(dets, frame_ids, 0, CRANE_T), best_with_score(dets, frame_ids, 1, MODULE_T), covered)
    raise FileNotFoundError(f"no detections for {video_id}")


class DetLiftLog(LiftLog):
    def __init__(self, *a, **k):
        super().__init__(*a, **k)
        self.crane, self.module, self.covered = load_boxes(self.v, self.fr.frame_ids)
        self.record["detector"] = {"source": "runs/detections_C (RF-DETR, C-holdout, 960 px)",
                                   "crane_threshold": CRANE_T, "module_threshold": MODULE_T,
                                   "seconds_covered": int(self.covered.sum())}
        self.prev_bounds = None

    # -- helpers
    def _px(self, b):
        W, H = self.fr.w, self.fr.h
        return [(b[0] - b[2] / 2) * W, (b[1] - b[3] / 2) * H, (b[0] + b[2] / 2) * W, (b[1] + b[3] / 2) * H]

    def window_covered(self, lo, hi):
        return bool(self.covered[max(lo, 0):hi + 1].mean() >= 0.8) if hi >= lo else False

    def img(self, idx, crop=None, out_w=None):
        if crop is not None or not self.cfg.get("det_draw", True):
            return super().img(idx, crop, out_w)
        im = self.fr.image(idx, None, out_w).convert("RGB")
        d = ImageDraw.Draw(im)
        sx, sy = im.width / self.fr.w, im.height / self.fr.h
        for arr, col in ((self.crane, (230, 40, 40)), (self.module, (40, 220, 40))):
            if not np.isnan(arr[idx][0]):
                x0, y0, x1, y1 = self._px(arr[idx][:4])
                d.rectangle([x0 * sx, y0 * sy, x1 * sx, y1 * sy], outline=col, width=3)
        return {"type": "input_image", "image_url": to_data_url(im), "detail": "high"}

    def measure(self, i, ref):
        m = self.module[i]
        if np.isnan(m[0]):
            return "detector hint: no module found"
        s = (f"detector hint: module maybe at centre ({m[0] * 1000:.0f}, {m[1] * 1000:.0f}), height "
             f"{m[3] * 1000:.0f}, confidence {m[4]:.2f}")
        if ref is not None and not np.isnan(self.module[ref][0]):
            r = self.module[ref]
            dist = float(np.hypot((m[0] - r[0]) * self.fr.w, (m[1] - r[1]) * self.fr.h))
            s += f"; moved {dist / max(r[3] * self.fr.h, 1):.1f} module heights since the reference picture"
        return s

    # -- 1. where to look
    def focus(self, a, b, lo, hi, span):
        """GPT-6.3 still says where to look (same request as the GPT-only method). The
        detector only sharpens it: if the detected module boxes of the window overlap the
        model's box, the close-up is cut around the detector boxes (smaller, so more pixels
        per module); if they do not overlap (the detector may be boxing a module nobody is
        working on, or has lost it), the model's box is kept."""
        c = self.cfg
        box, what, src = super().focus(a, b, lo, hi, span)
        if not c.get("det_focus", True):
            return box, what, src
        s0, s1 = span
        lo2, hi2 = max(lo, s0), min(hi, s1 - 1)
        mods = [self.module[i] for i in range(lo2, hi2 + 1, 2) if not np.isnan(self.module[i][0])]
        n = len(range(lo2, hi2 + 1, 2))
        if not n or len(mods) / n < 0.25:
            return box, what, src + "|detector:too_few_module_boxes"
        px = np.array([self._px(m[:4]) for m in mods])
        mid = np.c_[(px[:, 0] + px[:, 2]) / 2, (px[:, 1] + px[:, 3]) / 2]
        inside = (mid[:, 0] >= box[0]) & (mid[:, 0] <= box[2]) & (mid[:, 1] >= box[1]) & (mid[:, 1] <= box[3])
        if inside.mean() < 0.5:
            return box, what, src + "|detector:disagrees"
        px = px[inside]
        x0, y0, x1, y1 = px[:, 0].min(), px[:, 1].min(), px[:, 2].max(), px[:, 3].max()
        mh = float(np.median(px[:, 3] - px[:, 1]))
        # room above for the lifting frame and hook, to the sides and below for the workers
        dbox = clamp_box([x0 - 0.5 * mh, y0 - 1.2 * mh, x1 + 0.5 * mh, y1 + 0.4 * mh], self.fr.w, self.fr.h,
                         *c["focus_min"])
        if (dbox[2] - dbox[0]) * (dbox[3] - dbox[1]) >= (box[2] - box[0]) * (box[3] - box[1]):
            return box, what, src + "|detector:not_smaller"
        return dbox, what + f" (sharpened with detector module boxes, {int(inside.sum())} of {n} samples)", src + "|detector"

    # -- 2 + 3. the question with boxes drawn and numbers
    def boundary_question(self, a, b, lo, hi, span, rep, box, ref=None):
        c = self.cfg
        s0, s1 = span
        lo, hi = max(lo, s0), min(hi, s1 - 1)
        n_fixed = 2 if ref is not None and ref < lo else 0
        step = c["refine_step"]
        n_img = lambda st: len(range(lo, hi + 1, st)) + len(range(0, len(range(lo, hi + 1, st)), c["refine_wide_every"]))
        while n_fixed + n_img(step) > MAX_IMAGES:
            step += 1
        idxs = list(range(lo, hi + 1, step))
        text = P.BOUNDARY_PROMPT.format(site=self.site_text, t0=self.real[idxs[0]], t1=self.real[idxs[-1]],
                                        step=step, zone_name="the place where this change happens",
                                        gap_note="", a=a, b=b, event=P.EVENTS[b])
        use_num = c.get("det_numbers", True)
        content = [{"type": "input_text", "text": text + ("\n" + DETECTOR_NOTE if use_num else "")}]
        ow = None if box[2] - box[0] <= c["focus_max_w"] else c["focus_max_w"]
        r = ref if (ref is not None and ref < lo) else None
        if r is not None:
            content += [{"type": "input_text", "text": P.REFERENCE_TEXT.format(t=self.real[r], a=a)
                         + (" " + self.measure(r, None) if use_num else "")},
                        self.img(r, None, c["refine_wide_width"]), self.img(r, box, ow),
                        {"type": "input_text", "text": "The pictures for the question follow."}]
        for k, i in enumerate(idxs):
            line = f"t = {self.real[i]} s"
            if use_num:
                line += " | " + self.measure(i, r if r is not None else idxs[0])
            content.append({"type": "input_text", "text": line})
            if k % c["refine_wide_every"] == 0:
                content.append(self.img(i, None, c["refine_wide_width"]))
            content.append(self.img(i, box, ow))
        ans, _ = self.ask(content, P.BOUNDARY_SCHEMA, "boundary",
                          f"det boundary {a}>{b} {self.real[idxs[0]]}-{self.real[idxs[-1]]} r{rep}")
        ans["window"] = [self.real[idxs[0]], self.real[idxs[-1]]]
        ans["step_s"] = step
        return ans

    # dev only: ask only where the detector has boxes; copy the other boundaries from a
    # GPT-only run with the same site and coarse answers
    def refine_one(self, a, b, ia, ib, span, fa=None):
        m = self.cfg["refine_margin"]
        if self.prev_bounds is not None and not self.window_covered(ia - m, ib + m):
            for pb in self.prev_bounds:
                if pb["a"] == a and pb["b"] == b and pb["coarse"] == [self.real[ia], self.real[ib]]:
                    return dict(pb, how=pb["how"], copied_from_gpt_only=True)
        return super().refine_one(a, b, ia, ib, span, fa)
