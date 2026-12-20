"""Worked examples for the few-shot variant: short strips around a TRUE boundary from
OTHER videos (other sites only), shown before a boundary question so the model can see
where the annotator puts that boundary. The answer shown is the author's label.

Close-ups use the other video's own site zones, taken from the model's site answer of an
earlier development run of that video (pick-up zone for Hooking/Lifting/Idling,
installation zone for Positioning/Returning), at native resolution up to 1024 px wide.
The strip is 3 s apart over about 30 s; the boundary's place in the strip is shifted by a
fixed per-example offset so it is not always in the middle.
"""

import json
from pathlib import Path

from liftlog import STEPS, data

from .frames import Frames

ROOT = Path(__file__).resolve().parents[2]
PREFERRED_FROM = {"Hooking": "Idling", "Lifting": "Hooking", "Positioning": "Lifting",
                  "Returning": "Positioning", "Idling": "Returning"}
OFFSETS = [-6, 4, -2, 6, -4]


def true_boundaries(video_id):
    fid, lab = data.load_actions(video_id)
    out = []
    for i in range(1, len(lab)):
        if lab[i] != lab[i - 1] and fid[i] == fid[i - 1] + 1:
            out.append((STEPS[lab[i - 1]], STEPS[lab[i]], i))
    return out, [int(f) for f in fid]


def build_examples(videos, cfg, zone_run=None):
    zone_run = zone_run or cfg.get("fewshot_zone_run", "dev_v2")
    step, half = 3, 15      # 11 close-ups + 3 whole frames: keeps a request under the API's 50 images
    wide_every, wide_w, max_w = cfg.get("refine_wide_every", 5), cfg.get("refine_wide_width", 640), 1024
    out = []
    for k, b in enumerate(["Hooking", "Lifting", "Positioning", "Returning", "Idling"]):
        for v in videos:
            rec = json.loads((ROOT / "results" / "gpt_only" / zone_run / f"{v}_answer.json").read_text())
            zones = rec["stages"]["site"]["zones_px"]
            bounds, fid = true_boundaries(v)
            fr = Frames(v)
            cands = [(a, bb, i) for a, bb, i in bounds if bb == b and i - half - 8 >= 0 and i + half + 8 < fr.n
                     and fid[i + half + 8] - fid[i - half - 8] == 2 * (half + 8)]
            pref = [c for c in cands if c[0] == PREFERRED_FROM[b]] or cands
            if not pref:
                continue
            a, _, i = pref[0]
            zone = zones["pickup_zone" if b in ("Hooking", "Lifting", "Idling") else "install_zone"]
            ow = None if zone[2] - zone[0] <= max_w else max_w
            c0 = i + OFFSETS[k % len(OFFSETS)]
            idxs = list(range(c0 - half, c0 + half + 1, step))
            frames = []
            for n, j in enumerate(idxs):
                wide = fr.data_url(j, None, wide_w) if n % wide_every == 0 else None
                frames.append((fid[j] - 1, wide, fr.data_url(j, zone, ow)))
            # answer = first shown time at or after the true boundary
            first = min((fid[j] - 1 for j in idxs if j >= i), default=fid[i] - 1)
            out.append({"video": v, "a": a, "b": b, "answer": first, "true_second": fid[i] - 1, "frames": frames})
            break
    return out
