"""How right are the lift times, and the steps when a small time allowance is given at each change?

  python -I scripts/allowance_scores.py     writes results/allowance_scores.json and dashboard/data/accuracy.js

After the fact, not a test: these measures were chosen on 20 Dec after the strict score was known. Run after export_dashboard.py.
A second counts as right with allowance T when the person gives the same step within T seconds of it, never across a gap in the
recording. The same allowance is given to always saying Positioning, to show how much of the score is the allowance itself.
"""
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from liftlog import data  # noqa: E402

VIDEOS = "A1 A2 B1 B2 C1 C2 D1 E1".split()
LIFTING, POSITIONING = 2, 3
LABEL = "after the fact, not a test; measures chosen after the strict score was known"


def near(said, person, frame, allow):
    ok = said == person
    for s in range(1, allow + 1):
        joined = (frame[s:] - frame[:-s]) == s
        ok[:-s] |= joined & (said[:-s] == person[s:])
        ok[s:] |= joined & (said[s:] == person[:-s])
    return ok


def steps():
    vids = []
    for v in VIDEOS:
        frame, person = data.load_actions(v)
        said = np.array(json.loads((ROOT / f"results/sharp/answers/{v}_steps.json").read_text())["labels"])
        vids.append((np.asarray(frame).astype(int), np.asarray(person).astype(int), said))
    n, rows = sum(len(x[0]) for x in vids), []
    one = lambda a: np.where(a == LIFTING, POSITIONING, a)
    for allow in (0, 10, 30, 60, 180):
        r = {"allowance_s": allow}
        for key, f in (("five_steps", lambda a: a), ("lifting_and_positioning_as_one", one)):
            r[key] = sum(int(near(f(s), f(p), fr, allow).sum()) for fr, p, s in vids) / n
            r[key + "_always_positioning"] = sum(int(near(np.full_like(p, POSITIONING), f(p), fr, allow).sum()) for fr, p, s in vids) / n
        rows.append(r)
    return rows


def dashboard(v):
    t = (ROOT / f"dashboard/data/{v}.js").read_text()
    return json.JSONDecoder().raw_decode(t[t.index("{", t.index(f'["{v}"]')):])[0]


def designs_on_site_b(allow=60):
    """Every design on the same site with the same rule: one minute allowed, lifting and positioning as one, and strict next to it."""
    out = {}
    for name, key in (("trained_pipeline", "final_exam"), ("sequence_model", None), ("claude_first_blind_run", "detector_claude_reader"),
                      ("claude_now", "claude_reader_current"), ("always_positioning", "")):
        hit, strict, n = 0, 0, 0
        for v in ("B1", "B2"):
            frame, person = (np.asarray(x).astype(int) for x in data.load_actions(v))
            if key is None:                     # this model never trained on site B; its saved steps
                said = np.load(ROOT / f"results/seq/decoded/v2_dino_{v}_decoded.npy").astype(int)
            else:
                said = np.full(len(frame), 5 if key else POSITIONING)
                for k, a, b in (dashboard(v)["methods"][key]["runs"] if key else []):
                    said[(frame >= a) & (frame <= b)] = k
            one = lambda a: np.where(a == LIFTING, POSITIONING, a)
            hit, strict, n = hit + int(near(one(said), one(person), frame, allow).sum()), strict + int((said == person).sum()), n + len(frame)
        out[name] = {"allowance_60_s_as_one": hit / n, "strict": strict / n}
    return out


def recordings():
    """What the front page compares: lifts, speed and the step that takes most of the crane's time, per recording."""
    out = []
    for v in VIDEOS:
        d = dashboard(v)
        m, split = d["methods"]["claude_reader_current"], [0] * 6
        for k, a, b in m["runs"]:
            split[k] += b - a + 1
        full = [x["length"] for x in m["lifts"] if x["start_seen"] and x["end_seen"]]
        top = int(np.argmax(split))
        out.append({"id": v, "lifts": len(m["lifts"]), "full_lifts": len(full), "hours": d["seconds"] / 3600, "lifts_per_hour": len(m["lifts"]) / (d["seconds"] / 3600),
                    "typical_min": float(np.median(full)) / 60 if len(full) >= 3 else None, "seconds_per_step": split, "bottleneck": top,
                    "bottleneck_share": split[top] / sum(split), "bottleneck_percent": 100 * split[top] / sum(split)})
    return out


def lift_times():
    err, share, found, invented = [], [], 0, 0
    for v in VIDEOS:
        d = dashboard(v)
        true = {x["n"]: x for x in d["true"]["lifts"] if x["start_seen"] and x["end_seen"]}
        for x in d["methods"]["claude_reader_current"]["lifts"]:
            hit = (x.get("check") or {}).get("true")
            found, invented = found + (hit is not None), invented + (hit is None)
            q = true.get(hit)
            if q:
                err.append(abs(x["length"] - q["length"]))
                share.append(1 - err[-1] / q["length"])
    return {"lifts": len(err), "typical_error_s": float(np.median(err)), "typical_share_right": float(np.median(share)), "mean_share_right": float(np.mean(share)),
            "within_60_s": int(sum(e <= 60 for e in err)), "largest_error_s": max(err),
            "lifts_found": found, "lifts_invented": invented, "lifts_in_labels": sum(len(dashboard(v)["true"]["lifts"]) for v in VIDEOS)}


def table(out):
    r = ["| allowed at each change | five steps | always Positioning | lifting and positioning as one | always Positioning |", "|---|---|---|---|---|"]
    for x in out["steps"]:
        r.append("| " + (f"{x['allowance_s']} s" if x["allowance_s"] else "none (strict)") + "".join(
            f" | {x[k]:.1%}" for k in ("five_steps", "five_steps_always_positioning", "lifting_and_positioning_as_one", "lifting_and_positioning_as_one_always_positioning")) + " |")
    return "\n".join(r)


if __name__ == "__main__":
    out = {"label": LABEL, "lift_times": lift_times(), "steps": steps(), "designs_on_site_B": designs_on_site_b(), "recordings": recordings()}
    (ROOT / "results/allowance_scores.json").write_text(json.dumps(out, indent=1) + "\n")
    (ROOT / "dashboard/data/accuracy.js").write_text("// Generated by scripts/allowance_scores.py. Do not edit by hand.\nwindow.LIFTLOG_ACCURACY = " + json.dumps(out) + ";\n")
    print(json.dumps(out["lift_times"]), json.dumps(out["designs_on_site_B"]), table(out), sep="\n")
