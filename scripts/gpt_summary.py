"""Tables for docs/PICTURE_READING.md (formerly docs/GPT_ONLY.md), built from saved files only.

  python -I scripts/gpt_summary.py --runs dev_v2,dev_v3_fewshot --videos E1,D1
  python -I scripts/gpt_summary.py --spread dev_v2,dev_v2_rep2 --videos E1,D1
"""

import argparse
import json
import statistics
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RES = ROOT / "results" / "gpt_only"


def load(run, v, kind):
    p = RES / run / f"{v}_{kind}.json"
    return json.loads(p.read_text()) if p.exists() else None


def row(run, v):
    sc, u = load(run, v, "scores"), load(run, v, "usage")
    if not sc:
        return None
    st, cy = sc["steps"], sc["lifts"]
    tim = [m for m in sc["matched_lifts"] if m["fully_observed"]]
    f = lambda k: ", ".join(f"{m[k]:+d}" for m in tim) or "-"
    return (f"| {run} | {v} | {st['accuracy']:.3f} | {st['macro_f1']:.3f} | {cy['pred_records']} / {cy['true_records']}"
            f" / {cy['matched']} | {f('start_err_s')} | {f('end_err_s')} | {f('cycle_err_s')} | "
            f"{u['input_tokens']:,} | {u['requests']} |" if u else "")


def spread(runs, videos):
    print("| video | boundary | " + " | ".join(runs) + " | max - min (s) |")
    print("|---|---|" + "---|" * (len(runs) + 1))
    allspread = []
    for v in videos:
        recs = [load(r, v, "answer") for r in runs]
        if not all(recs):
            continue
        B = [r["stages"]["boundaries"] for r in recs]
        for k in range(min(len(b) for b in B)):
            s = [b[k]["second"] for b in B]
            if len({(b[k]["a"], b[k]["b"]) for b in B}) != 1:
                continue
            d = max(s) - min(s)
            allspread.append(d)
            print(f"| {v} | {B[0][k]['a']}>{B[0][k]['b']} | " + " | ".join(str(x) for x in s) + f" | {d} |")
    if allspread:
        print(f"\nboundaries compared: {len(allspread)}; median spread {statistics.median(allspread)} s; "
              f"within 4 s: {sum(d <= 4 for d in allspread)}; over 20 s: {sum(d > 20 for d in allspread)}; "
              f"max {max(allspread)} s")


def pooled(run, videos):
    """Site-level numbers over several videos: seconds pooled, lifts summed, errors listed."""
    import numpy as np
    S = [load(run, v, "scores") for v in videos]
    U = [load(run, v, "usage") for v in videos]
    if not all(S):
        return None
    n = sum(s["steps"]["seconds"] for s in S)
    acc = sum(s["steps"]["accuracy"] * s["steps"]["seconds"] for s in S) / n
    conf = sum(np.array(s["steps"]["confusion"]) for s in S)
    f1 = []
    for k in range(conf.shape[0]):
        tp, fp, fn = conf[k, k], conf[:, k].sum() - conf[k, k], conf[k, :].sum() - conf[k, k]
        f1.append(2 * tp / max(2 * tp + fp + fn, 1))
    L = {k: sum(s["lifts"][k] for s in S) for k in ("true_records", "pred_records", "matched", "missed_true",
                                                     "extra_pred", "matched_fully_observed", "true_fully_observed")}
    tim = [m for s in S for m in s["matched_lifts"] if m["fully_observed"]]
    med = lambda k: statistics.median(abs(m[k]) for m in tim) if tim else None
    tok = sum(u["input_tokens"] for u in U if u)
    secs = sum(u["seconds_of_video"] for u in U if u)
    return {"run": run, "videos": videos, "seconds": n, "accuracy": round(acc, 4), "macro_f1": round(float(np.mean(f1)), 4),
            "per_step_f1": [round(float(x), 3) for x in f1], "lifts": L,
            "start_err_s": [m["start_err_s"] for m in tim], "end_err_s": [m["end_err_s"] for m in tim],
            "cycle_err_s": [m["cycle_err_s"] for m in tim],
            "median_abs_start_end_cycle_s": [med("start_err_s"), med("end_err_s"), med("cycle_err_s")],
            "input_tokens": tok, "input_tokens_per_hour_of_video": round(tok * 3600 / max(secs, 1)),
            "requests": sum(u["requests"] for u in U if u), "wall_s": round(sum(u.get("wall_s", 0) for u in U if u))}


def headline(res_dir, run, v):
    """Headline rule fixed 20 Dec 00:15 (after the review), same for every method:
    found = IoU >= 0.5 one-to-one match; timed right = found, true lift seen from start to end,
    and start and end both within 60 s; invented = reported lifts with no match."""
    p = Path(res_dir) / run / f"{v}_scores.json"
    if not p.exists():
        return None
    sc = json.loads(p.read_text())
    L = sc["lifts"]
    full = [m for m in sc["matched_lifts"] if m["fully_observed"]]
    right = sum(abs(m["start_err_s"]) <= 60 and abs(m["end_err_s"]) <= 60 for m in full)
    med = lambda k: statistics.median(abs(m[k]) for m in full) if full else None
    rec = None
    ap = Path(res_dir) / run / f"{v}_answer.json"
    if ap.exists():
        B = json.loads(ap.read_text())["stages"].get("boundaries", [])
        rec = {"boundaries": len(B), "not_answered_by_model": sum(b.get("how") != "model" for b in B)}
    return {"run": run, "video": v, "timed_right": right, "fully_observed_true": L["true_fully_observed"],
            "found": L["matched"], "true": L["true_records"], "invented": L["extra_pred"],
            "median_abs_start_s": med("start_err_s"), "median_abs_end_s": med("end_err_s"),
            "median_abs_length_s": med("cycle_err_s"), "step_accuracy": round(sc["steps"]["accuracy"], 3),
            "fallbacks": rec}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", default="")
    ap.add_argument("--spread", default="")
    ap.add_argument("--videos", default="E1,D1")
    ap.add_argument("--pool", default="", help="comma list of runs: site-level pooled numbers as JSON")
    ap.add_argument("--headline", default="", help="comma list of runs: headline lift numbers per video")
    ap.add_argument("--res", default=str(RES))
    a = ap.parse_args()
    vids = a.videos.split(",")
    if a.runs:
        print("| run | video | step acc | macro F1 | lifts rep / true / matched | start err | end err | "
              "cycle err | input tokens | requests |")
        print("|---|---|---|---|---|---|---|---|---|---|")
        for r in a.runs.split(","):
            for v in vids:
                x = row(r, v)
                if x:
                    print(x)
    if a.headline:
        for r in a.headline.split(","):
            for v in vids:
                h = headline(a.res, r, v)
                if h:
                    print(json.dumps(h))
    if a.pool:
        for r in a.pool.split(","):
            print(json.dumps(pooled(r, vids)))
    if a.spread:
        spread(a.spread.split(","), vids)


if __name__ == "__main__":
    sys.exit(main())
