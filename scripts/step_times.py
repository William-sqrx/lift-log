"""Step-times layer on round 8 (src/gptlog/steptimes.py).

  python -I scripts/step_times.py practice --video E1 --code s1 --try 1     E1, D1, C1 only, before the freeze
  python -I scripts/step_times.py freeze | run --video V --code x | seal | score
"""
import argparse
import csv
import json
import shutil
import statistics as st
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "scripts")]

import r8_liftlog as R8  # noqa: E402
from gptlog.frames import Frames  # noqa: E402

VIDEOS, SITE = R8.VIDEOS, {"C1": "C", "C2": "C", "A1": "A", "A2": "A", "B1": "B", "B2": "B", "D1": "D", "E1": "E"}
OUT, RUNS, PACKS = ROOT / "results" / "steptimes", ROOT / "runs" / "steptimes", R8.PACK_ROOT
LABEL = "after the fact, not a test: designed after these videos were scored and their errors looked at"
FILES = R8.METHOD_FILES + ["src/gptlog/steptimes.py", "src/gptlog/prompts_steptimes.py", "scripts/step_times.py"]
STEP = ["start", "liftoff", "placed", "release", "end"]


def base(v):
    return json.loads((ROOT / "results/r8/answers" / f"{v}_answer.json").read_text())


def execute(v, code, runs, seeds, path):
    from gptlog.packs import PackClient
    from gptlog.steptimes import StepTimes, save
    (runs / "answers").mkdir(parents=True, exist_ok=True)
    for d in seeds:
        for f in d.glob("*.json"):
            if not (runs / "answers" / f.name).exists():
                shutil.copy2(f, runs / "answers" / f.name)
    cl = PackClient("run", f"st/{v}", runs / f"{v}_trace.jsonl", pack_root=PACKS, run_code=code)
    try:
        rec = StepTimes(v, cl, base(v)).run()
    finally:
        (PACKS / code).mkdir(parents=True, exist_ok=True)
        (PACKS / code / "RUN_DONE").write_text("done\n")
    rec["usage"] = dict(cl.stats, reused_saved=cl.reused)
    rec["reader"], rec["label"] = "claude", LABEL
    save(rec, path)
    print(json.dumps(rec["usage"]), flush=True)


def site_answer(v):
    """Only round 8's site answer is reused (the question is word for word the same)."""
    d = ROOT / "runs/r8_claude" / v
    k = next(json.loads(x)["request_sha256"] for x in (d / f"{v}_trace.jsonl").read_text().splitlines() if json.loads(x).get("tag") == "site")
    t = RUNS / "site" / v
    t.mkdir(parents=True, exist_ok=True)
    shutil.copy2(d / "answers" / f"{k}.json", t / f"{k}.json")
    return t


def check():
    fz = json.loads((OUT / "FROZEN.json").read_text())
    bad = [f for f, h in fz["code_sha256"].items() if R8.sha(ROOT / f) != h]
    if bad:
        raise SystemExit(f"changed since the freeze: {bad}")
    return fz


def moments(v, steps, frame_ids):
    """Per fully seen lift of round 8 that was found: signed error of each step time, before and after."""
    from gptlog.score import score
    from liftlog import data
    from liftlog.cycles import fully_observed
    b = base(v)
    fid, lab = data.load_actions(v)
    real, true = [int(f) - 1 for f in fid], [int(x) for x in lab]
    pos = {t: i for i, t in enumerate(real)}

    def firsts(L, a, z):
        out, prev = {}, None
        for name, code in (("liftoff", 2), ("placed", 3), ("release", 4)):
            out[name] = next((i for i in range(a, z) if L[i] == code and (prev is None or i > prev)), None)
            prev = out[name] if out[name] is not None else prev
        return out
    rows = []
    for m in score(v, b["labels"], frame_ids)["matched_lifts"]:
        t, p = m["true"], m["pred"]
        if not fully_observed(t):
            continue
        ta, tz, pa, pz = (pos[x - 1] for x in (t["start_frame"], t["end_frame"], p["start_frame"], p["end_frame"]))
        T, B = firsts(true, ta, tz + 1), firsts(b["labels"], pa, pz + 1)
        S = {k: None for k in B}
        for r in steps["lifts"] if steps else []:
            s = r["bounds"]["start"] if r["bounds"]["start"] is not None else (r.get("liftoff") or {}).get("index")
            if s is not None and pa - 2 <= s <= pz:
                S = {k: (r.get(k) or {}).get("index") for k in B}
                break
        row = {"video": v, "true_start_s": real[ta], "start": {"before": m["start_err_s"], "after": m["start_err_s"]},
               "end": {"before": m["end_err_s"], "after": m["end_err_s"]}}
        for k in B:
            row[k] = {"before": None if B[k] is None or T[k] is None else real[B[k]] - real[T[k]],
                      "after": None if S[k] is None or T[k] is None else real[S[k]] - real[T[k]]}
        rows.append(row)
    return rows


def waiting(v, steps):
    from liftlog import data
    _, lab = data.load_actions(v)
    n, b = [int(x) for x in lab], base(v)["labels"]
    s = steps["labels"]
    return {"video": v, "true_s": n.count(0), "before_s": b.count(0), "after_s": s.count(0), "not_sure_s": s.count(5),
            "right_before_s": sum(x == y == 0 for x, y in zip(n, b)), "right_after_s": sum(x == y == 0 for x, y in zip(n, s)),
            "steps_right_before": sum(x == y for x, y in zip(n, b)) / len(n), "steps_right_after": sum(x == y for x, y in zip(n, s)) / len(n)}


def summary(rows):
    out = {}
    for k in STEP:
        for w in ("before", "after"):
            e = [r[k][w] for r in rows if r[k][w] is not None]
            out.setdefault(k, {})[w] = {"n": len(e), "median_signed": st.median(e) if e else None,
                                        "median_size": st.median(map(abs, e)) if e else None, "within_30": sum(abs(x) <= 30 for x in e)}
    return out


def lifts_with_partly(v, steps):
    """Found and invented lifts with the partly filmed ones added (never counted as invented)."""
    from gptlog.score import score
    b, fr = base(v), Frames(v)
    pos, lab = {f - 1: i for i, f in enumerate(fr.frame_ids)}, list(b["labels"])
    for p in steps["partly_filmed"]:
        if p["first_step"] == "hooking" or p["edge"] == "recording end":
            for i in range(pos[p["from"]], pos[p["to"]] + 1):
                lab[i] = 1 if lab[i] == 0 else lab[i]
    a, c = score(v, b["labels"], fr.frame_ids)["lifts"], score(v, lab, fr.frame_ids)["lifts"]
    return {"video": v, "true": a["true_records"], "found_before": a["matched"], "invented_before": a["extra_pred"],
            "found_after": c["matched"], "partly_filmed_added": len(steps["partly_filmed"]),
            "no_liftoff_seen": sum(r["no_liftoff_seen"] for r in steps["lifts"])}


def evaluate(recs):
    M = [r for v in recs for r in moments(v, recs[v], Frames(v).frame_ids)]
    W = [waiting(v, recs[v]) for v in recs]
    return {"lifts": M, "pooled": summary(M), "per_site": {s: summary([r for r in M if SITE[r["video"]] == s]) for s in sorted({SITE[v] for v in recs})},
            "waiting": W, "counts": [lifts_with_partly(v, recs[v]) for v in recs]}


def show(res):
    for name, S in [("pooled", res["pooled"])] + list(res["per_site"].items()):
        print(name, {k: " -> ".join(f"{x['median_signed']}/{x['median_size']} {x['within_30']}of{x['n']}" for x in (S[k]["before"], S[k]["after"])) for k in STEP})
    for w in res["waiting"]:
        print(w)
    for c in res["counts"]:
        print(c)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("what", choices=["practice", "pscore", "freeze", "run", "seal", "score"])
    ap.add_argument("--video")
    ap.add_argument("--code")
    ap.add_argument("--try", dest="n", default="1")
    a = ap.parse_args()
    if a.what == "practice":
        assert a.video in ("E1", "D1", "C1") and not (OUT / "FROZEN.json").exists()
        d = RUNS / f"practice{a.n}" / a.video
        older = [RUNS / f"practice{k}" / a.video / "answers" for k in range(1, int(a.n))]
        execute(a.video, a.code, d, [site_answer(a.video)] + older, d / f"{a.video}_steps.json")
    elif a.what == "pscore":
        recs = {v: json.loads((RUNS / f"practice{a.n}" / v / f"{v}_steps.json").read_text()) for v in ("E1", "D1", "C1")}
        res = evaluate(recs)
        show(res)
        for r in res["lifts"]:
            print(r["video"], r["true_start_s"], {k: r[k]["after"] for k in STEP})
    elif a.what == "freeze":
        from gptlog.steptimes import ST_DEFAULTS
        assert not (OUT / "FROZEN.json").exists()
        OUT.mkdir(parents=True, exist_ok=True)
        (OUT / "FROZEN.json").write_text(json.dumps({
            "frozen_at": R8.now(), "label": LABEL, "base": "round 8 (kept by its own choice rule); its lift starts and ends are not moved",
            "cfg": ST_DEFAULTS, "reused_answers": "round 8's site answer; on E1, D1 and C1 the practice answers to word-for-word and picture-for-picture identical questions",
            "base_answer_sha256": {v: R8.sha(ROOT / "results/r8/answers" / f"{v}_answer.json") for v in VIDEOS},
            "code_sha256": {f: R8.sha(ROOT / f) for f in FILES}}, indent=1))
        print("frozen", R8.now())
    elif a.what == "run":
        check()
        path = OUT / "answers" / f"{a.video}_steps.json"
        assert not path.exists(), "one run per video"
        seeds = [site_answer(a.video)] + sorted((RUNS).glob(f"practice*/{a.video}/answers"))
        execute(a.video, a.code, RUNS / a.video, seeds, path)
    elif a.what == "seal":
        check()
        assert not (OUT / "SEALED.json").exists()
        (OUT / "SEALED.json").write_text(json.dumps({"sealed_at": R8.now(), "label": LABEL, "answer_sha256": {
            v: R8.sha(OUT / "answers" / f"{v}_steps.json") for v in VIDEOS}}, indent=1))
        print("sealed", R8.now())
    else:
        check()
        s = json.loads((OUT / "SEALED.json").read_text())["answer_sha256"]
        assert all(R8.sha(OUT / "answers" / f"{v}_steps.json") == h for v, h in s.items()) and not (OUT / "SCORED_ONCE.json").exists()
        res = dict(evaluate({v: json.loads((OUT / "answers" / f"{v}_steps.json").read_text()) for v in VIDEOS}), scored_at=R8.now(), label=LABEL)
        (OUT / "SCORED_ONCE.json").write_text(json.dumps(res, indent=1))
        with open(OUT / "step_times.csv", "w", newline="") as f:
            w = csv.writer(f)
            w.writerow(["video", "labelled_start_s"] + [f"{k}_error_s_{x}" for k in STEP for x in ("before", "after")])
            w.writerows([r["video"], r["true_start_s"]] + [r[k][x] for k in STEP for x in ("before", "after")] for r in res["lifts"])
        show(res)


if __name__ == "__main__":
    main()
