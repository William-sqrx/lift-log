"""Round 8 runner (src/gptlog/liftfirst_r8.py) and the runner for new footage.

  python -I scripts/r8_liftlog.py freeze
  python -I scripts/r8_liftlog.py run --video C2 --code k3          one of the eight, once, after the freeze
  python -I scripts/r8_liftlog.py seal
  python -I scripts/r8_liftlog.py score                             once, after the seal
  python -I scripts/r8_liftlog.py run --video N1 --code n1 [--method r7]     new footage
  python -I scripts/r8_liftlog.py marks --video N1 --marks marks/N1.csv [--method r7]

Questions go to reader agents as pack folders (gptlog.packs). Frames: data/frames_full/<video>/.
"""

import argparse
import csv
import hashlib
import json
import os
import shutil
import statistics as st
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from gptlog.frames import Frames  # noqa: E402

PACK_ROOT = Path(os.environ.get("CLAUDE_PACK_ROOT", "/private/tmp/claude-501/s/071748676948/scratchpad/claude_packs"))
VIDEOS = ["E1", "D1", "C1", "C2", "A1", "A2", "B1", "B2"]
SEED = {**{v: "r6_practice2" for v in ("E1", "D1", "C1")}, **{v: "r6_test" for v in ("C2", "A1", "A2", "B1", "B2")}}
METHOD_FILES = [f"src/gptlog/{f}.py" for f in (
    "liftfirst_r8", "prompts_r8", "liftfirst_r6", "prompts_r6", "persons", "liftfirst_r5", "prompts_r5", "liftfirst_r3",
    "prompts_r3", "liftfirst", "prompts_r2", "prompts", "pipeline", "frames", "packs", "api", "startrule_r7", "score")] + [
    "src/liftlog/cycles.py", "src/liftlog/evaluate.py", "scripts/r8_liftlog.py"]
LABEL = ("after the fact, not a test: designed after these videos were scored and after their labels and frames "
         "were looked at")
CHOICE = ("Written before scoring. Round 8 or round 7, unchanged, is what runs on new footage: the one with more lifts "
          "timed right over all eight videos (of 28). If equal: fewer invented; then more found; then the smaller "
          "median start error; if still equal, round 7. No further variant is made after the score. Timed right needs "
          "a start that was placed, or cut by the recording edge: a start that was not placed never counts.")
OUT = ROOT / "results" / "r8"
RUNS = ROOT / "runs" / "r8_claude"


def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def now():
    return time.strftime("%Y-%m-%d %H:%M:%S %Z")


def check_frozen():
    fz = json.loads((OUT / "FROZEN_r8.json").read_text())
    bad = [f for f, h in fz["code_sha256"].items() if sha(ROOT / f) != h]
    if bad:
        raise SystemExit(f"changed since the freeze: {bad}")
    return fz


def freeze():
    from gptlog.liftfirst_r8 import R8_DEFAULTS
    p = OUT / "FROZEN_r8.json"
    if p.exists():
        raise SystemExit("already frozen")
    OUT.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps({"frozen_at": now(), "round": 8, "label": LABEL, "choice_rule": CHOICE, "cfg": R8_DEFAULTS,
                             "reused_answers": "site, scan, lift-off, release, end and module-box answers of round 6",
                             "code_sha256": {f: sha(ROOT / f) for f in METHOD_FILES}}, indent=1))
    print("frozen", now())


def seed(v, dst):
    """Round 6's saved answers; a question is reused only if it is asked again word for word and
    picture for picture (the key is the hash of the whole request)."""
    src, n = ROOT / "runs" / "r6_claude" / SEED[v], 0
    dst.mkdir(parents=True, exist_ok=True)
    for line in (src / f"{v}_trace.jsonl").read_text().splitlines():
        k = json.loads(line).get("request_sha256")
        f = src / "answers" / f"{k}.json"
        if k and f.exists() and not (dst / f.name).exists():
            shutil.copy2(f, dst / f.name)
            n += 1
    return n


def paths(v, method):
    d = OUT / ("answers" if v in VIDEOS else f"new_{method}")
    return d / f"{v}_answer.json", RUNS / (v if method == "r8" else f"{v}_{method}")


def run(v, code, method):
    from gptlog.packs import PackClient
    fz = check_frozen()
    ans_path, runs = paths(v, method)
    if ans_path.exists():
        raise SystemExit(f"{ans_path} exists: one run per video")
    assert v not in VIDEOS or method == "r8", "round 7 on the eight videos is already in results/r7"
    if v in VIDEOS:
        print(f"seeded {seed(v, runs / 'answers')} saved round-6 answers", flush=True)
    cl = PackClient("run", f"r8/{v}", runs / f"{v}_trace.jsonl", pack_root=PACK_ROOT, run_code=code)
    t0 = time.time()
    if method == "r8":
        from gptlog.liftfirst_r8 import LiftFirst8
        lf = LiftFirst8(v, cl, fz["cfg"], log=lambda s: print(s, flush=True))
    else:
        from gptlog.liftfirst_r6 import LiftFirst6
        lf = LiftFirst6(v, cl, None, log=lambda s: print(s, flush=True))
    try:
        rec = lf.run()
    finally:
        (PACK_ROOT / code).mkdir(parents=True, exist_ok=True)
        (PACK_ROOT / code / "RUN_DONE").write_text("done\n")
    rec["labels"] = [int(x) for x in lf.labels_]
    if method == "r7":
        from gptlog import startrule_r7 as R
        rec["stages"]["lifts"] = R.apply(rec["stages"]["lifts"], "rule")
        rec["labels"], rec["counts"] = R.labels_of(v, rec["stages"]["lifts"])
        rec["lift_table"] = r7_table(rec)
    rec.update(reader="claude", frozen_at=fz["frozen_at"], label=LABEL if v in VIDEOS else "new footage, frozen method")
    rec["usage"] = dict(cl.stats, reused_saved=cl.reused, wall_s=round(time.time() - t0), seconds_of_video=lf.fr.n)
    ans_path.parent.mkdir(parents=True, exist_ok=True)
    ans_path.write_text(json.dumps(rec, indent=1))
    with open(ans_path.with_name(f"{v}_lifts.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, ["start_s", "start_status", "liftoff_s", "end_s", "end_status", "found_by"])
        w.writeheader()
        w.writerows({k: "not placed" if x is None and "not placed" in str(r.get(k.replace("_s", "_status"), "")) else x
                     for k, x in r.items()} for r in rec["lift_table"])
    print(json.dumps(rec["usage"]), flush=True)


def r7_table(rec):
    rows = []
    for s in rec["stages"]["lifts"]:
        for T in s["lifts"]:
            def sec(k):
                r = T.get(k)
                return Frames_real(rec["video"])[r["index"]] if r and r.get("found") else None
            a, b = T.get("start"), T.get("back")
            rows.append({"start_s": sec("start"), "start_status": "before the recording" if a is None else
                         (T.get("start_how", "placed") if a.get("found") else "not placed"),
                         "liftoff_s": sec("liftoff"), "end_s": sec("back"), "found_by": "scan",
                         "end_status": "after the recording" if b is None else ("placed" if b.get("found") else "not placed")})
    return rows


def Frames_real(v, _c={}):
    if v not in _c:
        _c[v] = [f - 1 for f in Frames(v).frame_ids]
    return _c[v]


def seal():
    check_frozen()
    p = OUT / "SEALED_r8.json"
    if p.exists():
        raise SystemExit("already sealed")
    d = {v: sha(paths(v, "r8")[0]) for v in VIDEOS}
    p.write_text(json.dumps({"sealed_at": now(), "label": LABEL, "answer_sha256": d}, indent=1))
    print("sealed", now())


def evaluate(v, labels, lifts):
    """Per true lift: found, errors, whether the start was placed, timed right."""
    from gptlog.score import score
    from liftlog.cycles import fully_observed
    sc = score(v, labels, Frames(v).frame_ids)
    flat = [T for s in lifts for T in s["lifts"]]
    by_lift = {}
    for T in flat:          # a predicted record belongs to the lift whose lift-off is inside it
        by_lift[T["seconds"][1] + 1] = T
    rows, m_by = [], {m["true"]["start_frame"]: m for m in sc["matched_lifts"]}
    for t in sc["true_records"]:
        m = m_by.get(t["start_frame"])
        r = {"true_start_s": t["start_frame"] - 1, "true_end_s": t["end_frame"] - 1, "fully_observed": bool(fully_observed(t)), "found": bool(m)}
        if m:
            a, b = m["pred"]["start_frame"], m["pred"]["end_frame"]
            T = next((T for k, T in sorted(by_lift.items()) if a <= k <= b + 1), None)
            s = (T or {}).get("start")
            placed = T is not None and (s is None or bool(s.get("found")))
            r.update(start_err_s=m["start_err_s"], end_err_s=m["end_err_s"], len_err_s=m["cycle_err_s"], start_placed=placed,
                     start_how=(T or {}).get("start_how", "before the recording" if T is not None and s is None else "reader"))
        r["timed_right"] = bool(m) and r["fully_observed"] and r["start_placed"] and abs(m["start_err_s"]) <= 60 and abs(m["end_err_s"]) <= 60
        rows.append(r)
    c = sc["lifts"]
    ns = [T for T in flat if T.get("start") is not None and not T["start"].get("found")]
    return {"video": v, "timed_right": sum(r["timed_right"] for r in rows), "fully_observed": c["true_fully_observed"],
            "found": c["matched"], "true_lifts": c["true_records"], "invented": c["extra_pred"], "starts_not_placed": len(ns),
            "step_accuracy": sc["steps"]["accuracy"], "lifts": rows}


def pool(rs):
    full = [r for x in rs for r in x["lifts"] if r["fully_observed"] and r["found"]]
    s = {k: sum(x[k] for x in rs) for k in ("timed_right", "fully_observed", "found", "true_lifts", "invented", "starts_not_placed")}
    for k in ("start", "end", "len"):
        s[f"median_{k}"] = st.median(abs(r[f"{k}_err_s"]) for r in full) if full else None
    return s


def choose(p8, p7):
    k = lambda p: (-p["timed_right"], p["invented"], -p["found"], p["median_start"])  # noqa: E731
    return "round 8" if k(p8) < k(p7) else "round 7"


def score_once():
    check_frozen()
    seal_ = json.loads((OUT / "SEALED_r8.json").read_text())
    assert all(sha(paths(v, "r8")[0]) == h for v, h in seal_["answer_sha256"].items()), "answers changed since the seal"
    p = OUT / "SCORED_ONCE_r8.json"
    if p.exists():
        raise SystemExit("already scored once")
    from gptlog import startrule_r7 as R
    res = {"scored_at": now(), "label": LABEL, "choice_rule": CHOICE, "rounds": {}}
    for name in ("round 7", "round 8"):
        rs = []
        for v in VIDEOS:
            if name == "round 8":
                a = json.loads(paths(v, "r8")[0].read_text())
                lab, lifts = a["labels"], a["stages"]["lifts"]
            else:
                a = json.loads((ROOT / "results" / "r6_claude" / SEED[v] / f"{v}_answer.json").read_text())
                lifts = R.apply(a["stages"]["lifts"], "rule")
                lab, _ = R.labels_of(v, lifts)
            rs.append(evaluate(v, lab, lifts))
        res["rounds"][name] = {"per_video": rs, "summary": {r["video"]: pool([r]) for r in rs}, "all_eight": pool(rs),
                               "five": pool([r for r in rs if SEED[r["video"]] == "r6_test"])}
    res["chosen_for_new_footage"] = choose(res["rounds"]["round 8"]["all_eight"], res["rounds"]["round 7"]["all_eight"])
    p.write_text(json.dumps(res, indent=1))
    print("scored", now(), "->", res["chosen_for_new_footage"])


def match_marks(true, pred):
    """One-to-one by overlap (intersection over union of seconds), best first, 0.5 or more."""
    def iou(a, b):
        i = min(a[1], b[1]) - max(a[0], b[0])
        return max(0, i) / (max(a[1], b[1]) - min(a[0], b[0])) if i > 0 else 0.0
    c = sorted(((iou(t, p), i, j) for i, t in enumerate(true) for j, p in enumerate(pred)), reverse=True)
    out, ut, up = {}, set(), set()
    for x, i, j in c:
        if x >= 0.5 and i not in ut and j not in up:
            out[i] = j
            ut.add(i)
            up.add(j)
    return out


def marks(v, path, method):
    """Score new footage against a person's marks: csv with start_s,end_s,whole_lift_visible (yes/no)."""
    check_frozen()
    rec = json.loads(paths(v, method)[0].read_text())
    real = Frames_real(v)
    with open(path, newline="") as f:
        T = [(int(r["start_s"]), int(r["end_s"]), r["whole_lift_visible"].strip().lower() == "yes") for r in csv.DictReader(f)]
    P = []
    for r in rec["lift_table"]:
        s = r["start_s"] if r["start_s"] is not None else (real[0] if r["start_status"] == "before the recording" else r["liftoff_s"])
        e = r["end_s"] if r["end_s"] is not None else (real[-1] if r["end_status"] == "after the recording" else None)
        if s is not None and e is not None and e > s:
            P.append((s, e, r))
    m = match_marks(T, P)
    rows = []
    for i, (a, b, full) in enumerate(T):
        p = P[m[i]] if i in m else None
        ds, de = (p[0] - a, p[1] - b) if p else (None, None)
        ok = bool(p) and full and "not placed" not in p[2]["start_status"] + p[2]["end_status"] and abs(ds) <= 60 and abs(de) <= 60
        rows.append({"marked": [a, b], "whole_lift_visible": full, "found": bool(p), "start_err_s": ds, "end_err_s": de,
                     "start_status": p[2]["start_status"] if p else None, "timed_right": ok})
    out = {"video": v, "method": method, "marks_sha256": sha(path), "answer_sha256": sha(paths(v, method)[0]), "scored_at": now(),
           "timed_right": sum(r["timed_right"] for r in rows), "of_fully_visible": sum(r["whole_lift_visible"] for r in rows),
           "found": len(m), "marked": len(T), "invented": len(rec["lift_table"]) - len(m), "lifts": rows}
    paths(v, method)[0].with_name(f"{v}_scores.json").write_text(json.dumps(out, indent=1))
    print(json.dumps(out, indent=1))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("what", choices=["freeze", "run", "seal", "score", "marks"])
    ap.add_argument("--video", default="")
    ap.add_argument("--code", default="")
    ap.add_argument("--marks", default="")
    ap.add_argument("--method", choices=["r8", "r7"], default="r8")
    a = ap.parse_args()
    if a.what == "run":
        run(a.video, a.code or a.video.lower(), a.method)
    elif a.what == "marks":
        marks(a.video, a.marks, a.method)
    else:
        {"freeze": freeze, "seal": seal, "score": score_once}[a.what]()


if __name__ == "__main__":
    main()
