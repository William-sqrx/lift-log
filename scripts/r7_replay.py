"""Round 7: apply one offline start rule (src/gptlog/startrule_r7.py) to round 6's saved
answers, once, with a baseline beside it. No picture reads.

  python -I scripts/r7_replay.py --check     rebuilds round 6's labels exactly (no scores)
  python -I scripts/r7_replay.py --freeze    writes results/r7/FROZEN_r7.json (no scores)
  python -I scripts/r7_replay.py --score     needs the freeze; refuses to run twice
"""

import argparse
import hashlib
import json
import statistics as st
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from gptlog import startrule_r7 as R  # noqa: E402
from gptlog.frames import Frames  # noqa: E402
from gptlog.score import score  # noqa: E402
from liftlog.cycles import fully_observed  # noqa: E402

RUN = {**{v: "r6_practice2" for v in ("E1", "D1", "C1")}, **{v: "r6_test" for v in ("C2", "A1", "A2", "B1", "B2")}}
FILES = ["src/gptlog/startrule_r7.py", "scripts/r7_replay.py", "src/gptlog/liftfirst_r5.py", "src/gptlog/frames.py",
         "src/gptlog/score.py", "src/liftlog/cycles.py", "src/liftlog/evaluate.py"]
LABEL = ("after the fact, not a test: the rule was written after round 6 was scored on these videos and after the "
         "gap between lifts was looked at in the labels")
OUT = ROOT / "results" / "r7"


def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def src(v):
    return ROOT / "results" / "r6_claude" / RUN[v] / f"{v}_answer.json"


def hashes():
    return {"code_sha256": {f: sha(ROOT / f) for f in FILES}, "input_sha256": {v: sha(src(v)) for v in RUN}}


def evaluate(v, mode):
    rec = json.loads(src(v).read_text())
    lifts = R.apply(rec["stages"]["lifts"], mode)
    lab, counts = R.labels_of(v, lifts)
    sc = score(v, lab, Frames(v).frame_ids)
    flat = [T for s in lifts for T in s["lifts"]]
    how = {T["seconds"][0] + 1: (T["start_how"], T.get("start")) for T in flat}
    rows, by_true = [], {m["true"]["start_frame"]: m for m in sc["matched_lifts"]}
    for t in sc["true_records"]:
        m = by_true.get(t["start_frame"])
        r = {"true_start": t["start_frame"], "true_end": t["end_frame"], "fully_observed": fully_observed(t), "found": bool(m)}
        if m:
            h, s = how.get(m["pred"]["start_frame"], ("?", None))
            r.update(start_err_s=m["start_err_s"], end_err_s=m["end_err_s"], len_err_s=m["cycle_err_s"], start_how=h,
                     start_placed=None if s is None else bool(s.get("found")))
        r["timed_right"] = bool(m) and r["fully_observed"] and abs(m["start_err_s"]) <= 60 and abs(m["end_err_s"]) <= 60
        rows.append(r)
    c = sc["lifts"]
    return {"video": v, "mode": mode, "found": c["matched"], "true_lifts": c["true_records"], "invented": c["extra_pred"],
            "fully_observed": c["true_fully_observed"], "timed_right": sum(r["timed_right"] for r in rows),
            "counts": counts, "step_accuracy": sc["steps"]["accuracy"], "lifts": rows}, lab


def summary(rs):
    full = [r for x in rs for r in x["lifts"] if r["fully_observed"] and r["found"]]
    md = lambda k: st.median(abs(r[k]) for r in full) if full else None  # noqa: E731
    s = {k: sum(x[k] for x in rs) for k in ("timed_right", "fully_observed", "found", "true_lifts", "invented")}
    s.update({k: sum(x["counts"][k] for x in rs) for k in ("start_placed", "start_not_placed", "start_unobserved")})
    s.update(median_start=md("start_err_s"), median_end=md("end_err_s"), median_len=md("len_err_s"))
    return s


def main():
    ap = argparse.ArgumentParser()
    g = ap.add_mutually_exclusive_group(required=True)
    for f in ("--check", "--freeze", "--score"):
        g.add_argument(f, action="store_true")
    a = ap.parse_args()
    fz = OUT / "FROZEN_r7.json"
    if a.check or a.freeze:
        for v in RUN:
            rec = json.loads(src(v).read_text())
            lab, _ = R.labels_of(v, R.apply(rec["stages"]["lifts"], "unchanged"))
            assert lab == rec["labels"], f"{v}: round 6 labels not reproduced"
        print("round 6 labels reproduced exactly on", ", ".join(RUN))
    if a.freeze:
        if fz.exists():
            raise SystemExit("already frozen")
        OUT.mkdir(parents=True, exist_ok=True)
        fz.write_text(json.dumps({"frozen_at": time.strftime("%Y-%m-%d %H:%M:%S %Z"), "label": LABEL, "rule": R.__doc__,
                                  "runs": RUN, **hashes()}, indent=1))
        print("frozen", json.loads(fz.read_text())["frozen_at"])
    if a.score:
        f, h = json.loads(fz.read_text()), hashes()
        assert f["code_sha256"] == h["code_sha256"] and f["input_sha256"] == h["input_sha256"], "changed since the freeze"
        if (OUT / "SCORED_ONCE.json").exists():
            raise SystemExit("already scored once")
        res = {"scored_at": time.strftime("%Y-%m-%d %H:%M:%S %Z"), "frozen_at": f["frozen_at"], "label": LABEL, "modes": {}}
        for mode in ("unchanged", "rule", "baseline"):
            rs = []
            for v in RUN:
                r, lab = evaluate(v, mode)
                rs.append(r)
                if mode != "unchanged":
                    (OUT / f"{v}_{mode}.json").write_text(json.dumps(dict(r, label=LABEL, labels=lab)))
            five = [r for r in rs if RUN[r["video"]] == "r6_test"]
            res["modes"][mode] = {"per_video": rs, "summary": {r["video"]: summary([r]) for r in rs},
                                  "pooled_all_eight": summary(rs), "pooled_five": summary(five)}
        (OUT / "SCORED_ONCE.json").write_text(json.dumps(res, indent=1))
        print("scored", res["scored_at"])


if __name__ == "__main__":
    main()
