"""Round 3 ("lift first" with detector-hinted starts, src/gptlog/liftfirst_r3.py), read either
in-session by Claude reader agents through pack folders (--reader claude) or by GPT-6.3
through the relay (--reader gpt). Practice: E1, D1, C1, C2, A1, A2. Test: B1, B2 only after the
coordinator says "run the final exam" (--phase test --frozen ... --final-exam).

  python -I scripts/r3_liftlog.py --reader claude --video A2 --run r3_practice --run-code r3a2
  python -I scripts/r3_liftlog.py --reader claude --video A2 --run r3_practice --score-only

Results: results/r3_<reader>/<run>/<video>_{answer,usage,scores}.json; traces in
runs/r3_<reader>/<run>/. Saved answers in runs/r3_<reader>/<run>/answers/ are reused for an
unchanged question (seed that folder from round 2 to re-ask only what round 3 changes).
"""

import argparse
import hashlib
import json
import os
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from gptlog.frames import Frames  # noqa: E402
from gptlog.score import score  # noqa: E402

PACK_ROOT = Path(os.environ.get("CLAUDE_PACK_ROOT", "/private/tmp/claude-501/s/071748676948/scratchpad/claude_packs"))
TEST_VIDEOS = {"B1", "B2"}
PRACTICE_VIDEOS = {"E1", "D1", "C1", "C2", "A1", "A2"}
METHOD_FILES = ["src/gptlog/liftfirst_r3.py", "src/gptlog/prompts_r3.py", "src/gptlog/liftfirst.py", "src/gptlog/prompts_r2.py", "src/gptlog/prompts.py",
                "src/gptlog/pipeline.py", "src/gptlog/frames.py", "src/gptlog/packs.py", "src/gptlog/api.py",
                "scripts/r3_liftlog.py"]


def code_hashes():
    return {f: hashlib.sha256((ROOT / f).read_bytes()).hexdigest() for f in METHOD_FILES}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--reader", choices=["claude", "gpt"], required=True)
    ap.add_argument("--video", required=True)
    ap.add_argument("--run", required=True)
    ap.add_argument("--phase", choices=["dev", "test"], default="dev")
    ap.add_argument("--frozen", default="")
    ap.add_argument("--cfg", default="{}")
    ap.add_argument("--run-code", default="")
    ap.add_argument("--score-only", action="store_true")
    ap.add_argument("--final-exam", action="store_true")
    ap.add_argument("--hint-csv", default="")
    a = ap.parse_args()
    if a.video[0] == "B" and not (a.final_exam and a.phase == "test" and a.frozen):
        raise SystemExit("site B is sealed")
    if a.video[0] == "B" and a.score_only and not a.final_exam:
        raise SystemExit("site B is sealed")
    if a.video in TEST_VIDEOS and a.phase != "test" and not a.score_only:
        raise SystemExit(f"{a.video} is a test video: use --phase test with --frozen")
    if a.video not in TEST_VIDEOS | PRACTICE_VIDEOS:
        raise SystemExit("unknown video for round 2")
    res = ROOT / "results" / f"r3_{a.reader}" / a.run
    runs = ROOT / "runs" / f"r3_{a.reader}" / a.run
    res.mkdir(parents=True, exist_ok=True)
    ans_path = res / f"{a.video}_answer.json"
    if not a.score_only:
        from gptlog.liftfirst_r3 import LiftFirst3  # noqa: E402
        cfg = json.loads(a.cfg)
        if a.phase == "test":
            fz = json.loads(Path(a.frozen).read_text())
            bad = [k for k, h in fz["code_sha256"].items() if code_hashes().get(k) != h]
            if bad:
                raise SystemExit(f"method files changed since freezing: {bad}")
            assert a.cfg == "{}", "no overrides on a test run"
            cfg = dict(fz["cfg"])
        trace = runs / f"{a.video}_trace.jsonl"
        if a.reader == "claude":
            from gptlog.packs import PackClient  # noqa: E402
            cl = PackClient(a.phase, f"{a.run}/{a.video}", trace, pack_root=PACK_ROOT, run_code=a.run_code or a.run)
        else:
            from gptlog import api  # noqa: E402
            cl = api.Client(a.phase, f"{a.run}/{a.video}", trace, max_tokens=int(3 * 1_000_000 * len(Frames(a.video).frame_ids) / 3600))
        t0 = time.time()
        lf = LiftFirst3(a.video, cl, cfg, log=lambda s: print(s, flush=True), hint_csv=a.hint_csv or None)
        try:
            rec = lf.run()
        finally:
            if a.reader == "claude":       # tells reader agents polling this run that no more packs will come
                (PACK_ROOT / (a.run_code or a.run) / "RUN_DONE").write_text("done\n")
        rec["labels"] = [int(x) for x in lf.labels_]
        rec["reader"] = a.reader
        ans_path.write_text(json.dumps(rec, indent=1))
        u = {"wall_s": round(time.time() - t0), "seconds_of_video": lf.fr.n, "reused_saved": cl.reused}
        if a.reader == "claude":
            u.update(cl.stats)
            u["sheet_reads_per_hour_of_video"] = round(cl.stats["sheets"] * 3600 / lf.fr.n)
        (res / f"{a.video}_usage.json").write_text(json.dumps(u, indent=2))
        print(json.dumps(u), flush=True)
        if a.phase == "test":
            return
    rec = json.loads(ans_path.read_text())
    sc = score(a.video, rec["labels"], Frames(a.video).frame_ids)
    (res / f"{a.video}_scores.json").write_text(json.dumps(sc, indent=1))
    st, cy = sc["steps"], sc["lifts"]
    full = [m for m in sc["matched_lifts"] if m["fully_observed"]]
    right = sum(abs(m["start_err_s"]) <= 60 and abs(m["end_err_s"]) <= 60 for m in full)
    print(f"{a.video} {a.run}: timed right {right}/{cy['true_fully_observed']} | found {cy['matched']}/"
          f"{cy['true_records']} | invented {cy['extra_pred']} | "
          + "; ".join(f"start {m['start_err_s']:+d} end {m['end_err_s']:+d} len {m['cycle_err_s']:+d}" for m in full)
          + f" | acc {st['accuracy']:.3f} | {rec.get('counts')}")


if __name__ == "__main__":
    main()
