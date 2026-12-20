"""Round 6 (src/gptlog/liftfirst_r6.py): round 5 with one change, the start question ("a
worker is on top of the module being picked up, or at its corners attaching slings", over a
close-up of that module, guided by a generic person detector). Read in-session by Claude
reader agents through pack folders.

Practice (settings tuned here): E1, D1, C1.
Test (one run each, after the freeze): C2, A1, A2, B1, B2. Test runs save the answer and do
not score. Scoring of the test videos (--score-sealed) refuses to run until
results/r6/SEALED.json holds the sha256 of all five saved answers, and they still match.

After the fact, not a blind test: the start question was changed after round 5 was scored on
these videos and after the coordinator looked at one B1 start.

  python -I scripts/r6_liftlog.py --video E1 --run r6_practice --run-code r6p_e1
  python -I scripts/r6_liftlog.py --video C2 --run r6_test --phase test --frozen results/r6/FROZEN_r6.json --run-code r6t_c2
  python -I scripts/r6_liftlog.py --score-sealed --run r6_test

Saved answers of unchanged questions (site, scan, lift-off, release, round-3 end) are reused:
--seed copies the round-3 answer folder for the video into this run's folder first.
"""

import argparse
import hashlib
import json
import os
import shutil
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from gptlog.frames import Frames  # noqa: E402
from gptlog.score import score  # noqa: E402

PACK_ROOT = Path(os.environ.get("CLAUDE_PACK_ROOT", "/private/tmp/claude-501/s/071748676948/scratchpad/claude_packs"))
PRACTICE = ["E1", "D1", "C1"]
TEST = ["C2", "A1", "A2", "B1", "B2"]
SEED_FROM = {"E1": "r3_practice3", "D1": "r3_practice3", "C1": "r3_practice3", "C2": "r3_practice3",
             "A1": "r3_practice3", "A2": "r3_practice3", "B1": "r3_final", "B2": "r3_final"}
METHOD_FILES = ["src/gptlog/liftfirst_r6.py", "src/gptlog/prompts_r6.py", "src/gptlog/persons.py", "src/gptlog/liftfirst_r5.py", "src/gptlog/prompts_r5.py", "src/gptlog/liftfirst_r3.py",
                "src/gptlog/prompts_r3.py", "src/gptlog/liftfirst.py", "src/gptlog/prompts_r2.py",
                "src/gptlog/prompts.py", "src/gptlog/pipeline.py", "src/gptlog/frames.py", "src/gptlog/packs.py",
                "src/gptlog/api.py", "scripts/r6_liftlog.py"]
LABEL = ("after the fact, not a blind test: the start question was changed after round 5 was scored on these "
         "videos and after the coordinator looked at one B1 start")


def code_hashes():
    return {f: hashlib.sha256((ROOT / f).read_bytes()).hexdigest() for f in METHOD_FILES}


def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def seed(video, runs):
    """Copy the round-3 saved answers for this video (questions are keyed by their payload hash,
    so only questions asked identically again are reused)."""
    src = ROOT / "runs" / "r3_claude" / SEED_FROM[video]
    trace = src / f"{video}_trace.jsonl"
    keys = set()
    for line in trace.read_text().splitlines():
        try:
            r = json.loads(line)
        except json.JSONDecodeError:
            continue
        k = r.get("request_sha256")
        if k:
            keys.add(k)
    dst = runs / "answers"
    dst.mkdir(parents=True, exist_ok=True)
    n = 0
    for f in (src / "answers").glob("*.json"):
        if (not keys or f.stem in keys) and not (dst / f.name).exists():
            shutil.copy2(f, dst / f.name)
            n += 1
    return n


def summary(video, sc, rec):
    full = [m for m in sc["matched_lifts"] if m["fully_observed"]]
    right = sum(abs(m["start_err_s"]) <= 60 and abs(m["end_err_s"]) <= 60 for m in full)
    cy = sc["lifts"]
    return {"video": video, "timed_right": right, "fully_observed": cy["true_fully_observed"],
            "found": cy["matched"], "true_lifts": cy["true_records"], "invented": cy["extra_pred"],
            "per_lift": [{"start_err_s": m["start_err_s"], "end_err_s": m["end_err_s"], "len_err_s": m["cycle_err_s"],
                          "fully_observed": m["fully_observed"]} for m in sc["matched_lifts"]],
            "step_accuracy": sc["steps"]["accuracy"], "counts": rec.get("counts")}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--video", default="")
    ap.add_argument("--run", required=True)
    ap.add_argument("--phase", choices=["dev", "test"], default="dev")
    ap.add_argument("--frozen", default="")
    ap.add_argument("--cfg", default="{}")
    ap.add_argument("--run-code", default="")
    ap.add_argument("--score-only", action="store_true")
    ap.add_argument("--score-sealed", action="store_true")
    ap.add_argument("--no-seed", action="store_true")
    a = ap.parse_args()
    res = ROOT / "results" / "r6_claude" / a.run
    runs = ROOT / "runs" / "r6_claude" / a.run

    if a.score_sealed:
        seal = json.loads((ROOT / "results" / "r6" / "SEALED.json").read_text())
        for v in TEST:
            p = res / f"{v}_answer.json"
            assert seal["answer_sha256"][v] == sha(p), f"{v} answer changed since sealing"
        out = []
        for v in TEST:
            rec = json.loads((res / f"{v}_answer.json").read_text())
            sc = score(v, rec["labels"], Frames(v).frame_ids)
            (res / f"{v}_scores.json").write_text(json.dumps(sc, indent=1))
            out.append(summary(v, sc, rec))
            print(json.dumps(out[-1]), flush=True)
        (res / "SCORED_ONCE.json").write_text(json.dumps({"scored_at": time.strftime("%Y-%m-%d %H:%M:%S"),
                                                          "label": LABEL, "videos": out}, indent=1))
        return

    v = a.video
    if v in TEST and a.score_only:
        raise SystemExit("test videos are scored only with --score-sealed, after all five are sealed")
    if v in TEST and not (a.phase == "test" and a.frozen):
        raise SystemExit(f"{v} is a test video: --phase test --frozen results/r6/FROZEN_r6.json")
    if v not in PRACTICE + TEST:
        raise SystemExit("unknown video for round 6")
    res.mkdir(parents=True, exist_ok=True)
    ans_path = res / f"{v}_answer.json"
    if not a.score_only:
        if a.phase == "test" and ans_path.exists():
            raise SystemExit(f"{ans_path} exists: one run per test video")
        from gptlog.liftfirst_r6 import LiftFirst6  # noqa: E402
        from gptlog.packs import PackClient  # noqa: E402
        cfg = json.loads(a.cfg)
        if a.phase == "test":
            fz = json.loads(Path(a.frozen).read_text())
            bad = [k for k, h in fz["code_sha256"].items() if code_hashes().get(k) != h]
            if bad:
                raise SystemExit(f"method files changed since freezing: {bad}")
            assert a.cfg == "{}", "no overrides on a test run"
            cfg = dict(fz["cfg"])
        if not a.no_seed:
            print(f"seeded {seed(v, runs)} saved round-3 answers", flush=True)
        trace = runs / f"{v}_trace.jsonl"
        code = a.run_code or a.run
        cl = PackClient(a.phase, f"{a.run}/{v}", trace, pack_root=PACK_ROOT, run_code=code)
        t0 = time.time()
        lf = LiftFirst6(v, cl, cfg, log=lambda s: print(s, flush=True))
        try:
            rec = lf.run()
        finally:
            (PACK_ROOT / code).mkdir(parents=True, exist_ok=True)
            (PACK_ROOT / code / "RUN_DONE").write_text("done\n")
        rec["labels"] = [int(x) for x in lf.labels_]
        rec["reader"] = "claude"
        rec["phase"] = a.phase
        ans_path.write_text(json.dumps(rec, indent=1))
        u = {"wall_s": round(time.time() - t0), "seconds_of_video": lf.fr.n, "reused_saved": cl.reused}
        u.update(cl.stats)
        (res / f"{v}_usage.json").write_text(json.dumps(u, indent=2))
        print(json.dumps(u), flush=True)
        if a.phase == "test":
            return
    rec = json.loads(ans_path.read_text())
    sc = score(v, rec["labels"], Frames(v).frame_ids)
    (res / f"{v}_scores.json").write_text(json.dumps(sc, indent=1))
    print(json.dumps(summary(v, sc, rec)), flush=True)


if __name__ == "__main__":
    main()
