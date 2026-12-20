"""Row "Claude, read in-session": the frozen staged method (settings and prompts from a
FROZEN_*.json file), with the questions answered by reader agents of this Claude
session through pack folders (src/gptlog/packs.py) instead of GPT-6.3.

  python -I scripts/claude_liftlog.py --video C1 --run r1_claude --phase test \
      --frozen results/gpt_only/FROZEN_gpt_only_v4_3.json --run-code r1a
  python -I scripts/claude_liftlog.py --video C1 --run r1_claude --score-only

The process waits for answers; list open packs with scripts/claude_packs_status.py.
Only the thread pool is widened (all independent questions of a stage are written at
once, so readers can work on them together); the questions themselves are unchanged.
"""

import argparse
import json
import os
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from gptlog import pipeline  # noqa: E402
from gptlog.frames import Frames  # noqa: E402
from gptlog.packs import PackClient  # noqa: E402
from gptlog.score import score  # noqa: E402

RES = ROOT / "results" / "claude_insession"
RUNS = ROOT / "runs" / "claude_insession"
PACK_ROOT = Path(os.environ.get("CLAUDE_PACK_ROOT", "/private/tmp/claude-501/s/071748676948/scratchpad/claude_packs"))


def wide_pool(n):
    return lambda *a, **k: ThreadPoolExecutor(n)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--video", required=True)
    ap.add_argument("--run", required=True)
    ap.add_argument("--phase", choices=["dev", "test"], default="dev")
    ap.add_argument("--frozen", default=str(ROOT / "results" / "gpt_only" / "FROZEN_gpt_only_v4_3.json"))
    ap.add_argument("--cfg", default="{}", help="JSON overrides (dev only)")
    ap.add_argument("--run-code", default="", help="neutral pack folder name, e.g. r1a")
    ap.add_argument("--score-only", action="store_true")
    ap.add_argument("--no-score", action="store_true")
    ap.add_argument("--workers", type=int, default=24)
    a = ap.parse_args()
    if a.video[0] == "B":
        raise SystemExit("site B is sealed for the final exam")
    if a.video[0] in "CA" and a.phase != "test":
        raise SystemExit("test sites need --phase test")
    out = RES / a.run
    out.mkdir(parents=True, exist_ok=True)
    ans_path = out / f"{a.video}_answer.json"
    if not a.score_only:
        fz = json.loads(Path(a.frozen).read_text())
        cfg = dict(fz["cfg"])
        if a.phase == "test":
            assert a.cfg == "{}", "no overrides on a test run"
        cfg.update(json.loads(a.cfg))
        pipeline.ThreadPoolExecutor = wide_pool(a.workers)
        trace = RUNS / a.run / f"{a.video}_trace.jsonl"
        cl = PackClient(a.phase, f"{a.run}/{a.video}", trace, pack_root=PACK_ROOT, run_code=a.run_code or a.run)
        t0 = time.time()
        ll = pipeline.LiftLog(a.video, cl, cfg, log=lambda s: print(s, flush=True))
        rec = ll.run()
        rec["labels"] = [int(x) for x in ll.labels]
        rec["reader"] = "Claude reader agents of this session (see runs/claude_insession/<run>/readers.jsonl)"
        rec["frozen_file"] = a.frozen
        ans_path.write_text(json.dumps(rec, indent=1))
        u = dict(cl.stats, reused_saved=cl.reused, wall_s=round(time.time() - t0), seconds_of_video=ll.fr.n,
                 pictures_per_hour_of_video=round(cl.stats["pictures"] * 3600 / ll.fr.n))
        (out / f"{a.video}_usage.json").write_text(json.dumps(u, indent=2))
        print(json.dumps(u), flush=True)
    if a.no_score or (a.phase == "test" and not a.score_only):
        return
    rec = json.loads(ans_path.read_text())
    sc = score(a.video, rec["labels"], Frames(a.video).frame_ids)
    (out / f"{a.video}_scores.json").write_text(json.dumps(sc, indent=1))
    st, cy = sc["steps"], sc["lifts"]
    print(f"{a.video} {a.run}: acc {st['accuracy']:.3f} F1 {st['macro_f1']:.3f} | lifts {cy['pred_records']} "
          f"vs {cy['true_records']}, matched {cy['matched']} | "
          + "; ".join(f"start {m['start_err_s']:+d} end {m['end_err_s']:+d} cyc {m['cycle_err_s']:+d}"
                      for m in sc["matched_lifts"] if m["fully_observed"]))


if __name__ == "__main__":
    main()
