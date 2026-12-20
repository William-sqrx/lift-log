"""Round 4 (offline, after the site B exam): replay round 3's saved answers for all eight
videos with the two start rules of src/gptlog/liftfirst_r4.py. No new picture reads.
Writes results/r4_claude/r4_after_exam/<video>_{answer,scores}.json (answer has "labels").

  python -I scripts/r4_replay.py
"""

import json
import shutil
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from gptlog.frames import Frames  # noqa: E402
from gptlog.liftfirst_r4 import CacheOnlyClient, LiftFirst4  # noqa: E402
from gptlog.score import score  # noqa: E402

SOURCES = {v: "r3_practice3" for v in ["E1", "D1", "C1", "C2", "A1", "A2"]}
SOURCES.update(B1="r3_final", B2="r3_final")
OUT = ROOT / "results" / "r4_claude" / "r4_after_exam"
RUNS = ROOT / "runs" / "r4_claude" / "r4_after_exam"
PACKS = Path("/private/tmp/claude-501/s/071748676948/scratchpad/claude_packs")


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    for v, src in SOURCES.items():
        ans_dir = RUNS / v / "answers"
        if not ans_dir.exists():
            shutil.copytree(ROOT / "runs" / "r3_claude" / src / "answers", ans_dir)
        cl = CacheOnlyClient("offline", f"r4/{v}", RUNS / v / "trace.jsonl", pack_root=PACKS, run_code=f"r4_{v.lower()}")
        lf = LiftFirst4(v, cl, log=lambda s: None)
        rec = lf.run()
        rec["labels"] = [int(x) for x in lf.labels_]
        rec["note"] = f"after the exam, all eight videos seen, not a test; replayed from runs/r3_claude/{src}/answers"
        (OUT / f"{v}_answer.json").write_text(json.dumps(rec, indent=1))
        (OUT / f"{v}_scores.json").write_text(json.dumps(score(v, rec["labels"], Frames(v).frame_ids), indent=1))
        print(v, "new reads", cl.stats["sheets"], rec["counts"])


if __name__ == "__main__":
    main()
