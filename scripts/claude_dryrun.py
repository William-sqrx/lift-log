"""Offline dry run of the in-session row: the runner writes real packs from real frames
(E1 or D1 only), a stub reader answers them from question.md alone, and the run goes
through stitching and scoring. Also reports pictures / sheets per pack for planning.

  python -I scripts/claude_dryrun.py --video E1
"""

import argparse
import json
import os
import re
import sys
import tempfile
import threading
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))


def stub_answer(q, n):
    times = [int(x) for x in re.findall(r"^t = (\d+) s$", q, re.M)]
    if '"camera_view"' in q:
        return {"camera_view": "s", "crane": "s", "pickup_zone": {"box": [500, 400, 900, 900], "description": "s"},
                "install_zone": {"box": [100, 300, 500, 800], "description": "s"}, "notes": ""}
    if '"labels"' in q:
        seq = ["Idling", "Hooking", "Lifting", "Positioning", "Returning", "Hooking", "Positioning", "Idling"]
        return {"labels": [{"t": t, "step": seq[(t // 90) % len(seq)]} for t in times], "notes": ""}
    if '"what"' in q:
        return {"box": [300, 300, 700, 700], "what": "s"}
    kind = ["in_window", "in_window", "after_window", "before_window", "no_change"][n % 5]
    if n % 13 == 0:
        return {"answer": "in_window"}                 # invalid on purpose: must be rejected and redone
    return {"answer": kind, "second": times[len(times) // 2] if kind == "in_window" else -1, "evidence": "s"}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--video", default="E1")
    a = ap.parse_args()
    assert a.video in ("E1", "D1")
    base = Path(os.environ.get("TMPDIR", tempfile.gettempdir())) / "claude_dryrun"
    os.environ["CLAUDE_PACK_ROOT"] = str(base / "packs")
    import claude_liftlog as cli
    cli.RES, cli.RUNS, cli.PACK_ROOT = base / "results", base / "runs", base / "packs"
    stop = threading.Event()
    seen = {"n": 0, "rejected": 0}

    def reader():
        while not stop.is_set():
            for d in sorted(cli.PACK_ROOT.glob("*/q*")):
                if (d / "PENDING").exists() and not (d / "answer.json").exists():
                    seen["n"] += 1
                    if (d / "REJECTED.txt").exists():
                        seen["rejected"] += 1
                        (d / "REJECTED.txt").unlink()
                        ans = stub_answer((d / "question.md").read_text(), 1)
                    else:
                        ans = stub_answer((d / "question.md").read_text(), seen["n"])
                    (d / "reader.txt").write_text("stub")
                    (d / "answer.json").write_text(json.dumps(ans))
            time.sleep(0.5)

    th = threading.Thread(target=reader, daemon=True)
    th.start()
    sys.argv = ["claude_liftlog.py", "--video", a.video, "--run", "dry", "--run-code", "dry"]
    cli.main()
    stop.set()
    metas = [json.loads(p.read_text()) for p in (cli.PACK_ROOT / "dry").glob("q*/meta.json")]
    print(json.dumps({"packs": len(metas), "pictures": sum(m["pictures"] for m in metas),
                      "sheets": sum(m["sheets"] for m in metas), "scaled_tiles": sum(m["scaled_tiles"] for m in metas),
                      "rejected_and_redone": seen["rejected"]}))


if __name__ == "__main__":
    main()
