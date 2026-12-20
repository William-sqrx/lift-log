"""Offline dry run of round 8 with a stub reader on a practice video (no model, no network):
checks the code path, the saved-answer reuse and the sheet count. The stub answers from the
practice labels, so nothing it prints is a result. Writes only under $TMPDIR.

  python -I scripts/r8_dryrun.py --video E1
"""

import argparse
import json
import os
import re
import shutil
import sys
import tempfile
import threading
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "scripts")]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--video", default="E1")
    v = ap.parse_args().video
    assert v in ("E1", "D1", "C1"), "practice videos only"
    import r8_liftlog as cli
    from gptlog.liftfirst_r8 import R8_DEFAULTS
    from liftlog import data
    lab = {int(f) - 1: int(x) for f, x in zip(*data.load_actions(v))}
    base = Path(os.environ.get("TMPDIR", tempfile.gettempdir())) / f"r8_dryrun_{v}"
    shutil.rmtree(base, ignore_errors=True)
    cli.PACK_ROOT, cli.OUT, cli.RUNS = base / "packs", base / "out", base / "runs"
    cli.check_frozen = lambda: {"cfg": R8_DEFAULTS, "frozen_at": "dry run"}
    stop, kinds = threading.Event(), {}

    def answer(q):
        ts = [int(x) for x in re.findall(r"^t = (\d+) s$", q, re.M)]
        if "found no lift in this stretch" in q:
            kinds["gap"] = kinds.get("gap", 0) + 1
            return {"frames": [{"t": t, "module_clear": "yes" if lab.get(t) in (2, 3) else "no",
                                "frame_attached": "yes" if lab.get(t) in (1, 2, 3) else "no"} for t in ts], "notes": "stub"}
        for key, name, f in (("hanging still?", "frame", lambda L: L in (1, 2, 3)), ("at work on this module", "worker", lambda L: L in (1, 2, 3)),
                             ("finished coming back", "back", lambda L: L in (0, 1)), ("finished moving away", "g_back", lambda L: L in (0, 1)),
                             ("been raised?", "g_liftoff", lambda L: L >= 2), ("come free", "g_release", lambda L: L in (0, 1, 4))):
            if key in q:
                kinds[name] = kinds.get(name, 0) + 1
                return {"answers": [{"t": t, "fact": "yes" if f(lab.get(t, 0)) else "no"} for t in ts], "evidence": "stub"}
        raise SystemExit("stub: a question that should have been reused was asked: " + q[:300])

    def reader():
        while not stop.is_set():
            for d in sorted(cli.PACK_ROOT.glob("*/q*")):
                if (d / "PENDING").exists() and not (d / "answer.json").exists():
                    (d / "answer.json").write_text(json.dumps(answer((d / "question.md").read_text())))
            time.sleep(0.2)

    threading.Thread(target=reader, daemon=True).start()
    cli.run(v, "dry", "r8")
    stop.set()
    rec = json.loads((base / "out" / "answers" / f"{v}_answer.json").read_text())
    print(json.dumps({"questions": kinds, "usage": rec["usage"], "counts": rec["counts"]}))
    print((base / "out" / "answers" / f"{v}_lifts.csv").read_text())
    r = cli.evaluate(v, rec["labels"], rec["stages"]["lifts"])
    print("stub only, not a result:", [(x["true_start_s"], x.get("start_err_s"), x.get("end_err_s"), x.get("start_how")) for x in r["lifts"]])


if __name__ == "__main__":
    main()
