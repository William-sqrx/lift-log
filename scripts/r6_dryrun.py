"""Offline dry run of round 6 with a stub reader (no model, no network) on a practice video:
saved round-3 answers are reused for unchanged questions; new questions are answered by a
stub from the practice video's own labels (so the run checks the bracket-then-narrow code
path, the reference strips and the sheet count; the scores are an upper bound, not a result).
Results go to $TMPDIR/r6_dryrun, never into results/.

  python -I scripts/r6_dryrun.py --video E1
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
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--video", default="E1")
    a = ap.parse_args()
    assert a.video in ("E1", "D1", "C1"), "practice videos only"
    from liftlog import data
    fid, lab = data.load_actions(a.video)
    sec2lab = {int(f): int(x) for f, x in zip(fid, lab)}
    base = Path(os.environ.get("TMPDIR", tempfile.gettempdir())) / "r6_dryrun"
    shutil.rmtree(base, ignore_errors=True)
    import r6_liftlog as cli
    src = ROOT / "runs" / "r3_claude" / "r3_practice3" / "answers"
    dst = base / "runs" / "r6_claude" / "dry" / "answers"
    dst.mkdir(parents=True)
    for f in src.glob("*.json"):
        shutil.copy2(f, dst / f.name)
    cli.PACK_ROOT = base / "packs"
    stop = threading.Event()
    cnt = {"n": 0, "kinds": {}}

    def answer(q):
        times = [int(x) for x in re.findall(r"^t = (\d+) s$", q, re.M)]
        if '"module_visible"' in q:
            m = re.search(r"(\d+) x (\d+) pixels", q)
            w, h = int(m.group(1)), int(m.group(2))
            cnt["kinds"]["box"] = cnt["kinds"].get("box", 0) + 1
            return {"module_visible": "yes", "x0": w // 4, "y0": h // 2, "x1": 3 * w // 4, "y1": 9 * h // 10,
                    "evidence": "stub"}
        if "Has hook-up of this module begun" in q:
            kind, f = "start6", (lambda L: L != 0)
        elif "finished coming back" in q:
            kind, f = "back", (lambda L: L in (0, 1))
        elif "lifted off" in q:
            kind, f = "liftoff", (lambda L: L >= 2)
        elif "come free" in q:
            kind, f = "release", (lambda L: L in (0, 1, 4))
        else:
            raise RuntimeError("stub: unexpected question kind (should have been reused)")
        cnt["kinds"][kind] = cnt["kinds"].get(kind, 0) + 1
        return {"answers": [{"t": t, "fact": "yes" if f(sec2lab.get(t, 0)) else "no"} for t in times],
                "evidence": "stub"}

    def reader():
        while not stop.is_set():
            for d in sorted(cli.PACK_ROOT.glob("*/q*")):
                if (d / "PENDING").exists() and not (d / "answer.json").exists():
                    cnt["n"] += 1
                    try:
                        ans = answer((d / "question.md").read_text())
                    except RuntimeError as e:
                        print(e, d)
                        continue
                    (d / "answer.json").write_text(json.dumps(ans))
            time.sleep(0.3)

    th = threading.Thread(target=reader, daemon=True)
    th.start()
    orig = cli.ROOT
    cli.ROOT = base
    sys.argv = ["r5_liftlog.py", "--video", a.video, "--run", "dry", "--run-code", "dry6" + a.video, "--no-seed"]
    try:
        cli.main()
    finally:
        cli.ROOT = orig
        stop.set()
    rec = json.loads((base / "results" / "r6_claude" / "dry" / f"{a.video}_answer.json").read_text())
    us = json.loads((base / "results" / "r6_claude" / "dry" / f"{a.video}_usage.json").read_text())
    print(json.dumps({"counts": rec["counts"], "new_questions": cnt, "usage": us}))


if __name__ == "__main__":
    main()
