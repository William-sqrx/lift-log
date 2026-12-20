"""Offline dry run of round 3 with a stub reader (no model, no network), on E1 or D1:
real frames are packed, a stub answers from question.md alone with a made-up 600 s
cycle, and the run goes through narrowing, labels and scoring. Checks the code path and
counts sheets; the scores mean nothing.

  python -I scripts/r3_dryrun.py --video D1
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

THR = {"come down to the next module": 100, "lifted off": 200, "final place": 300, "come free": 450,
       "finished coming back": 480}


def stub(q, n):
    times = [int(x) for x in re.findall(r"^t = (\d+) s$", q, re.M)]
    if '"camera_view"' in q:
        return {"camera_view": "s", "crane": "s", "pickup_zone": {"box": [500, 400, 900, 900], "description": "s"},
                "install_zone": {"box": [100, 300, 500, 800], "description": "s"}, "notes": ""}
    if '"module_hanging"' in q:
        fr = []
        for t in times:
            p = t % 600
            fr.append({"t": t, "module_hanging": "yes" if 200 <= p < 300 or (n % 7 == 0 and p < 20) else "no",
                       "hook_place": "install" if 300 <= p < 470 else ("pickup" if p < 200 else "between"),
                       "frame_on_module": "yes" if 100 <= p < 450 else ("unsure" if n % 5 == 0 else "no")})
        return {"frames": fr, "notes": ""}
    thr = next(v for k, v in THR.items() if k in q)
    lo = min(times) - min(times) % 600 if times else 0
    vals = []
    for t in times:
        p = t - lo
        vals.append("yes" if p >= thr else ("unsure" if n % 9 == 0 and t == times[1] else "no"))
    return {"answers": [{"t": t, "fact": f} for t, f in zip(times, vals)], "evidence": "stub"}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--video", default="E1")
    a = ap.parse_args()
    assert a.video in ("E1", "D1", "A2")
    base = Path(os.environ.get("TMPDIR", tempfile.gettempdir())) / "r3_dryrun"
    import r3_liftlog as cli
    cli.PACK_ROOT = base / "packs"
    cli.ROOT_RES = base
    orig_root = cli.ROOT
    stop = threading.Event()
    cnt = {"n": 0}

    def reader():
        while not stop.is_set():
            for d in sorted(cli.PACK_ROOT.glob("*/q*")):
                if (d / "PENDING").exists() and not (d / "answer.json").exists():
                    cnt["n"] += 1
                    (d / "answer.json").write_text(json.dumps(stub((d / "question.md").read_text(), cnt["n"])))
            time.sleep(0.3)

    th = threading.Thread(target=reader, daemon=True)
    th.start()
    # write results under the scratch folder, not the project
    cli.ROOT = base
    (base / "src").mkdir(parents=True, exist_ok=True)
    sys.argv = ["r2_liftlog.py", "--reader", "claude", "--video", a.video, "--run", "dry", "--run-code", "dry" + a.video]
    try:
        cli.main()
    finally:
        cli.ROOT = orig_root
        stop.set()
    rec = json.loads((base / "results" / "r3_claude" / "dry" / f"{a.video}_answer.json").read_text())
    print(json.dumps({"counts": rec["counts"], "repeat_spread": rec["repeat_spread_s"],
                      "lifts": sum(len(x["lifts"]) for x in rec["stages"]["lifts"])}))


if __name__ == "__main__":
    main()
