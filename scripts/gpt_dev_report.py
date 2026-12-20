"""Development diagnostics for a GPT-only run (dev videos only; refuses site C):
coarse labels vs truth, each refined boundary vs the nearest true boundary of the same
type, and the boundary answers. Prints; writes nothing.

  python -I scripts/gpt_dev_report.py --run dev_v1 --video E1
"""

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import numpy as np  # noqa: E402

from gptlog.score import boundaries  # noqa: E402
from liftlog import STEPS, data  # noqa: E402
from liftlog.cycles import runs  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True)
    ap.add_argument("--video", required=True)
    a = ap.parse_args()
    if a.video.startswith("C"):
        raise SystemExit("site C is the test site")
    rec = json.loads((ROOT / "results" / "gpt_only" / a.run / f"{a.video}_answer.json").read_text())
    fid, lab = data.load_actions(a.video)
    fid = [int(f) for f in fid]
    idx = {f - 1: i for i, f in enumerate(fid)}
    print("truth runs:", [(STEPS[k], fid[s] - 1, fid[e - 1] - 1) for k, s, e in runs(lab)])
    co = rec["stages"]["coarse"]["labels"]
    agree = [STEPS[lab[idx[int(t)]]] == s for t, s in co.items()]
    print(f"coarse samples agree with truth: {np.mean(agree):.3f} ({len(agree)})")
    for sp in rec["stages"]["clean"]:
        print("clean runs:", sp["runs"])
    bt = boundaries(fid, lab)
    for b in rec["stages"].get("boundaries", []):
        k = f"{b['a']}>{b['b']}"
        tb = [x - 1 for x in bt.get(k, [])]
        near = min(tb, key=lambda x: abs(x - b["second"])) if tb else None
        anyb = [x - 1 for v in bt.values() for x in v]
        nearany = min(anyb, key=lambda x: abs(x - b["second"])) if anyb else None
        tr = " | ".join(f"{t['answer']} {t['second']} w{t['window']}" for t in b["tries"])
        print(f"{k:24s} coarse {b['coarse']} -> {b['second']} ({b['how']}); nearest true same type "
              f"{near} ({'' if near is None else format(b['second'] - near, '+d')}); nearest any {nearany} :: {tr}")
        for t in b["tries"]:
            print("      evidence:", t["evidence"][:220])


if __name__ == "__main__":
    main()
