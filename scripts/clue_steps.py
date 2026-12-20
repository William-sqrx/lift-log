"""Do detector clues help the reader? (docs/PICTURE_READING.md, "Detector clues for the reader")

  python -I scripts/clue_steps.py C V0 V1 V2 V3      seal the answers of these readings on site C, then compare them
  python -I scripts/clue_steps.py B V0 V2            the same on site B, for the version chosen on C
V0 is the sharp reading (scripts/sharp_steps.py). After the fact, not a test. Every comparison is written once.
"""
import json
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "scripts")]
import sharp_steps as S  # noqa: E402
from liftlog import data  # noqa: E402
from liftlog.stepscore import step_scores  # noqa: E402

CLUES, OUT = S.WORK.parent / "clues", ROOT / "results" / "clues"
SITE = {"C": ["C1", "C2"], "B": ["B1", "B2"]}
NAME = ["idle", "hook", "lift", "pos", "ret", "unsure"]


def main(site, names):
    out = OUT / f"compare_{site}.json"
    assert not out.exists(), "already compared once"
    src = {(n, v): (S.WORK / "answers" if n == "V0" else CLUES / "answers" / n) / f"{v}.json" for n in names for v in SITE[site]}
    assert all(p.exists() for p in src.values()), [str(p) for p in src.values() if not p.exists()]
    lab = {k: S.labels(k[1], json.loads(p.read_text())) for k, p in src.items()}       # checks the windows too
    for (n, v), p in src.items():
        d = OUT / "answers" / n
        d.mkdir(parents=True, exist_ok=True)
        (d / f"{v}.json").write_text(p.read_text())
    res = {"label": S.LABEL, "sealed_at": time.strftime("%Y-%m-%d %H:%M:%S %Z"), "site": site,
           "answer_sha256": {f"{n}/{v}": S.sha(p) for (n, v), p in src.items()}, "readings": {}}
    y = {v: np.asarray(data.load_actions(v)[1]).astype(int) for v in SITE[site]}
    for n in ["layer", *names]:
        got = {v: np.array(S.layer(v)["labels"]) if n == "layer" else lab[n, v] for v in SITE[site]}
        r = step_scores(np.concatenate([y[v] for v in y]), np.concatenate([got[v] for v in y]))
        r["per_video"] = {v: float((got[v] == y[v]).mean()) for v in y}
        r["per_window"] = {w["window"]: float((got[v][w["from"]:w["to"]] == y[v][w["from"]:w["to"]]).mean())
                           for v in y for w in json.loads((S.WORK / f"task_{v}.json").read_text())}
        res["readings"][n] = r
        print(f"{n:6s} {r['share_right']:.4f}", {v: round(x, 3) for v, x in r["per_video"].items()},
              {s: round(x["same"], 2) for s, x in r["per_step"].items()}, "not sure", r["not_sure_seconds"])
    out.write_text(json.dumps(res, indent=1))
    for w in res["readings"]["layer"]["per_window"]:
        print(w, *(f"{n} {res['readings'][n]['per_window'][w]:.2f}" for n in res["readings"]))


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2:])
