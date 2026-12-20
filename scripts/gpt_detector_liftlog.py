"""Variant "detector + GPT-6.3" (see src/gptlog/detector_aid.py). Reuses the site and
coarse answers of a GPT-only run of the same video, so only the boundary stage differs.

  dev:  OPENAI_API_KEY=... OPENAI_BASE_URL=... python -I scripts/gpt_detector_liftlog.py \
          --video E1 --run dev_det --reuse dev_v4_ref_idle --dev-covered-only
  test: ... --video C1 --run test_C_det --reuse test_C_gpt --phase test --frozen results/gpt_only/FROZEN_detector_gpt.json
  score: ... --video C1 --run test_C_det --score-only
"""

import argparse
import hashlib
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from gptlog import api  # noqa: E402
from gptlog.frames import Frames  # noqa: E402
from gptlog.score import score  # noqa: E402

RES = ROOT / "results" / "gpt_only"
# from the practice runs (E1 about 1.4 M per hour, C1 1.35 M per hour); the guard is 3x this
EXPECTED_TOKENS_PER_HOUR = 1_450_000
RUNS = ROOT / "runs" / "gpt_only"


def code_hashes():
    files = sorted((ROOT / "src" / "gptlog").glob("*.py")) + [Path(__file__).resolve()]
    return {str(f.relative_to(ROOT)): hashlib.sha256(f.read_bytes()).hexdigest() for f in files}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--video", required=True)
    ap.add_argument("--run", required=True)
    ap.add_argument("--reuse", default="")
    ap.add_argument("--phase", choices=["dev", "test"], default="dev")
    ap.add_argument("--frozen", default="")
    ap.add_argument("--cfg", default="{}")
    ap.add_argument("--dev-covered-only", action="store_true",
                    help="ask only where detections exist; copy the other boundaries from --reuse")
    ap.add_argument("--score-only", action="store_true")
    a = ap.parse_args()
    out = RES / a.run
    out.mkdir(parents=True, exist_ok=True)
    ans_path = out / f"{a.video}_answer.json"
    if a.video[0] == "C" and a.phase != "test":
        raise SystemExit("site C is the test site: use --phase test")

    if not a.score_only:
        from gptlog.detector_aid import DetLiftLog  # noqa: E402
        prev = json.loads((RES / a.reuse / f"{a.video}_answer.json").read_text())
        prev["run_name"] = a.reuse
        cfg = dict(prev["cfg"])
        cfg.update(json.loads(a.cfg))
        if a.phase == "test":
            if not a.frozen or not Path(a.frozen).exists():
                raise SystemExit("--phase test needs --frozen")
            fz = json.loads(Path(a.frozen).read_text())
            now = code_hashes()
            bad = [k for k, h in fz["code_sha256"].items() if now.get(k) != h]
            if bad:
                raise SystemExit(f"method files changed since freezing: {bad}")
            cfg = dict(prev["cfg"], **fz["cfg_overrides"])
            assert not a.dev_covered_only
        trace = RUNS / a.run / f"{a.video}_trace.jsonl"
        n_sec = len(Frames(a.video).frame_ids)
        guard = int(3 * EXPECTED_TOKENS_PER_HOUR * n_sec / 3600 * max(1, cfg.get("repeats", 1)))
        cl = api.Client(a.phase, f"{a.run}/{a.video}", trace, max_tokens=guard)
        ll = DetLiftLog(a.video, cl, cfg, log=lambda s: print(s, flush=True))
        if a.dev_covered_only:
            ll.prev_bounds = prev["stages"]["boundaries"]
        rec = ll.run(prev=prev)
        rec["labels"] = [int(x) for x in ll.labels]
        ans_path.write_text(json.dumps(rec, indent=1))
        L = json.loads(api.LEDGER.read_text())
        u = L.get("runs", {}).get(f"{a.run}/{a.video}", {})
        u = dict(u, wall_s=rec["wall_s"], seconds_of_video=ll.fr.n,
                 input_tokens_per_hour_of_video=round(u.get("input_tokens", 0) * 3600 / ll.fr.n),
                 note="boundary stage only; site + coarse reused from " + a.reuse)
        (out / f"{a.video}_usage.json").write_text(json.dumps(u, indent=2))
        print(json.dumps(u), flush=True)
        if a.phase == "test":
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
