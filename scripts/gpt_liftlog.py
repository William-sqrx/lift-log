"""Lift log for one video using only GPT-6.3 Astra (see src/gptlog/pipeline.py).

  OPENAI_API_KEY=... OPENAI_BASE_URL=... python -I scripts/gpt_liftlog.py --video E1 --run dev_v1 --phase dev
  python -I scripts/gpt_liftlog.py --video E1 --run dev_v1 --score-only

Writes results/gpt_only/<run>/<video>_answer.json (every stage's answers, the timeline),
<video>_usage.json, and (unless --no-score) <video>_scores.json; request trace (no images,
no key) in runs/gpt_only/<run>/<video>_trace.jsonl. Running total of tokens in
runs/gpt_only/usage_total.json.

--phase test refuses to score: scoring the test site is a separate, deliberate step
(--score-only) after the run is saved.
"""

import argparse
import json
import sys
import time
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
TEST_SITES = ("C",)   # never sent before the method is frozen (see docs/GPT_ONLY.md)


def code_hashes():
    import hashlib
    files = sorted((ROOT / "src" / "gptlog").glob("*.py")) + [ROOT / "scripts" / "gpt_liftlog.py"]
    return {str(f.relative_to(ROOT)): hashlib.sha256(f.read_bytes()).hexdigest() for f in files}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--video", required=True)
    ap.add_argument("--run", required=True, help="run name, e.g. dev_v1")
    ap.add_argument("--phase", choices=["dev", "test"], default="dev")
    ap.add_argument("--repeats", type=int, default=1)
    ap.add_argument("--reasoning", default=None, choices=[None, "low", "medium", "high"])
    ap.add_argument("--few-shot", default="", help="comma list of OTHER videos to take worked examples from")
    ap.add_argument("--coarse-only", action="store_true")
    ap.add_argument("--reuse", default="", help="run name whose site + coarse answers are reused (boundary stage only)")
    ap.add_argument("--cfg", default="{}", help="JSON overrides of pipeline.DEFAULTS")
    ap.add_argument("--score-only", action="store_true")
    ap.add_argument("--no-score", action="store_true")
    ap.add_argument("--frozen", default="", help="path of the frozen-method file; required for --phase test")
    a = ap.parse_args()

    out = RES / a.run
    out.mkdir(parents=True, exist_ok=True)
    ans_path = out / f"{a.video}_answer.json"
    if a.video[0] in TEST_SITES and a.phase != "test":
        raise SystemExit("site C is the test site: use --phase test (after freezing the method)")
    if a.phase == "test" and not a.score_only:
        if not a.frozen or not Path(a.frozen).exists():
            raise SystemExit("--phase test needs --frozen <file> written before the run")

    if not a.score_only:
        from gptlog.pipeline import LiftLog  # noqa: E402
        cfg = json.loads(a.cfg)
        cfg.update({"repeats": a.repeats, "reasoning": a.reasoning, "few_shot": bool(a.few_shot)})
        if a.frozen:
            # the frozen file fixes the settings and the code: refuse if any method file changed
            fz = json.loads(Path(a.frozen).read_text())
            now = code_hashes()
            bad = [k for k, h in fz["code_sha256"].items() if now.get(k) != h]
            if bad:
                raise SystemExit(f"method files changed since freezing: {bad}")
            cfg = dict(fz["cfg"])
            assert not cfg.get("few_shot") and not a.few_shot and not a.reuse, "frozen run is zero-shot, full"
        examples = []
        if a.few_shot:
            from gptlog.fewshot import build_examples  # noqa: E402
            others = [v for v in a.few_shot.split(",") if v]
            assert a.video not in others and all(v[0] != a.video[0] for v in others), \
                "few-shot examples must come from other sites"
            examples = build_examples(others, cfg)
        trace = RUNS / a.run / f"{a.video}_trace.jsonl"
        if trace.exists():
            trace.rename(trace.with_name(trace.stem + f"_prev{int(time.time())}.jsonl"))
        n_sec = len(Frames(a.video).frame_ids)
        guard = int(3 * EXPECTED_TOKENS_PER_HOUR * n_sec / 3600 * max(1, cfg.get("repeats", 1)))
        cl = api.Client(a.phase, f"{a.run}/{a.video}", trace, max_tokens=guard)
        ll = LiftLog(a.video, cl, cfg, log=lambda s: print(s, flush=True), examples=examples)
        prev = None
        if a.reuse:
            prev = json.loads((RES / a.reuse / f"{a.video}_answer.json").read_text())
            prev["run_name"] = a.reuse
        rec = ll.run(coarse_only=a.coarse_only, prev=prev)
        rec["labels"] = [int(x) for x in ll.labels]
        rec["few_shot_from"] = a.few_shot
        rec["few_shot_examples"] = [{k: e[k] for k in ("video", "a", "b", "answer", "true_second")} for e in examples]
        ans_path.write_text(json.dumps(rec, indent=1))
        L = json.loads(api.LEDGER.read_text())
        u = L.get("runs", {}).get(f"{a.run}/{a.video}", {})
        u = dict(u, wall_s=rec["wall_s"], seconds_of_video=ll.fr.n,
                 input_tokens_per_hour_of_video=round(u.get("input_tokens", 0) * 3600 / ll.fr.n))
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
