"""Re-run every reported table from saved detections (no training, no detection) into
results/_reproduce/, then check each summary.csv is identical to the saved one.

  python -I scripts/reproduce.py              all tables
  python -I scripts/reproduce.py --only round1_dev_t0.5

Never touches results/<name>/ itself: earlier results are not overwritten.
After the 20 Dec review two scores were added to the scoring code ("lift timed right" and a
one-to-one boundary rule that counts misses). When a re-run gives back every saved number,
its summary.csv and details.json are kept as results/after_review/<name>/, the only place
those two new scores exist for runs made before the review (written once, never replaced).
Not re-run: v4_dev and the v1/v2/v4 feature-set folds (history; not quoted in the README).
Not re-run by default since 20 Dec 00:52 (disk space): detector_fold_C_v4_960, site_A_full,
site_A_full_balanced. They need the change maps from the 960 copies (runs/motion_960), which
were deleted; `--only <name>` still works after `scripts/motion_maps.py --source 960`.
All three were re-run and matched (results/after_review/) before the maps were deleted.
"""

import argparse
import csv
import shutil
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results" / "_reproduce"
PY = [sys.executable, "-I"]

# name -> command (writing into OUT / name)
JOBS = {
    "box_folds": ["scripts/box_folds.py", "--out", "{out}"],
    "detector_fold_C_960": ["scripts/detector_fold.py", "--test-site", "C",
                            "--out", "{out}", "--steps", "{out}/steps.npz"],
    "detector_fold_C_v4_960": ["scripts/detector_fold.py", "--test-site", "C", "--feature-set", "v4_960",
                               "--out", "{out}", "--steps", "{out}/steps.npz"],
    "site_A_full": ["scripts/experiments/site_a.py", "--out", "{out}", "--steps", "{out}/steps.npz"],
    "site_A_full_balanced": ["scripts/experiments/site_a.py", "--threshold-rule", "balanced",
                             "--out", "{out}", "--steps", "{out}/steps.npz"],
    "round1_dev": ["scripts/dev_round.py", "--out", "_reproduce/round1_dev", "--lift-travel", "1.0",
                   "--variants", "v3", "v5", "v5m"],
    "round1_dev_t0.3": ["scripts/dev_round.py", "--out", "_reproduce/round1_dev_t0.3",
                        "--lift-travel", "0.3", "--variants", "v3", "v5"],
    "round1_dev_t0.5": ["scripts/dev_round.py", "--out", "_reproduce/round1_dev_t0.5",
                        "--lift-travel", "0.5", "--variants", "v3", "v5"],
    "round2_dev": ["scripts/dev_round.py", "--out", "_reproduce/round2_dev",
                   "--lift-travel", "0.5", "--variants", "v3", "v5", "v5L"],
    "round3_dev": ["scripts/dev_round.py", "--out", "_reproduce/round3_dev",
                   "--lift-travel", "0.5", "--track-score", "0.3", "--variants", "v5t", "v5tL"],
    "round4_dev": ["scripts/dev_round.py", "--out", "_reproduce/round4_dev",
                   "--lift-travel", "0.5", "--track-score", "0.3", "--variants", "v6"],
    "round5_dev": ["scripts/dev_round.py", "--out", "_reproduce/round5_dev", "--lift-travel", "0.5",
                   "--track-score", "0.3", "--sustain-s", "10", "--variants", "v7"],
}


NEED_960_MAPS = {"detector_fold_C_v4_960", "site_A_full", "site_A_full_balanced"}


def rows(path):
    with open(path, newline="") as f:
        return list(csv.DictReader(f))


def same(new, saved, tol=1e-6):
    """Every saved row must come back identical (matched on site, boxes, model, cleaner).
    Rows the current code adds (a model added later) are allowed and named."""
    key = lambda r: (r["test_site"], r.get("boxes"), r["model"], r["smoothing"])  # noqa: E731
    new_by = {key(r): r for r in new}
    extra = sorted(set(new_by) - {key(r) for r in saved})
    for rb in saved:
        ra = new_by.get(key(rb))
        if ra is None:
            return False, f"missing row {key(rb)}"
        i = key(rb)
        for k in rb:
            x, y = ra.get(k), rb[k]
            if x == y:
                continue
            try:
                if abs(float(x) - float(y)) <= tol:
                    continue
            except (TypeError, ValueError):
                pass
            return False, f"row {i} {k}: {x} vs {y}"
    return True, (f"(+{len(extra)} rows from models added after this run: "
                  f"{sorted({e[2] for e in extra})})" if extra else "")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--only", nargs="*", default=[j for j in JOBS if j not in NEED_960_MAPS])
    args = ap.parse_args()
    bad = 0
    for name in args.only:
        out = OUT / name
        if out.exists():
            shutil.rmtree(out)
        out.parent.mkdir(parents=True, exist_ok=True)
        if not name.startswith("round"):
            out.mkdir()
        cmd = PY + [str(ROOT / JOBS[name][0])] + [a.format(out=out) for a in JOBS[name][1:]]
        r = subprocess.run(cmd, cwd=ROOT, capture_output=True, text=True)
        if r.returncode:
            print(f"FAIL {name}: exit {r.returncode}\n{r.stderr[-2000:]}")
            bad += 1
            continue
        ok, why = same(rows(out / "summary.csv"), rows(ROOT / "results" / name / "summary.csv"))
        print(("same " if ok else "DIFF ") + name + (" " + why if why else ""), flush=True)
        bad += not ok
        keep = ROOT / "results" / "after_review" / name
        if ok and not keep.exists():
            keep.mkdir(parents=True)
            for f in ("summary.csv", "details.json"):
                if (out / f).exists():
                    shutil.copy(out / f, keep / f)
            print(f"     kept {keep.relative_to(ROOT)}")
    sys.exit(1 if bad else 0)


if __name__ == "__main__":
    main()
