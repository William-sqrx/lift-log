"""Re-run the frozen site B exam from files in git and check it gives identical outputs.

Uses scripts/final_exam.py's own run_b() (so the hash check runs too) with the output
redirected to results/_reproduce/exam_B/, then compares every output file with the kept run
in results/final_frozen/exam_B/ (CSV byte for byte; per-second steps array by array).
Needs: results/final_frozen/ (model, thresholds, hashes), results/detections/detections_final/B/
and the annotation bundle (for scoring). No frames, no GPU.

  python -I scripts/rerun_exam_b.py
"""

import shutil
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

import numpy as np  # noqa: E402

import final_exam  # noqa: E402

KEPT = ROOT / "results" / "final_frozen" / "exam_B"
OUT = ROOT / "results" / "_reproduce" / "exam_B"


def main():
    if OUT.exists():
        shutil.rmtree(OUT)
    OUT.parent.mkdir(parents=True, exist_ok=True)
    final_exam.EXAM = OUT
    final_exam.run_b()
    bad = []
    for f in sorted(OUT.iterdir()):
        k = KEPT / f.name
        if f.suffix == ".npz":
            a, b = np.load(f), np.load(k)
            same = set(a.files) == set(b.files) and all(np.array_equal(a[x], b[x]) for x in a.files)
        elif f.suffix == ".json":
            same = f.read_text() == k.read_text()
        else:
            same = f.read_bytes() == k.read_bytes()
        print(("same " if same else "DIFF ") + f.name)
        bad += [] if same else [f.name]
    sys.exit(1 if bad else 0)


if __name__ == "__main__":
    main()
