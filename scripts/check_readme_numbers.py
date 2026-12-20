"""Fail if a number in README.md (or another doc given) cannot be found in a real result.

Where numbers may come from:
  - the output of scripts/print_tables.py (tables and facts computed from results/ and the
    dataset): this is the main source
  - results/**/summary.csv, results/**/detector_metrics.json, results/*.csv and
    results/datasets/*.txt (training-set sizes); never results/_reproduce/
  (The big details.json files are left out on purpose: they hold thousands of numbers, so
  almost anything would "match" by chance.)
  - pipeline.SETTINGS
  - docs/number_sources.txt: fixed facts (image sizes, dataset id, training settings),
    one per line with where each comes from

A README number matches a source value v if it equals v, or 100*v (a percentage), rounded
to the number of decimals written in the README. Integers from 0 to 10 are not checked
(counts of steps, sites, folds; too common to trace). Code blocks, inline code and link
targets are skipped.

  python -I scripts/check_readme_numbers.py                 README.md, docs/RESULTS.md, docs/WALKTHROUGH.md
  python -I scripts/check_readme_numbers.py README.md docs/RESULTS.md
"""

import json
import re
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

NUM = re.compile(r"(?<![\w.])-?\d[\d,]*(?:\.\d+)?")


def numbers_in(text):
    """Numbers as written (string), with their line numbers, outside code and links."""
    text = re.sub(r"```.*?```", lambda m: "\n" * m.group(0).count("\n"), text, flags=re.S)
    out = []
    for ln, line in enumerate(text.splitlines(), 1):
        line = re.sub(r"`[^`]*`", " ", line)
        line = re.sub(r"\]\([^)]*\)", "]", line)
        line = re.sub(r"https?://\S+", " ", line)
        line = re.sub(r"<!--.*?-->", " ", line)
        for m in NUM.finditer(line):
            s = m.group(0).replace(",", "")
            if re.fullmatch(r"-?\d+", s) and 0 <= abs(int(s)) <= 10:
                continue
            out.append((ln, m.group(0), s))
    return out


def source_values():
    vals = set()

    def add_text(t):
        for m in NUM.finditer(t):
            try:
                vals.add(float(m.group(0).replace(",", "")))
            except ValueError:
                pass
        for m in re.finditer(r"-?\d+(?:\.\d+)?e-?\d+", t):
            vals.add(float(m.group(0)))

    for p in (ROOT / "results").rglob("*"):
        if p.is_file() and "_reproduce" not in p.parts and (
                p.name in ("summary.csv", "detector_metrics.json", "readme_numbers.json", "engineering.json", "allowance_scores.json")
                or (p.parent.name == "datasets" and p.suffix == ".txt")
                or (p.parent.name == "results" and p.suffix == ".csv")):
            add_text(p.read_text(errors="ignore"))
    r = subprocess.run([sys.executable, "-I", str(ROOT / "scripts" / "print_tables.py")],
                       capture_output=True, text=True, cwd=ROOT, check=True)
    add_text(r.stdout)
    from liftlog import pipeline
    add_text(json.dumps(pipeline.SETTINGS))
    src = ROOT / "docs" / "number_sources.txt"
    if src.exists():
        for line in src.read_text().splitlines():
            if line.strip() and not line.startswith("#"):
                add_text(line.split("#")[0])
    return vals


def matches(s, vals):
    d = len(s.split(".")[1]) if "." in s else 0
    x = float(s)
    for v in vals:
        for cand in (v, v * 100, -v):
            if round(cand, d) == x or (d == 0 and abs(cand - x) < 0.5 and round(cand) == x):
                return True
    return False


def main():
    docs = sys.argv[1:] or ["README.md", "docs/ENGINEERING.md", "docs/DETAILS.md", "docs/RESULTS.md", "docs/WALKTHROUGH.md"]
    vals = source_values()
    bad = 0
    for doc in docs:
        for ln, raw, s in numbers_in((ROOT / doc).read_text()):
            if not matches(s, vals):
                print(f"{doc}:{ln}: {raw} not found in results/")
                bad += 1
    print(f"{bad} untraced number(s) in {', '.join(docs)}" if bad else f"all numbers traced in {', '.join(docs)}")
    sys.exit(1 if bad else 0)


if __name__ == "__main__":
    main()
