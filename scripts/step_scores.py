"""Step score of the picture reader's current version (round 8 + sharp reading), second by second.

  python -I scripts/step_scores.py          write results/step_scores.json from the sealed answers

It makes no new answers: it reads results/sharp/answers/ (each file must match its hash in
SEALED.json) and the released labels. It also scores the second annotator and the reader on the
nine windows that person relabelled, which shows how far two people agree.
"""

import csv
import hashlib
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from liftlog import STEPS, data  # noqa: E402
from liftlog.stepscore import step_scores  # noqa: E402

OUT = ROOT / "results" / "step_scores.json"
SEALED = ROOT / "results" / "sharp" / "SEALED.json"


def answers():
    sealed = json.loads(SEALED.read_text())["answer_sha256"]
    out = {}
    for v, h in sealed.items():
        raw = (SEALED.parent / "answers" / f"{v}_steps.json").read_bytes()
        if hashlib.sha256(raw).hexdigest() != h:
            raise SystemExit(f"{v}: not the answer hashed in {SEALED.relative_to(ROOT)}")
        out[v] = np.array(json.loads(raw)["labels"], int)
    return out


def windows():
    """The second annotator's nine windows: [(sample, video, frame ids, labels)]."""
    rows, out = {}, []
    with open(data.BUNDLE / "validation" / "activity_reannotation.csv", newline="", encoding="utf-8") as f:
        for r in csv.DictReader(f):
            rows.setdefault((r["sample_id"], r["video_id"]), []).append(r)
    for (s, v), rs in rows.items():
        f = np.concatenate([np.arange(int(r["start_frame"]), int(r["end_frame"]) + 1) for r in rs])
        k = np.concatenate([np.full(int(r["end_frame"]) - int(r["start_frame"]) + 1, STEPS.index(r["activity"].strip())) for r in rs])
        out.append((s, v, f, k))
    return out


def build():
    ans, true, per, T, P = answers(), {}, {}, [], []
    for v, p in ans.items():
        fid, t = data.load_actions(v)
        true[v] = (fid, t)
        per[v] = {k: x for k, x in step_scores(t, p).items() if k in ("seconds", "share_right", "macro_f1")}
        T.append(t)
        P.append(p)
    T, P = np.concatenate(T), np.concatenate(P)
    A, B, C = [], [], []
    for s, v, f, second in windows():
        fid, t = true[v]
        i = np.searchsorted(fid, f)
        ok = (i < len(fid)) & (fid[np.minimum(i, len(fid) - 1)] == f)
        A.append(t[i[ok]])
        B.append(second[ok])
        C.append(ans[v][i[ok]])
    n, (A, B, C) = len(A), map(np.concatenate, (A, B, C))
    pos = STEPS.index("Positioning")
    site_b = np.concatenate([true[v][1] for v in ("B1", "B2")])
    return {"what": "share of seconds where the reader (round 8 + sharp reading) gives the person's step",
            "label": json.loads(SEALED.read_text())["label"],
            "main_score_since": "20 Dec 2026, chosen after the results were seen; before that it was lift timing",
            "all_eight": step_scores(T, P), "per_video": per,
            "always_positioning": {"all_eight": float((T == pos).mean()), "site_B": float((site_b == pos).mean())},
            "two_people": {"windows": n, "seconds": len(A), "hours": len(A) / 3600, "of_hours": len(T) / 3600,
                           "second_person_vs_person": float((A == B).mean()), "reader_vs_person": float((A == C).mean()),
                           "reader_vs_second_person": float((B == C).mean())}}


if __name__ == "__main__":
    r = build()
    OUT.write_text(json.dumps(r, indent=1) + "\n")
    a = r["all_eight"]
    print(f"same step: {a['share_right']:.1%} of {a['seconds']} s; always Positioning {r['always_positioning']}")
    print({k: round(100 * x["same"], 1) for k, x in a["per_step"].items()})
    print(r["two_people"])
