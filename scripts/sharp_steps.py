"""Sharp reading: Claude reads the steps again from uncut camera pixels (docs/PICTURE_READING.md, last section).

  python -I scripts/sharp_steps.py tasks | seal | score
Windows are fixed by rule from the step-times layer, without the labels: every lift from its hook-up to its release, and
every stretch outside the lifts that the layer had asked about. All of them are read again, right or wrong.
"""
import hashlib
import json
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "scripts")]
from gptlog.steptimes import StepTimes  # noqa: E402
from liftlog import data  # noqa: E402

VIDEOS = ["A1", "A2", "B1", "B2", "C1", "C2", "D1", "E1"]
WORK = Path("/private/tmp/claude-501/s/620249351558/scratchpad/sharp")
OUT, LAYER = ROOT / "results" / "sharp", ROOT / "results" / "steptimes" / "answers"
CODE = {"idle": 0, "hooking": 1, "lifting": 2, "positioning": 3, "returning": 4, "not_sure": 5}
LABEL = "after the fact, not a test: rereading designed after these videos were scored and their errors looked at"


def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def layer(v):
    return json.loads((LAYER / f"{v}_steps.json").read_text())


def tasks():
    ids = {"root": str(ROOT / "data/frames_full")}
    for v in VIDEOS:
        a, r8 = layer(v), json.loads((ROOT / "results/r8/answers" / f"{v}_answer.json").read_text())
        fid = [int(f) for f in data.load_actions(v)[0]]
        ids[v] = fid
        boxes = [T.get("module_box") or {} for s in r8["stages"]["lifts"] for T in s["lifts"]]
        W, cur, sp = [(c["a"], c["b"], "outside the lifts", {}) for c in a["checks"]], 0, None
        for k, r in enumerate(a["lifts"]):
            if r["span"] != sp:
                sp, cur = r["span"], r["span"][0]
            lo, hi = StepTimes.extent(None, r, cur)
            cur = hi
            rel = r["release"]["index"] if (r.get("release") or {}).get("found") else hi
            hint = {"pick_up": boxes[k].get("crop") if k < len(boxes) else None, "final_place": (r.get("spot_box") or {}).get("crop")}
            if rel - lo >= 5:
                W.append((lo, rel, "one lift, from about hook-up to about the moment the frame leaves", hint))
        W.sort(key=lambda w: w[:2])
        out = [{"window": f"{v}-{i:02d}", "from": int(x), "to": int(y), "what": what, "hint_boxes": h,
                "cuts": [i2 for i2 in range(x + 1, y) if fid[i2] != fid[i2 - 1] + 1]} for i, (x, y, what, h) in enumerate(W, 1)]
        (WORK / f"task_{v}.json").write_text(json.dumps(out, indent=1))
        print(v, len(out), "windows", sum(w["to"] - w["from"] for w in out), "of", len(fid), "s", max((w["to"] - w["from"] for w in out)))
    (WORK / "ids.json").write_text(json.dumps(ids))
    OUT.mkdir(exist_ok=True)
    fz = {"frozen_at": time.strftime("%Y-%m-%d %H:%M:%S %Z"), "label": LABEL, "sha256": {p.name: sha(p) for p in
          [WORK / "GUIDE.md", WORK / "look.py", *sorted(WORK.glob("task_*.json"))]} | {"scripts/sharp_steps.py": sha(__file__)}}
    (OUT / "FROZEN.json").write_text(json.dumps(fz, indent=1))
    for n in ("GUIDE.md", "look.py"):
        (OUT / n).write_text((WORK / n).read_text())


def labels(v, ans):
    """The layer's steps, with every window replaced by the new reading."""
    lab = np.array(layer(v)["labels"])
    T = json.loads((WORK / f"task_{v}.json").read_text())
    assert [a["window"] for a in ans] == [w["window"] for w in T], (v, "windows")
    for w, a in zip(T, ans):
        s = a["segments"]
        assert s[0][0] == w["from"] and s[-1][1] == w["to"] and all(p[1] == q[0] for p, q in zip(s, s[1:])), (v, w["window"])
        for x, y, step in s:
            assert y > x, (v, w["window"], x, y)
            lab[x:y] = CODE[step]
    return lab


def check_frozen():
    fz = json.loads((OUT / "FROZEN.json").read_text())
    for n, h in fz["sha256"].items():
        assert sha(ROOT / n if "/" in n else WORK / n) == h, f"{n} changed since the freeze"


def seal():
    check_frozen()
    assert not (OUT / "SEALED.json").exists()
    (OUT / "answers").mkdir(exist_ok=True)
    h = {}
    for v in VIDEOS:
        ans = json.loads((WORK / "answers" / f"{v}.json").read_text())
        lab = labels(v, ans)
        T = json.loads((WORK / f"task_{v}.json").read_text())
        p = OUT / "answers" / f"{v}_steps.json"
        p.write_text(json.dumps({"video": v, "label": LABEL, "reader": "claude", "tasks": T, "windows": ans, "labels": [int(x) for x in lab]}))
        h[v] = sha(p)
    (OUT / "SEALED.json").write_text(json.dumps({"sealed_at": time.strftime("%Y-%m-%d %H:%M:%S %Z"), "label": LABEL, "answer_sha256": h}, indent=1))
    print("sealed", h)


def score():
    from liftlog.stepscore import step_scores
    seal_ = json.loads((OUT / "SEALED.json").read_text())
    out, Y, P, Q = {"label": LABEL, "per_video": {}, "windows": []}, [], [], []
    for v in VIDEOS:
        p = OUT / "answers" / f"{v}_steps.json"
        assert sha(p) == seal_["answer_sha256"][v], v
        new = json.loads(p.read_text())
        y, a, b = np.asarray(data.load_actions(v)[1]).astype(int), np.array(layer(v)["labels"]), np.array(new["labels"])
        out["per_video"][v] = {"before": float((a == y).mean()), "after": float((b == y).mean())}
        for w in new["tasks"]:
            s = slice(w["from"], w["to"])
            out["windows"].append({"window": w["window"], "seconds": w["to"] - w["from"], "before": float((a[s] == y[s]).mean()), "after": float((b[s] == y[s]).mean())})
        Y.append(y), P.append(a), Q.append(b)
    y, a, b = map(np.concatenate, (Y, P, Q))
    out["before"], out["after"] = step_scores(y, a), step_scores(y, b)
    out["seconds_fixed"], out["seconds_newly_wrong"] = int(((a != y) & (b == y)).sum()), int(((a == y) & (b != y)).sum())
    (OUT / "SCORED_ONCE.json").write_text(json.dumps(out, indent=1))
    print(json.dumps({k: out[k] for k in ("per_video", "seconds_fixed", "seconds_newly_wrong")}, indent=1))
    for k in ("before", "after"):
        print(k, round(out[k]["share_right"], 4), out[k]["not_sure_seconds"], {s: round(x["same"], 3) for s, x in out[k]["per_step"].items()})
    for w in out["windows"]:
        print(w["window"], w["seconds"], f"{w['before']:.2f} -> {w['after']:.2f}")


if __name__ == "__main__":
    {"tasks": tasks, "seal": seal, "score": score}[sys.argv[1]]()
