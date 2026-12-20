"""Run the complete command path with a stub model and no network, before any site C
launch: site, coarse, order-of-work fill-in, idle probe, focus, boundary questions
(including window moves past the start / end of the recording and a question that
raises), stitching, writing the answer, scoring. Also the detector+GPT command.

  python -I scripts/gpt_dryrun.py --video E1          # GPT-only command
  python -I scripts/gpt_dryrun.py --video E1 --det    # detector+GPT command (reuses the dry GPT-only run)

Writes only under the scratch folder given by --out (default $TMPDIR/gptlog_dryrun).
Exit code 0 = the path ran end to end.
"""

import argparse
import hashlib
import json
import os
import re
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

from gptlog import api  # noqa: E402

STEPS = ["Idling", "Hooking", "Lifting", "Positioning", "Returning"]


class StubClient:
    """Answers every request from its text alone, deterministically, without the network.
    Coarse: a cycle with deliberate skips (to exercise the order-of-work fill-in).
    Boundary: a mix of in_window, moves, no_change and an error, by a hash of the window."""

    calls = 0

    def __init__(self, phase, run, trace_path=None, max_tokens=None):
        self.phase, self.run, self.trace_path, self.reused = phase, run, trace_path, 0

    def create(self, body, tag=""):
        StubClient.calls += 1
        content = body["input"][0]["content"]
        texts = [c["text"] for c in content if c["type"] == "input_text"]
        name = body["text"]["format"]["name"]
        times = [int(m.group(1)) for t in texts for m in [re.match(r"t = (\d+) s", t)] if m]
        h = int(hashlib.md5(tag.encode()).hexdigest(), 16)
        if name == "site":
            ans = {"camera_view": "stub", "crane": "stub",
                   "pickup_zone": {"box": [500, 400, 900, 900], "description": "stub"},
                   "install_zone": {"box": [100, 300, 500, 800], "description": "stub"}, "notes": ""}
        elif name == "coarse":
            seq = ["Idling", "Hooking", "Lifting", "Positioning", "Returning", "Hooking", "Positioning", "Idling"]
            ans = {"labels": [{"t": t, "step": seq[(t // 90) % len(seq)]} for t in times], "notes": ""}
        elif name == "focus":
            ans = {"box": [300, 300, 700, 700], "what": "stub"} if h % 5 else {"box": [1, 1, 2, 2], "what": "bad"}
        elif name == "boundary":
            if h % 11 == 0:
                raise IndexError("stub failure inside a boundary question")
            kind = ["in_window", "in_window", "after_window", "before_window", "no_change"][h % 5]
            if "Idling" in tag and h % 2:
                kind = "after_window"
            sec = times[len(times) // 2] if kind == "in_window" else -1
            ans = {"answer": kind, "second": sec, "evidence": "stub"}
        else:
            raise ValueError(name)
        return {"status": "completed", "usage": {"input_tokens": 0, "output_tokens": 0},
                "output": [{"type": "message", "content": [{"type": "output_text", "text": json.dumps(ans)}]}]}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--video", default="E1")
    ap.add_argument("--det", action="store_true")
    ap.add_argument("--out", default=os.path.join(os.environ.get("TMPDIR", tempfile.gettempdir()), "gptlog_dryrun"))
    a = ap.parse_args()
    assert a.video[0] != "C", "the dry run never touches site C"
    out = Path(a.out)
    api.Client = StubClient
    if not a.det:
        import gpt_liftlog as cli
        cli.api.Client = StubClient
        cli.RES, cli.RUNS = out / "results", out / "runs"
        sys.argv = ["gpt_liftlog.py", "--video", a.video, "--run", "dry", "--cfg",
                    json.dumps({"reference": True, "idle_probe": True})]
        cli.main()
        rec = json.loads((out / "results" / "dry" / f"{a.video}_answer.json").read_text())
    else:
        import gpt_detector_liftlog as cli
        cli.api.Client = StubClient
        cli.RES, cli.RUNS = out / "results", out / "runs"
        sys.argv = ["gpt_detector_liftlog.py", "--video", a.video, "--run", "dry_det", "--reuse", "dry"]
        cli.main()
        rec = json.loads((out / "results" / "dry_det" / f"{a.video}_answer.json").read_text())
    B = rec["stages"]["boundaries"]
    hows = {}
    for b in B:
        hows[b["how"].split(":")[0]] = hows.get(b["how"].split(":")[0], 0) + 1
    edges = sum(any(t.get("at_recording_edge") for t in b["tries"]) for b in B)
    print(json.dumps({"video": a.video, "det": a.det, "stub_requests": StubClient.calls, "boundaries": len(B),
                      "how": hows, "recording_edge_answers": edges,
                      "grammar_insertions": rec["stages"].get("grammar_insertions"),
                      "labels": len(rec["labels"])}))


if __name__ == "__main__":
    main()
