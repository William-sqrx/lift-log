"""API probes for the GPT-only lift log (development video E1 only, no labels sent).

Measures, for the same 8 frames, what each way of showing frames costs in input tokens
and whether the gateway accepts it:
  A  plain input_image, detail high      B  plain input_image, detail low
  C  frames inside a client video_read result we fill ourselves ("prefilled read")
  D  structured output (json_schema)      E  reasoning effort parameter
Writes results/gpt_only/probe.json.
"""

import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from gptlog import api  # noqa: E402
from gptlog.frames import Frames  # noqa: E402

SECS = [100, 200, 300, 400, 500, 600, 700, 800]
Q = ("These are frames from a fixed construction-site camera, one every 100 seconds. For each frame, "
     "say in a few words what the crane hook is doing.")
SCHEMA = {"type": "object", "additionalProperties": False, "required": ["frames"],
          "properties": {"frames": {"type": "array", "items": {
              "type": "object", "additionalProperties": False, "required": ["second", "hook"],
              "properties": {"second": {"type": "integer"}, "hook": {"type": "string"}}}}}}


def main():
    fr = Frames("E1")
    cl = api.Client("dev", "probe", ROOT / "runs" / "gpt_only" / "probe_trace.jsonl")
    urls = [fr.data_url(s, out_w=768) for s in SECS]
    out = {}

    def images(detail):
        c = [{"type": "input_text", "text": Q}]
        for s, u in zip(SECS, urls):
            c += [{"type": "input_text", "text": f"t = {s} s"},
                  {"type": "input_image", "image_url": u, "detail": detail}]
        return [{"role": "user", "content": c}]

    def run(name, body):
        t0 = time.time()
        try:
            r = cl.create(dict({"model": api.MODEL, "store": False}, **body), tag=name)
            out[name] = {"ok": True, "usage": api.usage_of(r), "s": round(time.time() - t0, 1),
                         "text": api.output_text(r)[:400], "model": r.get("model")}
        except api.Stop as e:
            out[name] = {"ok": False, "error": str(e)[:400]}
        print(name, json.dumps(out[name])[:500], flush=True)

    run("A_input_image_high", {"input": images("high")})
    run("B_input_image_low", {"input": images("low")})
    # C: a read result we fill ourselves, as if the model had asked for these frames
    call = {"type": "video_read_call", "id": "vrc_probe0001", "call_id": "call_probe0001",
            "execution": "client", "status": "completed", "video_id": "cam",
            "start_seconds": 100, "end_seconds": 801, "modalities": ["frames"],
            "frames": {"fps": 0.01, "size": {"width": 768, "height": 432}}}
    res = {"type": "video_read_call_output", "call_id": "call_probe0001", "execution": "client",
           "status": "completed",
           "output": {"frames": [{"timestamp_seconds": s, "image_url": u} for s, u in zip(SECS, urls)]}}
    run("C_prefilled_video_read", {
        "tools": [{"type": "video_read", "execution": "client"}],
        "input": [{"role": "user", "content": [
            {"type": "input_video_reference", "execution": "client", "video_id": "cam"},
            {"type": "input_text", "text": Q + " The frames are already loaded below; do not read more."}]},
            call, res]})
    run("D_json_schema", {"input": images("low"),
                          "text": {"format": {"type": "json_schema", "name": "hook", "schema": SCHEMA,
                                              "strict": True}}})
    run("E_reasoning_high", {"input": images("low"), "reasoning": {"effort": "high"}})
    (ROOT / "results" / "gpt_only").mkdir(parents=True, exist_ok=True)
    (ROOT / "results" / "gpt_only" / "probe.json").write_text(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
