"""Zero-training comparison: ask a video model (GPT-6.3 Astra, OpenAI Responses API,
native `video_read` tool in client mode) for the same lift log the trained pipeline
produces, then score it with the pipeline's own scoring code.

  OPENAI_API_KEY=... OPENAI_BASE_URL=https://.../v1 python -I scripts/vlm_astra.py --video E1
  python -I scripts/vlm_astra.py --video E1 --score-only      re-score a saved answer

How the video is served (client mode: the model asks, this script answers from disk):
  * The released frames are 1 per second, 960x540. They are presented as ONE continuous
    video in frame-file order: frame number k in that order (0-based) has
    timestamp_seconds = k. For E1 that is the real clock. For D1 (frames 1-2126, then
    2214-3765 after an 87 s recording gap) the gap is simply not shown: video second 2126
    is frame 2214. The model is not told about the gap. For scoring, every video second
    is mapped back to its frame number, and the lift rule (cycles.find_cycles) splits at
    the frame-number jump, exactly as for the truth.
  * Metadata: duration = number of frames, 960x540, source_fps 1, no audio.
  * A read for [start, end) at fps f samples t = start + n/f (t < end and t < duration);
    each sample shows the frame at floor(t), duplicates dropped, so asking for more than
    1 fps returns the frames that exist, with their true whole-second timestamps.
    frames.crop is applied in source pixels (960x540), then the result is resized to
    frames.size (no size: crop size, or 960x540). JPEG quality 80.
  * Transport cap: a single read that would return more than MAX_FRAMES_PER_READ frames
    gets a short text reply asking for a shorter interval or a lower fps (the guide's
    "unavailable media" reply). No other answer is ever withheld.

Full-size run (--frames-root data/frames_full --out-subdir full): the same, but frames
come from the original 3840x2160 JPEGs, the metadata reports the true source size, and
crops are in full-size source pixels. Decoding uses PIL draft (DCT scaling) when the
output is at least 2x smaller than the source region. Extra per-read caps, because one
4K read could otherwise be huge: at most MAX_OUT_MEGAPIXELS_PER_READ megapixels returned
in one read, and at most MAX_REPLAY_IMAGE_MB of image data in the whole conversation
(it is replayed on every request). A refused read gets the same kind of short text reply
and is counted in the usage file. Prompt, limits and scoring are unchanged.

Limits per video: stop after 2,000,000 billed input tokens, 60 round trips or 40 minutes.
Shortly before a limit (SOFT_* below) pending reads are answered with a text reply that
the reading budget is used up and the final JSON is due now.

The script reads only OPENAI_API_KEY and OPENAI_BASE_URL from the environment. It never
logs the key or image data. Everything the model asked for is logged to
runs/vlm_astra/<video>_trace.jsonl.
"""

import argparse
import base64
import io
import json
import os
import re
import sys
import time
from pathlib import Path

import numpy as np
import requests
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from liftlog import STEPS, data  # noqa: E402
from liftlog.cycles import find_cycles, fully_observed  # noqa: E402
from liftlog.evaluate import cycle_scores, frame_scores, match_cycles  # noqa: E402

MODEL = "gpt-6.3-astra"
SRC_W, SRC_H = 960, 540
JPEG_QUALITY = 80
MAX_FRAMES_PER_READ = 300
MAX_OUT_MEGAPIXELS_PER_READ = 60      # e.g. ~7 full 3840x2160 frames, or 300 frames of 448x448
MAX_REPLAY_IMAGE_MB = 150             # base64 image data across the whole conversation

HARD_INPUT_TOKENS = 2_000_000
HARD_ROUNDS = 60
HARD_SECONDS = 40 * 60
SOFT_INPUT_TOKENS = 1_600_000
SOFT_ROUNDS = 55
SOFT_SECONDS = 34 * 60

VIDEO_REF_ID = "site_camera"
OUT_RES = ROOT / "results" / "vlm_astra"
OUT_RUNS = ROOT / "runs" / "vlm_astra"

PROMPT = """\
This video is a time-lapse from a fixed camera on a construction site where a crane installs prefabricated building modules (modular construction: whole room-sized boxes are brought in, usually on trucks, and lifted into place one by one). The video has one frame per second of real time, so one second of video is one second of real time. Timestamps are seconds from the start of the video. There is no audio.

Your task is to write a lift log for this video: for every second, which step of the installation work is happening, and the list of lifts.

The five steps (use exactly these names):
- Idling: no installation work is being done (for example breaks, or waiting for a module to arrive).
- Hooking: the crew connects the crane's lifting frame to a module that is sitting on a truck or in the yard.
- Lifting: the crane hoists the rigged module up and moves it to where it will be installed.
- Positioning: the module's position is adjusted, it is set down in its final place, and the lifting frame is disconnected from it.
- Returning: once the lifting frame is disconnected, the crane swings its boom and brings the hook (and lifting frame) back for the next module.

A lift (one installation cycle) normally goes Hooking, then Lifting, then Positioning, then Returning. A lift starts at the first second of its Hooking and ends at the last second of its Returning. Idling can happen inside a lift (for example a long stop before the hook comes back). If the video starts partway through a lift (the first thing you see is Lifting, Positioning or Returning), label those seconds with their steps but do not count them as a lift, because the start of that lift was not recorded. If the video ends before a lift has finished its Returning, still list that lift, with its end at the end of the video and "complete": false.

Use the video_read tool to look at the video. Look at as much of it as you need, at whatever frame rate, size and crop you need, so that the start and end of each step are as accurate as you can make them.

When you are done, reply with only one JSON object and no other text, in this format:
{
  "duration_seconds": <length of the video in seconds>,
  "timeline": [
    {"start": <seconds>, "end": <seconds>, "step": "<Idling|Hooking|Lifting|Positioning|Returning>"}
  ],
  "lifts": [
    {"start": <seconds>, "end": <seconds>, "complete": <true|false>}
  ],
  "notes": "<one or two sentences on anything you were unsure about>"
}

Rules for the JSON:
- Every interval covers the seconds t with start <= t < end.
- The timeline segments are in time order, do not overlap, and together cover the whole video from 0 to duration_seconds, so every second has exactly one step. The idle intervals are the timeline segments whose step is Idling.
- Each lift starts where its first Hooking segment starts, and ends where its last Returning segment ends (or at the end of the video if it was cut off). The steps inside a lift are the timeline segments between its start and end.
"""


# ---------------------------------------------------------------- frames on disk

class Video:
    def __init__(self, video_id, frames_root=None):
        self.video_id = video_id
        self.root = Path(frames_root) if frames_root else data.FRAMES
        d = self.root / video_id
        pat = re.compile(rf"^{re.escape(video_id)}_(\d{{6}})\.jpg$")
        ids = sorted(int(m.group(1)) for p in d.iterdir() if (m := pat.match(p.name)))
        if not ids:
            raise SystemExit(f"no frames for {video_id} in {d}")
        self.frame_ids = ids          # video second k shows frame_ids[k]
        self.n = len(ids)
        with Image.open(self.path(0)) as im:   # true source size (all frames of a video share it)
            self.src_w, self.src_h = im.size

    def path(self, idx):
        return data.frame_path(self.video_id, self.frame_ids[idx], frames=self.root)

    def metadata(self):
        return {"duration_seconds": self.n, "width": self.src_w, "height": self.src_h,
                "source_fps": 1, "has_audio": False}

    def out_size(self, size, crop):
        if size:
            return size
        if crop:
            return (crop[2] - crop[0], crop[3] - crop[1])
        return (self.src_w, self.src_h)

    def sample_indices(self, start, end, fps):
        start = max(0.0, float(start))
        end = min(float(end), float(self.n))
        if end <= start:
            return []
        fps = float(fps) if fps else 1.0
        if fps <= 0:
            fps = 1.0
        out, k = [], 0
        while True:
            t = start + k / fps
            if t >= end:
                break
            i = int(np.floor(t + 1e-9))
            if 0 <= i < self.n and (not out or i > out[-1]):
                out.append(i)
            k += 1
            if k > 10 * self.n + 10:
                break
        return out

    def encode(self, idx, size, crop):
        with Image.open(self.path(idx)) as im:
            region = crop or (0, 0, self.src_w, self.src_h)
            rw, rh = region[2] - region[0], region[3] - region[1]
            ow, oh = self.out_size(size, crop)
            scale = min(rw / ow, rh / oh)
            if scale >= 2 and im.format == "JPEG" and self.src_w > SRC_W:   # full-size run only
                # DCT-domain downscale while decoding (1/2, 1/4 or 1/8), never below the
                # resolution the output needs; crop coordinates are scaled to match.
                im.draft("RGB", (int(self.src_w / scale) + 1, int(self.src_h / scale) + 1))
            im = im.convert("RGB")
            fx, fy = im.size[0] / self.src_w, im.size[1] / self.src_h
            if crop:
                im = im.crop((round(region[0] * fx), round(region[1] * fy),
                              round(region[2] * fx), round(region[3] * fy)))
            if im.size != (ow, oh):
                im = im.resize((ow, oh), Image.BILINEAR)
            buf = io.BytesIO()
            im.save(buf, "JPEG", quality=JPEG_QUALITY)
        return "data:image/jpeg;base64," + base64.b64encode(buf.getvalue()).decode("ascii")


def parse_crop(c, src_w=SRC_W, src_h=SRC_H):
    """Crop box (left, top, right, bottom) in source pixels from the call's frames.crop."""
    if not c:
        return None
    if isinstance(c, dict):
        if {"x", "y", "width", "height"} <= c.keys():
            l, t, w, h = (float(c[k]) for k in ("x", "y", "width", "height"))
            box = (l, t, l + w, t + h)
        elif {"left", "top", "width", "height"} <= c.keys():
            l, t, w, h = (float(c[k]) for k in ("left", "top", "width", "height"))
            box = (l, t, l + w, t + h)
        elif {"left", "top", "right", "bottom"} <= c.keys():
            box = tuple(float(c[k]) for k in ("left", "top", "right", "bottom"))
        elif {"x1", "y1", "x2", "y2"} <= c.keys():
            box = tuple(float(c[k]) for k in ("x1", "y1", "x2", "y2"))
        else:
            raise ValueError(f"unknown crop shape {sorted(c.keys())}")
    elif isinstance(c, (list, tuple)) and len(c) == 4:
        l, t, w, h = (float(v) for v in c)
        box = (l, t, l + w, t + h)
    else:
        raise ValueError("unknown crop shape")
    l, t, r, b = box
    l, t = max(0, int(round(l))), max(0, int(round(t)))
    r, b = min(src_w, int(round(r))), min(src_h, int(round(b)))
    if r - l < 2 or b - t < 2:
        raise ValueError("crop is empty inside the frame")
    return (l, t, r, b)


def parse_size(s, crop):
    if isinstance(s, dict) and s.get("width") and s.get("height"):
        return (max(1, int(s["width"])), max(1, int(s["height"])))
    if crop:
        return (crop[2] - crop[0], crop[3] - crop[1])
    return None


# ---------------------------------------------------------------- API

class Stop(Exception):
    pass


def post(base, key, body, trace_meta):
    url = base.rstrip("/") + "/responses"
    payload = json.dumps(body)
    trace_meta["request_bytes"] = len(payload)
    delay = 10
    for attempt in range(8):
        t0 = time.time()
        try:
            r = requests.post(url, data=payload, timeout=900,
                              headers={"Authorization": f"Bearer {key}",
                                       "Content-Type": "application/json"})
        except requests.RequestException as e:
            trace_meta.setdefault("retries", []).append({"error": type(e).__name__})
            time.sleep(delay)
            delay = min(delay * 2, 120)
            continue
        trace_meta["latency_s"] = round(time.time() - t0, 1)
        trace_meta["http_status"] = r.status_code
        if r.status_code == 200:
            return r.json()
        text = r.text[:2000]
        if r.status_code == 429 and ("insufficient_quota" in text or "credit_balance_exhausted" in text):
            raise Stop(f"HTTP 429 out of credit: {text[:300]}")
        if r.status_code in (429, 500, 502, 503, 504, 520, 522, 524):
            trace_meta.setdefault("retries", []).append({"status": r.status_code, "body": text[:200]})
            time.sleep(delay)
            delay = min(delay * 2, 120)
            continue
        if r.status_code == 400 and "video tool is not enabled" in text:
            # The gateway spreads requests over several upstream accounts; some of them
            # do not have the video tool. Measured: about 1 in 6 minimal requests. Retry.
            trace_meta.setdefault("retries", []).append({"status": 400, "body": text[:200]})
            time.sleep(3)
            continue
        raise Stop(f"HTTP {r.status_code}: {text[:600]}")
    raise Stop("gave up after 8 attempts (see retries in trace)")


def usage_of(resp):
    u = resp.get("usage") or {}
    det = u.get("input_tokens_details") or {}
    odet = u.get("output_tokens_details") or {}
    return {"input_tokens": int(u.get("input_tokens") or 0),
            "cached_tokens": int(det.get("cached_tokens") or 0),
            "output_tokens": int(u.get("output_tokens") or 0),
            "reasoning_tokens": int(odet.get("reasoning_tokens") or 0)}


def message_text(output):
    parts = []
    for it in output:
        if it.get("type") == "message":
            for c in it.get("content") or []:
                if c.get("type") in ("output_text", "text"):
                    parts.append(c.get("text") or "")
    return "\n".join(parts).strip()


def parse_answer(text):
    t = text.strip()
    m = re.search(r"```(?:json)?\s*(\{.*\})\s*```", t, re.S)
    if m:
        t = m.group(1)
    else:
        a, b = t.find("{"), t.rfind("}")
        if a >= 0 and b > a:
            t = t[a:b + 1]
    obj = json.loads(t)
    if not isinstance(obj, dict) or not isinstance(obj.get("timeline"), list):
        raise ValueError("answer has no timeline list")
    return obj


ID_PREFIX = {"video_metadata_call": "vmc", "video_read_call": "vrc"}


def replayable(item):
    """Output item to send back as input. The gateway sometimes returns video tool-call
    items with their id prefix rewritten to "fc_" (function-call style). The upstream API
    then rejects them on replay ("Expected an ID that begins with 'vmc'"), and an item
    without an id is rejected too ("Missing required parameter"). So a rewritten prefix is
    put back (fc_<rest> -> vrc_<rest> / vmc_<rest>).
    The upstream API also rejects, on replay, numbers with more than 16 decimal places,
    which the model itself produces (fps 0.03333333333333333 = 1/30). Numbers in a read
    call are rounded to 12 decimal places on replay. Nothing else is changed."""
    want = ID_PREFIX.get(item.get("type"))
    iid = str(item.get("id", ""))
    if want and iid and not iid.startswith(want + "_"):
        rest = iid.split("_", 1)[1] if "_" in iid else iid
        item = dict(item, id=f"{want}_{rest}")
    if item.get("type") == "video_read_call":
        item = _round_floats(item)
    return item


def _round_floats(o):
    if isinstance(o, float):
        return round(o, 12)
    if isinstance(o, dict):
        return {k: _round_floats(v) for k, v in o.items()}
    if isinstance(o, list):
        return [_round_floats(v) for v in o]
    return o


def run_model(video, base, key, trace_path):
    trace = open(trace_path, "w", encoding="utf-8")

    def log(rec):
        trace.write(json.dumps(rec) + "\n")
        trace.flush()

    tools = [{"type": "video_read", "execution": "client"}]
    inp = [{"role": "user", "content": [
        {"type": "input_video_reference", "execution": "client", "video_id": VIDEO_REF_ID},
        {"type": "input_text", "text": PROMPT}]}]
    t_start = time.time()
    tot = {"requests": 0, "input_tokens": 0, "cached_tokens": 0, "output_tokens": 0,
           "reasoning_tokens": 0, "frames_returned": 0, "reads": 0, "metadata_calls": 0,
           "reads_refused_too_large": 0, "reads_refused_budget": 0,
           "reads_refused_megapixels": 0, "reads_refused_payload": 0, "image_mb_sent": 0.0,
           "source_size": [video.src_w, video.src_h], "frames_root": str(video.root)}
    final_text, stop_reason, format_retry_used = None, None, False
    last_input = 0
    wrap_up = False
    log({"event": "start", "video": video.video_id, "model": MODEL, "duration_s": video.n,
         "max_frames_per_read": MAX_FRAMES_PER_READ, "jpeg_quality": JPEG_QUALITY,
         "source_size": [video.src_w, video.src_h],
         "max_out_megapixels_per_read": MAX_OUT_MEGAPIXELS_PER_READ,
         "max_replay_image_mb": MAX_REPLAY_IMAGE_MB})
    while True:
        elapsed = time.time() - t_start
        if tot["requests"] >= HARD_ROUNDS:
            stop_reason = "hard limit: round trips"
            break
        if elapsed >= HARD_SECONDS:
            stop_reason = "hard limit: wall time"
            break
        if tot["input_tokens"] >= HARD_INPUT_TOKENS:
            stop_reason = "hard limit: input tokens"
            break
        body = {"model": MODEL, "store": False, "include": ["reasoning.encrypted_content"],
                "tools": tools, "input": inp}
        meta = {"event": "request", "round": tot["requests"] + 1, "input_items": len(inp)}
        try:
            resp = post(base, key, body, meta)
        except Stop as e:
            meta["error"] = str(e)
            log(meta)
            stop_reason = f"API error: {e}"
            break
        tot["requests"] += 1
        u = usage_of(resp)
        for k in ("input_tokens", "cached_tokens", "output_tokens", "reasoning_tokens"):
            tot[k] += u[k]
        last_input = u["input_tokens"]
        output = resp.get("output") or []
        meta.update({"usage": u, "status": resp.get("status"), "model_reported": resp.get("model"),
                     "output_types": [it.get("type") for it in output],
                     "incomplete_details": resp.get("incomplete_details"),
                     "output_id_prefixes": [[it.get("type"), str(it.get("id", ""))[:4],
                                             str(it.get("call_id", ""))[:5]] for it in output]})
        calls = [it for it in output if it.get("type") in ("video_metadata_call", "video_read_call")]
        unknown = [it.get("type") for it in output
                   if it.get("type") not in ("video_metadata_call", "video_read_call", "message", "reasoning")]
        if unknown:
            meta["unknown_output_types"] = unknown
        elapsed = time.time() - t_start
        if (tot["input_tokens"] >= SOFT_INPUT_TOKENS or tot["requests"] >= SOFT_ROUNDS
                or elapsed >= SOFT_SECONDS):
            wrap_up = True
        results, call_logs = [], []
        est_new_tokens = 0
        for c in calls:
            cl = {"type": c["type"], "call_id": c.get("call_id"), "status": c.get("status")}
            if c["type"] == "video_metadata_call":
                tot["metadata_calls"] += 1
                results.append({"type": "video_metadata_call_output", "execution": "client",
                                "call_id": c["call_id"], "output": video.metadata()})
                cl["returned"] = video.metadata()
            else:
                tot["reads"] += 1
                fr = c.get("frames") or {}
                cl.update({"start_seconds": c.get("start_seconds"), "end_seconds": c.get("end_seconds"),
                           "modalities": c.get("modalities"), "fps": fr.get("fps"),
                           "size": fr.get("size"), "crop": fr.get("crop"),
                           "compression": c.get("compression"),
                           "frames_keys": sorted(fr.keys())})
                out = None
                try:
                    crop = parse_crop(fr.get("crop"), video.src_w, video.src_h)
                    size = parse_size(fr.get("size"), crop)
                    idx = video.sample_indices(c.get("start_seconds") or 0,
                                               c.get("end_seconds") if c.get("end_seconds") is not None else video.n,
                                               fr.get("fps") or 1)
                except (ValueError, TypeError) as e:
                    out = f"Could not read this request: {e}. Please send a valid request."
                    idx = []
                if out is None and wrap_up:
                    out = ("The reading budget for this task is used up. Do not request more video; "
                           "give your final JSON answer now from what you have already seen.")
                    tot["reads_refused_budget"] += 1
                elif out is None and len(idx) > MAX_FRAMES_PER_READ:
                    out = (f"This read would return {len(idx)} frames, more than the {MAX_FRAMES_PER_READ} "
                           "allowed in one read. Please request a shorter interval or a lower fps.")
                    tot["reads_refused_too_large"] += 1
                elif out is None and len(idx) * np.prod(video.out_size(size, crop)) / 1e6 > MAX_OUT_MEGAPIXELS_PER_READ:
                    mp = len(idx) * np.prod(video.out_size(size, crop)) / 1e6
                    out = (f"This read would return {mp:.0f} megapixels of images, more than the "
                           f"{MAX_OUT_MEGAPIXELS_PER_READ} allowed in one read. Please request a shorter "
                           "interval, a lower fps, a smaller size or a crop.")
                    tot["reads_refused_megapixels"] += 1
                elif out is None and not idx:
                    out = (f"No frames in this interval. The video has {video.n} frames, one per second, "
                           f"with timestamps 0 to {video.n - 1}.")
                frames = None
                if out is None:
                    frames = [{"timestamp_seconds": i, "image_url": video.encode(i, size, crop)} for i in idx]
                    mb = sum(len(f["image_url"]) for f in frames) / 1e6
                    if tot["image_mb_sent"] + mb > MAX_REPLAY_IMAGE_MB:
                        out = (f"This read would add {mb:.0f} MB of images, and the conversation already "
                               f"holds {tot['image_mb_sent']:.0f} MB of the {MAX_REPLAY_IMAGE_MB} MB allowed. "
                               "Please request fewer frames, a smaller size or a crop.")
                        tot["reads_refused_payload"] += 1
                        frames = None
                    else:
                        tot["image_mb_sent"] = round(tot["image_mb_sent"] + mb, 2)
                if frames is not None:
                    out = {"frames": frames}
                    tot["frames_returned"] += len(frames)
                    w, h = video.out_size(size, crop)
                    est_new_tokens += len(frames) * (w * h) / 800.0
                    cl.update({"frames_returned": len(frames), "first_ts": idx[0], "last_ts": idx[-1],
                               "returned_size": [w, h], "crop_box_px": list(crop) if crop else None})
                else:
                    cl["text_reply"] = out
                    cl["frames_returned"] = 0
                results.append({"type": "video_read_call_output", "execution": "client",
                                "call_id": c["call_id"], "status": "completed", "output": out})
            call_logs.append(cl)
        meta["calls"] = call_logs
        meta["est_new_image_tokens"] = int(est_new_tokens)
        meta["totals_so_far"] = dict(tot, wall_s=round(time.time() - t_start, 1))
        log(meta)

        inp = inp + [replayable(it) for it in output] + results
        if calls:
            if last_input + est_new_tokens + tot["input_tokens"] > HARD_INPUT_TOKENS:
                # the next request alone would take the total past the hard cap
                stop_reason = "hard limit: input tokens (next request would pass the cap)"
                break
            continue
        text = message_text(output)
        if not text:
            stop_reason = f"no tool call and no message (status {resp.get('status')})"
            break
        try:
            parse_answer(text)
            final_text = text
            stop_reason = "final answer"
            break
        except (ValueError, json.JSONDecodeError) as e:
            if format_retry_used:
                final_text = text
                stop_reason = f"final answer not parseable after one format retry: {e}"
                break
            format_retry_used = True
            log({"event": "format_retry", "parse_error": str(e)[:200]})
            inp = inp + [{"role": "user", "content": [{"type": "input_text", "text":
                "Your last reply could not be parsed as JSON. Reply with only the JSON object in the "
                "required format, with no other text."}]}]
    tot["wall_s"] = round(time.time() - t_start, 1)
    tot["stop_reason"] = stop_reason
    tot["format_retry_used"] = format_retry_used
    log({"event": "end", "totals": tot})
    trace.close()
    return final_text, tot


# ---------------------------------------------------------------- scoring

STEP_ID = {s.lower(): i for i, s in enumerate(STEPS)}


def answer_to_labels(ans, n):
    """Per-second step ids (index = video second). Later segments overwrite earlier ones
    on overlap; seconds no segment covers are counted and scored as Idling."""
    lab = np.full(n, -1, dtype=int)
    bad = []
    for seg in ans.get("timeline") or []:
        try:
            s, e = float(seg["start"]), float(seg["end"])
            k = STEP_ID[str(seg["step"]).strip().lower()]
        except (KeyError, TypeError, ValueError):
            bad.append(seg)
            continue
        a, b = max(0, int(np.ceil(s - 1e-9))), min(n, int(np.ceil(e - 1e-9)))
        if b > a:
            lab[a:b] = k
    uncovered = int((lab < 0).sum())
    lab[lab < 0] = 0
    return lab, uncovered, bad


def declared_lifts(ans, frame_ids, video_id):
    n = len(frame_ids)
    out = []
    for i, L in enumerate(ans.get("lifts") or []):
        try:
            s, e = float(L["start"]), float(L["end"])
        except (KeyError, TypeError, ValueError):
            continue
        a = min(n - 1, max(0, int(np.ceil(s - 1e-9))))
        b = min(n - 1, max(a, int(np.ceil(e - 1e-9)) - 1))   # last second inside the lift
        out.append({"video_id": video_id, "cycle_index": i + 1, "start_frame": int(frame_ids[a]),
                    "end_frame": int(frame_ids[b]), "complete": bool(L.get("complete", True)),
                    "start_s": s, "end_s": e})
    return out


def score(video_id, ans, frame_ids_disk):
    fid, lab_true = data.load_actions(video_id)
    assert list(map(int, fid)) == list(frame_ids_disk), "frames on disk differ from labelled frames"
    pred, uncovered, bad = answer_to_labels(ans, len(fid))
    true_recs = find_cycles(fid, lab_true, video_id)
    pred_recs = find_cycles(fid, pred, video_id)
    fs = frame_scores(lab_true, pred)
    cs = cycle_scores(true_recs, pred_recs)
    pairs, _, _ = match_cycles(true_recs, pred_recs)
    matched = [{"true": {k: t[k] for k in ("cycle_index", "start_frame", "end_frame", "complete",
                                           "start_observed", "end_observed", "duration_s")},
                "pred": {k: p[k] for k in ("cycle_index", "start_frame", "end_frame", "complete",
                                           "start_observed", "end_observed", "duration_s")},
                "iou": round(o, 3), "fully_observed": fully_observed(t)} for t, p, o in pairs]
    # Secondary: the lifts the model listed itself (start/end only)
    dl = declared_lifts(ans, fid, video_id)
    dpairs, dmiss, dextra = match_cycles(true_recs, dl)
    dtimed = [(t, p) for t, p, _ in dpairs if fully_observed(t)]
    declared = {
        "pred_records": len(dl), "matched": len(dpairs), "missed_true": len(dmiss),
        "extra_pred": len(dextra),
        "pairs": [{"true_start_frame": t["start_frame"], "true_end_frame": t["end_frame"],
                   "pred_start_frame": p["start_frame"], "pred_end_frame": p["end_frame"],
                   "iou": round(o, 3), "fully_observed": fully_observed(t)} for t, p, o in dpairs],
        "start_error_s": [p["start_frame"] - t["start_frame"] for t, p in dtimed],
        "end_error_s": [p["end_frame"] - t["end_frame"] for t, p in dtimed],
        "duration_error_s": [(p["end_frame"] - p["start_frame"] + 1) - t["duration_s"] for t, p in dtimed],
    }
    return {
        "video_id": video_id, "seconds": int(len(fid)),
        "uncovered_seconds_scored_as_idling": uncovered, "unparseable_segments": len(bad),
        "steps": fs, "lifts_from_steps": cs, "matched_lifts": matched,
        "true_records": true_recs, "pred_records_from_steps": pred_recs,
        "declared_lifts": declared,
    }


def boundaries(frame_ids, lab):
    """{'From>To': [frame_id where the new step starts, ...]}; no boundary across a frame-id jump."""
    out = {}
    for i in range(1, len(lab)):
        if lab[i] != lab[i - 1] and frame_ids[i] == frame_ids[i - 1] + 1:
            out.setdefault(f"{STEPS[lab[i - 1]]}>{STEPS[lab[i]]}", []).append(int(frame_ids[i]))
    return out


def boundary_offsets(frame_ids, lab_true, lab_pred):
    """Pair boundaries of the same transition type, nearest first, one to one, no distance
    cap: the rule the dataset uses for its human re-annotation check
    (validation/activity_boundary_pairs.csv). Returns {type: {abs offsets, unmatched}}."""
    bt, bp = boundaries(frame_ids, lab_true), boundaries(frame_ids, lab_pred)
    res = {}
    for k in sorted(set(bt) | set(bp)):
        t, p = bt.get(k, []), bp.get(k, [])
        cands = sorted((abs(a - b), i, j) for i, a in enumerate(t) for j, b in enumerate(p))
        ut, up, offs = set(), set(), []
        for d, i, j in cands:
            if i in ut or j in up:
                continue
            ut.add(i)
            up.add(j)
            offs.append(p[j] - t[i])
        res[k] = {"matched": len(offs), "abs_offsets_s": sorted(abs(o) for o in offs),
                  "signed_offsets_s": offs, "true_only": len(t) - len(ut), "pred_only": len(p) - len(up)}
    return res


def human_reference(bundle=data.BUNDLE):
    """Median |offset| per transition type over matched pairs in the dataset's own
    second-annotator check (validation/activity_boundary_pairs.csv)."""
    import csv
    d = {}
    with open(Path(bundle) / "validation" / "activity_boundary_pairs.csv", newline="") as f:
        for r in csv.DictReader(f):
            if r["status"] == "matched":
                d.setdefault(r["transition"], []).append(abs(float(r["offset_sec"])))
    return {k: {"n": len(v), "median_abs_s": float(np.median(v)), "abs_offsets_s": sorted(v)}
            for k, v in sorted(d.items())}


def _jsonable(o):
    if isinstance(o, dict):
        return {k: _jsonable(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [_jsonable(v) for v in o]
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, (np.floating,)):
        return float(o)
    if isinstance(o, np.bool_):
        return bool(o)
    return o


def boundary_report():
    out = {"human_vs_human": human_reference(), "runs": {}}
    for run, d in (("960x540", OUT_RES), ("full", OUT_RES / "full")):
        for p in sorted(d.glob("*_answer.json")):
            vid = p.name.split("_")[0]
            if "attempt" in p.name:
                continue
            saved = json.loads(p.read_text())
            if not saved.get("parsed"):
                continue
            fid, lab = data.load_actions(vid)
            pred, _, _ = answer_to_labels(saved["parsed"], len(fid))
            out["runs"].setdefault(run, {})[vid] = boundary_offsets([int(f) for f in fid], lab, pred)
    (OUT_RES / "boundary_offsets.json").write_text(json.dumps(_jsonable(out), indent=2))
    ks = sorted(out["human_vs_human"])
    print("transition | human n, median | " + " | ".join(f"{r} {v}" for r in out["runs"] for v in out["runs"][r]))
    for k in ks + sorted({k for r in out["runs"].values() for v in r.values() for k in v} - set(ks)):
        h = out["human_vs_human"].get(k)
        cells = []
        for r in out["runs"].values():
            for v in r.values():
                x = v.get(k)
                cells.append("-" if not x else f"{x['abs_offsets_s']} (+{x['true_only']} true only, +{x['pred_only']} pred only)")
        print(f"{k} | " + (f"{h['n']}, {h['median_abs_s']}" if h else "-") + " | " + " | ".join(cells))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--video")
    ap.add_argument("--boundary-report", action="store_true",
                    help="per-transition boundary offsets of every saved answer (both runs) next to "
                         "the dataset's human-vs-human reference; writes results/vlm_astra/boundary_offsets.json")
    ap.add_argument("--tag", default="", help="suffix for output files (use for re-runs)")
    ap.add_argument("--score-only", action="store_true")
    ap.add_argument("--frames-root", default=None,
                    help="serve frames from this folder instead of data/frames (e.g. data/frames_full)")
    ap.add_argument("--out-subdir", default="",
                    help="write to results/vlm_astra/<sub>/ and runs/vlm_astra/<sub>/ (e.g. full)")
    a = ap.parse_args()
    if a.boundary_report:
        return boundary_report()
    if not a.video:
        ap.error("--video is required")
    out_res = OUT_RES / a.out_subdir if a.out_subdir else OUT_RES
    out_runs = OUT_RUNS / a.out_subdir if a.out_subdir else OUT_RUNS
    out_res.mkdir(parents=True, exist_ok=True)
    out_runs.mkdir(parents=True, exist_ok=True)
    stem = a.video + (f"_{a.tag}" if a.tag else "")
    root = Path(a.frames_root) if a.frames_root else None
    if root is not None and not root.is_absolute():
        root = ROOT / root
    video = Video(a.video, root)
    ans_path = out_res / f"{stem}_answer.json"

    if not a.score_only:
        key, base = os.environ.get("OPENAI_API_KEY"), os.environ.get("OPENAI_BASE_URL")
        if not key or not base:
            raise SystemExit("set OPENAI_API_KEY and OPENAI_BASE_URL")
        text, usage = run_model(video, base, key, out_runs / f"{stem}_trace.jsonl")
        usage.update({"video": a.video, "model_requested": MODEL, "seconds_of_video": video.n})
        (out_res / f"{stem}_usage.json").write_text(json.dumps(usage, indent=2))
        parsed, err = None, None
        if text:
            try:
                parsed = parse_answer(text)
            except (ValueError, json.JSONDecodeError) as e:
                err = str(e)
        ans_path.write_text(json.dumps({"video": a.video, "raw_text": text, "parsed": parsed,
                                        "parse_error": err, "stop_reason": usage["stop_reason"]},
                                       indent=2, ensure_ascii=False))
        print(json.dumps(usage, indent=2))

    saved = json.loads(ans_path.read_text())
    if not saved.get("parsed"):
        print("no parsed answer; nothing to score")
        return
    sc = _jsonable(score(a.video, saved["parsed"], video.frame_ids))
    (out_res / f"{stem}_scores.json").write_text(json.dumps(sc, indent=2))
    st, cy = sc["steps"], sc["lifts_from_steps"]
    print(f"{a.video}: step accuracy {st['accuracy']:.3f}, macro F1 {st['macro_f1']:.3f}; "
          f"lifts true {cy['true_records']}, reported {cy['pred_records']}, matched {cy['matched']}; "
          f"start err {cy['start_error']}, end err {cy['end_error']}, cycle time err {cy['duration_error']}")


if __name__ == "__main__":
    main()
