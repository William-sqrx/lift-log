"""Responses API client for GPT-6.3 Astra through an OpenAI-compatible gateway.

* Reads only OPENAI_API_KEY and OPENAI_BASE_URL. Never logs the key or image data.
* Retries the gateway's transient errors (5xx, 429 without a quota message, and the
  gateway's "video tool is not enabled for this organization" 400, which comes from some
  of its upstream accounts). Stops on quota errors.
* A shared token ledger (runs/gpt_only/usage_total.json) enforces hard caps on billed
  input tokens per phase ("dev", "test") and in total, and is updated after every
  request. A request is refused before sending if its phase is already at its cap.
* At most MAX_IN_FLIGHT requests at once (a process-wide semaphore).
"""

import hashlib
import json
import os
import threading
import time
from pathlib import Path

import requests

MODEL = "gpt-6.3-astra"
ROOT = Path(__file__).resolve().parents[2]
LEDGER = ROOT / "runs" / "gpt_only" / "usage_total.json"
# 19 Dec: caps raised to 30 M, then removed at William's request ("Tokens no limit is fine").
# Usage is still recorded; the guard against runaway bugs is per run (Client.max_tokens).
CAPS = {"dev": 10 ** 12, "test": 10 ** 12, "total": 10 ** 12}
MAX_IN_FLIGHT = 3

_sem = threading.Semaphore(MAX_IN_FLIGHT)
_lock = threading.Lock()


class Stop(Exception):
    """Unrecoverable: quota, cap reached, or a request the API rejects."""


class CapReached(Stop):
    pass


def _read_ledger():
    if LEDGER.exists():
        return json.loads(LEDGER.read_text())
    return {"caps": CAPS, "phases": {}, "total": {"requests": 0, "input_tokens": 0,
                                                    "cached_tokens": 0, "output_tokens": 0}}


def ledger_add(phase, usage, run=None):
    with _lock:
        L = _read_ledger()
        for tgt in (L["total"], L["phases"].setdefault(phase, {"requests": 0, "input_tokens": 0,
                                                              "cached_tokens": 0, "output_tokens": 0})):
            tgt["requests"] += 1
            for k in ("input_tokens", "cached_tokens", "output_tokens"):
                tgt[k] += int(usage.get(k, 0))
        if run:
            r = L.setdefault("runs", {}).setdefault(run, {"phase": phase, "requests": 0, "input_tokens": 0,
                                                          "cached_tokens": 0, "output_tokens": 0})
            r["requests"] += 1
            for k in ("input_tokens", "cached_tokens", "output_tokens"):
                r[k] += int(usage.get(k, 0))
        L["updated"] = time.strftime("%Y-%m-%d %H:%M:%S")
        LEDGER.parent.mkdir(parents=True, exist_ok=True)
        tmp = LEDGER.with_suffix(".tmp")
        tmp.write_text(json.dumps(L, indent=2))
        tmp.replace(LEDGER)


def check_caps(phase):
    L = _read_ledger()
    used = L["phases"].get(phase, {}).get("input_tokens", 0)
    if used >= CAPS[phase]:
        raise CapReached(f"{phase} input-token cap reached ({used:,} >= {CAPS[phase]:,})")
    if L["total"]["input_tokens"] >= CAPS["total"]:
        raise CapReached(f"total input-token cap reached ({L['total']['input_tokens']:,})")


def usage_of(resp):
    u = resp.get("usage") or {}
    return {"input_tokens": int(u.get("input_tokens") or 0),
            "cached_tokens": int((u.get("input_tokens_details") or {}).get("cached_tokens") or 0),
            "output_tokens": int(u.get("output_tokens") or 0),
            "reasoning_tokens": int((u.get("output_tokens_details") or {}).get("reasoning_tokens") or 0)}


class Client:
    def __init__(self, phase, run, trace_path=None, max_tokens=None):
        self.key = os.environ.get("OPENAI_API_KEY")
        self.base = (os.environ.get("OPENAI_BASE_URL") or "").rstrip("/")
        if not self.key or not self.base:
            raise SystemExit("set OPENAI_API_KEY and OPENAI_BASE_URL")
        assert phase in ("dev", "test")
        self.phase, self.run = phase, run
        self.trace_path = Path(trace_path) if trace_path else None
        self._tlock = threading.Lock()
        # every answer is saved to disk the moment it arrives, keyed by the exact request
        # (pictures included); a restart of the same run reuses it instead of asking again
        self.answers_dir = self.trace_path.parent / "answers" if self.trace_path else None
        self.reused = 0
        # bug guard: stop if this run bills more than max_tokens (about 3x the practice runs)
        self.max_tokens, self.billed = max_tokens, 0

    def trace(self, rec):
        if not self.trace_path:
            return
        with self._tlock:
            self.trace_path.parent.mkdir(parents=True, exist_ok=True)
            with open(self.trace_path, "a", encoding="utf-8") as f:
                f.write(json.dumps(rec) + "\n")

    def create(self, body, tag=""):
        """POST /responses. Returns the parsed JSON. `tag` labels the trace record."""
        payload = json.dumps(body)
        key = hashlib.sha256(payload.encode()).hexdigest()
        rec = {"t": time.strftime("%H:%M:%S"), "tag": tag, "request_bytes": len(payload), "retries": [],
               "request_sha256": key}
        saved = self.answers_dir / f"{key}.json" if self.answers_dir else None
        if saved and saved.exists():
            resp = json.loads(saved.read_text())
            rec.update(reused_saved_answer=True, usage=usage_of(resp), status=resp.get("status"),
                       answer_text=output_text(resp)[:4000])
            with self._tlock:
                self.reused += 1
            self.trace(rec)
            return resp
        check_caps(self.phase)
        if self.max_tokens and self.billed >= self.max_tokens:
            raise CapReached(f"run guard: {self.billed:,} input tokens >= {self.max_tokens:,} (about 3x expected)")
        delay = 8
        with _sem:
            for attempt in range(10):
                t0 = time.time()
                try:
                    r = requests.post(self.base + "/responses", data=payload, timeout=(20, 240),
                                      headers={"Authorization": f"Bearer {self.key}",
                                               "Content-Type": "application/json"})
                except requests.RequestException as e:
                    rec["retries"].append(type(e).__name__)
                    time.sleep(delay)
                    delay = min(delay * 2, 120)
                    continue
                rec["latency_s"] = round(time.time() - t0, 1)
                rec["http_status"] = r.status_code
                if r.status_code == 200:
                    resp = r.json()
                    u = usage_of(resp)
                    rec["usage"] = u
                    rec["status"] = resp.get("status")
                    rec["model_reported"] = resp.get("model")
                    rec["answer_text"] = output_text(resp)[:4000]   # the model's JSON answer (no images)
                    ledger_add(self.phase, u, self.run)
                    with self._tlock:
                        self.billed += u["input_tokens"]
                    if saved:
                        saved.parent.mkdir(parents=True, exist_ok=True)
                        tmp = saved.with_suffix(f".{os.getpid()}.{threading.get_ident()}.tmp")  # unique: the same question can be asked twice at once
                        tmp.write_text(json.dumps(resp))
                        tmp.replace(saved)
                    self.trace(rec)
                    return resp
                text = r.text[:1500]
                if r.status_code == 429 and ("insufficient_quota" in text or "credit_balance_exhausted" in text):
                    rec["error"] = text[:300]
                    self.trace(rec)
                    raise Stop(f"HTTP 429 out of credit: {text[:200]}")
                if r.status_code in (429, 500, 502, 503, 504, 520, 522, 524) or (
                        r.status_code == 400 and "video tool is not enabled" in text):
                    rec["retries"].append(r.status_code)
                    time.sleep(3 if r.status_code == 400 else delay)
                    if r.status_code != 400:
                        delay = min(delay * 2, 120)
                    continue
                rec["error"] = text[:600]
                self.trace(rec)
                raise Stop(f"HTTP {r.status_code}: {text[:600]}")
        rec["error"] = "gave up after 10 attempts"
        self.trace(rec)
        raise Stop("gave up after 10 attempts")


def output_text(resp):
    parts = []
    for it in resp.get("output") or []:
        if it.get("type") == "message":
            for c in it.get("content") or []:
                if c.get("type") in ("output_text", "text"):
                    parts.append(c.get("text") or "")
    return "\n".join(parts).strip()


ID_PREFIX = {"video_metadata_call": "vmc", "video_read_call": "vrc"}


def replayable(item):
    """Output item made safe to send back (see scripts/vlm_astra.py): restore the
    gateway-rewritten id prefix and round floats to 12 decimals in read calls."""
    want = ID_PREFIX.get(item.get("type"))
    iid = str(item.get("id", ""))
    if want and iid and not iid.startswith(want + "_"):
        rest = iid.split("_", 1)[1] if "_" in iid else iid
        item = dict(item, id=f"{want}_{rest}")
    if item.get("type") == "video_read_call":
        item = _round(item)
    return item


def _round(o):
    if isinstance(o, float):
        return round(o, 12)
    if isinstance(o, dict):
        return {k: _round(v) for k, v in o.items()}
    if isinstance(o, list):
        return [_round(v) for v in o]
    return o
