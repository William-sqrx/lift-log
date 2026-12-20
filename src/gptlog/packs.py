"""In-session reading ("Claude, read in-session"): the same staged method, but each
question is written to disk as a pack (pictures + question.md + schema) for a reader
agent of this Claude session, instead of being sent to GPT-6.3.

PackClient has the same create(body, tag) interface as api.Client, so the frozen
pipeline runs unchanged. It writes the pack, then waits until the reader writes
answer.json in that folder, checks it against the answer schema, saves it (resumable:
keyed by the exact request, like api.Client) and returns it in the Responses shape.

Pictures: every picture of the request is kept at its own size. To cut the number of
Read calls, consecutive pictures are put on one sheet when they fit together within
SHEET_MAX_SIDE x SHEET_MAX_SIDE and SHEET_MAX_PIXELS; a picture never shrinks to make
room. Each picture on a sheet has a caption bar above it (its position in the request,
its time line, whole frame or close-up). A picture larger than the sheet limit on its
own is scaled down to fit; that is counted (scaled_tiles) and reported.

Blindness relies on instructions to the reader, not on an API boundary: packs live
outside the project folder with neutral names and hold only pictures and the question.
"""

import base64
import hashlib
import io
import json
import os
import threading
import time
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

from .api import usage_of

SHEET_MAX_SIDE = 1568
SHEET_MAX_PIXELS = 1_150_000   # about what a picture can be before the reader downsizes it
CAPTION_H = 30
GAP = 6
try:
    FONT = ImageFont.truetype("/System/Library/Fonts/Supplemental/Arial Bold.ttf", 20)
except OSError:
    FONT = ImageFont.load_default()


def decode(url):
    return Image.open(io.BytesIO(base64.b64decode(url.split(",", 1)[1]))).convert("RGB")


def build_items(content, schema_name):
    """Walk the request content in order -> (text blocks, picture list with captions).
    Returns a list of ("text", str) and ("pic", index) items plus the pictures."""
    items, pics = [], []
    last_line, group = "", []
    for c in content:
        if c["type"] == "input_text":
            t = c["text"].strip()
            items.append(("text", t))
            last_line = t if len(t) < 60 else ""
            group = []
        elif c["type"] == "input_image":
            im = decode(c["image_url"])
            group.append(len(pics))
            pics.append({"im": im, "line": last_line, "group_pos": len(group)})
            items.append(("pic", len(pics) - 1))
    # whole frame vs close-up
    for k, p in enumerate(pics):
        if schema_name in ("site", "coarse", "focus"):
            p["kind"] = "whole frame (reduced)"
        else:
            nxt = pics[k + 1] if k + 1 < len(pics) else None
            first_of_two = nxt is not None and nxt["line"] == p["line"] and nxt["group_pos"] == p["group_pos"] + 1
            p["kind"] = "whole frame (reduced)" if first_of_two else "close-up (full camera resolution)"
    return items, pics


def make_sheets(pics):
    """Greedy packing in order; returns sheets [(PIL image, [pic indices])] and #scaled."""
    sheets, cur, scaled = [], [], 0

    def tile(k):
        nonlocal scaled
        p = pics[k]
        im = p["im"]
        w, h = im.size
        s = min(1.0, SHEET_MAX_SIDE / w, (SHEET_MAX_SIDE - CAPTION_H) / h,
                (SHEET_MAX_PIXELS / (w * (h + CAPTION_H))) ** 0.5)
        if s < 1.0:
            scaled += 1
            im = im.resize((int(w * s), int(h * s)), Image.LANCZOS)
        cap = f"#{k + 1}  {p['line']}  {p['kind']}".strip()
        t = Image.new("RGB", (im.width, im.height + CAPTION_H), (255, 255, 255))
        t.paste(im, (0, CAPTION_H))
        ImageDraw.Draw(t).text((6, 4), cap, fill=(0, 0, 0), font=FONT)
        return t

    def layout(tiles):
        rows, row, rw, rh = [], [], 0, 0
        for t in tiles:
            if row and rw + GAP + t.width > SHEET_MAX_SIDE:
                rows.append((row, rw, rh))
                row, rw, rh = [], 0, 0
            row.append(t)
            rw = rw + (GAP if len(row) > 1 else 0) + t.width
            rh = max(rh, t.height)
        if row:
            rows.append((row, rw, rh))
        W = max(r[1] for r in rows)
        H = sum(r[2] for r in rows) + GAP * (len(rows) - 1)
        return rows, W, H

    tiles = {}
    for k in range(len(pics)):
        tiles[k] = tile(k)
        trial = cur + [k]
        rows, W, H = layout([tiles[j] for j in trial])
        if cur and (W > SHEET_MAX_SIDE or H > SHEET_MAX_SIDE or W * H > SHEET_MAX_PIXELS):
            sheets.append(cur)
            cur = [k]
        else:
            cur = trial
    if cur:
        sheets.append(cur)
    out = []
    for idx in sheets:
        rows, W, H = layout([tiles[j] for j in idx])
        sh = Image.new("RGB", (W, H), (255, 255, 255))
        y = 0
        for row, rw, rh in rows:
            x = 0
            for t in row:
                sh.paste(t, (x, y))
                x += t.width + GAP
            y += rh + GAP
        out.append((sh, idx))
    return out, scaled


def check_answer(ans, schema):
    """Strict check of the answer against the (small) JSON schemas used here."""
    def ok(v, s, path):
        t = s.get("type")
        if t == "object":
            if not isinstance(v, dict):
                return f"{path} must be an object"
            for r in s.get("required", []):
                if r not in v:
                    return f"{path}.{r} missing"
            if s.get("additionalProperties") is False:
                extra = set(v) - set(s.get("properties", {}))
                if extra:
                    return f"{path} has extra keys {sorted(extra)}"
            for k, sub in s.get("properties", {}).items():
                if k in v:
                    e = ok(v[k], sub, f"{path}.{k}")
                    if e:
                        return e
        elif t == "array":
            if not isinstance(v, list):
                return f"{path} must be a list"
            for i, x in enumerate(v):
                e = ok(x, s.get("items", {}), f"{path}[{i}]")
                if e:
                    return e
        elif t == "string":
            if not isinstance(v, str):
                return f"{path} must be a string"
            if "enum" in s and v not in s["enum"]:
                return f"{path} must be one of {s['enum']}"
        elif t == "integer":
            if not isinstance(v, int) or isinstance(v, bool):
                return f"{path} must be an integer"
        elif t == "number":
            if not isinstance(v, (int, float)) or isinstance(v, bool):
                return f"{path} must be a number"
        return None
    return ok(ans, schema, "answer")


class PackClient:
    """Drop-in for api.Client: questions go to reader agents through pack folders."""

    def __init__(self, phase, run, trace_path=None, max_tokens=None, pack_root=None, run_code="r"):
        self.phase, self.run = phase, run
        self.trace_path = Path(trace_path) if trace_path else None
        self.answers_dir = self.trace_path.parent / "answers" if self.trace_path else None
        self.pack_root = Path(pack_root) / run_code
        self.pack_root.mkdir(parents=True, exist_ok=True)
        self._lock = threading.Lock()
        self.reused = 0
        self.stats = {"packs": 0, "pictures": 0, "sheets": 0, "scaled_tiles": 0}

    def trace(self, rec):
        if not self.trace_path:
            return
        with self._lock:
            self.trace_path.parent.mkdir(parents=True, exist_ok=True)
            with open(self.trace_path, "a", encoding="utf-8") as f:
                f.write(json.dumps(rec) + "\n")

    def _pack_dir(self, key):
        # neutral, stable name: sequence number from an index file + short hash
        idx_file = self.pack_root / "index.json"
        with self._lock:
            idx = json.loads(idx_file.read_text()) if idx_file.exists() else {}
            if key not in idx:
                idx[key] = f"q{len(idx) + 1:04d}"
                idx_file.write_text(json.dumps(idx, indent=1))
            return self.pack_root / idx[key]

    def create(self, body, tag=""):
        payload = json.dumps(body)
        key = hashlib.sha256(payload.encode()).hexdigest()
        rec = {"t": time.strftime("%H:%M:%S"), "tag": tag, "request_sha256": key}
        saved = self.answers_dir / f"{key}.json" if self.answers_dir else None
        if saved and saved.exists():
            resp = json.loads(saved.read_text())
            rec.update(reused_saved_answer=True, answer_text=resp["output"][0]["content"][0]["text"])
            self.reused += 1
            self.trace(rec)
            return resp
        fmt = body["text"]["format"]
        schema, name = fmt["schema"], fmt["name"]
        d = self._pack_dir(key)
        if not (d / "question.md").exists():
            self.write_pack(d, body["input"][0]["content"], schema, name)
        meta = json.loads((d / "meta.json").read_text())
        while True:
            a = d / "answer.json"
            if a.exists():
                try:
                    ans = json.loads(a.read_text())
                    err = check_answer(ans, schema)
                except json.JSONDecodeError as e:
                    err = f"not valid JSON: {e}"
                if not err:
                    break
                n = len(list(d.glob("answer_rejected_*.json")))
                a.rename(d / f"answer_rejected_{n + 1}.json")
                (d / "REJECTED.txt").write_text(f"Your answer.json was rejected: {err}. Write a corrected answer.json.\n")
                (d / "PENDING").write_text("")
            time.sleep(3)
        (d / "PENDING").unlink(missing_ok=True)
        reader = (d / "reader.txt").read_text().strip() if (d / "reader.txt").exists() else ""
        text = json.dumps(ans)
        resp = {"status": "completed", "model": reader or "in-session reader",
                "usage": {"input_tokens": 0, "output_tokens": 0},
                "pictures": meta["pictures"], "sheets": meta["sheets"],
                "output": [{"type": "message", "content": [{"type": "output_text", "text": text}]}]}
        if saved:
            saved.parent.mkdir(parents=True, exist_ok=True)
            tmp = saved.with_suffix(f".{os.getpid()}.{threading.get_ident()}.tmp")  # unique: the same question can be asked twice at once
            tmp.write_text(json.dumps(resp))
            tmp.replace(saved)
        with self._lock:
            self.stats["packs"] += 1
            self.stats["pictures"] += meta["pictures"]
            self.stats["sheets"] += meta["sheets"]
            self.stats["scaled_tiles"] += meta["scaled_tiles"]
        rec.update(pack=d.name, pictures=meta["pictures"], sheets=meta["sheets"], scaled_tiles=meta["scaled_tiles"],
                   reader=reader, answer_text=text[:4000], usage=usage_of(resp))
        self.trace(rec)
        return resp

    def write_pack(self, d, content, schema, name):
        d.mkdir(parents=True, exist_ok=True)
        items, pics = build_items(content, name)
        sheets, scaled = make_sheets(pics)
        where = {}
        for n, (sh, idx) in enumerate(sheets, 1):
            fn = f"sheet_{n:02d}.jpg"
            sh.save(d / fn, "JPEG", quality=92)
            for k in idx:
                where[k] = fn
        lines = ["# Question", "",
                 "Read every sheet named below with the Read tool, in order, before answering. "
                 "Each picture on a sheet has a caption bar above it: its number (#), its time line, and whether it is "
                 "a reduced whole frame or a close-up at full camera resolution.", ""]
        last_sheet = None
        for kind, v in items:
            if kind == "text":
                lines += [v, ""]
            else:
                fn = where[v]
                if fn != last_sheet:
                    lines.append(f"[sheet {fn}]")
                    last_sheet = fn
                lines.append(f"- picture #{v + 1} ({pics[v]['kind']}) is on {fn}")
        lines += ["", "# Answer", "",
                  "Write your answer as JSON to the file answer.json in this folder (only the JSON, nothing else). "
                  "It must match this JSON schema exactly (all required keys, no other keys, values from the "
                  "allowed lists):", "", "```json", json.dumps(schema, indent=1), "```", ""]
        (d / "question.md").write_text("\n".join(lines))
        (d / "meta.json").write_text(json.dumps({"pictures": len(pics), "sheets": len(sheets), "scaled_tiles": scaled}))
        (d / "PENDING").write_text("")
