"""Sped-up monitor replay of a GPT-only lift log: wide camera view (no boxes), GPT's step
vs the annotation's step, timeline strips (annotation / GPT) and the running lift log.
Uses liftlog.monitor.draw read-only. H.264 MP4, no audio. Also writes stills.

  python -I scripts/gpt_monitor_video.py --run test_C_gpt --video C1 --every 3 --stills 300,1500,2600,4000
"""

import argparse
import json
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import cv2  # noqa: E402
import numpy as np  # noqa: E402

from gptlog.frames import Frames  # noqa: E402
from liftlog import data, monitor  # noqa: E402
from liftlog.cycles import find_cycles  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True)
    ap.add_argument("--video", required=True)
    ap.add_argument("--every", type=int, default=3)
    ap.add_argument("--fps", type=int, default=30)
    ap.add_argument("--stills", default="", help="comma list of video seconds (index) to save as JPEG")
    ap.add_argument("--title", default="GPT-6.3 Astra only (no training)")
    a = ap.parse_args()
    rec = json.loads((ROOT / "results" / "gpt_only" / a.run / f"{a.video}_answer.json").read_text())
    pred = np.asarray(rec["labels"], int)
    fid, true = data.load_actions(a.video)
    fr = Frames(a.video)
    assert len(pred) == len(fid) == fr.n
    ours, truth = find_cycles(fid, pred, a.video), find_cycles(fid, true, a.video)
    strip = monitor.timeline_strip(true, pred, 1100)
    out = ROOT / "runs" / "gpt_only" / f"monitor_{a.run}_{a.video}.mp4"
    stills = {int(s) for s in a.stills.split(",") if s}
    ff = subprocess.Popen(
        ["ffmpeg", "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "bgr24",
         "-s", f"{monitor.W}x{monitor.H}", "-r", str(a.fps), "-i", "-", "-an",
         "-c:v", "libx264", "-threads", "2", "-pix_fmt", "yuv420p", "-crf", "26", "-preset", "medium", str(out)],
        stdin=subprocess.PIPE)
    nan = np.full(4, np.nan)
    written = 0
    idxs = sorted(set(range(0, len(fid), a.every)) | stills)
    for i in idxs:
        sec = int(fid[i])
        img = cv2.cvtColor(np.asarray(fr.image(i, None, monitor.CAM_W)), cv2.COLOR_RGB2BGR)  # wide view only
        done = [r for r in ours if r["end_frame"] <= sec]
        running = next((r["start_frame"] for r in ours if r["start_frame"] <= sec < r["end_frame"]), None)
        canvas = monitor.draw(img, a.video, sec, i, len(fid), nan, nan, int(true[i]), int(pred[i]),
                              strip, done, running, sum(r["end_frame"] <= sec for r in truth), a.title)
        if i % a.every == 0:
            ff.stdin.write(canvas.tobytes())
            written += 1
        if i in stills:
            cv2.imwrite(str(out.with_name(f"{out.stem}_still_{i:05d}.jpg")), canvas, [cv2.IMWRITE_JPEG_QUALITY, 88])
    ff.stdin.close()
    ff.wait()
    print(f"{out}: {written} frames, {written / a.fps:.0f} s at {a.fps} fps")


if __name__ == "__main__":
    main()
