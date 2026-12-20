"""Render the monitor replay for a held-out site: wide camera view with the detector's
boxes, our step vs the annotation's step, a timeline strip and the running lift log.

Input: the .npz written by scripts/detector_fold.py (steps per smoothing kind and the
detector's best boxes per second). Output: H.264 MP4 with no audio track.

Usage:
  python -I scripts/make_monitor_video.py --site C --kind offline --every 3 --fps 30
"""

import argparse
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import cv2  # noqa: E402
import numpy as np  # noqa: E402

from liftlog import data, monitor  # noqa: E402
from liftlog.cycles import find_cycles  # noqa: E402

TITLES = {"offline": "end-of-day result (cleaner looks ahead)",
          "live_30s": "live, each second decided 30 s late",
          "live_now": "live, no look-ahead"}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--site", default="C")
    ap.add_argument("--npz", default=None)
    ap.add_argument("--kind", default="offline", choices=list(TITLES))
    ap.add_argument("--every", type=int, default=3, help="show every Nth second")
    ap.add_argument("--fps", type=int, default=30)
    ap.add_argument("--out", default=None)
    ap.add_argument("--still", type=int, default=None,
                    help="also save the monitor frame at this second index (of --still-video) as JPEG")
    ap.add_argument("--still-video", default=None, help="video for --still (default: the first)")
    args = ap.parse_args()

    npz = np.load(args.npz or ROOT / "runs" / f"detector_fold_{args.site}_960_steps.npz")
    out = Path(args.out or ROOT / "runs" / "videos" / f"monitor_{args.site}_{args.kind}.mp4")
    out.parent.mkdir(parents=True, exist_ok=True)
    ff = subprocess.Popen(
        ["ffmpeg", "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "bgr24",
         "-s", f"{monitor.W}x{monitor.H}", "-r", str(args.fps), "-i", "-", "-an",
         "-c:v", "libx264", "-threads", "2", "-pix_fmt", "yuv420p", "-crf", "26", "-preset", "medium", str(out)],
        stdin=subprocess.PIPE)
    _, test_ids = data.load_split(args.site)
    written = 0
    for v in test_ids:
        fid, true = data.load_actions(v)
        pred = npz[f"{args.kind}/{v}"]
        crane, module = npz[f"boxes/{v}/crane"], npz[f"boxes/{v}/module"]
        assert len(pred) == len(fid) == len(crane)
        ours = find_cycles(fid, pred, v)
        truth = find_cycles(fid, true, v)
        strip = monitor.timeline_strip(true, pred, 1100)
        for i in range(0, len(fid), args.every):
            sec = int(fid[i])
            img = data.read_frame_960(v, sec)
            done = [r for r in ours if r["end_frame"] <= sec]
            running = next((r["start_frame"] for r in ours if r["start_frame"] <= sec < r["end_frame"]), None)
            canvas = monitor.draw(img, v, sec, i, len(fid), crane[i], module[i], int(true[i]), int(pred[i]),
                                  strip, done, running, sum(r["end_frame"] <= sec for r in truth),
                                  TITLES[args.kind])
            ff.stdin.write(canvas.tobytes())
            written += 1
            if args.still is not None and v == (args.still_video or test_ids[0]) and i == args.still // args.every * args.every:
                cv2.imwrite(str(out.with_suffix(".jpg")), canvas, [cv2.IMWRITE_JPEG_QUALITY, 85])
    ff.stdin.close()
    ff.wait()
    print(f"{out}: {written} frames, {written / args.fps:.0f} s at {args.fps} fps")


if __name__ == "__main__":
    main()
