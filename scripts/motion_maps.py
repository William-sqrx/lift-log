"""Experiment v4, step 1: change maps (difference to the previous second, averaged into a
160 x 90 grid) for every labelled second, saved to runs/motion_<source>/<video>.npy.
Single thread; about 10 ms a frame for the 3840 x 2160 originals.

Usage:  python -I scripts/motion_maps.py --source full                # all 8 videos
        python -I scripts/motion_maps.py --source 960 --videos E1 D1
"""

import argparse
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import cv2  # noqa: E402
import numpy as np  # noqa: E402

from liftlog import data, motion  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--videos", nargs="*", default=[v["video_id"] for v in data.videos()])
    ap.add_argument("--source", choices=["full", "960"], required=True)
    args = ap.parse_args()
    frames = data.FRAMES_FULL if args.source == "full" else data.FRAMES
    cv2.setNumThreads(1)
    for v in args.videos:
        if not data.site_ready(data.site_of(v), frames):
            sys.exit(f"frames for {v} are not complete in {frames}")
        t = time.time()
        fid, _ = data.load_actions(v)
        out = motion.open_out(v, args.source, len(fid))   # written straight to disk (low memory)
        maps, valid = motion.motion_maps(fid, [data.frame_path(v, f, frames) for f in fid], out=out)
        motion.save(v, args.source, maps, valid, fid)
        mean = float(np.mean([maps[i].mean() for i in np.flatnonzero(valid)[::50]]))
        print(f"{v}: {len(fid)} seconds, {int(valid.sum())} with a previous second, "
              f"mean change {mean:.2f} grey levels (every 50th), {time.time() - t:.0f} s", flush=True)


if __name__ == "__main__":
    main()
