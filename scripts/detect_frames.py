"""Run the detector on every labelled second of some videos; save raw detections as CSV.

Output: <out>/<video>.csv with columns frame_id, class_id, score, cx, cy, w, h
(normalised), keeping the top 3 boxes per class per frame with score >= 0.05.
Thresholds are applied later (chosen on validation frames, not on the test site).

Usage:
  python -I scripts/detect_frames.py --checkpoint runs/det_C/checkpoint_best_total.pth \
      --videos C1 C2 --out runs/detections_C
  python -I scripts/detect_frames.py ... --videos A1 A2 --valid-part   # last 20 % only
Must run outside a restricted macOS sandbox for the Apple GPU (MPS) to be visible.
"""

import os

os.environ.setdefault("OMP_NUM_THREADS", "4")
os.environ.setdefault("PYTORCH_ENABLE_MPS_FALLBACK", "1")

import argparse  # noqa: E402
import csv  # noqa: E402
import sys  # noqa: E402
import time  # noqa: E402
from pathlib import Path  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import cv2  # noqa: E402

from liftlog import data  # noqa: E402
from liftlog.detect import Detector  # noqa: E402

VALID_FRACTION = 0.2  # same as make_detector_dataset.py


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--checkpoint", required=True)
    ap.add_argument("--videos", nargs="+", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--valid-part", action="store_true", help="only the last 20 %% of each video")
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--limit", type=int, default=0, help="first N frames only (speed test)")
    args = ap.parse_args()

    import torch
    torch.set_num_threads(4)
    det = Detector(args.checkpoint)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    for v in args.videos:
        fid, _ = data.load_actions(v)
        if args.valid_part:
            fid = fid[int(len(fid) * (1 - VALID_FRACTION)):]
        if args.limit:
            fid = fid[:args.limit]
        path = out / f"{v}.csv"
        tmp = path.with_suffix(".tmp")
        t0 = time.time()
        with open(tmp, "w", newline="") as f:
            w = csv.writer(f)
            w.writerow(["frame_id", "class_id", "score", "cx", "cy", "w", "h"])
            for k in range(0, len(fid), args.batch):
                chunk = fid[k:k + args.batch]
                imgs = [cv2.cvtColor(data.read_frame_960(v, x), cv2.COLOR_BGR2RGB) for x in chunk]
                for x, rows in zip(chunk, det(imgs)):
                    for cls in (0, 1):
                        top = sorted((r for r in rows if r[0] == cls), key=lambda r: -r[1])[:3]
                        for r in top:
                            w.writerow([int(x), r[0], f"{r[1]:.4f}"] + [f"{z:.6f}" for z in r[2:]])
                if k % (args.batch * 100) == 0:
                    print(f"{v}: {k + len(chunk)}/{len(fid)} frames, {(k + len(chunk)) / (time.time() - t0):.1f} fps", flush=True)
        tmp.replace(path)
        print(f"{v}: done, {len(fid)} frames in {(time.time() - t0) / 60:.1f} min", flush=True)


if __name__ == "__main__":
    main()
