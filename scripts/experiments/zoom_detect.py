"""Run the two-stage (whole frame + full-resolution window) detector on original frames.

Writes <out>/<video>.csv with one row per kept detection:
  frame_id, stage (1 = whole frame, 2 = window), class_id, score, cx, cy, w, h
(boxes in whole-frame normalised coordinates, top 3 per class and stage, score >= 0.05)
and <out>/<video>_windows.csv: frame_id, x0, y0 of the window (empty if none).

Usage:  python -I scripts/experiments/zoom_detect.py --checkpoint runs/zoom_A/checkpoint_best_total.pth \
            --video A2 --first 10690 --last 23609 --out runs/zoom_A_detections
"""

import argparse
import csv
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

import cv2  # noqa: E402
import numpy as np  # noqa: E402

from liftlog import data, zoom  # noqa: E402
from liftlog.detect import Detector  # noqa: E402


def top_rows(rows, k=3):
    out = []
    for cls in (0, 1):
        out += sorted((r for r in rows if r[0] == cls), key=lambda r: -r[1])[:k]
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--checkpoint", required=True)
    ap.add_argument("--video", required=True)
    ap.add_argument("--first", type=int, required=True)
    ap.add_argument("--last", type=int, required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--batch", type=int, default=8)
    args = ap.parse_args()

    import torch
    torch.set_num_threads(4)
    det = Detector(args.checkpoint)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    fid, _ = data.load_actions(args.video)
    fid = fid[(fid >= args.first) & (fid <= args.last)]
    placer = zoom.Placer()
    t0 = time.time()
    with open(out / f"{args.video}.csv", "w", newline="") as f, \
            open(out / f"{args.video}_windows.csv", "w", newline="") as g:
        w, wg = csv.writer(f), csv.writer(g)
        w.writerow(["frame_id", "stage", "class_id", "score", "cx", "cy", "w", "h"])
        wg.writerow(["frame_id", "x0", "y0"])
        prev = None
        for k in range(0, len(fid), args.batch):
            chunk = fid[k:k + args.batch]
            full = [cv2.imread(str(data.frame_path(args.video, x, data.FRAMES_FULL))) for x in chunk]
            whole = [cv2.cvtColor(cv2.resize(im, (zoom.WW, zoom.WH), interpolation=cv2.INTER_AREA),
                                  cv2.COLOR_BGR2RGB) for im in full]
            s1 = det(whole)
            wins, crops = [], []
            for x, rows in zip(chunk, s1):
                mods = [r for r in rows if r[0] == 1]
                best = max(mods, key=lambda r: r[1]) if mods else None
                o = placer.place(int(x), np.array(best[2:]) if best else None, best[1] if best else 0.0,
                                 new_span=prev is not None and x != prev + 1)
                prev = x
                wins.append(o)
            for im, o in zip(full, wins):
                if o is not None:
                    crops.append(cv2.cvtColor(im[o[1]:o[1] + zoom.WH, o[0]:o[0] + zoom.WW], cv2.COLOR_BGR2RGB))
            s2 = iter(det(crops)) if crops else iter(())
            for x, rows, o in zip(chunk, s1, wins):
                for r in top_rows(rows):
                    w.writerow([int(x), 1, r[0], f"{r[1]:.4f}"] + [f"{z:.6f}" for z in r[2:]])
                wg.writerow([int(x), "" if o is None else o[0], "" if o is None else o[1]])
                if o is not None:
                    for r in top_rows(next(s2)):
                        b = zoom.from_window(np.array(r[2:]), *o)
                        w.writerow([int(x), 2, r[0], f"{r[1]:.4f}"] + [f"{z:.6f}" for z in b])
            if k % (args.batch * 50) == 0:
                print(f"{args.video}: {k + len(chunk)}/{len(fid)} s, {(k + len(chunk)) / (time.time() - t0):.1f} s/s",
                      flush=True)
    print(f"{args.video}: done, {len(fid)} s in {(time.time() - t0) / 60:.1f} min", flush=True)


if __name__ == "__main__":
    main()
