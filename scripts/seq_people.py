"""Method 3, optional step 1b: people and vehicles in the two activity crops, per second.

The COCO-pretrained RF-DETR Nano on disk (runs/weights/rf-detr-nano.pth, never trained on
these sites) is run on the same two crops as the picture features (centres from the
feature cache, which only uses the current and past seconds). Per crop and second:
for person, car, truck: number of boxes with score >= 0.3, number >= 0.5, highest score,
sum of scores. Saved per video to runs/seq/people/<video>.npy, (N, 2, 12) float16.

Motivated by an observation the coordinator made on site B frames (workers getting on the
module mark the lift start there); so this variant's design is informed by site B.

  python -I scripts/seq_people.py --videos E1 D1 C1 C2 B1 B2 A1 A2
"""

import argparse
import os
import sys
import time
from multiprocessing import Pool
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

import numpy as np  # noqa: E402

from liftlog import data  # noqa: E402
from seqmodel import features as F  # noqa: E402

OUT = ROOT / "runs" / "seq" / "people"
CLASSES = (1, 3, 8)          # COCO ids as RF-DETR reports them: person, car, truck
BATCH = 16


def _crops(args):
    import cv2
    cv2.setNumThreads(1)
    path, cen = args
    img = cv2.imread(str(path), cv2.IMREAD_REDUCED_COLOR_2)
    out = []
    for k, side in ((0, F.SHORT_SIDE), (1, F.LONG_SIDE)):
        x0, y0, x1, y1 = F.crop_box(cen[k][0], cen[k][1], side)
        out.append(np.ascontiguousarray(img[y0:y1, x0:x1][:, :, ::-1]))
    return out


def bounded(pool, fn, jobs, ahead=64):
    """Results in order, at most `ahead` decoded at once (pool.imap reads ahead without
    limit: the decoded crops of a whole video piled up in memory, 13 GB on C2, 13:37)."""
    for a in range(0, len(jobs), ahead):
        yield from pool.map(fn, jobs[a:a + ahead], chunksize=4)


def summarise(det):
    row = []
    for c in CLASSES:
        s = det.confidence[det.class_id == c] if len(det) else np.zeros(0)
        row += [float((s >= 0.3).sum()), float((s >= 0.5).sum()), float(s.max()) if len(s) else 0.0, float(s.sum())]
    return row


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--videos", nargs="*", default=["E1", "D1", "C1", "C2", "B1", "B2", "A1", "A2"])
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--device", default="mps")
    args = ap.parse_args()
    os.environ["RF_HOME"] = str(ROOT / "runs" / "seq" / "rfhome")
    import torch
    torch.set_num_threads(2)
    from rfdetr import RFDETRNano
    import seq_extract
    model = RFDETRNano(pretrain_weights=os.environ["RF_HOME"] + "/rf-detr-nano.pth", device=args.device)
    OUT.mkdir(parents=True, exist_ok=True)
    with Pool(args.workers) as pool:
        for v in args.videos:
            f = OUT / f"{v}.npy"
            if f.exists():
                continue
            t = time.time()
            c = seq_extract.load(v)
            fid = c["frame_ids"]
            jobs = [(data.frame_path(v, x, data.FRAMES_FULL), c["centres"][i]) for i, x in enumerate(fid)]
            res = np.zeros((len(fid), 2, 4 * len(CLASSES)), np.float16)
            buf, idx = [], []
            for i, crops in enumerate(bounded(pool, _crops, jobs)):
                buf += crops
                idx.append(i)
                if len(idx) == BATCH or i == len(fid) - 1:
                    dets = model.predict(buf, threshold=0.3)
                    for j, ii in enumerate(idx):
                        res[ii, 0] = summarise(dets[2 * j])
                        res[ii, 1] = summarise(dets[2 * j + 1])
                    buf, idx = [], []
            np.save(OUT / f"{v}.tmp.npy", res)
            os.replace(OUT / f"{v}.tmp.npy", f)
            print(f"{v}: {len(fid)} s in {time.time() - t:.0f} s, mean persons (>=0.3) short crop "
                  f"{res[:, 0, 0].astype(float).mean():.2f}", flush=True)


if __name__ == "__main__":
    main()
