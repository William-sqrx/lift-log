"""Method 3, V-JEPA 2 test: clip features of the two activity crops (docs/SEQUENCE_MODEL.md).

Frozen encoder of facebook/vjepa2-vitl-fpc64-256, loaded offline. Clips of 16 seconds; the
crop is held still at the place of the clip's 9th second. Saved per 40 clips to
runs/seq/vjepa/<video>/part_<k>.npy, (clips, 8 time steps, 4 streams, 1024) float16, so an
interruption loses at most one part. Read-ahead is bounded to one batch of clips.

  python -I scripts/seq_vjepa.py            # needs Metal, so outside the command sandbox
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
from seqmodel import clips as C  # noqa: E402
from seqmodel import features as F  # noqa: E402

WEIGHTS = ROOT / "runs" / "weights" / "vjepa2-vitl-fpc64-256"
OUT = ROOT / "runs" / "seq" / "vjepa"
STREAMS = ["short_mean", "short_centre", "long_mean", "long_centre"]
PART, BATCH, SIZE = 40, 2, 256          # clips per file, clips per GPU batch, crop side
MEAN = np.array([0.485, 0.456, 0.406], np.float32)
STD = np.array([0.229, 0.224, 0.225], np.float32)


def _crops(args):
    """The short and long crop of one second, RGB uint8."""
    import cv2
    cv2.setNumThreads(1)
    path, cen = args
    img = cv2.imread(str(path), cv2.IMREAD_REDUCED_COLOR_2)
    assert img is not None and img.shape[:2] == (F.HALF_H, F.HALF_W), path
    out = []
    for k, side in ((0, F.SHORT_SIDE), (1, F.LONG_SIDE)):
        x0, y0, x1, y1 = F.crop_box(cen[k][0], cen[k][1], side)
        out.append(cv2.resize(img[y0:y1, x0:x1], (SIZE, SIZE), interpolation=cv2.INTER_AREA)[:, :, ::-1])
    return np.stack(out)


def complete(v):
    n = len(C.clip_starts(data.load_actions(v)[0]))
    return all((OUT / v / f"part_{k:03d}.npy").exists() for k in range((n + PART - 1) // PART))


def load(v):
    """(seconds, 4 streams, 1024) float16, aligned to the labelled seconds of v."""
    fid, _ = data.load_actions(v)
    starts = C.clip_starts(fid)
    n = (len(starts) + PART - 1) // PART
    feats = np.concatenate([np.load(OUT / v / f"part_{k:03d}.npy") for k in range(n)])
    assert len(feats) == len(starts), f"{v}: clips missing"
    return C.spread(feats, starts, len(fid))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--videos", nargs="*", default=["E1", "D1", "C1", "C2", "B1", "B2", "A1", "A2"])
    ap.add_argument("--workers", type=int, default=3)
    args = ap.parse_args()
    os.environ["HF_HUB_OFFLINE"] = os.environ["TRANSFORMERS_OFFLINE"] = "1"
    import torch
    from transformers import VJEPA2Model
    import seq_extract
    torch.set_num_threads(2)
    net, info = VJEPA2Model.from_pretrained(str(WEIGHTS), local_files_only=True, dtype=torch.float16,
                                            output_loading_info=True)
    print("missing weights:", sorted(info["missing_keys"])[:5], "unexpected:", len(info["unexpected_keys"]), flush=True)
    assert not info["missing_keys"], "checkpoint does not fill the model"
    net = net.eval().to("mps")
    with Pool(args.workers) as pool:
        for v in args.videos:
            cen, fid = (lambda c: (c["centres"], c["frame_ids"]))(seq_extract.load(v))
            starts = C.clip_starts(fid)
            (OUT / v).mkdir(parents=True, exist_ok=True)
            for k in range((len(starts) + PART - 1) // PART):
                f = OUT / v / f"part_{k:03d}.npy"
                if f.exists():
                    continue
                t, rows = time.time(), []
                part = starts[k * PART:(k + 1) * PART]
                for i in range(0, len(part), BATCH):
                    ss = part[i:i + BATCH]
                    jobs = [(data.frame_path(v, fid[r], data.FRAMES_FULL), cen[s + C.CLIP // 2])
                            for s in ss for r in range(s, s + C.CLIP)]
                    x = np.stack(pool.map(_crops, jobs, chunksize=4)).reshape(len(ss), C.CLIP, 2, SIZE, SIZE, 3)
                    x = x.transpose(0, 2, 1, 5, 3, 4).reshape(len(ss) * 2, C.CLIP, 3, SIZE, SIZE)
                    with torch.no_grad():
                        x = torch.from_numpy(x).to("mps").float() / 255.0
                        x = (x - torch.tensor(MEAN, device="mps").view(3, 1, 1)) / torch.tensor(STD, device="mps").view(3, 1, 1)
                        h = net(pixel_values_videos=x.half(), skip_predictor=True).last_hidden_state.float()
                        g = h.reshape(len(ss), 2, C.CLIP // C.TUBELET, 16, 16, -1)
                        z = torch.stack([g.mean((3, 4)), g[:, :, :, 4:12, 4:12].mean((3, 4))], 2)   # clip, crop, kind, step, dim
                        z = z.reshape(len(ss), 4, C.CLIP // C.TUBELET, -1).transpose(1, 2).cpu().numpy()
                    assert np.isfinite(z).all(), (v, k)
                    rows.append(z.astype(np.float16))
                tmp = f.with_suffix(".tmp.npy")
                np.save(tmp, np.concatenate(rows))
                os.replace(tmp, f)
                print(f"{v} part {k + 1}/{(len(starts) + PART - 1) // PART}: {len(part)} clips in {time.time() - t:.0f} s", flush=True)
            print(f"{v} done {time.strftime('%H:%M')}", flush=True)


if __name__ == "__main__":
    main()
