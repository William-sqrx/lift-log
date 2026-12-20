"""Method 3, step 1: per-second features for every labelled second of every video.

One pass over the original frames (decoded at half size by a few worker processes):
change map (160 x 90), the two activity-heat crop centres, and DINOv2 ViT-B/14 features of
the whole frame and of the two crops. Saved in chunks of CHUNK seconds to
runs/seq/feat/<video>/chunk_<k>.npz, so an interruption loses at most one chunk; a chunk
also stores the heat state at its end so the next chunk continues exactly.

Usage (Metal needs to run outside the command sandbox):
  python -I scripts/seq_extract.py --videos E1 D1 C1 C2 B1 B2 A1 A2 --workers 3
"""

import argparse
import os
import sys
import time
from multiprocessing import Pool
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import numpy as np  # noqa: E402

from liftlog import data  # noqa: E402
from seqmodel import features as F  # noqa: E402

OUT = ROOT / "runs" / "seq" / "feat"
CHUNK = 1000
BATCH = 16
MEAN = np.array([0.485, 0.456, 0.406], np.float32)
STD = np.array([0.229, 0.224, 0.225], np.float32)
EMB_NAMES = ["whole_cls", "whole_mean", "short_cls", "short_mean", "short_centre",
             "long_cls", "long_mean", "long_centre"]


def _decode(path):
    import cv2
    cv2.setNumThreads(1)
    img = cv2.imread(str(path), cv2.IMREAD_REDUCED_COLOR_2)
    if img is None:
        raise FileNotFoundError(path)
    assert img.shape[:2] == (F.HALF_H, F.HALF_W), (path, img.shape)
    return img


def _bounded(pool, paths, ahead=64):
    """Decoded frames in order, at most `ahead` in memory (pool.imap has no limit)."""
    for a in range(0, len(paths), ahead):
        yield from pool.map(_decode, paths[a:a + ahead], chunksize=4)


def _prep(bgr, size):
    import cv2
    rgb = cv2.resize(bgr, size, interpolation=cv2.INTER_AREA)[:, :, ::-1].astype(np.float32) / 255.0
    return ((rgb - MEAN) / STD).transpose(2, 0, 1)


class Embedder:
    def __init__(self, device):
        import torch
        import transformers
        os.environ["HF_HUB_OFFLINE"] = "1"
        os.environ["TRANSFORMERS_OFFLINE"] = "1"
        self.torch = torch
        self.device = device
        self.m = transformers.AutoModel.from_pretrained(str(ROOT / "runs" / "weights" / "dinov2-base"),
                                                        local_files_only=True).eval().to(device)

    def _run(self, arr):
        t = self.torch
        with t.no_grad():
            h = self.m(pixel_values=t.from_numpy(np.stack(arr)).to(self.device)).last_hidden_state
        return h.float().cpu().numpy()

    def __call__(self, wholes, shorts, longs):
        """Lists of preprocessed arrays -> (B, 8, 768) float16."""
        hw = self._run(wholes)                     # (B, 1 + 16*28, 768)
        out = [hw[:, 0], hw[:, 1:].mean(1)]
        for crops in (shorts, longs):
            hc = self._run(crops)                  # (B, 1 + 16*16, 768)
            grid = hc[:, 1:].reshape(len(crops), 16, 16, -1)
            out += [hc[:, 0], hc[:, 1:].mean(1), grid[:, 4:12, 4:12].reshape(len(crops), 64, -1).mean(1)]
        return np.stack(out, 1).astype(np.float16)


def run_video(v, pool, emb, log):
    import cv2
    fid, _ = data.load_actions(v)
    paths = [data.frame_path(v, f, data.FRAMES_FULL) for f in fid]
    missing = [p for p in paths if not p.exists()]
    assert not missing, f"{v}: {len(missing)} labelled frames missing, first {missing[0]}"
    d = OUT / v
    d.mkdir(parents=True, exist_ok=True)
    n_chunks = (len(fid) + CHUNK - 1) // CHUNK
    tracker = F.HeatTracker()
    for k in range(n_chunks):
        f = d / f"chunk_{k:03d}.npz"
        if f.exists():
            tracker.load(np.load(f)["heat_end"])
            continue
        t0 = time.time()
        i0, i1 = k * CHUNK, min((k + 1) * CHUNK, len(fid))
        n = i1 - i0
        maps = np.zeros((n, F.GRID_H, F.GRID_W), np.uint8)
        valid = np.zeros(n, bool)
        centres = np.zeros((n, 2, 2), np.float32)
        embs = np.zeros((n, len(EMB_NAMES), 768), np.float16)
        prev = None
        if i0 > 0 and fid[i0 - 1] == fid[i0] - 1:
            prev = cv2.cvtColor(_decode(paths[i0 - 1]), cv2.COLOR_BGR2GRAY)
        bw, bs, bl, bidx = [], [], [], []
        for j, img in enumerate(_bounded(pool, paths[i0:i1])):
            i = i0 + j
            grey = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
            new_span = i == 0 or fid[i] != fid[i - 1] + 1
            if new_span:
                tracker.reset()
                prev = None
            if prev is not None:
                maps[j] = F.motion_map(grey, prev)
                valid[j] = True
            prev = grey
            tracker.update(maps[j], valid[j])
            (sx, sy), (lx, ly) = tracker.centres()
            centres[j] = [[sx, sy], [lx, ly]]
            x0, y0, x1, y1 = F.crop_box(sx, sy, F.SHORT_SIDE)
            bs.append(_prep(img[y0:y1, x0:x1], (224, 224)))
            x0, y0, x1, y1 = F.crop_box(lx, ly, F.LONG_SIDE)
            bl.append(_prep(img[y0:y1, x0:x1], (224, 224)))
            bw.append(_prep(img, (392, 224)))
            bidx.append(j)
            if len(bidx) == BATCH or j == n - 1:
                embs[bidx] = emb(bw, bs, bl)
                bw, bs, bl, bidx = [], [], [], []
        np.savez(f, frame_ids=fid[i0:i1], maps=maps, valid=valid, centres=centres, emb=embs,
                 heat_end=tracker.state().astype(np.float32))
        print(f"{v} chunk {k + 1}/{n_chunks}: {n} s in {time.time() - t0:.0f} s", file=log, flush=True)


def compact(v):
    """Drop the picture features from a video's chunks once runs/seq/blocks/<v>.npz holds
    them (per-video centred, float16). Their per-video means are kept in
    runs/seq/blocks/<v>_embmean.npy, so the originals can be rebuilt to rounding."""
    d = OUT / v
    fid, _ = data.load_actions(v)
    files = [d / f"chunk_{k:03d}.npz" for k in range((len(fid) + CHUNK - 1) // CHUNK)]
    with np.load(files[0]) as z:
        if "emb" not in z.files:
            return
    total, n = 0.0, 0
    for f in files:
        with np.load(f) as z:
            e = z["emb"].astype(np.float64)
            total, n = total + e.sum(0), n + len(e)
    mean = (total / n).astype(np.float32)
    block = np.load(ROOT / "runs" / "seq" / "blocks" / f"{v}.npz")["emb"]
    i = 0
    for f in files:                                     # check before deleting anything
        with np.load(f) as z:
            e = z["emb"].astype(np.float32)
        assert np.abs(block[i:i + len(e)] + mean - e).max() < 0.05 * max(1.0, np.abs(e).max()), (v, f)
        i += len(e)
    np.save(ROOT / "runs" / "seq" / "blocks" / f"{v}_embmean.npy", mean)
    for f in files:
        with np.load(f) as z:
            keep = {k: z[k] for k in z.files if k != "emb"}
        tmp = f.with_suffix(".tmp.npz")
        np.savez_compressed(tmp, **keep)
        os.replace(tmp, f)


def load(v):
    """All chunks of a video, concatenated and checked against the labelled frame ids.
    (The picture features are absent after compact(); runs/seq/blocks holds them.)"""
    fid, _ = data.load_actions(v)
    d = OUT / v
    n_chunks = (len(fid) + CHUNK - 1) // CHUNK
    parts = [np.load(d / f"chunk_{k:03d}.npz") for k in range(n_chunks)]
    keys = [k for k in ("frame_ids", "maps", "valid", "centres", "emb") if k in parts[0].files]
    out = {key: np.concatenate([p[key] for p in parts]) for key in keys}
    assert np.array_equal(out["frame_ids"], fid), f"{v}: cached seconds differ from labelled seconds"
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--videos", nargs="*", default=["E1", "D1", "C1", "C2", "B1", "B2", "A1", "A2"])
    ap.add_argument("--workers", type=int, default=3)
    ap.add_argument("--device", default="mps")
    args = ap.parse_args()
    import torch
    torch.set_num_threads(2)
    emb = Embedder(args.device)
    with Pool(args.workers) as pool:
        for v in args.videos:
            t = time.time()
            run_video(v, pool, emb, sys.stdout)
            print(f"{v} done in {time.time() - t:.0f} s", flush=True)


if __name__ == "__main__":
    main()
