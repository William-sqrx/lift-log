"""Site A, full-size zoom design: detector training images from the ORIGINAL frames.

For every sampled second of a part (train / valid / test of zoom.SITE_A):
  (every --every seconds; every --every/4 seconds where there is no module box)
  * a whole-frame image (original resized to 1280 x 720; stage 1 sees this),
  * a 1280 x 720 window of original pixels (stage 2 sees this), placed like at run time:
    on the module box (with a random shift, standing in for stage 1's error), or, without
    a module box, on the last module position of the past 60 s, or else at a random spot
    (these teach "no worked-on module here", e.g. a module waiting in the yard).
Labels are always the dataset's boxes, re-expressed in the image's coordinates (boxes less
than 30% inside a window are dropped). Writes data/zoom_A/{train,valid,test}/ (YOLO).

Usage:  python -I scripts/experiments/make_zoom_dataset.py --every 20
"""

import argparse
import shutil
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

import cv2  # noqa: E402
import numpy as np  # noqa: E402

from liftlog import data, zoom  # noqa: E402
from liftlog.cycles import spans  # noqa: E402
from liftlog.yolo import yolo_lines  # noqa: E402

SEED = 0
JITTER = 0.25   # window shift, as a share of the window size


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--every", type=int, default=20)
    ap.add_argument("--out", default=str(ROOT / "data" / "zoom_A"))
    args = ap.parse_args()
    if not data.site_ready("A", data.FRAMES_FULL):
        sys.exit("site A originals not complete (no data/frames_full/.done_A)")
    out = Path(args.out)
    if out.exists():
        shutil.rmtree(out)
    rng = np.random.default_rng(SEED)
    counts = {}
    for part in ("train", "valid", "test"):
        (out / part / "images").mkdir(parents=True)
        (out / part / "labels").mkdir(parents=True)
        k = counts.setdefault(part, {"whole": 0, "window": 0, "window_with_module": 0, "random_window": 0})
        for v in ("A1", "A2"):
            fid, _ = data.load_actions(v)
            crane, module = data.load_tracks(v, fid)
            mask = zoom.part_mask(part, v, fid)
            span_of = np.zeros(len(fid), int)
            for n, (s0, s1) in enumerate(spans(fid)):
                span_of[s0:s1] = n
            last = None      # (index, centre) of the last module box seen
            for i in range(len(fid)):
                if i > 0 and span_of[i] != span_of[i - 1]:
                    last = None
                if not np.isnan(module[i, 0]):
                    last = (i, module[i, :2])
                # seconds with no worked-on module are rare (about 7% at site A): sample them
                # 4x as often so the detector sees enough "no module here" windows
                step = args.every if not np.isnan(module[i, 0]) else max(args.every // 4, 1)
                if not mask[i] or (fid[i] - 1) % step:
                    continue
                img = cv2.imread(str(data.frame_path(v, fid[i], data.FRAMES_FULL)))
                assert img is not None and img.shape[:2] == (zoom.FH, zoom.FW), (v, fid[i])
                name = f"{v}_{fid[i]:06d}"
                whole = cv2.resize(img, (zoom.WW, zoom.WH), interpolation=cv2.INTER_AREA)
                cv2.imwrite(str(out / part / "images" / f"{name}_whole.jpg"), whole, [cv2.IMWRITE_JPEG_QUALITY, 92])
                (out / part / "labels" / f"{name}_whole.txt").write_text(yolo_lines(crane[i], module[i]))
                k["whole"] += 1
                if not np.isnan(module[i, 0]):
                    c = module[i, :2] + rng.uniform(-JITTER, JITTER, 2) * [zoom.WW / zoom.FW, zoom.WH / zoom.FH]
                elif last is not None and i - last[0] <= zoom.REMEMBER_S:
                    c = last[1]
                else:
                    c = rng.uniform([0.15, 0.3], [0.85, 0.9])
                    k["random_window"] += 1
                x0, y0 = zoom.window_origin(*c)
                win = img[y0:y0 + zoom.WH, x0:x0 + zoom.WW]
                cv2.imwrite(str(out / part / "images" / f"{name}_window.jpg"), win, [cv2.IMWRITE_JPEG_QUALITY, 92])
                mb = zoom.to_window(module[i], x0, y0)
                (out / part / "labels" / f"{name}_window.txt").write_text(
                    yolo_lines(zoom.to_window(crane[i], x0, y0), mb))
                k["window"] += 1
                k["window_with_module"] += int(not np.isnan(mb[0]))
        print(part, k, flush=True)
    (out / "data.yaml").write_text(f"path: {out}\ntrain: train/images\nval: valid/images\ntest: test/images\n"
                                   "nc: 2\nnames: [crane, module]\n")
    (out / "SUMMARY.txt").write_text(f"site A zoom dataset, every {args.every} s, split zoom.SITE_A\n"
                                     + "\n".join(f"{p}: {c}" for p, c in counts.items()) + "\n")


if __name__ == "__main__":
    main()
