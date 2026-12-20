"""Build a 2-class (crane, module) YOLO-format dataset for one held-out site.

Images are hard links (or copies) of the 960x540 frames in data/frames/; labels come
from the dataset's tracks/ boxes (keyframe-held, slightly loose). Workers are not used.

  train  every --every-th second of the training sites' videos, first 80 % of each video
  valid  every --every-th second of the last 20 % of each training video (a later stretch
         of the same cameras: only used to pick the best epoch, the detection threshold
         and the box-noise level, never for reported test scores)
  test   every --test-every-th second of the held-out site (detector metrics only)

Usage:  python -I scripts/make_detector_dataset.py --test-site C [--every 25] [--smoke]
"""

import argparse
import os
import shutil
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import numpy as np  # noqa: E402

from liftlog import data  # noqa: E402
from liftlog.yolo import yolo_lines  # noqa: E402

VALID_FRACTION = 0.2


def link(src, dst):
    try:
        os.link(src, dst)
    except OSError:
        shutil.copy2(src, dst)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--test-site", default="C")
    ap.add_argument("--every", type=int, default=25)
    ap.add_argument("--test-every", type=int, default=10)
    ap.add_argument("--smoke", action="store_true", help="tiny set from sites D and E only")
    ap.add_argument("--out", default=None)
    ap.add_argument("--only-test", action="store_true",
                    help="(re)build only the test split, keeping train/ and valid/")
    ap.add_argument("--no-test", action="store_true",
                    help="build train/ and valid/ only (held-out frames not on disk yet)")
    args = ap.parse_args()

    train_ids, test_ids = data.load_split(args.test_site)
    if args.smoke:
        train_ids, test_ids, args.every, args.test_every = ["D1"], ["E1"], 60, 60
        args.test_site = "E (smoke test: train D1)"
    if args.no_test:
        test_ids = []
    out = Path(args.out or ROOT / "data" / (f"det_smoke" if args.smoke else f"det_holdout_{args.test_site}"))
    for site in {data.site_of(v) for v in train_ids + test_ids}:
        if not (data.site_ready(site) or data.site_ready(site, data.FRAMES_FULL)):
            sys.exit(f"frames for site {site} are not complete yet")
    if args.only_test:
        shutil.rmtree(out / "test", ignore_errors=True)
        train_ids = []
    elif out.exists():
        shutil.rmtree(out)

    plan = []
    for v in train_ids:
        fid, _ = data.load_actions(v)
        crane, module = data.load_tracks(v, fid)
        cut = int(len(fid) * (1 - VALID_FRACTION))
        for i in range(0, len(fid), args.every):
            plan.append(("train" if i < cut else "valid", v, fid[i], crane[i], module[i]))
    for v in test_ids:
        fid, _ = data.load_actions(v)
        crane, module = data.load_tracks(v, fid)
        for i in range(0, len(fid), args.test_every):
            plan.append(("test", v, fid[i], crane[i], module[i]))

    counts = {}
    for split, v, f, c, m in plan:
        img_dir, lab_dir = out / split / "images", out / split / "labels"
        img_dir.mkdir(parents=True, exist_ok=True)
        lab_dir.mkdir(parents=True, exist_ok=True)
        src = data.frame_path(v, f)
        name = src.stem
        if src.exists():          # 960 copy on disk: hard link (first runs)
            link(src, img_dir / f"{name}.jpg")
        else:                     # else decode the original at 1/4 size (960 x 540)
            import cv2
            cv2.imwrite(str(img_dir / f"{name}.jpg"), data.read_frame_960(v, f), [cv2.IMWRITE_JPEG_QUALITY, 95])
        (lab_dir / f"{name}.txt").write_text(yolo_lines(c, m))
        k = counts.setdefault(split, {"images": 0, "crane": 0, "module": 0})
        k["images"] += 1
        k["crane"] += int(not np.isnan(c[0]))
        k["module"] += int(not np.isnan(m[0]))
    test_line = "test: test/images\n" if (out / "test" / "images").exists() else ""
    (out / "data.yaml").write_text(
        f"path: {out}\ntrain: train/images\nval: valid/images\n{test_line}"
        "nc: 2\nnames: [crane, module]\n")
    summary = "\n".join(f"{s}: {k['images']} images, {k['crane']} crane boxes, {k['module']} module boxes"
                        for s, k in sorted(counts.items()))
    header = f"test site {args.test_site}, sampling every {args.every} s (test every {args.test_every} s)\n"
    old = (out / "SUMMARY.txt").read_text() if args.only_test and (out / "SUMMARY.txt").exists() else ""
    keep = "".join(line + "\n" for line in old.splitlines()[1:] if not line.startswith("test:"))
    (out / "SUMMARY.txt").write_text(header + keep + summary + "\n")
    print(summary)


if __name__ == "__main__":
    main()
