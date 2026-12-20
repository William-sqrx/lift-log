"""Check the full-resolution stage by eye: for a few seconds, cut the work area around the
module (1280 x 720 original pixels, a third of the frame width: a wide shot of the work
area, not a close-up) and draw the windows the clues are read from, and the cells whose
change since the previous second is high ("active").

Left: the same area from the 960 x 540 copy, enlarged 4x. Right: the original pixels.
Boxes are the dataset's annotation boxes (mechanics check, not a score).

Usage:  python -I scripts/experiments/preview_full.py --video E1 --seconds 150 260 400 650
"""

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

import cv2  # noqa: E402
import numpy as np  # noqa: E402

from liftlog import STEPS, data, motion  # noqa: E402

CW, CH = 1280, 720       # crop size in original pixels
FW, FH = 3840, 2160


def crop_origin(box):
    cx, cy = box[0] * FW, box[1] * FH
    x0 = int(np.clip(cx - CW / 2, 0, FW - CW))
    y0 = int(np.clip(cy - CH / 2, 0, FH - CH))
    return x0, y0


def to_px(box, x0, y0):
    cx, cy, w, h = box
    return (int((cx - w / 2) * FW - x0), int((cy - h / 2) * FH - y0),
            int((cx + w / 2) * FW - x0), int((cy + h / 2) * FH - y0))


def panel(img_full_size, cmap, med, module, x0, y0, title):
    """img_full_size: the crop at 1280 x 720 (from either source); cmap: 160 x 90 change map."""
    out = img_full_size.copy()
    cell = FW / motion.GRID_W     # 24 original pixels
    overlay = out.copy()
    for gy in range(motion.GRID_H):
        for gx in range(motion.GRID_W):
            if cmap[gy, gx] > med + motion.ACTIVE_LEVEL:
                px, py = int(gx * cell - x0), int(gy * cell - y0)
                if -cell < px < CW and -cell < py < CH:
                    cv2.rectangle(overlay, (px, py), (int(px + cell), int(py + cell)), (0, 0, 255), -1)
    out = cv2.addWeighted(overlay, 0.35, out, 0.65, 0)
    for box, colour in ((motion.near(module), (255, 255, 0)), (motion.above(module), (0, 215, 255)),
                        (module, (0, 200, 0))):
        a, b, c, d = to_px(box, x0, y0)
        cv2.rectangle(out, (a, b), (c, d), colour, 3)
    cv2.rectangle(out, (0, 0), (CW, 44), (0, 0, 0), -1)
    cv2.putText(out, title, (12, 31), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (255, 255, 255), 2, cv2.LINE_AA)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--video", required=True)
    ap.add_argument("--seconds", type=int, nargs="+", required=True)
    ap.add_argument("--out", default=str(ROOT / "runs" / "preview_full"))
    args = ap.parse_args()
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    v = args.video
    fid, lab = data.load_actions(v)
    crane, module = data.load_tracks(v, fid)
    for sec in args.seconds:
        i = int(np.searchsorted(fid, sec))
        assert fid[i] == sec and fid[i - 1] == sec - 1, "need the second and the one before"
        box = module[i]
        assert not np.isnan(box[0]), f"no module box at {v} {sec}"
        x0, y0 = crop_origin(box)
        panels = []
        for src in ("960", "full"):
            read = (lambda s: data.read_frame_960(v, s)) if src == "960" else \
                (lambda s: cv2.imread(str(data.frame_path(v, s, data.FRAMES_FULL))))
            cur, prev = read(sec), read(sec - 1)
            cmap = motion.pooled_change(cv2.cvtColor(cur, cv2.COLOR_BGR2GRAY), cv2.cvtColor(prev, cv2.COLOR_BGR2GRAY))
            med = float(np.median(cmap))
            s = cur.shape[1] / FW
            area = cur[int(y0 * s):int((y0 + CH) * s), int(x0 * s):int((x0 + CW) * s)]
            area = cv2.resize(area, (CW, CH), interpolation=cv2.INTER_NEAREST if s < 1 else cv2.INTER_AREA)
            near = motion.region(cmap.astype(np.float32), motion.near(box))
            share = float(np.mean(near > med + motion.ACTIVE_LEVEL))
            label = "960x540 copy, enlarged 4x" if src == "960" else "original 3840x2160 pixels"
            panels.append(panel(area, cmap, med, box, x0, y0,
                                f"{label} | active cells near module {share:.0%}"))
        img = np.hstack(panels)
        cv2.rectangle(img, (0, CH - 40), (2 * CW, CH), (0, 0, 0), -1)
        cv2.putText(img, f"{v} second {sec}   labelled step: {STEPS[lab[i]]}   green = module box, "
                         f"yellow = band above, cyan = near window, red = changed since 1 s ago",
                    (12, CH - 12), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2, cv2.LINE_AA)
        path = out_dir / f"{v}_{sec:06d}_{STEPS[lab[i]].lower()}.jpg"
        cv2.imwrite(str(path), img, [cv2.IMWRITE_JPEG_QUALITY, 88])
        print(path)


if __name__ == "__main__":
    main()
