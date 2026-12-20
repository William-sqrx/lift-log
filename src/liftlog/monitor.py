"""Draw one monitor frame: camera view with boxes, step now (ours vs annotation),
a timeline strip for the whole video, and the lift log so far. OpenCV + numpy only.

Layout (1280 x 720):
  +------------------------------+-----------+
  | camera frame 960 x 540       | side panel|
  | (whole wide shot, no crops)  | step now, |
  |                              | lift log  |
  +------------------------------+-----------+
  | timeline: annotation row, our row, cursor |
  +-------------------------------------------+
"""

import cv2
import numpy as np

from . import STEPS

W, H = 1280, 720
CAM_W, CAM_H = 960, 540
# BGR colours per step: Idling grey, Hooking orange, Lifting blue, Positioning green, Returning purple
COLOURS = [(150, 150, 150), (40, 140, 240), (220, 120, 30), (60, 170, 60), (170, 80, 160)]
CRANE_BGR, MODULE_BGR = (60, 60, 230), (40, 200, 40)
FONT = cv2.FONT_HERSHEY_SIMPLEX


def _text(img, s, xy, scale=0.5, colour=(240, 240, 240), thick=1, backing=False):
    if backing:  # dark box behind text drawn over the camera image
        (tw, th), base = cv2.getTextSize(s, FONT, scale, thick)
        x, y = xy
        cv2.rectangle(img, (x - 3, y - th - 4), (x + tw + 3, y + base + 2), (0, 0, 0), -1)
    cv2.putText(img, s, xy, FONT, scale, colour, thick, cv2.LINE_AA)


def _box(img, b, colour, label):
    if b is None or np.isnan(b[0]):
        return
    x0, y0 = int((b[0] - b[2] / 2) * CAM_W), int((b[1] - b[3] / 2) * CAM_H)
    x1, y1 = int((b[0] + b[2] / 2) * CAM_W), int((b[1] + b[3] / 2) * CAM_H)
    cv2.rectangle(img, (x0, y0), (x1, y1), colour, 2)
    _text(img, label, (x0 + 3, max(y0 - 6, 14)), 0.45, colour, backing=True)


def hms(seconds):
    seconds = int(seconds)
    return f"{seconds // 3600:d}:{seconds // 60 % 60:02d}:{seconds % 60:02d}"


def timeline_strip(true_steps, pred_steps, width, height=56):
    """Static strip image: top row annotation, bottom row ours, one column per pixel."""
    strip = np.full((height, width, 3), 30, np.uint8)
    n = len(true_steps)
    for x in range(width):
        i = min(int(x * n / width), n - 1)
        strip[8:26, x] = COLOURS[int(true_steps[i])]
        strip[32:50, x] = COLOURS[int(pred_steps[i])]
    return strip


def draw(frame_bgr, video_id, second, i, n, crane, module, true_step, pred_step,
         strip, log_rows, in_progress, true_done, title):
    canvas = np.full((H, W, 3), 22, np.uint8)
    cam = cv2.resize(frame_bgr, (CAM_W, CAM_H)) if frame_bgr.shape[:2] != (CAM_H, CAM_W) else frame_bgr.copy()
    _box(cam, crane, CRANE_BGR, "crane")
    _box(cam, module, MODULE_BGR, "module")
    canvas[:CAM_H, :CAM_W] = cam
    _text(canvas, f"{video_id}  t = {hms(second)}  (1 frame per second, replay sped up)", (10, 22), 0.55,
          backing=True)

    # side panel
    x = CAM_W + 12
    _text(canvas, title, (x, 24), 0.5, (200, 200, 200))
    _text(canvas, "Step now", (x, 58), 0.6)
    cv2.rectangle(canvas, (x, 68), (x + 18, 86), COLOURS[pred_step], -1)
    _text(canvas, f"ours: {STEPS[pred_step]}", (x + 26, 83), 0.55)
    cv2.rectangle(canvas, (x, 94), (x + 18, 112), COLOURS[true_step], -1)
    _text(canvas, f"annotation: {STEPS[true_step]}", (x + 26, 109), 0.5, (200, 200, 200))
    ok = pred_step == true_step
    _text(canvas, "match" if ok else "differs", (x, 136), 0.5, (90, 200, 90) if ok else (80, 80, 230))

    _text(canvas, "Lift log (ours)", (x, 172), 0.6)
    _text(canvas, "start     total  hook lift pos ret", (x, 194), 0.38, (190, 190, 190))
    y = 214
    for r in log_rows[-10:]:
        flag = "" if (r["complete"] and r["start_observed"] and r["end_observed"]) else "*"
        _text(canvas, f"{hms(r['start_frame'])} {r['duration_s'] // 60:3d}m{r['duration_s'] % 60:02d}"
                      f" {r['hooking_s']:4d} {r['lifting_s']:4d} {r['positioning_s']:4d} {r['returning_s']:3d}{flag}",
              (x, y), 0.38)
        y += 20
    if in_progress is not None:
        _text(canvas, f"{hms(in_progress)} in progress", (x, y), 0.38, (120, 200, 240))
        y += 20
    _text(canvas, f"lifts logged: {len(log_rows)}", (x, 470), 0.5)
    _text(canvas, f"annotation so far: {true_done}", (x, 492), 0.45, (200, 200, 200))
    _text(canvas, "* = incomplete or cut off", (x, 514), 0.38, (170, 170, 170))

    # timeline
    y0 = CAM_H + 22
    _text(canvas, "annotation", (10, y0 + 20), 0.4)
    _text(canvas, "ours", (10, y0 + 44), 0.4)
    sx, sw = 100, W - 110
    canvas[y0:y0 + strip.shape[0], sx:sx + sw] = cv2.resize(strip, (sw, strip.shape[0]), interpolation=cv2.INTER_NEAREST)
    cx = sx + int(i / max(n - 1, 1) * (sw - 1))
    cv2.line(canvas, (cx, y0 - 4), (cx, y0 + strip.shape[0] + 4), (255, 255, 255), 2)
    lx = 100
    for k, name in enumerate(STEPS):
        cv2.rectangle(canvas, (lx, H - 36), (lx + 14, H - 22), COLOURS[k], -1)
        _text(canvas, name, (lx + 20, H - 24), 0.42)
        lx += 150
    return canvas
