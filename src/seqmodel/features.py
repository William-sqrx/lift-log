"""Per-second features that need no training on any site.

Pure numpy (cv2 only where noted) so the parts that could be silently wrong are testable:
  * motion_map: |grey(t) - grey(t-1)| averaged into a GRID_W x GRID_H grid.
  * HeatTracker: decaying heat of recent change (causal: only seconds <= t), its peak, and
    the crop box cut around it. Reset at every span start (frame id jump).
  * motion_scalars: place-free numbers from one change map (how much moved, how big and
    where the largest moving region is).
  * temporal_motion: per-span history features (region motion over the last seconds).

Alignment convention, as in liftlog: row i of every per-second array belongs to
frame_ids[i]; a second whose previous second (frame id - 1) is not in the recording gets
an all-zero change map and valid = False.
"""

import numpy as np

GRID_W, GRID_H = 160, 90
HALF_W, HALF_H = 1920, 1080          # frames are decoded at half size
ACTIVE = (4, 8, 16, 32)               # grey levels above the picture's median
SHORT_TAU, LONG_TAU = 20.0, 180.0     # seconds of memory of the two heat maps
SHORT_SIDE, LONG_SIDE = 360, 540      # crop side in half-size pixels (1/3 and 1/2 of height)


def spans(frame_ids):
    out, start = [], 0
    for i in range(1, len(frame_ids)):
        if frame_ids[i] != frame_ids[i - 1] + 1:
            out.append((start, i))
            start = i
    if len(frame_ids):
        out.append((start, len(frame_ids)))
    return out


def motion_map(cur, prev):
    """uint8 (GRID_H, GRID_W): mean absolute grey difference per cell (cv2)."""
    import cv2
    diff = cv2.absdiff(cur, prev)
    return cv2.resize(diff, (GRID_W, GRID_H), interpolation=cv2.INTER_AREA)


def _blur(h):
    """3x3 binomial blur twice (about sigma 1.4 cells), edges replicated."""
    for _ in range(2):
        p = np.pad(h, 1, mode="edge")
        h = (p[:-2] + 2 * p[1:-1] + p[2:]) / 4.0
        p = np.pad(h, ((0, 0), (1, 1)), mode="edge")
        h = (p[:, :-2] + 2 * p[:, 1:-1] + p[:, 2:]) / 4.0
    return h


def activity(m):
    """Change above the picture's median, minus a small floor (noise, compression)."""
    m = np.asarray(m, np.float32)
    return np.maximum(m - np.median(m) - ACTIVE[0], 0.0)


class HeatTracker:
    """Two decaying heat maps of recent activity; peaks give the crop centres.

    update(map, valid) must be called once per second in order; reset() at a span start.
    Peaks are in grid cells; centre() converts to half-size pixels (cx, cy)."""

    def __init__(self):
        self.reset()

    def reset(self):
        self.short = np.zeros((GRID_H, GRID_W), np.float32)
        self.long = np.zeros((GRID_H, GRID_W), np.float32)

    def update(self, m, valid):
        a = activity(m) if valid else np.zeros((GRID_H, GRID_W), np.float32)
        self.short = self.short * np.exp(-1.0 / SHORT_TAU) + a
        self.long = self.long * np.exp(-1.0 / LONG_TAU) + a

    @staticmethod
    def _peak(h):
        if not np.any(h > 0):
            return GRID_W / 2.0, GRID_H / 2.0
        b = _blur(h)
        y, x = np.unravel_index(int(np.argmax(b)), b.shape)
        return x + 0.5, y + 0.5

    def centres(self):
        """[(cx, cy) short, (cx, cy) long] in half-size pixels."""
        out = []
        for h in (self.short, self.long):
            x, y = self._peak(h)
            out.append((x * HALF_W / GRID_W, y * HALF_H / GRID_H))
        return out

    def state(self):
        return np.stack([self.short, self.long])

    def load(self, st):
        self.short, self.long = st[0].astype(np.float32), st[1].astype(np.float32)


def crop_box(cx, cy, side, w=HALF_W, h=HALF_H):
    """Square box (x0, y0, x1, y1) of `side` px centred on (cx, cy), shifted to lie inside."""
    x0 = int(round(cx - side / 2))
    y0 = int(round(cy - side / 2))
    x0 = min(max(x0, 0), w - side)
    y0 = min(max(y0, 0), h - side)
    return x0, y0, x0 + side, y0 + side


def _components(mask):
    """Connected components (4-neighbour) of a bool grid: list of (area, cx, cy, w, h)."""
    import cv2
    n, lab, stats, cent = cv2.connectedComponentsWithStats(mask.astype(np.uint8), connectivity=4)
    out = []
    for k in range(1, n):
        x, y, w, h, area = stats[k]
        out.append((int(area), float(cent[k][0]), float(cent[k][1]), int(w), int(h)))
    return sorted(out, reverse=True)


SCALAR_NAMES = (
    ["med", "mean", "p90", "p99", "max"]
    + [f"active{t}" for t in ACTIVE]
    + ["blob1_area", "blob1_x", "blob1_y", "blob1_w", "blob1_h", "blob2_area", "n_blobs",
       "wx", "wy", "wsx", "wsy"]
)


def motion_scalars(m, valid):
    """Place-free numbers from one change map (zeros if not valid). Areas are shares of the
    grid; places are fractions of width / height (used for movement, see temporal_motion)."""
    out = np.zeros(len(SCALAR_NAMES), np.float32)
    if not valid:
        return out
    m = np.asarray(m, np.float32)
    med = float(np.median(m))
    q = np.percentile(m, [90, 99])
    out[0:5] = [med, m.mean(), q[0], q[1], m.max()]
    n = m.size
    for k, t in enumerate(ACTIVE):
        out[5 + k] = float(np.mean(m > med + t))
    comps = _components(m > med + ACTIVE[1])
    if comps:
        a, cx, cy, w, h = comps[0]
        out[9:14] = [a / n, cx / GRID_W, cy / GRID_H, w / GRID_W, h / GRID_H]
        out[14] = comps[1][0] / n if len(comps) > 1 else 0.0
        out[15] = min(len(comps), 50) / 50.0
    a = activity(m)
    s = a.sum()
    if s > 0:
        ys, xs = np.mgrid[0:GRID_H, 0:GRID_W]
        wx, wy = (a * xs).sum() / s, (a * ys).sum() / s
        out[16:20] = [wx / GRID_W, wy / GRID_H,
                      np.sqrt((a * (xs - wx) ** 2).sum() / s) / GRID_W,
                      np.sqrt((a * (ys - wy) ** 2).sum() / s) / GRID_H]
    else:
        out[16:18] = [0.5, 0.5]
    return out


def lagged_diff(x, frame_ids, lag):
    """x[t] - x[t - lag] inside a span (0 where t - lag is before the span start)."""
    x = np.asarray(x, np.float32)
    out = np.zeros_like(x)
    for s0, s1 in spans(list(frame_ids)):
        if s1 - s0 > lag:
            out[s0 + lag:s1] = x[s0 + lag:s1] - x[s0:s1 - lag]
    return out


def cos_change(e, frame_ids, lag):
    """1 - cosine(e[t], e[t - lag]) inside a span, 0 before the span has `lag` seconds."""
    e = np.asarray(e, np.float32)
    n = e / np.maximum(np.linalg.norm(e, axis=1, keepdims=True), 1e-6)
    out = np.zeros(len(e), np.float32)
    for s0, s1 in spans(list(frame_ids)):
        if s1 - s0 > lag:
            out[s0 + lag:s1] = 1.0 - np.sum(n[s0 + lag:s1] * n[s0:s1 - lag], axis=1)
    return out
