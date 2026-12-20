"""Picture-change clues (experiment v4): how much the image changed since one second ago.

STATUS: experiment, NOT in the main path. Measured three times (v4 at site C, v4 on the
full-size site A run, v5m at the load box in round 1); never beat the boxes-only features.

The camera is fixed and frames are 1 s apart, so subtracting the previous frame shows
what moved: a module being lifted, the crane slewing, workers and slings at a module
being hooked. A module waiting in the yard with nobody near it shows almost no change.

Step 1 (once per video, the slow part): for every second, the absolute grey-level
difference to the previous second, computed on the source pixels and then averaged into
cells of a 160 x 90 grid ("change map"), saved to runs/motion_<source>/<video>.npy.
  source "full": the original 3840 x 2160 frames  -> each cell is 24 x 24 original pixels
  source "960":  the 960 x 540 copies             -> each cell is  6 x  6 copy pixels
Same grid, so the two differ only in the detail the difference was computed on. A worker
(about 46 x 74 px in the originals) is a few cells of real change at full size; in the
960 copy the same worker is about 11 x 18 px and much of the fine change is averaged away
before the difference is taken. Seconds whose previous second is not in the recording
(start of a span) get an all-zero map and are marked invalid.

Step 2 (per box source, fast): read the cells inside windows placed from the boxes,
subtract the whole picture's median change (so a cloud shadow or light change that
touches the whole picture does not count as local), average over the past 10 or 30 s.
Only the current and past seconds are used, as for the other features.
"""

from pathlib import Path

import numpy as np

from .cycles import spans

GRID_W, GRID_H = 160, 90
ACTIVE_LEVEL = 8      # a cell is "active" if its change is this many grey levels above the median
ROOT = Path(__file__).resolve().parents[2]

MOTION_FEATURES = [
    "px_frame_10s",    # median change of the whole picture, last 10 s (light, shake, rain)
    "px_module_10s",   # change inside the module box above the picture's median, last 10 s
    "px_above_10s",    # same, in a band one module-height tall just above the module box
    "px_near_active_10s",  # share of active cells in a window 3x the module's size, last 10 s
    "px_crane_10s",    # same as px_module, inside the crane box, last 10 s
    "px_crane_30s",    # same, inside the crane box, last 30 s
]


def motion_dir(source):
    return ROOT / "runs" / f"motion_{source}"


def read_grey(path):
    """Grey image at the file's own size (cv2 imported here so step 2 tests need no cv2)."""
    import cv2
    img = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
    if img is None:
        raise FileNotFoundError(path)
    return img


def pooled_change(cur, prev):
    """|cur - prev| on the source pixels, averaged into GRID_W x GRID_H cells."""
    import cv2
    diff = cv2.absdiff(cur, prev)
    return cv2.resize(diff, (GRID_W, GRID_H), interpolation=cv2.INTER_AREA)


def motion_maps(frame_ids, paths, out=None):
    """(N, GRID_H, GRID_W) uint8 change maps and a valid mask (previous second present).
    out: optional preallocated (e.g. memory-mapped) array to write into."""
    frame_ids = np.asarray(frame_ids)
    maps = np.zeros((len(frame_ids), GRID_H, GRID_W), np.uint8) if out is None else out
    maps[0] = 0
    valid = np.zeros(len(frame_ids), bool)
    prev = None
    for i, p in enumerate(paths):
        cur = read_grey(p)
        if i > 0 and frame_ids[i] == frame_ids[i - 1] + 1 and prev is not None:
            maps[i] = pooled_change(cur, prev)
            valid[i] = True
        prev = cur
    return maps, valid


def open_out(video_id, source, n):
    d = motion_dir(source)
    d.mkdir(parents=True, exist_ok=True)
    return np.lib.format.open_memmap(d / f"{video_id}.npy", mode="w+", dtype=np.uint8, shape=(n, GRID_H, GRID_W))


def save(video_id, source, maps, valid, frame_ids):
    d = motion_dir(source)
    d.mkdir(parents=True, exist_ok=True)
    if isinstance(maps, np.memmap):
        maps.flush()
    else:
        np.save(d / f"{video_id}.npy", maps)
    np.savez(d / f"{video_id}_index.npz", valid=valid, frame_ids=np.asarray(frame_ids))


def load(video_id, source, frame_ids):
    d = motion_dir(source)
    maps = np.load(d / f"{video_id}.npy", mmap_mode="r")
    idx = np.load(d / f"{video_id}_index.npz")
    frame_ids = np.asarray(frame_ids)
    if np.array_equal(idx["frame_ids"], frame_ids):
        return maps, idx["valid"]
    # a subset of the video's seconds (e.g. the validation part): pick those rows. The
    # first picked second keeps its change map: that still only uses the second before it.
    pos = np.searchsorted(idx["frame_ids"], frame_ids)
    assert np.array_equal(idx["frame_ids"][pos], frame_ids), "change map missing seconds"
    return maps[pos[0]:pos[-1] + 1] if np.all(np.diff(pos) == 1) else maps[pos], idx["valid"][pos]


def _cells(box):
    """Grid cell range [x0, x1) x [y0, y1) covered by a (cx, cy, w, h) box; at least 1 cell."""
    cx, cy, w, h = box
    x0 = int(np.clip(np.floor((cx - w / 2) * GRID_W), 0, GRID_W - 1))
    y0 = int(np.clip(np.floor((cy - h / 2) * GRID_H), 0, GRID_H - 1))
    x1 = int(np.clip(np.ceil((cx + w / 2) * GRID_W), x0 + 1, GRID_W))
    y1 = int(np.clip(np.ceil((cy + h / 2) * GRID_H), y0 + 1, GRID_H))
    return x0, x1, y0, y1


def region(m, box):
    """Cells of map m inside box, or None if there is no box."""
    if box is None or np.isnan(box[0]):
        return None
    x0, x1, y0, y1 = _cells(box)
    return m[y0:y1, x0:x1]


def above(box):
    """Band of the module's width and height directly above it (slings, lifting frame, hook)."""
    if np.isnan(box[0]):
        return box
    cx, cy, w, h = box
    return np.array([cx, cy - h, w, h])


def near(box):
    """Window around the module: the module plus one module size on every side."""
    if np.isnan(box[0]):
        return box
    cx, cy, w, h = box
    return np.array([cx, cy, 3 * w, 3 * h])


def compute(frame_ids, maps, valid, crane, module):
    """(N, len(MOTION_FEATURES)) from change maps and the CLEANED crane / module boxes.

    Per second: local = mean change in the window - median change of the whole picture
    (0 when the window has no box or the second has no previous second). Then the mean
    over the last 10 or 30 s of the same span (fewer at a span start).
    """
    frame_ids = np.asarray(frame_ids)
    n = len(frame_ids)
    raw = np.zeros((n, 5))   # frame median, module, above, near-active share, crane
    for i in range(n):
        if not valid[i]:
            continue
        m = np.asarray(maps[i], dtype=np.float32)
        med = float(np.median(m))
        raw[i, 0] = med
        for k, box in ((1, module[i]), (2, above(module[i])), (4, crane[i])):
            r = region(m, box)
            raw[i, k] = 0.0 if r is None else float(r.mean()) - med
        r = region(m, near(module[i]))
        raw[i, 3] = 0.0 if r is None else float(np.mean(r > med + ACTIVE_LEVEL))
    out = np.zeros((n, len(MOTION_FEATURES)))
    for s0, s1 in spans(frame_ids):
        for col, src, win in ((0, 0, 10), (1, 1, 10), (2, 2, 10), (3, 3, 10), (4, 4, 10), (5, 4, 30)):
            c = np.concatenate([[0.0], np.cumsum(raw[s0:s1, src])])
            k = np.arange(s1 - s0)
            lo = np.maximum(k - win + 1, 0)
            out[s0:s1, col] = (c[k + 1] - c[lo]) / (k + 1 - lo)
    return out
