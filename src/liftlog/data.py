"""Read the MoCIV annotation bundle (plain csv + numpy, no pandas).

Everything under data/ is treated as untrusted input: we only parse CSV numbers and
fixed column names, and never execute anything from the bundle.

Conventions used everywhere in this package:
  * frame_id is the dataset's 1-based, 1-frame-per-second index. A difference of 1 in
    frame_id is one second. Ids can jump (unlabelled waiting time, or the D1 recording
    gap); we never join on row order, always on frame_id.
  * Boxes are (cx, cy, w, h), normalised to [0, 1] by image width and height, as in the
    dataset. A missing box is a row of NaN.
"""

import csv
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
BUNDLE = ROOT / "data" / "bundle"
FRAMES = ROOT / "data" / "frames"            # 960 x 540 copies (first runs; optional now)
FRAMES_FULL = ROOT / "data" / "frames_full"  # original 3840 x 2160 frames

CRANE, MODULE = 0, 1


def _rows(path):
    with open(path, newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def videos(bundle=BUNDLE):
    """List of dicts from metadata/videos.csv (video_id, site, camera_position, ...)."""
    return _rows(Path(bundle) / "metadata" / "videos.csv")


def site_of(video_id):
    return video_id[0]


def load_actions(video_id, bundle=BUNDLE):
    """Return (frame_ids, labels) as int arrays, sorted by frame_id."""
    rows = _rows(Path(bundle) / "annotations" / "action" / f"{video_id}.csv")
    fid = np.array([int(r["frame_id"]) for r in rows], dtype=np.int64)
    lab = np.array([int(r["activity"]) for r in rows], dtype=np.int64)
    order = np.argsort(fid, kind="stable")
    fid, lab = fid[order], lab[order]
    assert np.all(np.diff(fid) > 0), f"duplicate frame ids in {video_id}"
    assert lab.min() >= 0 and lab.max() <= 4
    return fid, lab


def load_tracks(video_id, frame_ids, bundle=BUNDLE):
    """Crane and module boxes from annotations/tracks/, aligned to `frame_ids`.

    Returns (crane, module), each an (N, 4) float array of (cx, cy, w, h) with NaN rows
    where there is no box. At most one box per class per frame is expected; the dataset
    has three frames with two module boxes, for which we keep the larger box.
    """
    index = {int(f): i for i, f in enumerate(frame_ids)}
    out = {CRANE: np.full((len(frame_ids), 4), np.nan), MODULE: np.full((len(frame_ids), 4), np.nan)}
    for r in _rows(Path(bundle) / "annotations" / "tracks" / f"{video_id}.csv"):
        i = index.get(int(r["frame_id"]))
        cls = int(r["class"])
        if i is None or cls not in out:
            continue
        box = np.array([float(r["cx"]), float(r["cy"]), float(r["w"]), float(r["h"])])
        old = out[cls][i]
        if np.isnan(old[0]) or box[2] * box[3] > old[2] * old[3]:
            out[cls][i] = box
    return out[CRANE], out[MODULE]


def load_cycles(bundle=BUNDLE):
    """metadata/cycles.csv as a list of dicts with typed values."""
    out = []
    for r in _rows(Path(bundle) / "metadata" / "cycles.csv"):
        out.append({
            "video_id": r["video_id"],
            "cycle_index": int(r["cycle_index"]),
            "start_frame": int(r["start_frame"]),
            "end_frame": int(r["end_frame"]),
            "complete": r["complete"] == "True",
            "start_observed": r["start_observed"] == "True",
            "end_observed": r["end_observed"] == "True",
        })
    return out


def load_split(test_site, bundle=BUNDLE):
    """Leave-one-site-out video lists from splits/leave_one_site_out/: (train, test)."""
    d = Path(bundle) / "splits" / "leave_one_site_out"
    read = lambda p: [line.strip() for line in open(p, encoding="utf-8") if line.strip()]
    return read(d / f"site{test_site}_train.txt"), read(d / f"site{test_site}_test.txt")


def frame_path(video_id, frame_id, frames=FRAMES):
    return Path(frames) / video_id / f"{video_id}_{int(frame_id):06d}.jpg"


def site_ready(site, frames=FRAMES):
    return (Path(frames) / f".done_{site}").exists()


def read_frame_960(video_id, frame_id):
    """A 960 x 540 BGR frame: the 960 copy if it is on disk, else the original decoded at
    1/4 size (JPEG reduced decoding; nearly but not bit-for-bit the same as the copies the
    first runs used, which were made by scripts/shrink_tar.py)."""
    import cv2
    p = frame_path(video_id, frame_id)
    if p.exists():
        return cv2.imread(str(p))
    return cv2.imread(str(frame_path(video_id, frame_id, FRAMES_FULL)), cv2.IMREAD_REDUCED_COLOR_4)
