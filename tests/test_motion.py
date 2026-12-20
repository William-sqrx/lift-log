import numpy as np

from liftlog import motion
from liftlog.motion import GRID_H, GRID_W, MOTION_FEATURES

NAN = np.full(4, np.nan)
MODULE = np.array([0.5, 0.6, 0.2, 0.2])   # cx, cy, w, h
CRANE = np.array([0.3, 0.4, 0.2, 0.6])


def scene(n=40, module_motion=0, everywhere=0):
    maps = np.full((n, GRID_H, GRID_W), everywhere, np.uint8)
    x0, x1, y0, y1 = motion._cells(MODULE)
    maps[:, y0:y1, x0:x1] += module_motion
    return maps


def col(name):
    return MOTION_FEATURES.index(name)


def test_motion_inside_module_box_counts_whole_frame_change_does_not():
    n = 40
    fid = np.arange(1, n + 1)
    valid = np.ones(n, bool)
    module = np.tile(MODULE, (n, 1))
    crane = np.tile(CRANE, (n, 1))
    X = motion.compute(fid, scene(n, module_motion=30), valid, crane, module)
    assert np.allclose(X[:, col("px_module_10s")], 30)
    assert np.allclose(X[:, col("px_crane_10s")], 0)
    # a light change over the whole picture is removed by subtracting the frame median
    X = motion.compute(fid, scene(n, everywhere=12), valid, crane, module)
    assert np.allclose(X[:, col("px_module_10s")], 0)
    assert np.allclose(X[:, col("px_frame_10s")], 12)


def test_no_box_means_zero_and_band_is_above_the_module():
    n = 20
    fid = np.arange(1, n + 1)
    maps = scene(n, module_motion=30)
    X = motion.compute(fid, maps, np.ones(n, bool), np.tile(NAN, (n, 1)), np.tile(NAN, (n, 1)))
    assert np.allclose(X[:, col("px_module_10s")], 0) and np.allclose(X[:, col("px_crane_10s")], 0)
    band = motion.above(MODULE)
    assert np.isclose(band[1] + band[3] / 2, MODULE[1] - MODULE[3] / 2)   # band bottom = module top
    w = motion.near(MODULE)
    assert np.allclose(w, [0.5, 0.6, 0.6, 0.6])                          # module + 1 size each side


def test_active_share_counts_small_moving_things_near_the_module():
    n = 12
    fid = np.arange(1, n + 1)
    maps = np.full((n, GRID_H, GRID_W), 2, np.uint8)
    x0, x1, y0, y1 = motion._cells(motion.near(MODULE))
    maps[:, y0, x0] = 40                       # one busy cell in the corner of the window
    X = motion.compute(fid, maps, np.ones(n, bool), np.tile(CRANE, (n, 1)), np.tile(MODULE, (n, 1)))
    share = 1 / ((x1 - x0) * (y1 - y0))
    assert np.allclose(X[:, col("px_near_active_10s")], share)
    assert np.allclose(X[:, col("px_module_10s")], 0)   # the module box itself is quiet


def test_only_past_seconds_are_used_and_spans_restart():
    n = 40
    fid = np.concatenate([np.arange(1, 21), np.arange(101, 121)])   # two spans
    valid = np.ones(n, bool)
    valid[[0, 20]] = False                                         # no previous second there
    module = np.tile(MODULE, (n, 1))
    crane = np.tile(CRANE, (n, 1))
    maps = scene(n, module_motion=30)
    X = motion.compute(fid, maps, valid, crane, module)
    later = maps.copy()
    later[30:] = 200                                                # change the future only
    X2 = motion.compute(fid, later, valid, crane, module)
    assert np.array_equal(X[:30], X2[:30])
    # first second of each span has no previous frame: 0, and windows do not cross spans
    assert X[0, col("px_module_10s")] == 0 and X[20, col("px_module_10s")] == 0
    assert np.isclose(X[21, col("px_module_10s")], 15)              # mean of (0, 30)


def test_change_maps_from_files_keep_fine_detail(tmp_path):
    import cv2
    a = np.zeros((540, 960), np.uint8)
    b = a.copy()
    b[300:400, 400:600] = 200
    paths = []
    for k, img in enumerate([a, b, b]):
        p = tmp_path / f"f{k}.jpg"
        cv2.imwrite(str(p), img)
        paths.append(p)
    maps, valid = motion.motion_maps([1, 2, 3], paths)
    assert valid.tolist() == [False, True, True]
    assert maps[1].max() > 100 and maps[2].max() < 10
    # a fine pattern that shifts by one pixel: averaging first would hide it,
    # differencing first (what we do) keeps it
    stripes = np.tile(np.array([0, 255], np.uint8), 480)[None, :].repeat(540, 0)
    shifted = np.roll(stripes, 1, axis=1)
    cell = motion.pooled_change(stripes, shifted)
    assert cell.min() > 200
