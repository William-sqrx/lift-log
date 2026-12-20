"""Calibration on validation frames: threshold choice and noise measurement recover
known values from synthetic detector output."""

import numpy as np

from liftlog.calibrate import add_noise, choose_threshold, measure_noise, presence_f1


def synthetic(sigma=0.04, miss=0.1, n=4000, seed=0):
    """Annotation: a module held still in blocks of 50 s, absent every other block.
    Detector: the same box with relative noise `sigma`, missing `miss` of the time with
    score 0.2, otherwise score 0.8; plus 0.15-score false boxes when there is no module."""
    rng = np.random.default_rng(seed)
    fid = np.arange(1, n + 1)
    true = np.full((n, 4), np.nan)
    for b in range(0, n, 100):
        true[b:b + 50] = [rng.uniform(0.2, 0.8), rng.uniform(0.2, 0.8), 0.1, 0.15]
    dets = {}
    for i, f in enumerate(fid):
        if not np.isnan(true[i, 0]):
            box = true[i] + rng.normal(0, sigma, 4) * np.array([0.1, 0.15, 0.1, 0.15])
            score = 0.2 if rng.random() < miss else 0.8
            dets[int(f)] = [(1, score, *box)]
        else:
            dets[int(f)] = [(1, 0.15, 0.5, 0.5, 0.1, 0.1)]
    return [{"frame_ids": fid, "true": {0: true, 1: true}, "dets": dets}]


def test_presence_f1():
    f1, p, r = presence_f1(np.array([1, 1, 0, 0], bool), np.array([1, 0, 1, 0], bool))
    assert (p, r) == (0.5, 0.5) and np.isclose(f1, 0.5)


def test_threshold_sits_between_false_boxes_and_real_ones():
    thr, f1, p, r = choose_threshold(synthetic(), cls=1)
    assert 0.15 < thr <= 0.2                       # drops the 0.15 false boxes, keeps 0.2+
    assert p == 1.0 and r == 1.0


def test_noise_and_miss_rate_are_recovered():
    noise = measure_noise(synthetic(sigma=0.04, miss=0.1), thr=0.5)
    assert abs(noise["sigma"] - 0.04) < 0.004
    # each coordinate on its own: cx and w relative to width, cy and h relative to height
    assert all(abs(x - 0.04) < 0.005 for x in noise["sigma_per_coord"]), noise["sigma_per_coord"]
    assert abs(noise["miss_rate"] - 0.1) < 0.02


def test_add_noise_scales_with_box_size_and_drops_rows():
    rng = np.random.default_rng(1)
    box = np.tile([0.5, 0.5, 0.2, 0.1], (20000, 1))
    out = add_noise(box, 0.05, 0.25, rng)
    kept = ~np.isnan(out[:, 0])
    assert abs(kept.mean() - 0.75) < 0.02
    assert abs(np.std(out[kept, 0] - 0.5) - 0.05 * 0.2) < 0.001   # x noise relative to width
    assert abs(np.std(out[kept, 1] - 0.5) - 0.05 * 0.1) < 0.001   # y noise relative to height
