"""Method 3: the explicit-duration cleaner keeps the order of work, recovers noisy labels,
treats each recording span on its own, and its durations come only from given labels."""

import numpy as np

from seqmodel import hsmm

ORDER = np.zeros((5, 5), bool)
for a, b in [(0, 1), (1, 2), (2, 3), (3, 4), (4, 0), (4, 1), (0, 4)]:
    ORDER[a, b] = True
LENGTHS = {0: [100, 150, 60], 1: [200, 190, 180], 2: [300, 250, 280], 3: [800, 500, 600], 4: [100, 80, 90]}


def _noisy(lab, rng, good=0.4):
    p = np.full((len(lab), 5), 0.15)
    p[np.arange(len(lab)), lab] = good
    p += rng.uniform(0, 0.3, p.shape)
    return p / p.sum(1, keepdims=True)


def test_recovers_noisy_sequence():
    rng = np.random.default_rng(0)
    lab = np.array([0] * 100 + [1] * 200 + [2] * 300 + [3] * 800 + [4] * 100 + [0] * 150 + [1] * 190
                   + [2] * 250 + [3] * 500 + [4] * 80 + [0] * 50)
    out = hsmm.decode(np.arange(1, len(lab) + 1), _noisy(lab, rng), ORDER, hsmm.hazards(LENGTHS))
    assert (out == lab).mean() > 0.98


def test_output_only_uses_allowed_steps_changes():
    rng = np.random.default_rng(1)
    p = rng.dirichlet(np.ones(5), 3000)
    fid = np.concatenate([np.arange(1, 1501), np.arange(2000, 3500)])
    out = hsmm.decode(fid, p, ORDER, hsmm.hazards(LENGTHS), alpha=0.5)
    for i in range(1, len(out)):
        if fid[i] == fid[i - 1] + 1 and out[i] != out[i - 1]:
            assert ORDER[out[i - 1], out[i]]


def test_span_is_decoded_on_its_own():
    rng = np.random.default_rng(2)
    p = rng.dirichlet(np.ones(5), 1200)
    fid = np.concatenate([np.arange(1, 601), np.arange(900, 1500)])
    hz = hsmm.hazards(LENGTHS)
    whole = hsmm.decode(fid, p, ORDER, hz)
    assert np.array_equal(whole[:600], hsmm.decode(fid[:600], p[:600], ORDER, hz))
    assert np.array_equal(whole[600:], hsmm.decode(fid[600:], p[600:], ORDER, hz))


def test_run_lengths_skip_runs_cut_by_span_edges():
    lab = np.array([1] * 5 + [2] * 7 + [3] * 3 + [4] * 4)
    L = hsmm.run_lengths([lab], [np.arange(1, 20)])
    assert L[2] == [7] and L[3] == [3] and L[1] == [] and L[4] == []
