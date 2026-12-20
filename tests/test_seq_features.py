"""Method 3: per-second feature alignment, span handling, the D1 label gap, crops."""

import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

from liftlog import data  # noqa: E402
from seqmodel import features as F  # noqa: E402
from seqmodel import model as M  # noqa: E402

HAVE_BUNDLE = (data.BUNDLE / "annotations" / "action" / "D1.csv").exists()


def test_lagged_diff_never_crosses_a_span():
    fid = np.array([1, 2, 3, 4, 10, 11, 12])
    x = np.array([0, 1, 2, 3, 100, 101, 102], float)
    d1 = F.lagged_diff(x, fid, 1)
    assert d1.tolist() == [0, 1, 1, 1, 0, 1, 1]       # 0 at the span start, not 97
    d2 = F.lagged_diff(x, fid, 2)
    assert d2.tolist() == [0, 0, 2, 2, 0, 0, 2]


def test_cos_change_is_zero_at_span_start_and_one_for_orthogonal():
    fid = np.array([5, 6, 20, 21])
    e = np.array([[1, 0], [0, 1], [1, 0], [1, 0]], float)
    c = F.cos_change(e, fid, 1)
    assert np.allclose(c, [0, 1, 0, 0])


def test_heat_tracker_follows_activity_and_crop_stays_inside():
    t = F.HeatTracker()
    m = np.zeros((F.GRID_H, F.GRID_W), np.uint8)
    m[10:14, 150:154] = 60                               # activity near the top-right corner
    t.update(m, True)
    (sx, sy), _ = t.centres()
    assert abs(sx - 152 * F.HALF_W / F.GRID_W) < 30 and abs(sy - 12 * F.HALF_H / F.GRID_H) < 30
    x0, y0, x1, y1 = F.crop_box(sx, sy, F.SHORT_SIDE)
    assert 0 <= x0 and x1 <= F.HALF_W and 0 <= y0 and y1 <= F.HALF_H and x1 - x0 == F.SHORT_SIDE
    t.reset()
    assert t.centres()[0] == (F.HALF_W / 2, F.HALF_H / 2)   # nothing remembered after a reset


def test_invalid_second_adds_no_heat_and_gives_zero_scalars():
    t = F.HeatTracker()
    m = np.full((F.GRID_H, F.GRID_W), 0, np.uint8)
    m[0, 0] = 200
    t.update(m, False)
    assert t.short.sum() == 0
    assert np.all(F.motion_scalars(m, False) == 0)


def test_motion_map_shape_and_values():
    cv2 = pytest.importorskip("cv2")
    a = np.zeros((F.HALF_H, F.HALF_W), np.uint8)
    b = a.copy()
    b[:12, :12] = 120                                   # exactly one grid cell changes
    m = F.motion_map(b, a)
    assert m.shape == (F.GRID_H, F.GRID_W)
    assert m[0, 0] == 120 and m.sum() == 120


@pytest.mark.skipif(not HAVE_BUNDLE, reason="bundle not present")
def test_d1_label_gap_is_two_spans():
    fid, _ = data.load_actions("D1")
    sp = F.spans(list(fid))
    assert len(sp) == 2
    assert fid[sp[0][1] - 1] == 2126 and fid[sp[1][0]] == 2214


def _cache_ready(v):
    return (ROOT / "runs" / "seq" / "feat" / v / "chunk_000.npz").exists() and \
        len(list((ROOT / "runs" / "seq" / "feat" / v).glob("chunk_*.npz"))) == (len(data.load_actions(v)[0]) + 999) // 1000


@pytest.mark.skipif(not HAVE_BUNDLE, reason="bundle not present")
def test_feature_cache_aligned_to_labelled_seconds():
    import seq_extract
    done = [v for v in ["D1", "E1", "C1"] if _cache_ready(v)]
    if not done:
        pytest.skip("feature cache not built")
    for v in done:
        c = seq_extract.load(v)                         # asserts frame ids == labelled ids
        fid = c["frame_ids"]
        starts = {a for a, _ in F.spans(list(fid))}
        # valid (has a previous second) exactly where the previous frame id is t - 1
        assert all(c["valid"][i] == (i not in starts) for i in range(len(fid)))
        assert all(c["maps"][i].max() == 0 for i in starts)
        if "emb" in c:                                  # absent after seq_extract.compact()
            assert np.isfinite(c["emb"].astype(np.float32)).all()
        if v == "D1":
            i = int(np.flatnonzero(fid == 2214)[0])
            assert not c["valid"][i] and c["valid"][i + 1]


def test_boundary_weights_mark_lift_start_and_end():
    fid = np.arange(1, 21)
    lab = np.array([0] * 5 + [1] * 3 + [2] * 3 + [3] * 3 + [4] * 3 + [0] * 3)
    w = M.boundary_weights(fid, lab, radius=1, extra=2.0)
    assert w[5] == 3 and w[4] == 3 and w[6] == 3          # first Hooking second (index 5) +- 1
    assert w[16] == 3 and w[17] == 3                      # last Returning second (index 16) +- 1
    assert w[10] == 1
