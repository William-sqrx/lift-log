"""Method 3: fold splitting with no site leakage, and scoring with the project's definitions."""

import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

from liftlog import data  # noqa: E402
from seqmodel import evaluate as E  # noqa: E402
from seqmodel import folds  # noqa: E402

HAVE_BUNDLE = (data.BUNDLE / "metadata" / "cycles.csv").exists()


def test_outer_folds_cover_every_video_once_and_never_leak():
    seen = []
    for s in folds.SITES:
        tr, te = folds.outer(s)
        assert {v[0] for v in te} == {s}
        assert s not in {v[0] for v in tr}
        assert sorted(tr + te) == sorted(folds.VIDEOS)
        seen += te
    assert sorted(seen) == sorted(folds.VIDEOS)


def test_inner_holdouts_never_touch_the_test_site():
    for s in folds.SITES:
        inn = folds.inner(s)
        assert len(inn) == 4
        for x, tr, val in inn:
            assert x != s
            assert s not in {v[0] for v in tr + val}
            assert {v[0] for v in val} == {x} and x not in {v[0] for v in tr}


def test_pair_model_is_the_inner_model_of_both_folds():
    assert len(folds.pair_models()) == 10
    for s in folds.SITES:
        for x, tr, _ in folds.inner(s):
            assert sorted(tr) == sorted(folds.pair_train(frozenset({s, x})))


@pytest.mark.skipif(not HAVE_BUNDLE, reason="bundle not present")
def test_true_labels_score_perfectly():
    preds = {v: data.load_actions(v) for v in folds.VIDEOS}
    p, per = E.score_videos(preds)
    assert p["true_lifts"] == 41 and p["fully_observed"] == 28
    assert p["timed_right"] == 28 and p["found"] == 41 and p["invented"] == 0
    assert p["accuracy"] == 1.0


@pytest.mark.skipif(not HAVE_BUNDLE, reason="bundle not present")
def test_start_shift_over_60_s_is_not_timed_right():
    fid, lab = data.load_actions("E1")
    pred = lab.copy()
    i = int(np.flatnonzero(fid == 85)[0])            # E1's first lift starts at frame 85
    pred[i:i + 61] = 0                               # start 61 s late
    p, _ = E.score_videos({"E1": (fid, pred)})
    assert p["found"] == 3 and p["timed_right"] == p["fully_observed"] - 1
    pred = lab.copy()
    pred[i:i + 60] = 0                               # 60 s late is still within the rule
    p, _ = E.score_videos({"E1": (fid, pred)})
    assert p["timed_right"] == p["fully_observed"]


@pytest.mark.skipif(not HAVE_BUNDLE, reason="bundle not present")
def test_site_adapted_mask_scores_only_the_rest():
    import seq_run
    fid, lab = data.load_actions("C2")
    fit_m, rest = seq_run.adapt_mask("C2")
    assert not (fit_m & rest).any() and (fit_m | rest).all()
    assert fid[fit_m].max() < fid[rest].min()
    p, _ = E.score_videos({"C2": (fid, lab)}, keep={"C2": rest})
    assert p["seconds"] == int(rest.sum()) and p["invented"] == 0
