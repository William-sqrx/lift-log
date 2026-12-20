"""The main score: seconds where the method gives the person's step."""

import json
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

from liftlog.evaluate import frame_scores  # noqa: E402
from liftlog.stepscore import NOT_SURE, step_scores  # noqa: E402


def test_same_numbers_as_the_locked_scorer():
    rng = np.random.default_rng(0)
    t, p = rng.integers(0, 5, 500), rng.integers(0, 5, 500)
    a, b = step_scores(t, p), frame_scores(t, p)
    assert a["share_right"] == pytest.approx(b["accuracy"]) and a["macro_f1"] == pytest.approx(b["macro_f1"])
    for s, x in a["per_step"].items():
        assert x["same"] == pytest.approx(b["per_step"][s]["recall"])
        assert x["right_when_said"] == pytest.approx(b["per_step"][s]["precision"])


def test_not_sure_is_never_right():
    r = step_scores([2, 2, 3, 3], [2, NOT_SURE, 3, 3])
    assert r["share_right"] == 0.75 and r["not_sure_seconds"] == 1
    assert r["per_step"]["Lifting"]["same"] == 0.5 and r["per_step"]["Lifting"]["right_when_said"] == 1


def test_saved_file_is_what_the_sealed_answers_give():
    import step_scores as S
    if not (S.OUT.exists() and (S.data.BUNDLE / "validation").exists()):
        pytest.skip("no answers or no bundle")
    assert json.loads(json.dumps(S.build())) == json.loads(S.OUT.read_text())
    d = json.loads(S.OUT.read_text())
    assert d["label"].startswith("after the fact, not a test")
    for v, x in json.loads((S.SEALED.parent / "SCORED_ONCE.json").read_text())["per_video"].items():
        assert d["per_video"][v]["share_right"] == pytest.approx(x["after"])      # scored once, same number
