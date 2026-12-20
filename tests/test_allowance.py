"""The time allowance in scripts/allowance_scores.py: near counts, far does not, and never across a recording gap."""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from allowance_scores import near  # noqa: E402


def test_change_called_late_counts_only_within_the_allowance():
    person, said, frame = np.array([0, 0, 1, 1, 1, 1]), np.array([0, 0, 0, 0, 0, 1]), np.arange(6)
    assert near(said, person, frame, 0).tolist() == [True, True, False, False, False, True]
    assert near(said, person, frame, 1).tolist() == [True, True, True, False, False, True]


def test_never_looks_across_a_gap():
    person, said, frame = np.array([0, 0, 1, 1]), np.array([0, 0, 0, 0]), np.array([1, 2, 50, 51])
    assert near(said, person, frame, 3).tolist() == [True, True, False, False]
