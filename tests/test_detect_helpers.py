"""Pure helpers around the detector: YOLO label lines and best box per class."""

import numpy as np

from liftlog.detect import best_boxes
from liftlog.yolo import clamp_box, yolo_lines


def test_yolo_lines_order_clamp_and_missing_module():
    crane = np.array([0.5, 0.5, 0.2, 0.6])
    module = np.array([np.nan] * 4)
    assert yolo_lines(crane, module) == "0 0.500000 0.500000 0.200000 0.600000\n"
    # a box poking out of the image by a hair is clipped to the border
    cx, cy, w, h = clamp_box([0.95, 0.5, 0.1000002, 0.2])
    assert cx + w / 2 <= 1.0 and np.isclose(w, 0.1, atol=1e-6)
    assert yolo_lines(np.array([np.nan] * 4), np.array([np.nan] * 4)) == ""


def test_best_boxes_takes_highest_score_above_threshold():
    dets = {1: [(1, 0.4, 0.1, 0.1, 0.1, 0.1), (1, 0.9, 0.5, 0.5, 0.1, 0.1), (0, 0.95, 0.3, 0.3, 0.2, 0.5)],
            2: [(1, 0.2, 0.7, 0.7, 0.1, 0.1)]}
    out = best_boxes(dets, [1, 2, 3], cls=1, threshold=0.3)
    assert np.allclose(out[0], [0.5, 0.5, 0.1, 0.1])     # highest-scoring module, crane ignored
    assert np.isnan(out[1]).all()                         # below threshold
    assert np.isnan(out[2]).all()                         # no detections at all
