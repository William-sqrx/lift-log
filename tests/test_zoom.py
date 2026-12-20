import numpy as np

from liftlog import zoom


def test_window_stays_inside_the_frame_and_boxes_round_trip():
    assert zoom.window_origin(0.0, 0.0) == (0, 0)
    assert zoom.window_origin(1.0, 1.0) == (zoom.FW - zoom.WW, zoom.FH - zoom.WH)
    box = np.array([0.5, 0.5, 0.05, 0.08])
    x0, y0 = zoom.window_origin(0.5, 0.5)
    w = zoom.to_window(box, x0, y0)
    assert np.allclose(w[:2], 0.5) and np.isclose(w[2], 0.05 * zoom.FW / zoom.WW)
    assert np.allclose(zoom.from_window(w, x0, y0), box)


def test_boxes_mostly_outside_the_window_are_dropped_and_others_clipped():
    x0, y0 = 0, 0
    far = np.array([0.9, 0.9, 0.05, 0.05])
    assert np.isnan(zoom.to_window(far, x0, y0)[0])
    edge = np.array([zoom.WW / zoom.FW, 0.1, 0.05, 0.05])     # half inside, at the right edge
    w = zoom.to_window(edge, x0, y0)
    assert np.isclose(w[0] + w[2] / 2, 1.0) and np.isclose(w[2], 0.05 * zoom.FW / zoom.WW / 2)
    assert np.isnan(zoom.to_window(np.full(4, np.nan), x0, y0)[0])


def test_placer_uses_only_the_past_and_forgets():
    p = zoom.Placer()
    assert p.place(1, None, 0.0) is None
    a = p.place(2, np.array([0.5, 0.5, 0.1, 0.1]), 0.9)
    assert p.place(3, None, 0.0) == a                       # remembered
    assert p.place(2 + zoom.REMEMBER_S, None, 0.0) == a
    assert p.place(3 + zoom.REMEMBER_S, None, 0.0) is None  # forgotten after REMEMBER_S
    p.place(100, np.array([0.5, 0.5, 0.1, 0.1]), 0.9)
    assert p.place(101, None, 0.0, new_span=True) is None   # new recording span: forget
    assert p.place(102, np.array([0.2, 0.2, 0.1, 0.1]), 0.1) is None   # low score: ignored
