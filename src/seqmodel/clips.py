"""Cutting recording spans into clips for the video model, and spreading clip features back
to seconds. Pure numpy, tested in tests/test_seq_clips.py."""

import numpy as np

from .features import spans

CLIP, TUBELET = 16, 2                  # seconds per clip; frames per encoder time step


def clip_starts(frame_ids):
    """Row index of each clip's first second. Clips never cross a span boundary; the last
    clip of a span is moved back to end with the span."""
    out = []
    for a, b in spans(list(frame_ids)):
        assert b - a >= CLIP, "span shorter than a clip"
        s = list(range(a, b - CLIP + 1, CLIP))
        if s[-1] + CLIP < b:
            s.append(b - CLIP)
        out += s
    return np.array(out, int)


def spread(feats, starts, n):
    """(clips, CLIP / TUBELET, ...) -> (n, ...): each second gets the time step of the
    earliest clip that covers it."""
    clip, step = np.full(n, -1), np.zeros(n, int)
    for c in range(len(starts) - 1, -1, -1):
        rows = np.arange(starts[c], starts[c] + CLIP)
        clip[rows], step[rows] = c, np.arange(CLIP) // TUBELET
    assert (clip >= 0).all(), "seconds without a clip"
    return feats[clip, step]
