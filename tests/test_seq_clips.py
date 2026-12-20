"""Method 3, V-JEPA 2 test: clips stay inside recording spans and map back to their seconds."""

import numpy as np

from seqmodel import clips as C


def test_clips_cover_every_second_without_crossing_a_gap():
    fid = np.concatenate([np.arange(1, 41), np.arange(100, 133)])      # spans of 40 and 33 s
    st = C.clip_starts(fid)
    assert st.tolist() == [0, 16, 24, 40, 56, 57]
    for s in st:
        assert fid[s + C.CLIP - 1] - fid[s] == C.CLIP - 1
    assert set(np.concatenate([np.arange(s, s + C.CLIP) for s in st])) == set(range(len(fid)))


def test_spread_gives_each_second_its_own_time_step():
    fid = np.concatenate([np.arange(1, 41), np.arange(100, 133)])
    st = C.clip_starts(fid)
    # a fake feature = the frame id of the first frame of each time step
    feats = np.array([[fid[s + t * C.TUBELET] for t in range(C.CLIP // C.TUBELET)] for s in st])
    out = C.spread(feats, st, len(fid))
    assert ((fid - out >= 0) & (fid - out < C.TUBELET)).all()
