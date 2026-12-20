"""Offline checks for scripts/vlm_astra.py (no network): frame sampling, crop parsing,
answer -> per-second labels, and that a perfect answer scores perfectly."""

import importlib.util
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("vlm_astra", ROOT / "scripts" / "vlm_astra.py")
va = importlib.util.module_from_spec(spec)
sys.modules["vlm_astra"] = va
spec.loader.exec_module(va)

from liftlog import data  # noqa: E402
from liftlog.cycles import runs  # noqa: E402


class FakeVideo(va.Video):
    def __init__(self, n):
        self.video_id, self.n, self.frame_ids = "X", n, list(range(1, n + 1))


def test_sampling_never_invents_frames():
    v = FakeVideo(100)
    assert v.sample_indices(0, 10, 1) == list(range(10))
    assert v.sample_indices(0, 4, 2) == [0, 1, 2, 3]          # 2 fps -> the frames that exist
    assert v.sample_indices(0, 100, 0.1) == list(range(0, 100, 10))
    assert v.sample_indices(95, 200, 1) == [95, 96, 97, 98, 99]
    assert v.sample_indices(2.5, 5, 1) == [2, 3, 4]
    assert v.sample_indices(50, 50, 1) == []


def test_crop_and_size():
    assert va.parse_crop({"x": 10, "y": 20, "width": 100, "height": 50}) == (10, 20, 110, 70)
    assert va.parse_crop({"x": 900, "y": 500, "width": 100, "height": 100}) == (900, 500, 960, 540)
    assert va.parse_size(None, (0, 0, 480, 270)) == (480, 270)
    assert va.parse_size({"width": 320, "height": 180}, None) == (320, 180)
    with pytest.raises(ValueError):
        va.parse_crop({"foo": 1})


def test_labels_from_answer():
    ans = {"timeline": [{"start": 0, "end": 3, "step": "Hooking"},
                        {"start": 3, "end": 5, "step": "lifting"},
                        {"start": 7, "end": 10, "step": "Returning"}]}
    lab, unc, bad = va.answer_to_labels(ans, 10)
    assert lab.tolist() == [1, 1, 1, 2, 2, 0, 0, 4, 4, 4]
    assert unc == 2 and bad == []


@pytest.mark.skipif(not (data.BUNDLE / "annotations" / "action" / "D1.csv").exists(), reason="no bundle")
@pytest.mark.parametrize("vid", ["E1", "D1"])
def test_perfect_answer_scores_perfectly(vid):
    fid, lab = data.load_actions(vid)
    timeline = [{"start": i0, "end": i1, "step": va.STEPS[k]} for k, i0, i1 in runs(lab)]
    sc = va.score(vid, {"timeline": timeline, "lifts": []}, [int(f) for f in fid])
    assert sc["steps"]["accuracy"] == 1.0
    cy = sc["lifts_from_steps"]
    assert cy["matched"] == cy["true_records"] == cy["pred_records"]
    assert cy["start_error"]["max_abs_s"] in (0.0, None)


FULL = ROOT / "data" / "frames_full"


@pytest.mark.skipif(not (FULL / ".done_E").exists(), reason="no full-size frames")
def test_full_size_serving_and_draft_crop():
    import base64
    import io

    import numpy as np
    from PIL import Image

    v = va.Video("E1", FULL)
    assert (v.src_w, v.src_h) == (3840, 2160)
    assert v.metadata()["width"] == 3840 and v.metadata()["height"] == 2160
    crop = va.parse_crop({"x": 800, "y": 1200, "width": 1000, "height": 840}, v.src_w, v.src_h)
    assert crop == (800, 1200, 1800, 2040)
    assert va.parse_crop({"x": 3800, "y": 2100, "width": 400, "height": 400}, 3840, 2160) == (3800, 2100, 3840, 2160)

    def dec(url):
        return np.asarray(Image.open(io.BytesIO(base64.b64decode(url.split(",", 1)[1]))).convert("L"), float)

    small = dec(v.encode(0, (250, 210), crop))           # draft path (4x smaller)
    with Image.open(v.path(0)) as im:                      # reference: full decode, crop, resize
        ref = np.asarray(im.convert("RGB").crop(crop).resize((250, 210), Image.BILINEAR).convert("L"), float)
    assert small.shape == ref.shape == (210, 250)
    assert np.abs(small - ref).mean() < 6                  # same picture, not shifted
    assert dec(v.encode(0, None, crop)).shape == (840, 1000)   # no size: crop at full resolution
    assert dec(v.encode(0, (256, 144), None)).shape == (144, 256)
