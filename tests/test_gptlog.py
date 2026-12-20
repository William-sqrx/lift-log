"""Offline checks for src/gptlog (no network): run cleaning, stitching, gaps, scoring,
boundary pairing, ledger caps, and the relay-quirk fixes."""

import json

import numpy as np
import pytest

from gptlog import api
from gptlog.frames import clamp_box
from gptlog.pipeline import LiftLog, spans_of
from gptlog.score import boundary_offsets, score
from liftlog import data
from liftlog.cycles import runs


class FakeFrames:
    def __init__(self, frame_ids):
        self.frame_ids, self.n, self.w, self.h = list(frame_ids), len(frame_ids), 3840, 2160


def make(frame_ids, coarse, cfg=None):
    ll = LiftLog.__new__(LiftLog)
    ll.v, ll.fr, ll.cfg, ll.log = "X", FakeFrames(frame_ids), dict({"min_run": 2}, **(cfg or {})), lambda s: None
    ll.real = [f - 1 for f in ll.fr.frame_ids]
    ll.idx_of = {t: i for i, t in enumerate(ll.real)}
    ll.spans = spans_of(ll.fr.frame_ids)
    ll.record = {"stages": {}}
    ll.coarse_labels = coarse
    return ll


def test_spans_split_at_gaps():
    assert spans_of([1, 2, 3, 10, 11]) == [(0, 3), (3, 5)]


def test_clean_merges_short_runs_and_keeps_order():
    lab = ["Idling"] * 5 + ["Hooking"] * 4 + ["Lifting"] + ["Hooking"] + ["Lifting"] * 3 + ["Positioning"] * 4
    ll = make(range(1, 191), {i * 10: l for i, l in enumerate(lab)})
    (span, rr), = ll.clean()
    assert [r[0] for r in rr] == ["Idling", "Hooking", "Lifting", "Positioning"]
    assert rr[0][1] == 0 and rr[-1][2] == 170


def test_stitch_uses_refined_boundaries_and_never_reorders():
    ll = make(range(1, 101), {0: "Idling", 10: "Idling", 20: "Hooking", 30: "Hooking", 40: "Lifting", 50: "Lifting"})
    ll.clean()
    ll.bounds = [{"index": 17}, {"index": 12}]          # second answer earlier than the first
    lab = ll.stitch()
    assert lab[:17].tolist() == [0] * 17 and lab[17] == 1
    assert lab[18] == 2 and lab[-1] == 2                 # pushed after the first boundary
    assert ll.record["stages"]["stitch"]["order_fixes"] == 1


def test_stitch_respects_recording_gap():
    fids = list(range(1, 51)) + list(range(100, 150))
    coarse = {i: "Hooking" for i in range(0, 50, 10)}
    coarse.update({i: "Lifting" for i in range(50, 100, 10)})
    ll = make(fids, coarse)
    ll.clean()
    ll.bounds = []
    lab = ll.stitch()
    assert lab[:50].tolist() == [1] * 50 and lab[50:].tolist() == [2] * 50


def test_clamp_box():
    assert clamp_box((10, 10, 20, 20), 3840, 2160, 768, 480) == (0, 0, 768, 480)
    assert clamp_box((3800, 2100, 3900, 2200), 3840, 2160, 768, 480) == (3072, 1680, 3840, 2160)


def test_boundary_offsets_pairing():
    fid = list(range(1, 21))
    t = [0] * 5 + [1] * 10 + [2] * 5
    p = [0] * 7 + [1] * 10 + [2] * 3
    off = boundary_offsets(fid, t, p)
    assert off["Idling>Hooking"]["signed_offsets_s"] == [2]
    assert off["Hooking>Lifting"]["signed_offsets_s"] == [2]


@pytest.mark.parametrize("vid", ["E1", "D1"])
def test_truth_scores_perfectly(vid):
    fid, lab = data.load_actions(vid)
    sc = score(vid, lab.tolist(), fid.tolist())
    assert sc["steps"]["accuracy"] == 1.0 and sc["lifts"]["matched"] == sc["lifts"]["true_records"]


def test_replayable_fixes_relay_quirks():
    it = {"type": "video_read_call", "id": "fc_abc", "frames": {"fps": 0.03333333333333333}}
    r = api.replayable(it)
    assert r["id"] == "vrc_abc" and r["frames"]["fps"] == round(1 / 30, 12)


def test_ledger_caps(tmp_path, monkeypatch):
    monkeypatch.setattr(api, "LEDGER", tmp_path / "u.json")
    monkeypatch.setitem(api.CAPS, "dev", 100)
    api.ledger_add("dev", {"input_tokens": 60}, "r/v")
    api.check_caps("dev")
    api.ledger_add("dev", {"input_tokens": 60}, "r/v")
    with pytest.raises(api.CapReached):
        api.check_caps("dev")
    L = json.loads((tmp_path / "u.json").read_text())
    assert L["runs"]["r/v"]["input_tokens"] == 120 and L["total"]["requests"] == 2


def test_grammar_inserts_skipped_steps_only():
    from gptlog.pipeline import apply_grammar
    runs_in = [("Hooking", 0, 50), ("Positioning", 60, 90), ("Returning", 100, 120), ("Hooking", 130, 150)]
    out, n = apply_grammar(runs_in)
    assert [r[0] for r in out] == ["Hooking", "Lifting", "Positioning", "Returning", "Hooking"] and n == 1
    assert out[1] == ("Lifting", 60, 50)
    same, n2 = apply_grammar([("Lifting", 0, 10), ("Hooking", 20, 30)])   # backwards: left alone
    assert n2 == 0 and len(same) == 2


def test_stitch_handles_inserted_empty_run():
    ll = make(range(1, 101), {0: "Hooking", 10: "Hooking", 20: "Positioning", 30: "Positioning"})
    ll.clean()
    assert [r[0] for r in ll.runs[0][1]] == ["Hooking", "Lifting", "Positioning"]
    ll.bounds = [{"index": 12}, {"index": 18}]
    lab = ll.stitch()
    assert lab[11] == 1 and lab[12] == 2 and lab[17] == 2 and lab[18] == 3


def test_idle_probe_is_empty_unless_found():
    coarse = {0: "Returning", 10: "Returning", 20: "Hooking", 30: "Hooking"}
    ll = make(range(1, 41), coarse, {"idle_probe": True})
    ll.clean()
    assert [r[0] for r in ll.runs[0][1]] == ["Returning", "Idling", "Hooking"]
    ll.bounds = [{"index": 14, "how": "fallback_midpoint"}, {"index": 25, "how": "model"}]
    lab = ll.stitch()
    assert (lab == 0).sum() == 0 and lab[24] == 4 and lab[25] == 1      # no stop found: no Idling
    ll.bounds = [{"index": 14, "how": "model"}, {"index": 25, "how": "model"}]
    lab = ll.stitch()
    assert lab[13] == 4 and lab[14] == 0 and lab[24] == 0 and lab[25] == 1


def test_detector_aid_offline():
    """Detector variant without any request: focus box from module boxes, numbers, drawn frames."""
    import numpy as np
    from gptlog.detector_aid import DetLiftLog
    ll = DetLiftLog("E1", None, {"reference": True})
    assert ll.covered.sum() > 300 and not ll.covered[:1000].any()       # only the validation part
    has = ~np.isnan(ll.module[:, 0])
    lo = next(i for i in range(len(has) - 40) if ll.covered[i] and has[i:i + 41].mean() > 0.6)
    from gptlog.pipeline import LiftLog
    orig = LiftLog.focus
    LiftLog.focus = lambda self, *a: ([0, 0, ll.fr.w, ll.fr.h], "whole", "model")   # stub the model's box
    try:
        box, what, src = ll.focus("Hooking", "Lifting", lo, lo + 40, ll.spans[0])
    finally:
        LiftLog.focus = orig
    assert src == "model|detector" and box[2] - box[0] >= 768 and box[3] <= ll.fr.h
    assert ll.measure(lo, lo - 10).startswith("detector hint:")
    im = ll.img(lo, None, 640)
    assert im["image_url"].startswith("data:image/jpeg;base64,")
    assert ll.window_covered(lo, lo + 40) and not ll.window_covered(0, 40)


def test_window_shift_stops_at_recording_end():
    from gptlog.pipeline import DEFAULTS
    ll = make(range(1, 101), {0: "Idling", 10: "Idling", 80: "Idling", 90: "Hooking"}, dict(DEFAULTS))
    ll.clean()
    ll.focus = lambda *a: ([0, 0, 100, 100], "", "test")
    ll.boundary_question = lambda *a, **k: {"answer": "after_window", "second": -1, "evidence": ""}
    (a, fa, ia), (b, ib, _) = ll.runs[0][1][0], ll.runs[0][1][1]
    r = ll.refine_one(a, b, ia, ib, ll.runs[0][0], fa)
    assert r["second"] == 99 and r["how"] == "model"


def test_client_saves_and_reuses_answers(tmp_path, monkeypatch):
    from gptlog import api
    monkeypatch.setenv("OPENAI_API_KEY", "x")
    monkeypatch.setenv("OPENAI_BASE_URL", "http://stub.invalid/v1")
    monkeypatch.setattr(api, "LEDGER", tmp_path / "ledger.json")
    posts = []

    class R:
        status_code = 200
        text = ""

        def json(self):
            return {"status": "completed", "usage": {"input_tokens": 7},
                    "output": [{"type": "message", "content": [{"type": "output_text", "text": "{\"a\": 1}"}]}]}

    monkeypatch.setattr(api.requests, "post", lambda *a, **k: posts.append(1) or R())
    c = api.Client("dev", "r/v", tmp_path / "r" / "v_trace.jsonl")
    body = {"model": "m", "input": [{"role": "user", "content": [{"type": "input_text", "text": "q"}]}]}
    assert api.output_text(c.create(body, "t")) == '{"a": 1}' and len(posts) == 1
    c2 = api.Client("dev", "r/v", tmp_path / "r" / "v_trace.jsonl")       # a restart
    assert api.output_text(c2.create(body, "t")) == '{"a": 1}' and len(posts) == 1 and c2.reused == 1
    import json as _j
    assert _j.loads((tmp_path / "ledger.json").read_text())["total"]["input_tokens"] == 7   # reuse is not billed
    g = api.Client("dev", "r/w", tmp_path / "r" / "w_trace.jsonl", max_tokens=5)
    g.create(dict(body, model="m2"), "t")
    import pytest
    with pytest.raises(api.CapReached):
        g.create(dict(body, model="m3"), "t")
