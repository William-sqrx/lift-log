"""Offline checks for scripts/export_dashboard.py: label expansion, runs with a recording
gap, the lift table for one video, and that a method with no files is "not run yet"."""

import importlib.util
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("export_dashboard", ROOT / "scripts" / "export_dashboard.py")
ed = importlib.util.module_from_spec(spec)
sys.modules["export_dashboard"] = ed
spec.loader.exec_module(ed)


def test_answer_to_labels_rounding_and_gaps():
    tl = [{"start": 0, "end": 2.5, "step": "Hooking"},
          {"start": 2.5, "end": 5, "step": "lifting"},
          {"start": 1, "end": 2, "step": "Positioning"},      # later segment overwrites
          {"start": 3, "end": 4, "step": "Flying"}]           # unknown step: skipped
    lab, uncovered, bad = ed.answer_to_labels(tl, 6)
    assert lab.tolist() == [1, 3, 1, 2, 2, 0]                 # second 5 uncovered -> Idling
    assert uncovered == 1 and bad == 1


def test_answer_to_labels_same_as_vlm_astra():
    pytest.importorskip("requests")
    spec2 = importlib.util.spec_from_file_location("vlm_astra_ref", ROOT / "scripts" / "vlm_astra.py")
    va = importlib.util.module_from_spec(spec2)
    spec2.loader.exec_module(va)
    rng = np.random.default_rng(0)
    for _ in range(50):
        tl = []
        for _ in range(rng.integers(1, 8)):
            s = float(rng.uniform(0, 90))
            tl.append({"start": round(s, 1), "end": round(s + float(rng.uniform(0, 30)), 1),
                       "step": ed.STEPS[int(rng.integers(0, 5))]})
        ours, u1, _ = ed.answer_to_labels(tl, 100)
        theirs, u2, _ = va.answer_to_labels({"timeline": tl}, 100)
        assert ours.tolist() == theirs.tolist() and u1 == u2


def test_step_runs_break_at_recording_gap():
    assert ed.step_runs([1, 2, 3, 5, 6], [0, 0, 1, 1, 1]) == [[0, 1, 2], [1, 3, 3], [1, 5, 6]]
    assert ed.recording_gaps([1, 2, 3, 5, 6]) == [[3, 5]]


def test_lift_table_d1_gpt_single():
    if not (ROOT / "results" / "vlm_astra" / "full" / "D1_answer.json").exists():
        pytest.skip("GPT-6.3 single-request answer for D1 not present")
    meth = [m for m in ed.methods({}) if m["key"] == "gpt_single"]
    v, _ = ed.export_video("D1", meth, {}, frames=None)
    m = v["methods"]["gpt_single"]
    assert m["status"] == "ok"
    assert round(m["scores"]["share_right"], 3) == 0.808
    assert (m["scores"]["found"], m["scores"]["true_lifts"]) == (3, 3)
    first = m["table"][0]
    assert (first["system"]["start"], first["system"]["end"]) == (907, 1860)
    assert (first["true"]["start"], first["true"]["end"]) == (855, 1861)
    assert first["diff"] == {"start": 52, "liftoff": -1, "end": -1, "length": -53}
    assert first["system"]["partly_seen"] is False
    assert [r["system"]["partly_seen"] for r in m["table"][1:]] == [True, True]
    assert v["true"]["matches_cycles_csv"] is True
    assert v["gaps"] == [[2126, 2214]]
    # summary row: the system's lifts and waiting time come from the same labels
    assert m["summary"]["lifts"] == 3 and m["summary"]["fully_seen"] == 1
    assert m["summary"]["typical_s"] == 954


def test_missing_method_is_not_run_yet():
    def nothing(vid, fid, cfg):
        return None
    meth = [{"key": "ghost", "name": "Ghost", "how": "", "caveat": "", "adapter": nothing}]
    v, _ = ed.export_video("E1", meth, {}, frames=None)
    assert v["methods"]["ghost"] == {"status": ed.NOT_RUN}
    assert ed.NOT_RUN == "not run yet"
    # a real adapter on a video it never ran on
    assert ed.adapter_gpt_single("B1", [], {}) is None
    det_gpt = [m for m in ed.methods({}) if m["key"] == "detector_gpt"][0]["adapter"]
    fid, _ = ed.data.load_actions("E1")
    assert det_gpt("E1", [int(f) for f in fid], {}) is None


def _staged(vid):
    fid, _ = ed.data.load_actions(vid)
    meth = [m for m in ed.methods({}) if m["key"] == "gpt_staged"][0]
    return meth["adapter"](vid, [int(f) for f in fid], {})


def test_staged_rows_follow_the_frozen_file():
    if not ed.FROZEN_GPT.exists():
        pytest.skip("no frozen file")
    e1 = _staged("E1")
    # the frozen settings, not the dropped few-shot variant (same videos, more recent name)
    assert e1["run"] == "dev_v4_ref_idle" and e1["role"] == "practice"
    c1 = _staged("C1")
    if c1 is not None:
        assert c1["run"].startswith("test_") and c1["role"] == "test"


def test_two_qualifying_runs_stop_the_export(tmp_path):
    want = {"a": 1}
    for name in ("dev_x", "dev_y"):
        (tmp_path / name).mkdir()
        (tmp_path / name / "E1_answer.json").write_text('{"cfg": {"a": 1}, "labels": []}')
    (tmp_path / "test_z").mkdir()
    (tmp_path / "test_z" / "E1_answer.json").write_text('{"cfg": {"a": 1}, "labels": []}')
    with pytest.raises(SystemExit):
        ed.frozen_run(tmp_path, "E1", want, True)
    assert ed.frozen_run(tmp_path, "E1", want, True, ["dev_y"])[0].name == "dev_y"
    assert ed.frozen_run(tmp_path, "E1", {"a": 2}, True) is None
    # test_ folders never stand for a practice video
    assert ed.frozen_run(tmp_path, "E1", want, True, ["test_z"]) is None


def test_lift_timed_right_rule():
    fid, true_lab = ed.data.load_actions("D1")
    fid = [int(f) for f in fid]
    true_recs = ed.find_cycles(fid, true_lab, "D1")
    res = ed.adapter_gpt_single("D1", fid, {})
    recs = ed.find_cycles(fid, res["labels"], "D1")
    checks, missed = ed.lift_checks(true_recs, recs)
    first = checks[recs[0]["cycle_index"]]
    assert (first["start"], first["end"]) == (52, -1)
    assert first["timed_right"] is (abs(52) <= 60 and abs(-1) <= 60)
    sc = ed.method_scores(true_lab, res["labels"], true_recs, recs)
    assert sc["timed_right"] == 1 and sc["timed_within_s"] == 60
    # a lift 61 s late is not timed right
    shifted = [dict(r, start_frame=r["start_frame"] + 61) for r in true_recs]
    c, _ = ed.lift_checks(true_recs, shifted)
    assert all(v["timed_right"] in (False, None) for v in c.values())


def test_detector_boxes_are_system_output_or_null():
    folders = ed._detector_folders()
    if not folders:
        pytest.skip("no detector run")
    details = __import__("json").loads((folders[0] / "details.json").read_text())
    vid = details["test_videos"][0]
    fid, _ = ed.data.load_actions(vid)
    boxes = ed.video_shapes(vid, [int(f) for f in fid])
    if boxes is None:
        pytest.skip("detector steps file not present")
    assert {"crane", "module"} <= set(boxes) and boxes["seen_in_training"] is False
    assert len(boxes["module"]) == len(fid)
    assert all(b is None or (len(b) == 4 and 0 <= b[0] <= 1) for b in boxes["module"])
    # a method without boxes exports none
    meth = [m for m in ed.methods({}) if m["key"] == "gpt_single"]
    v, _ = ed.export_video("E1", meth, {}, frames=None)
    assert "boxes" not in v["methods"]["gpt_single"]
    # E1 has no detector output today: no shapes are made up for it
    if not (ed.DISPLAY_DIR / "E1.csv").exists():
        assert "shapes" not in v


def test_video_settings_one_frame_per_second():
    s = ed.video_settings(1923)
    assert s["fps"] == ed.VIDEO_FPS and s["frames"] == 1923
    assert s["maxrate"] * (1923 / s["fps"]) / 8e6 <= ed.VIDEO_MAX_MB + 1e-6


def test_second_labeller_reference():
    h = ed.human_reference()
    assert h["windows"] == 9
    assert round(h["share_right"], 3) == 0.872
    # the field holds macro F1 and is named for it
    assert "balanced" not in h and 0 < h["macro_f1"] <= 1


def test_lift_first_rows_follow_their_frozen_file():
    fz = ed.r2_frozen()
    if fz is None:
        pytest.skip("no round 2 frozen file")
    def run(vid):
        fid, _ = ed.data.load_actions(vid)
        return ed.adapter_lift_first(vid, [int(f) for f in fid], {})
    for vid in fz["practice"]["videos"]:
        r = run(vid)
        if r is not None:
            assert r["role"] == "practice" and r["run"] == fz["practice"]["final_practice_run"].split("/")[-1]
    c2 = run("C2")
    if c2 is not None:
        assert c2["role"] == "test" and "test" in c2["run"]
    # sealed videos never get a row
    assert run("B1") is None


def test_round1_claude_row_needs_a_scored_run():
    meth = [m for m in ed.methods({}) if m["key"] == "claude_staged"][0]
    fid, _ = ed.data.load_actions("C1")
    r = meth["adapter"]("C1", [int(f) for f in fid], {})
    assert r is None or "check" in r


def _fid(vid):
    fid, _ = ed.data.load_actions(vid)
    return [int(f) for f in fid]


def test_round3_refuses_other_settings_and_unsealed_answers(tmp_path, monkeypatch):
    import json
    if not ed.R3_FROZEN.exists():
        pytest.skip("no round 3 freeze")
    fz = json.loads(ed.R3_FROZEN.read_text())
    b = fz["test"][0]
    good = ed.adapter_r3(b, _fid(b), {})
    assert good["role"] == "test" and "sealed" in good["role_label"]
    # settings that differ from the freeze stop the export
    bad = dict(fz, cfg="something else")
    p = tmp_path / "FROZEN_r3.json"
    p.write_text(json.dumps(bad))
    monkeypatch.setattr(ed, "R3_FROZEN", p)
    with pytest.raises(SystemExit):
        ed.adapter_r3(b, _fid(b), {})
    # an answer that is not the sealed one stops the export
    monkeypatch.setattr(ed, "R3_FROZEN", ed.RESULTS / "r3" / "FROZEN_r3.json")
    seal = json.loads(ed.R3_SEALED.read_text())
    for f in seal["files"].values():
        f["sha256"] = "0" * 64
    s = tmp_path / "B_SEALED.json"
    s.write_text(json.dumps(seal))
    monkeypatch.setattr(ed, "R3_SEALED", s)
    with pytest.raises(SystemExit):
        ed.adapter_r3(b, _fid(b), {})


def test_round3_practice_label_names_detector_training():
    if not ed.R3_FROZEN.exists():
        pytest.skip("no round 3 freeze")
    r = ed.adapter_r3("E1", _fid("E1"), {})
    assert r["role"] == "practice" and "tuned on this video" in r["role_note"]
    if ed._saw_in_training("E1").startswith("partly"):
        assert "also trained" in r["role_note"]


def test_after_exam_row_is_always_labelled_and_never_opens():
    if not ed.R4_RUN.is_dir():
        pytest.skip("no round 4 run")
    for p in ed.R4_RUN.glob("*_answer.json"):
        vid = p.name.split("_")[0]
        r = ed.adapter_r4(vid, _fid(vid), {})
        assert r["role"] == "after_exam" and r["role_label"] == "after the exam, not a test"
    # the fallback opening view never picks it either
    meth = ed.methods({})
    v, _ = ed.export_video("B2", meth, {}, frames=None)
    v["methods"]["detector_claude_reader"] = {"status": ed.NOT_RUN}
    v["methods"]["final_exam"] = {"status": ed.NOT_RUN}
    vid, key, _, _ = ed.default_view({"B2": v}, meth)
    assert key != "detector_claude_reader_after_exam"


def test_opening_view_is_fixed_not_ranked_by_score():
    meth = ed.methods({})
    videos = {}
    for vid in ("B1", "B2"):
        videos[vid], _ = ed.export_video(vid, meth, {}, frames=None)
    vid, key, why, note = ed.default_view(videos, meth)
    assert (vid, key) == ed.DEFAULT_VIEW == ("B2", "detector_claude_reader")
    # a better score elsewhere does not move it
    e = videos["B1"]["methods"]["final_exam"]
    e["scores"] = dict(e["scores"], timed_right=99, found=99, extra=0)
    assert ed.default_view(videos, meth)[:2] == ("B2", "detector_claude_reader")
    b1 = videos["B1"]["methods"]["detector_claude_reader"]["scores"]
    if b1["found"] == 0:
        assert "B1" in note and str(b1["true_lifts"]) in note


def test_final_exam_uses_its_own_lift_log():
    if not (ed.EXAM_DIR / "lift_log_offline.csv").exists():
        pytest.skip("no exam outputs")
    meth = [m for m in ed.methods({}) if m["key"] == "final_exam"]
    for vid in ("B1", "B2"):
        r = ed.adapter_exam(vid, _fid(vid), {})
        v, checks = ed.export_video(vid, meth, {}, frames=None)
        s = v["methods"]["final_exam"]["scores"]
        f, matched, extra, timed = r["lift_check"]
        assert (s["found"], s["extra"], s["timed_right"]) == (matched, extra, timed)
        assert abs(s["share_right"] - r["check"][1]) < 5e-5   # the csv keeps 4 decimals


def test_current_reader_recomputed_labelled_and_tied_to_its_seal(tmp_path, monkeypatch):
    import json
    if not ed.R8_SCORED.exists():
        pytest.skip("no round 8 score")
    meth = [m for m in ed.methods({}) if m["key"] == "claude_reader_current"]
    sealed = json.loads(ed.R8_SEALED.read_text())
    tot = [0, 0, 0]
    for vid in sealed["answer_sha256"]:
        r = ed.adapter_r8(vid, _fid(vid), {})
        v, _ = ed.export_video(vid, meth, {}, frames=None)
        e = v["methods"]["claude_reader_current"]
        s = e["scores"]
        assert (s["found"], s["extra"], s["timed_right"]) == r["lift_check"][1:]
        assert e["checked_against"]["same"]
        assert e["role"] == "after_exam" and e["role_label"] == "after the fact, not a test"
        # the steps are the sharp reading's, the lifts are round 8's own: same starts and ends
        lab = ed.labels_from_answer(json.loads((ed.R8_DIR / "answers" / f"{vid}_answer.json").read_text()), len(_fid(vid)))
        assert [(L["start"], L["end"]) for L in e["lifts"]] == [
            (c["start_frame"], c["end_frame"]) for c in ed.find_cycles(_fid(vid), lab, vid)]
        steps = json.loads((ed.ST_SEALED.parent / "answers" / f"{vid}_steps.json").read_text())["labels"]
        assert r["labels"].tolist() == steps
        at = dict(zip(_fid(vid), steps))
        for L in e["lifts"]:                       # seconds per step and lift-off follow the steps shown
            inside = [at[f] for f in range(L["start"], L["end"] + 1) if f in at]
            assert L["split"] == [inside.count(k) for k in range(5)]
            assert L["liftoff"] is None or at[L["liftoff"]] == 2
        tot = [a + b for a, b in zip(tot, (s["timed_right"], s["found"], s["extra"]))]
    assert tot == [26, 39, 1]
    sealed["answer_sha256"]["B2"] = "0" * 64
    p = tmp_path / "SEALED_r8.json"
    p.write_text(json.dumps(sealed))
    monkeypatch.setattr(ed, "R8_SEALED", p)
    with pytest.raises(SystemExit):
        ed.adapter_r8("B2", _fid("B2"), {})
    monkeypatch.undo()
    st = json.loads(ed.ST_SEALED.read_text())
    st["answer_sha256"]["B2"] = "0" * 64
    (tmp_path / "SEALED.json").write_text(json.dumps(st))
    (tmp_path / "answers").symlink_to(ed.ST_SEALED.parent / "answers")
    monkeypatch.setattr(ed, "ST_SEALED", tmp_path / "SEALED.json")
    monkeypatch.setattr(ed, "_rel", str)
    with pytest.raises(SystemExit):
        ed.adapter_r8("B2", _fid("B2"), {})


def test_liftoff_is_the_first_lifting_second_of_the_lift():
    recs = [{"start_frame": 2, "end_frame": 6}, {"start_frame": 7, "end_frame": 9}]
    out = ed.add_liftoff(recs, range(1, 10), [2, 1, 1, 2, 2, 4, 1, 3, 4])
    assert [r["liftoff_frame"] for r in out] == [4, None]      # Lifting at second 1 belongs to no lift
    assert "liftoff_frame" not in recs[0]


def test_version_before_recomputed_labelled_and_tied_to_its_freeze(tmp_path, monkeypatch):
    import json
    if not ed.R7_FROZEN.exists():
        pytest.skip("no round 7 run")
    meth = [m for m in ed.methods({}) if m["key"] == "claude_reader_round7"]
    for vid in json.loads(ed.R7_FROZEN.read_text())["runs"]:
        r = ed.adapter_r7(vid, _fid(vid), {})
        v, _ = ed.export_video(vid, meth, {}, frames=None)
        e = v["methods"]["claude_reader_round7"]
        s = e["scores"]
        assert (s["found"], s["extra"], s["timed_right"]) == r["lift_check"][1:]
        assert e["checked_against"]["same"]
        assert e["role"] == "after_exam" and e["role_label"] == "after the fact, not a test"
        assert e["role_note"].startswith("After the fact, not a test")
    fz = json.loads(ed.R7_FROZEN.read_text())
    fz["input_sha256"]["B2"] = "0" * 64
    p = tmp_path / "FROZEN_r7.json"
    p.write_text(json.dumps(fz))
    monkeypatch.setattr(ed, "R7_FROZEN", p)
    with pytest.raises(SystemExit):
        ed.adapter_r7("B2", _fid("B2"), {})


def test_method_order_current_before_superseded():
    k = [m["key"] for m in ed.methods({})]
    assert k[:3] == ["detector_claude_reader", "claude_reader_current", "final_exam"]
    assert min(k.index(x) for x in ("claude_lift_first", "detector_claude_reader_after_exam", "claude_reader_round7")) > 2
