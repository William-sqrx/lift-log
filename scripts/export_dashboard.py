"""Export the data behind the dashboard (dashboard/index.html and details.html).

    python3 -I scripts/export_dashboard.py              data + missing videos
    python3 -I scripts/export_dashboard.py --no-video   data only
    python3 -I scripts/export_dashboard.py --check-video  frame mapping check

Every number the page shows is computed here from files that already exist:
  * truth: data/bundle/annotations/action/<video>.csv (frame_id, activity 0..4); lifts
    from liftlog.cycles.find_cycles (checked against data/bundle/metadata/cycles.csv);
  * one adapter per method (below); a method whose files are missing for a video is
    exported as "not run yet", never as zero;
  * references: "always guess Positioning" (computed per video) and "a second human
    labeller" (data/bundle/validation/activity_reannotation.csv against the truth).
Scores use the project's own scoring code (liftlog.evaluate), so they match the
results/*/scores files; the exporter re-checks that and prints the comparison.

Output (plain JS files, so the page works from file:// without a server):
  dashboard/data/index.js        list of videos and methods, references, credits
  dashboard/data/<video>.js      one video: steps, lifts, lift table, scores, boxes
  dashboard/video/<video>.mp4    silent replay video: source frame k (k-th second in
                                 sorted frame order) = video frame k, at VIDEO_FPS, so
                                 video second index = floor(currentTime * VIDEO_FPS)

Video seconds: the frames of a video are indexed by position in the sorted frame list
(frame ids can jump, e.g. the D1 recording gap). Times on the page are recording time,
frame_id - 1 seconds, so a gap shows as a gap.

Read-only use of the bundle: CSV/JSON only, nothing under data/bundle/tools is run.
"""

import argparse
import csv
import json
import math
import os
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from liftlog import STEPS, data  # noqa: E402
from liftlog.cycles import find_cycles, fully_observed  # noqa: E402
from liftlog.evaluate import cycle_scores, frame_scores, match_cycles  # noqa: E402
from liftlog.stepscore import step_scores  # noqa: E402

NOT_RUN = "not run yet"
POSITIONING = STEPS.index("Positioning")
LIFTING = STEPS.index("Lifting")
RESULTS = ROOT / "results"
DASH = ROOT / "dashboard"
VIDEO_ORDER = ["E1", "D1"]                   # shown first in the picker
DEFAULT_VIEW = ("B2", "detector_claude_reader")   # fixed choice: the sealed test run on site B

# Replay videos: one source frame (one recorded second) = one video frame
VIDEO_FPS = 30                               # playbackRate 1 = 30x real time
VIDEO_W, VIDEO_H = 1280, 720
VIDEO_CRF = 27
VIDEO_MAX_MB = 28                            # bitrate cap so each file stays under ~30 MB
FFMPEG = "ffmpeg"


# ---------------------------------------------------------------- label helpers

STEP_ID = {s.lower(): i for i, s in enumerate(STEPS)}


def answer_to_labels(timeline, n):
    """Per-second step ids from a list of {start, end, step} in video seconds.

    Same rule as answer_to_labels in scripts/vlm_astra.py (copied so the exporter does
    not import a script that talks to the network): a segment covers the seconds
    ceil(start) .. ceil(end) - 1, later segments overwrite earlier ones, and seconds no
    segment covers are counted and scored as Idling. Returns (labels, uncovered, bad)."""
    lab = np.full(n, -1, dtype=int)
    bad = 0
    for seg in timeline or []:
        try:
            s, e = float(seg["start"]), float(seg["end"])
            k = STEP_ID[str(seg["step"]).strip().lower()]
        except (KeyError, TypeError, ValueError):
            bad += 1
            continue
        a, b = max(0, int(np.ceil(s - 1e-9))), min(n, int(np.ceil(e - 1e-9)))
        if b > a:
            lab[a:b] = k
    uncovered = int((lab < 0).sum())
    lab[lab < 0] = 0
    return lab, uncovered, bad


def step_runs(frame_ids, labels):
    """Runs of one step as [step, first_frame_id, last_frame_id]; a run also ends at a
    frame-id jump, so recording gaps stay visible."""
    out = []
    for i, (f, k) in enumerate(zip(frame_ids, labels)):
        f, k = int(f), int(k)
        if out and out[-1][0] == k and out[-1][2] == f - 1:
            out[-1][2] = f
        else:
            out.append([k, f, f])
    return out


def recording_gaps(frame_ids):
    """[[last_frame_before, first_frame_after], ...] where frame ids jump."""
    return [[int(a), int(b)] for a, b in zip(frame_ids[:-1], frame_ids[1:]) if b != a + 1]


# ---------------------------------------------------------------- method adapters
# Each adapter answers for one video: None when the method has no files for it (the
# page then says "not run yet"), else {"labels", "sources", "check"}. "check" names a
# score file written by the method itself; the exporter compares its own accuracy to it.

def adapter_gpt_single(vid, fid, cfg):
    """WIRED. results/vlm_astra/full/<video>_answer.json, parsed.timeline (video seconds)."""
    d = RESULTS / "vlm_astra" / "full"
    p = d / f"{vid}_answer.json"
    if not p.exists():
        return None
    ans = json.loads(p.read_text())
    parsed = ans.get("parsed")
    if not parsed or not parsed.get("timeline"):
        return None
    lab, uncovered, bad = answer_to_labels(parsed["timeline"], len(fid))
    out = {"labels": lab, "sources": [str(p.relative_to(ROOT))],
           "notes": {"uncovered_seconds": uncovered, "unreadable_segments": bad}}
    s = d / f"{vid}_scores.json"
    if s.exists():
        out["check"] = (str(s.relative_to(ROOT)), json.loads(s.read_text())["steps"]["accuracy"])
    return out


# The frozen staged method. FROZEN_gpt_only.json holds the settings ("cfg") the method was
# frozen with; its "chosen_from" says they were chosen on E1 and D1 only, so those two are
# practice videos and every other video is a test video. A run stands for the method on a
# video only if its <video>_answer.json carries exactly those settings, and (for the GPT
# folders, which are named dev_* / test_*) only if the folder's phase fits the video. Nothing
# is chosen by "newest folder", so a new run cannot change what a row shows without the
# exporter saying so; two qualifying runs for one video stop the export (pin with --pin).
GPT_ONLY = RESULTS / "gpt_only"
CLAUDE_RES = RESULTS / "claude_insession"
FROZEN_GPT = GPT_ONLY / "FROZEN_gpt_only.json"
FROZEN_DETGPT = GPT_ONLY / "FROZEN_detector_gpt.json"
PRACTICE_VIDEOS = ("E1", "D1")
TIMED_WITHIN_S = 60                           # rule fixed 20 Dec 00:15: start and end within 60 s


def frozen_cfg(kind):
    """Settings a run must carry: 'reader' = FROZEN_gpt_only.json cfg; 'detector' = the same
    plus FROZEN_detector_gpt.json cfg_overrides. None when the frozen file is missing."""
    if not FROZEN_GPT.exists():
        return None
    cfg = json.loads(FROZEN_GPT.read_text())["cfg"]
    if kind == "detector":
        if not FROZEN_DETGPT.exists():
            return None
        cfg = dict(cfg, **json.loads(FROZEN_DETGPT.read_text())["cfg_overrides"])
    return cfg


def video_role(vid):
    return "practice" if vid in PRACTICE_VIDEOS else "test"


def frozen_run(root, vid, want, phase_names, pinned=None):
    """(folder, answer) of the one run under `root` that answers `vid` with settings `want`."""
    if want is None or not root.is_dir():
        return None
    hits = []
    for d in sorted(x for x in root.iterdir() if x.is_dir()):
        p = d / f"{vid}_answer.json"
        if not p.is_file() or (pinned and d.name not in pinned):
            continue
        if phase_names and not d.name.startswith("dev_" if video_role(vid) == "practice" else "test_"):
            continue
        ans = json.loads(p.read_text())
        if ans.get("cfg") == want:
            hits.append((d, ans))
    if len(hits) > 1:
        raise SystemExit(f"{vid}: several runs under {root} carry the frozen "
                         f"settings ({', '.join(d.name for d, _ in hits)}); pin one with --pin")
    return hits[0] if hits else None


def labels_from_answer(ans, n):
    """'labels' (one step id per video second, what the method itself scores), else
    'timeline' with the rule of answer_to_labels."""
    if isinstance(ans.get("labels"), list) and len(ans["labels"]) == n:
        return np.asarray(ans["labels"], int)
    if ans.get("timeline"):
        return answer_to_labels(ans["timeline"], n)[0]
    return None


ROLE_NOTE = {
    "practice": "Practice run: the settings were chosen on this video, so the method has seen "
                "its answers indirectly.",
    "test": "Test run: settings frozen before this site was run; one run, kept as it came out.",
}


def make_adapter_frozen(root, kind, phase_names, pin_key, need_scores=False):
    """WIRED. One row of the frozen staged method: GPT-6.3 or Claude reading the pictures,
    with or without the detector's boxes. results/<root>/<run>/<video>_answer.json."""
    def adapter(vid, fid, cfg):
        hit = frozen_run(root, vid, frozen_cfg(kind), phase_names, (cfg.get("pin") or {}).get(pin_key))
        if hit is None:
            return None
        run, ans = hit
        lab = labels_from_answer(ans, len(fid))
        if lab is None:
            return None
        p = run / f"{vid}_answer.json"
        if need_scores and not (run / f"{vid}_scores.json").exists():
            return None                 # never completed and scored: "not run yet"
        out = {"labels": lab, "sources": [str(p.relative_to(ROOT))], "run": run.name,
               "role": video_role(vid)}
        sc = run / f"{vid}_scores.json"
        if sc.exists():
            out["check"] = (str(sc.relative_to(ROOT)), json.loads(sc.read_text())["steps"]["accuracy"])
        return out
    return adapter


def _detector_folders():
    return sorted(d for d in RESULTS.glob("detector_fold_*") if (d / "details.json").exists())


def make_adapter_detector(folder):
    """WIRED. results/detector_fold_<name>/details.json (which videos were held out) and
    the per-second steps the same run saved in runs/detector_fold_<name>_steps.npz under
    'offline/<video>' (the run's primary output: tree with measured box noise, cleaned
    with the order-of-work rule). Pooled accuracy is checked against summary.csv.
    The same file holds the detector's own boxes ('boxes/<video>/crane|module', best box
    per second above the validation threshold, normalised cx, cy, w, h): system output,
    not the dataset's boxes."""
    steps_path = ROOT / "runs" / f"{folder.name}_steps.npz"

    def adapter(vid, fid, cfg):
        details = json.loads((folder / "details.json").read_text())
        if vid not in details.get("test_videos", []) or not steps_path.exists():
            return None
        with np.load(steps_path, allow_pickle=False) as z:
            key = f"offline/{vid}"
            if key not in z.files:
                return None
            lab = np.asarray(z[key], int)
            boxes = {}
            for obj in ("crane", "module"):
                k = f"boxes/{vid}/{obj}"
                if k in z.files:
                    boxes[obj] = np.asarray(z[k], float)
        if len(lab) != len(fid):
            return None
        return {"labels": lab, "boxes": boxes, "sources": [str(steps_path.relative_to(ROOT)),
                                           str((folder / "details.json").relative_to(ROOT))],
                "pooled_check": (str((folder / "summary.csv").relative_to(ROOT)), details["test_videos"])}
    return adapter


def adapter_site_a_zoom(vid, fid, cfg):
    """WAITING. Site A full-size two-stage detector (scripts/site_a.py, STATUS: running).
    No result files yet; wire it like make_adapter_detector once they exist."""
    return None


# Round 2, "lift first" (results/r2/FROZEN_r2*.json, newest frozen_at wins). The frozen file
# names the practice videos and the final practice run; its "tests" list names the test
# videos, whose runs are folders under results/r2_claude/ with "test" in the name. A run
# counts only if its answer carries exactly the frozen settings.
R2_DIR = RESULTS / "r2"
R2_RES = RESULTS / "r2_claude"


def r2_frozen():
    files = sorted(R2_DIR.glob("FROZEN_r2*.json")) if R2_DIR.is_dir() else []
    fz = [json.loads(p.read_text()) for p in files]
    return max(fz, key=lambda d: d.get("frozen_at", "")) if fz else None


def adapter_lift_first(vid, fid, cfg):
    """WIRED. Round 2 reader ("VLM reader, lift first")."""
    import re
    fz = r2_frozen()
    if fz is None:
        return None
    practice = fz.get("practice", {}).get("videos", [])
    tests = {v for t in fz.get("tests", []) for v in re.findall(r"\b([A-E]\d)\b", t)}
    if vid in practice:
        role, runs = "practice", [ROOT / fz["practice"]["final_practice_run"]]
    elif vid in tests:
        role, runs = "test", [d for d in sorted(R2_RES.glob("*")) if d.is_dir() and "test" in d.name]
    else:
        return None
    hits = []
    for d in runs:
        p = d / f"{vid}_answer.json"
        if p.is_file():
            ans = json.loads(p.read_text())
            if ans.get("cfg") == fz["cfg"]:
                hits.append((d, ans))
    if len(hits) > 1:
        raise SystemExit(f"{vid}: several round 2 runs carry the frozen settings: {[d.name for d, _ in hits]}")
    if not hits:
        return None
    run, ans = hits[0]
    lab = labels_from_answer(ans, len(fid))
    if lab is None:
        return None
    out = {"labels": lab, "sources": [str((run / f"{vid}_answer.json").relative_to(ROOT))], "run": run.name, "role": role}
    sc = run / f"{vid}_scores.json"
    if sc.exists():
        out["check"] = (str(sc.relative_to(ROOT)), json.loads(sc.read_text())["steps"]["accuracy"])
    return out


# Round 3, "Detector + VLM reader": frozen in results/r3/FROZEN_r3.json; the site B answers
# were sealed (SHA-256) in results/r3/B_SEALED.json before scoring. Test videos come from
# results/r3_claude/r3_final/, practice videos from the freeze's final_practice_run.
R3_FROZEN = RESULTS / "r3" / "FROZEN_r3.json"
R3_SEALED = RESULTS / "r3" / "B_SEALED.json"
R3_TEST_RUN = RESULTS / "r3_claude" / "r3_final"
R4_RUN = RESULTS / "r4_claude" / "r4_after_exam"
EXAM_DIR = RESULTS / "final_frozen" / "exam_B"


def _rel(path):
    try:
        return str(path.relative_to(ROOT))
    except ValueError:
        return str(path)


def _hhmm(stamp):
    return str(stamp)[11:16]


def _sha256(path):
    import hashlib
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _saw_in_training(vid):
    p = DISPLAY_DIR / "_sources.json"
    meta = json.loads(p.read_text()).get(vid, {}) if p.exists() else {}
    return str(meta.get("saw_this_site_in_training", "")).strip().lower()


def _answer_result(run, vid, fid):
    p = run / f"{vid}_answer.json"
    if not p.is_file():
        return None, None
    ans = json.loads(p.read_text())
    lab = labels_from_answer(ans, len(fid))
    if lab is None:
        return None, None
    out = {"labels": lab, "sources": [str(p.relative_to(ROOT))], "run": run.name}
    sc = run / f"{vid}_scores.json"
    if sc.exists():
        out["check"] = (str(sc.relative_to(ROOT)), json.loads(sc.read_text())["steps"]["accuracy"])
    return out, ans


def adapter_r3(vid, fid, cfg):
    """WIRED. Round 3 ("Detector + VLM reader"). Refuses (SystemExit) a run whose settings
    differ from the freeze, and a sealed answer whose SHA-256 differs from the seal."""
    if not R3_FROZEN.exists():
        return None
    fz = json.loads(R3_FROZEN.read_text())
    if vid in fz.get("test", []):
        run = R3_TEST_RUN
    elif vid in fz.get("practice", []):
        run = ROOT / fz["final_practice_run"]
    else:
        return None
    out, ans = _answer_result(run, vid, fid)
    if out is None:
        return None
    if ans.get("cfg") != fz["cfg"]:
        raise SystemExit(f"{_rel(run)}/{vid}_answer.json: settings differ from {_rel(R3_FROZEN)}")
    if vid in fz["test"]:
        seal = json.loads(R3_SEALED.read_text())
        rel = out["sources"][0]
        if seal["files"].get(rel, {}).get("sha256") != _sha256(ROOT / rel):
            raise SystemExit(f"{rel}: not the answer sealed in {_rel(R3_SEALED)}")
        out["sources"].append(_rel(R3_SEALED))
        out.update(role="test", role_label="test run, sealed before scoring, one run",
                   role_note=f"Test run: settings frozen at {_hhmm(fz['frozen_at'])}, before site B was run; "
                             f"the answers were sealed at {_hhmm(seal['sealed_at_local'])}, before they were "
                             "scored. One run, kept as it came out.")
    else:
        note = "Practice run: the method was tuned on this video."
        if _saw_in_training(vid).startswith("partly") or _saw_in_training(vid).startswith("yes"):
            note += " The detector that gave the hints had also trained on frames of this video."
        out.update(role="practice", role_label="practice run", role_note=note)
    out["sources"].append(_rel(R3_FROZEN))
    return out


R4_NOTE = ("After the exam, not a test: round 3's saved answers replayed with two start rules "
           "added after the site B scores were seen; all eight videos had been seen by then.")


def adapter_r4(vid, fid, cfg):
    """WIRED. Round 4, fixed after the exam: every video carries the after-the-exam label."""
    out, ans = _answer_result(R4_RUN, vid, fid)
    if out is None:
        return None
    cfgs = {json.dumps(json.loads((p).read_text()).get("cfg"), sort_keys=True) for p in R4_RUN.glob("*_answer.json")}
    if len(cfgs) != 1:
        raise SystemExit(f"{R4_RUN.relative_to(ROOT)}: the videos were run with different settings")
    out.update(role="after_exam", role_label="after the exam, not a test", role_note=R4_NOTE)
    return out


# Round 8, the reader's current version: the start is the later of "the lifting frame has settled
# over the module" and "a worker is at the module".
R8_DIR = RESULTS / "r8"
R8_SEALED = R8_DIR / "SEALED_r8.json"
R8_SCORED = R8_DIR / "SCORED_ONCE_r8.json"
# The sharp reading on top of round 8: the steps, read again from uncut camera pixels. It gives
# the steps; round 8 gives the lifts, which the reading may not move.
ST_SEALED = RESULTS / "sharp" / "SEALED.json"
STEP_SCORES = RESULTS / "step_scores.json"         # scripts/step_scores.py


def resplit(recs, fid, labels):
    """Copies of the lift records with the seconds per step counted again from `labels`."""
    fid, labels = np.asarray(fid), np.asarray(labels, int)
    out = []
    for r in recs:
        inside = labels[(fid >= r["start_frame"]) & (fid <= r["end_frame"])]
        out.append(dict(r, **{f"{s.lower()}_s": int((inside == k).sum()) for k, s in enumerate(STEPS)}))
    return out


def adapter_r8(vid, fid, cfg):
    """WIRED. Lifts from results/r8/answers/<video>_answer.json, steps from
    results/sharp/answers/<video>_steps.json. Refuses (SystemExit) an answer that is not the one
    hashed in its seal, or whose label is not the sealed one."""
    p = R8_DIR / "answers" / f"{vid}_answer.json"
    if not (R8_SEALED.exists() and R8_SCORED.exists() and p.exists()):
        return None
    sealed, ans = json.loads(R8_SEALED.read_text()), json.loads(p.read_text())
    if _sha256(p) != sealed["answer_sha256"].get(vid):
        raise SystemExit(f"{_rel(p)}: not the answer hashed in {_rel(R8_SEALED)}")
    if ans.get("label") != sealed["label"]:
        raise SystemExit(f"{_rel(p)}: label differs from {_rel(R8_SEALED)}")
    lab = labels_from_answer(ans, len(fid))
    if lab is None:
        return None
    own = next(r for r in json.loads(R8_SCORED.read_text())["rounds"]["round 8"]["per_video"] if r["video"] == vid)
    note = sealed["label"][0].upper() + sealed["label"][1:] + "."
    q = ST_SEALED.parent / "answers" / f"{vid}_steps.json"
    if _sha256(q) != json.loads(ST_SEALED.read_text())["answer_sha256"].get(vid):
        raise SystemExit(f"{_rel(q)}: not the answer hashed in {_rel(ST_SEALED)}")
    steps = np.asarray(json.loads(q.read_text())["labels"], int)
    if len(steps) != len(fid):
        raise SystemExit(f"{_rel(q)}: {len(steps)} steps for {len(fid)} seconds")
    share = json.loads(STEP_SCORES.read_text())["per_video"][vid]["share_right"]
    return {"labels": steps, "records": resplit(find_cycles(list(fid), lab, vid), fid, steps),
            "sources": [_rel(p), _rel(R8_SEALED), _rel(R8_SCORED), _rel(q), _rel(ST_SEALED)], "run": R8_DIR.name,
            "role": "after_exam", "role_label": "after the fact, not a test", "role_note": note,
            "check": (_rel(STEP_SCORES), share),
            "lift_check": (_rel(R8_SCORED), own["found"], own["invented"], own["timed_right"])}


# Round 7, the version before: one offline rule on round 6's saved answers.
R7_DIR = RESULTS / "r7"
R7_FROZEN = R7_DIR / "FROZEN_r7.json"
R6_RES = RESULTS / "r6_claude"


def adapter_r7(vid, fid, cfg):
    """WIRED. results/r7/<video>_rule.json. Refuses (SystemExit) a file whose label is not the
    frozen one, or whose round 6 input answer is not the one hashed in the freeze."""
    p = R7_DIR / f"{vid}_rule.json"
    if not R7_FROZEN.exists() or not p.exists():
        return None
    fz, ans = json.loads(R7_FROZEN.read_text()), json.loads(p.read_text())
    src = R6_RES / fz["runs"].get(vid, "") / f"{vid}_answer.json"
    if ans.get("label") != fz["label"] or ans.get("mode") != "rule":
        raise SystemExit(f"{_rel(p)}: label or mode differs from {_rel(R7_FROZEN)}")
    if not src.is_file() or _sha256(src) != fz["input_sha256"].get(vid):
        raise SystemExit(f"{_rel(src)}: not the answer hashed in {_rel(R7_FROZEN)}")
    lab = labels_from_answer(ans, len(fid))
    if lab is None:
        return None
    note = fz["label"][0].upper() + fz["label"][1:] + "."
    return {"labels": lab, "sources": [_rel(p), _rel(R7_FROZEN)], "run": R7_DIR.name,
            "role": "after_exam", "role_label": "after the fact, not a test", "role_note": note,
            "check": (_rel(p), ans["step_accuracy"]),
            "lift_check": (_rel(p), ans["found"], ans["invented"], ans["timed_right"])}


EXAM_NOTE = ("Final exam, one run: the detector used here never saw site B's pictures, but earlier "
             "versions of the rules were scored on site B, so site B is not an untouched test for the rules.")


def adapter_exam(vid, fid, cfg):
    """WIRED. The trained pipeline's one frozen run on site B (offline cleaner):
    results/final_frozen/exam_B/steps_offline.npz, checked against per_video.csv."""
    npz = EXAM_DIR / "steps_offline.npz"
    if not npz.exists():
        return None
    with np.load(npz, allow_pickle=False) as z:
        if vid not in z.files:
            return None
        lab = np.asarray(z[vid], int)
    if len(lab) != len(fid):
        return None
    # The pipeline's lifts are its own lift log: the lift rule on these steps, then lifts with
    # no new pick-up merged into the one before (track.merge_without_new_load). Use that log.
    log = EXAM_DIR / "lift_log_offline.csv"
    ints = ("cycle_index", "start_frame", "end_frame", "duration_s", "hooking_s", "lifting_s",
            "positioning_s", "returning_s", "idling_s")
    recs = []
    for r in csv.DictReader(open(log, newline="")):
        if r["video_id"] == vid:
            recs.append({k: (int(v) if k in ints else (v == "True") if v in ("True", "False") else v)
                         for k, v in r.items()})
    out = {"labels": lab, "records": recs, "sources": [str(npz.relative_to(ROOT)), str(log.relative_to(ROOT))],
           "run": EXAM_DIR.name, "role": "test", "role_label": "final exam, one run", "role_note": EXAM_NOTE}
    pv = EXAM_DIR / "per_video.csv"
    for r in csv.DictReader(open(pv, newline="")) if pv.exists() else []:
        if r["test_site"] == vid and r["smoothing"] == "offline":
            out["check"] = (str(pv.relative_to(ROOT)), float(r["accuracy"]))
            out["lift_check"] = (str(pv.relative_to(ROOT)), int(r["matched"]), int(r["extra_pred"]),
                                 int(r["timed_right"]))
    return out


DETECTOR_ROWS = {   # feature set -> plain name and what to say about it
    "v3": ("Trained detector + rules", ""),
    "v4_960": ("Trained detector + rules, with picture-change clues",
               " Not the chosen version: on the practice sites the clues did not help."),
}
DETECTOR_HOW = ("A box detector trained on the other sites finds the crane and the module; a small "
                "decision tree turns the boxes into steps.")
DETECTOR_CAVEAT = ("Site {site} pictures were never used to train the detector, but the tree's inputs "
                   "were changed twice after site {site} was first scored, so site {site} is practice "
                   "for it, not a clean test. Frames reduced before detection; one training run.")
STAGED_HOW = ("Several smaller questions about the pictures: first a rough step every few seconds, "
              "then a close look at each change of step. Settings frozen on the practice videos.")


def methods(cfg):
    m = [
        # the exam run, the current version, the trained pipeline's exam; then earlier versions
        {"key": "detector_claude_reader", "name": "Detector + VLM reader",
         "how": "Finds the lifts first, then pins each lift's start and end, with a hint from the trained "
                "detector for where each lift starts: the last second the crane box was still moving "
                "before lift-off. Claude agents in a working session read the pictures.",
         "caveat": "", "adapter": adapter_r3},
        {"key": "claude_reader_current", "name": "VLM reader",
         "how": "Finds the lifts first. A lift starts when the lifting frame has settled over the module "
                "and workers are at it, whichever comes later, and never before the previous lift has "
                "ended. Long stretches without a lift are looked at again in close-up. Claude agents in "
                "a working session read the pictures. No detector is used for the timing. A last, closer "
                "look sets when one step changes to the next; it may not move a lift's start or end, so "
                "the steps and the lifts can disagree.",
         "caveat": "", "adapter": adapter_r8},
        {"key": "final_exam", "name": "Trained detector + rules, final exam",
         "how": DETECTOR_HOW + " The frozen final version, run once on site B.",
         "caveat": "", "adapter": adapter_exam},
        {"key": "detector_claude_reader_after_exam", "name": "Detector + VLM reader, fixed after the exam",
         "how": "The same saved answers as Detector + VLM reader, replayed with two start rules "
                "added after the site B scores were seen. No new picture reads.",
         "caveat": "", "adapter": adapter_r4},
        {"key": "claude_reader_round7", "name": "VLM reader, lift starts when a worker climbs on",
         "how": "Like the \"VLM reader\" row, but the start is when a worker gets on the module, wherever "
                "the lifting frame is, and there is no second look at stretches without a lift. A general "
                "person detector, not trained on these sites, only suggested which seconds to look at first.",
         "caveat": "", "adapter": adapter_r7},
        {"key": "claude_lift_first", "name": "VLM reader, lift first",
         "how": "Finds the lifts first, then pins each lift's start and end; a lift ends only when "
                "the hook comes free. The pictures were read by Claude agents in a working session.",
         "caveat": "", "adapter": adapter_lift_first},
        {"key": "gpt_single", "name": "GPT-6.3, one request",
         "how": "The model was given the whole video (original frames) in one conversation "
                "and wrote down the step for each stretch of time.",
         "caveat": "One run per video.", "adapter": adapter_gpt_single},
        {"key": "gpt_staged", "name": "GPT-6.3, staged", "how": STAGED_HOW, "caveat": "",
         "adapter": make_adapter_frozen(GPT_ONLY, "reader", True, "gpt_staged")},
        {"key": "claude_staged", "name": "VLM, read in-session",
         "how": STAGED_HOW + " Same method and questions as GPT-6.3, staged; Claude agents of a "
                "working session read the pictures instead of GPT-6.3.", "caveat": "",
         "adapter": make_adapter_frozen(CLAUDE_RES, "reader", False, "claude_staged", need_scores=True)},
    ]
    for f in _detector_folders():
        details = json.loads((f / "details.json").read_text())
        fs = details.get("settings", {}).get("feature_set")
        if fs not in DETECTOR_ROWS:
            print(f"  skipped {f.name}: feature set {fs} has no plain name in DETECTOR_ROWS")
            continue
        name, extra = DETECTOR_ROWS[fs]
        m.append({"key": "detector_" + f.name[len("detector_fold_"):], "name": name, "how": DETECTOR_HOW,
                  "caveat": DETECTOR_CAVEAT.format(site=details.get("test_site", "?")) + extra,
                  "adapter": make_adapter_detector(f)})
    m.append({"key": "detector_gpt", "name": "Trained detector + GPT-6.3",
              "how": "GPT-6.3, staged, also shown the detector's boxes.",
              "caveat": "Settings frozen without a practice check, and its instructions describe "
                        "detector mistakes that were found by scoring site C, so site C is not a "
                        "clean test for it.",
              "adapter": make_adapter_frozen(GPT_ONLY, "detector", True, "detector_gpt")})
    if CLAUDE_RES.is_dir() and any(frozen_run(CLAUDE_RES, v, frozen_cfg("detector"), False)
                                   for v in {p.name.split("_")[0] for p in CLAUDE_RES.glob("*/*_answer.json")}):
        m.append({"key": "detector_claude", "name": "Trained detector + VLM",
                  "how": "VLM, read in-session, also shown the detector's boxes.", "caveat": "",
                  "adapter": make_adapter_frozen(CLAUDE_RES, "detector", False, "detector_claude")})
    return m


# ---------------------------------------------------------------- per-video numbers

STEP_KEYS = [f"{s.lower()}_s" for s in STEPS]


def lift_summary(recs, labels):
    """Summary row numbers for one source (truth or a method)."""
    full = [r for r in recs if fully_observed(r)]
    longest = max(full, key=lambda r: r["duration_s"]) if full else None
    idle = int((np.asarray(labels) == 0).sum())
    return {
        "lifts": len(recs),
        "partly_seen": len(recs) - len(full),
        "fully_seen": len(full),
        "typical_s": float(np.median([r["duration_s"] for r in full])) if full else None,
        "longest": {"lift": longest["cycle_index"], "s": longest["duration_s"]} if longest else None,
        "idle_s": idle,
        "idle_share": idle / len(labels) if len(labels) else None,
        "recorded_s": len(labels),
    }


def add_liftoff(recs, fid, labels):
    """Copies of the lift records with "liftoff_frame": the first Lifting second inside the lift, or
    None when the lift has no Lifting second. Same rule for the true lifts and every method's."""
    up = [int(f) for f, s in zip(fid, labels) if int(s) == LIFTING]
    return [dict(r, liftoff_frame=next((f for f in up if r["start_frame"] <= f <= r["end_frame"]), None))
            for r in recs]


def _rec(r):
    if r is None:
        return None
    longest = max(range(5), key=lambda k: r[STEP_KEYS[k]])   # Idling inside a lift counts too
    return {"n": r["cycle_index"], "start": r["start_frame"], "liftoff": r.get("liftoff_frame"), "end": r["end_frame"],
            "length": r["duration_s"], "split": [r[k] for k in STEP_KEYS],
            "partly_seen": not fully_observed(r), "complete": r["complete"],
            "start_seen": r["start_observed"], "end_seen": r["end_observed"],
            "longest_step": longest, "longest_step_s": r[STEP_KEYS[longest]]}


def lift_table(true_recs, pred_recs):
    """Rows in time order: matched pairs, system-only lifts, and true lifts the system
    missed. Differences are system minus true, in seconds."""
    pairs, missed, extra = match_cycles(true_recs, pred_recs)
    rows = []
    for t, p, iou in pairs:
        rows.append({"system": _rec(p), "true": _rec(t), "overlap": round(iou, 3),
                     "diff": {"start": p["start_frame"] - t["start_frame"],
                              "liftoff": None if None in (p.get("liftoff_frame"), t.get("liftoff_frame"))
                              else p["liftoff_frame"] - t["liftoff_frame"],
                              "end": p["end_frame"] - t["end_frame"],
                              "length": p["duration_s"] - t["duration_s"]}})
    rows += [{"system": _rec(p), "true": None, "overlap": None, "diff": None} for p in extra]
    rows += [{"system": None, "true": _rec(t), "overlap": None, "diff": None} for t in missed]
    rows.sort(key=lambda r: (r["system"] or r["true"])["start"])
    return rows


def _err(stats):
    return {"median_abs_s": stats["median_abs_s"], "n": stats["n"]}


def lift_checks(true_recs, pred_recs):
    """Per system lift: the true lift it overlaps and whether it is timed right (start and end
    both within TIMED_WITHIN_S of the true ones; judged only when the true lift is seen from
    start to end, else None). Also the true lifts no system lift overlaps."""
    pairs, missed, extra = match_cycles(true_recs, pred_recs)
    checks = {}
    for t, p, _ in pairs:
        ds, de = p["start_frame"] - t["start_frame"], p["end_frame"] - t["end_frame"]
        checks[p["cycle_index"]] = {"true": t["cycle_index"], "start": ds, "end": de,
                                    "timed_right": (abs(ds) <= TIMED_WITHIN_S and abs(de) <= TIMED_WITHIN_S)
                                    if fully_observed(t) else None}
    for p in extra:
        checks[p["cycle_index"]] = {"true": None}
    return checks, [t["cycle_index"] for t in missed]


def method_scores(true_lab, pred_lab, true_recs, pred_recs):
    fs = step_scores(true_lab, pred_lab)          # the main score; "not sure" never counts as right
    cs = cycle_scores(true_recs, pred_recs)
    checks, _ = lift_checks(true_recs, pred_recs)
    judged = [c for c in checks.values() if c.get("timed_right") is not None]
    return {"timed_right": sum(c["timed_right"] for c in judged), "timed_within_s": TIMED_WITHIN_S,
            "share_right": fs["share_right"], "macro_f1": fs["macro_f1"],
            "same_by_step": [fs["per_step"][s]["same"] for s in STEPS], "not_sure_s": fs["not_sure_seconds"],
            "true_lifts": cs["true_records"], "true_fully_seen": cs["true_fully_observed"],
            "found": cs["matched"], "system_lifts": cs["pred_records"], "extra": cs["extra_pred"],
            "missed": cs["missed_true"],
            "start_err": _err(cs["start_error"]), "end_err": _err(cs["end_error"]),
            "length_err": _err(cs["duration_error"])}


def human_reference(bundle=data.BUNDLE):
    """A second person re-labelled 9 windows (validation/activity_reannotation.csv).
    Compare each re-labelled second with the original label of the same frame."""
    rows = list(csv.DictReader(open(Path(bundle) / "validation" / "activity_reannotation.csv",
                                    newline="", encoding="utf-8")))
    cache, y_true, y_second, windows = {}, [], [], set()
    for r in rows:
        v = r["video_id"]
        if v not in cache:
            f, lab = data.load_actions(v, bundle)
            cache[v] = dict(zip(f.tolist(), lab.tolist()))
        k = STEPS.index(r["activity"].strip())
        windows.add(r["sample_id"])
        for f in range(int(r["start_frame"]), int(r["end_frame"]) + 1):
            if f in cache[v]:
                y_true.append(cache[v][f])
                y_second.append(k)
    fs = frame_scores(y_true, y_second)
    return {"share_right": fs["accuracy"], "macro_f1": fs["macro_f1"], "seconds": len(y_true),
            "windows": len(windows), "videos": sorted(cache),
            "source": "data/bundle/validation/activity_reannotation.csv"}


# ---------------------------------------------------------------- replay video

def video_paths(vid, out_dir=DASH):
    return out_dir / "video" / f"{vid}.mp4", out_dir / "video" / f"{vid}.json"


def video_settings(n):
    seconds = n / VIDEO_FPS
    maxrate = int(VIDEO_MAX_MB * 8e6 / seconds)          # bits per second
    return {"fps": VIDEO_FPS, "w": VIDEO_W, "h": VIDEO_H, "crf": VIDEO_CRF,
            "maxrate": maxrate, "frames": n}


def build_video(vid, fid, write=True, out_dir=DASH):
    """Silent H.264 MP4 from the original frames, one frame per recorded second, in
    sorted frame order (a recording gap is simply not in the video, as in the answers).
    Decodes one original at a time with PIL draft and pipes raw RGB to ffmpeg (2 threads).
    Skips the work when a file made with the same settings exists."""
    mp4, side = video_paths(vid, out_dir)
    cfg = video_settings(len(fid))
    info = {"src": f"video/{vid}.mp4", **cfg}
    if not write or (mp4.exists() and side.exists() and json.loads(side.read_text()) == cfg):
        return info
    from PIL import Image
    mp4.parent.mkdir(parents=True, exist_ok=True)
    tmp = mp4.with_suffix(".part.mp4")
    cmd = [FFMPEG, "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "rgb24",
           "-s", f"{VIDEO_W}x{VIDEO_H}", "-framerate", str(VIDEO_FPS), "-i", "-", "-an",
           "-c:v", "libx264", "-preset", "medium", "-crf", str(VIDEO_CRF),
           "-maxrate", str(cfg["maxrate"]), "-bufsize", str(2 * cfg["maxrate"]),
           "-g", str(VIDEO_FPS), "-pix_fmt", "yuv420p", "-movflags", "+faststart",
           "-threads", "2", str(tmp)]
    proc = subprocess.Popen(cmd, stdin=subprocess.PIPE)
    for f in fid:
        with Image.open(data.frame_path(vid, f, data.FRAMES_FULL)) as im:
            im.draft("RGB", (VIDEO_W, VIDEO_H))
            proc.stdin.write(im.convert("RGB").resize((VIDEO_W, VIDEO_H), Image.BILINEAR).tobytes())
    proc.stdin.close()
    if proc.wait() != 0:
        raise RuntimeError(f"ffmpeg failed for {vid}")
    tmp.replace(mp4)
    side.write_text(json.dumps(cfg))
    return info


def _thumb(img):
    from PIL import Image
    return np.asarray(img.convert("L").resize((160, 90), Image.BILINEAR), float)


def check_video(vid, idxs, out_dir=DASH):
    """For each position k: decode video frame k with ffmpeg and find which of the source
    frames k-2..k+2 it looks most like. Returns [(k, frame_id, best_match_k, error)]."""
    from PIL import Image
    import io
    fid, _ = data.load_actions(vid)
    mp4, _ = video_paths(vid, out_dir)
    out = []
    for k in idxs:
        raw = subprocess.run([FFMPEG, "-loglevel", "error", "-i", str(mp4), "-vf", f"select=eq(n\\,{k})",
                              "-vframes", "1", "-f", "image2pipe", "-vcodec", "png", "-"],
                             capture_output=True, check=True).stdout
        got = _thumb(Image.open(io.BytesIO(raw)))
        errs = {}
        for j in range(max(0, k - 2), min(len(fid), k + 3)):
            with Image.open(data.frame_path(vid, int(fid[j]), data.FRAMES_FULL)) as im:
                im.draft("RGB", (320, 180))
                errs[j] = float(np.mean(np.abs(_thumb(im) - got)))
        best = min(errs, key=errs.get)
        out.append((k, int(fid[k]), best, round(errs[best], 2), round(errs[k] - errs[best], 2)))
    return out


def original_frame_size(vid, fid):
    from PIL import Image
    with Image.open(data.frame_path(vid, int(fid[0]), data.FRAMES_FULL)) as im:
        return list(im.size)


def detector_boxes(boxes):
    """Per-second boxes as [cx, cy, w, h] rounded, or null where nothing was found."""
    out = {}
    for obj, arr in boxes.items():
        out[obj] = [None if np.isnan(b[0]) else [round(float(x), 4) for x in b] for b in arr]
    return out


# ---------------------------------------------------------------- shapes on the replay
# The replay draws the trained detector's own output (never the dataset's boxes). One layer
# per video, whatever method gives the steps. Sources, first usable wins:
#   results/detections_display/<video>.csv (scripts/export_detections_display.py): one row
#       per second: best crane box above its threshold, and the module the tracker treats as
#       the load (load_seen 1 = detected this second; 0 = held, not used here: the page holds
#       for 3 s itself and then fades). _sources.json says which model and whether it had
#       seen the site. Used only when the file covers every second of the video.
#   runs/detector_fold_<name>_steps.npz 'boxes/<video>/crane|module' of a detector fold
#       (best box per second above the validation threshold; the module box is the one the
#       detector is most sure of, not a tracked load), the chosen feature set first.
DISPLAY_DIR = RESULTS / "detections_display"


def _display_csv(vid, fid):
    p = DISPLAY_DIR / f"{vid}.csv"
    if not p.exists():
        return None
    rows = list(csv.DictReader(open(p, newline="")))
    if len(rows) != len(fid) or any(int(r["frame_id"]) != f for r, f in zip(rows, fid)):
        print(f"  {p.relative_to(ROOT)}: does not cover every second of {vid}; not used")
        return None

    def box(r, pre, need_seen):
        if not r.get(pre + "_cx") or (need_seen and r.get(pre + "_seen") != "1"):
            return [np.nan] * 4
        return [float(r[pre + k]) for k in ("_cx", "_cy", "_w", "_h")]
    boxes = {"crane": np.array([box(r, "crane", False) for r in rows], float),
             "module": np.array([box(r, "load", True) for r in rows], float)}
    src_p = DISPLAY_DIR / "_sources.json"
    meta = json.loads(src_p.read_text()).get(vid, {}) if src_p.exists() else {}
    saw = str(meta.get("saw_this_site_in_training", "")).strip().lower()
    seen = False if saw == "no" else True if saw.startswith("yes") else ("partly" if saw.startswith("partly") else None)
    return {"boxes": boxes, "seen": seen, "kind": "tracked_load", "model": meta.get("model"),
            "source": [str(p.relative_to(ROOT))] + ([str(src_p.relative_to(ROOT))] if meta else [])}


def video_shapes(vid, fid):
    """{'crane', 'module', 'kind', 'source', 'seen_in_training', 'site'} or None."""
    site = vid[0]
    d = _display_csv(vid, fid)
    if d is None:
        order = sorted(_detector_folders(), key=lambda f: json.loads((f / "details.json").read_text())
                       .get("settings", {}).get("feature_set") != "v3")
        for f in order:
            npz = ROOT / "runs" / f"{f.name}_steps.npz"
            if not npz.exists():
                continue
            with np.load(npz, allow_pickle=False) as z:
                if f"boxes/{vid}/module" not in z.files:
                    continue
                boxes = {o: np.asarray(z[f"boxes/{vid}/{o}"], float) for o in ("crane", "module")
                         if f"boxes/{vid}/{o}" in z.files}
            details = json.loads((f / "details.json").read_text())
            d = {"boxes": boxes, "seen": site in {v[0] for v in details.get("train_videos", [])},
                 "kind": "best_module", "model": None,
                 "source": [str(npz.relative_to(ROOT)), str((f / "details.json").relative_to(ROOT))]}
            break
    if d is None or any(len(b) != len(fid) for b in d["boxes"].values()):
        return None
    out = detector_boxes(d["boxes"])
    out.update({"source": d["source"], "seen_in_training": d["seen"], "site": site, "kind": d["kind"]})
    return out


def shape_quality(shapes, fid, true_recs):
    """How well the shapes follow the load: share of seconds inside true lifts with a module
    box, and the typical jump of the module box centre from one second to the next (share
    of the picture width), on consecutive seconds that both have a box."""
    if not shapes:
        return None
    pos = {int(f): i for i, f in enumerate(fid)}
    inside = [pos[f] for r in true_recs for f in range(r["start_frame"], r["end_frame"] + 1) if f in pos]
    mod = shapes["module"]
    have = [i for i in inside if mod[i] is not None]
    jumps = [math.hypot(mod[i][0] - mod[i - 1][0], mod[i][1] - mod[i - 1][1])
             for i in inside if i > 0 and mod[i] is not None and mod[i - 1] is not None]
    return {"in_lift_seconds": len(inside), "load_share": len(have) / len(inside) if inside else None,
            "typical_jump": float(np.median(jumps)) if jumps else None}


def default_view(videos, meth):
    """A fixed, declared choice, not ranked by score: DEFAULT_VIEW (B2 with Detector + Claude
    reader, the test run sealed before scoring). If that result is missing, the first video
    and the first method in list order that has a result, never an after-the-exam one."""
    vid, key = DEFAULT_VIEW
    e = videos.get(vid, {}).get("methods", {}).get(key, {})
    if e.get("status") != "ok":
        order = [m["key"] for m in meth]
        for v in videos:
            ok = [k for k in order if videos[v]["methods"].get(k, {}).get("status") == "ok"
                  and videos[v]["methods"][k].get("role") != "after_exam"]
            if ok:
                vid, key = v, ok[0]
                break
        return vid, key, "fixed choice missing; opened on the first video and method with a result", None
    names = {m["key"]: m["name"] for m in meth}
    why = f"fixed choice: {vid} with {names[key]} ({e.get('role_label', 'one run')})"
    # say how the same method did on the other camera of the same site
    note = None
    for v, ve in videos.items():
        o = ve["methods"].get(key, {})
        if v != vid and v[0] == vid[0] and o.get("status") == "ok" and o["scores"]["found"] == 0:
            note = (f"On the other site {vid[0]} camera ({v}), this method as frozen found none of the "
                    f"{o['scores']['true_lifts']} lifts.")
    return vid, key, why, note


# ---------------------------------------------------------------- export

def export_video(vid, meth, cfg, frames=True):
    fid, true_lab = data.load_actions(vid)
    fid_l = [int(f) for f in fid]
    true_recs = add_liftoff(find_cycles(fid_l, true_lab, vid), fid_l, true_lab)

    # answer key: the lift rule on the true labels must give metadata/cycles.csv
    meta = [c for c in data.load_cycles() if c["video_id"] == vid]
    keys = ("cycle_index", "start_frame", "end_frame", "complete", "start_observed", "end_observed")
    cycles_csv_ok = [{k: c[k] for k in keys} for c in meta] == [{k: r[k] for k in keys} for r in true_recs]

    out = {
        "id": vid, "seconds": len(fid_l), "first_frame": fid_l[0], "last_frame": fid_l[-1],
        "gaps": recording_gaps(fid_l),
        "true": {"runs": step_runs(fid_l, true_lab), "lifts": [_rec(r) for r in true_recs],
                 "summary": lift_summary(true_recs, true_lab),
                 "table": lift_table(true_recs, true_recs),
                 "matches_cycles_csv": cycles_csv_ok},
        "methods": {},
        "references": {},
    }
    checks = []
    for m in meth:
        res = m["adapter"](vid, fid_l, cfg)
        if res is None:
            out["methods"][m["key"]] = {"status": NOT_RUN}
            continue
        lab = np.asarray(res["labels"], int)
        recs = add_liftoff(res["records"] if "records" in res else find_cycles(fid_l, lab, vid), fid_l, lab)
        sc = method_scores(true_lab, lab, true_recs, recs)
        lchecks, missed = lift_checks(true_recs, recs)
        lifts = [_rec(r) for r in recs]
        for L in lifts:
            L["check"] = lchecks[L["n"]]
        entry = {"status": "ok", "runs": step_runs(fid_l, lab), "lifts": lifts, "missed_true": missed,
                 "summary": lift_summary(recs, lab), "table": lift_table(true_recs, recs),
                 "scores": sc, "sources": res["sources"], "run": res.get("run")}
        if res.get("role"):
            entry["role"] = res["role"]
            entry["role_label"] = res.get("role_label", res["role"] + " run")
            entry["role_note"] = res.get("role_note") or ROLE_NOTE[res["role"]]
        if "check" in res:
            f, acc = res["check"]
            entry["checked_against"] = {"file": f, "their_share_right": acc,
                                        "same": abs(acc - sc["share_right"]) < 5e-5}   # csv files keep 4 decimals
            checks.append(f"{vid} {m['key']}: ours {sc['share_right']:.4f}, {f} {acc:.4f}")
        if "lift_check" in res:
            f, mt, ex, tr = res["lift_check"]
            same = (sc["found"], sc["extra"], sc["timed_right"]) == (mt, ex, tr)
            checks.append(f"{vid} {m['key']} lifts: ours {sc['found']} found, {sc['extra']} invented, "
                          f"{sc['timed_right']} timed right; {f} {mt}, {ex}, {tr}" + ("" if same else "  MISMATCH"))
        if "pooled_check" in res:
            entry["pooled_check"] = res["pooled_check"]
        entry["_labels"] = lab        # for pooled checks; removed before writing
        out["methods"][m["key"]] = entry

    # reference: always guess Positioning
    always = np.full(len(fid_l), POSITIONING)
    out["references"]["always_positioning"] = method_scores(true_lab, always, true_recs,
                                                            find_cycles(fid_l, always, vid))
    shapes = video_shapes(vid, fid_l)
    if shapes:
        out["shapes"] = shapes
        out["shapes_quality"] = shape_quality(shapes, fid_l, true_recs)
    if frames is not None:
        out["video"] = build_video(vid, fid_l, write=frames)
    return out, checks


def pooled_detector_checks(videos, meth):
    """Detector runs score C1 + C2 together in summary.csv: recompute that pooled accuracy."""
    lines = []
    for m in meth:
        if not m["key"].startswith("detector_") or m["key"] == "detector_gpt":
            continue
        parts = [(v, videos[v]["methods"].get(m["key"], {})) for v in videos]
        parts = [(v, e) for v, e in parts if e.get("status") == "ok"]
        if not parts or "pooled_check" not in parts[0][1]:
            continue
        f, test_videos = parts[0][1]["pooled_check"]
        if sorted(v for v, _ in parts) != sorted(test_videos):
            continue
        yt, yp = [], []
        for v, e in parts:
            _, lab = data.load_actions(v)
            yt += list(lab)
            yp += list(e["_labels"])
        ours = frame_scores(yt, yp)["accuracy"]
        theirs = None
        with open(ROOT / f, newline="") as fh:
            for r in csv.DictReader(fh):
                if r["model"] == "decision_tree_noise" and r["smoothing"] == "offline":
                    theirs = float(r["accuracy"])
        lines.append(f"pooled {'+'.join(test_videos)} {m['key']}: ours {ours:.4f}, {f} {theirs}")
        for v, e in parts:
            e["pooled_check"] = {"file": f, "videos": test_videos, "our_share_right": ours,
                                 "their_share_right": theirs,
                                 "same": theirs is not None and abs(round(ours, 4) - theirs) < 1e-4}
    return lines


def hidden_by_share(videos, meth):
    """The clearest case of a high share of seconds hiding a badly timed or invented lift:
    among results with at least 80% of seconds right, the one with the largest start error
    on a lift seen from start to end (then the most invented lifts)."""
    names = {m["key"]: m["name"] for m in meth}
    best = None
    for v, e in videos.items():
        for k, r in e["methods"].items():
            if r.get("status") != "ok" or r["scores"]["share_right"] < 0.8:
                continue
            judged = [L["check"] for L in r["lifts"] if L["check"].get("timed_right") is not None]
            worst = max(judged, key=lambda c: abs(c["start"]), default=None)
            key = (abs(worst["start"]) if worst else 0, r["scores"]["extra"])
            if key[0] <= TIMED_WITHIN_S and key[1] == 0:
                continue
            if best is None or key > best[0]:
                best = (key, {"video": v, "method": k, "method_name": names[k],
                              "share_right": r["scores"]["share_right"],
                              "worst_start_s": worst["start"] if worst else None,
                              "invented": r["scores"]["extra"]})
    return best[1] if best else None


def step_headline():
    """The main score over all eight videos, for the top of the scores page (results/step_scores.json)."""
    d = json.loads(STEP_SCORES.read_text())
    return {"share_right": d["all_eight"]["share_right"], "label": d["label"],
            "by_step": [{"same": x["same"], "mixed_with": x["mostly_mixed_with"]}
                        for x in (d["all_eight"]["per_step"][s] for s in STEPS)],
            "always_positioning": d["always_positioning"]["all_eight"],
            "second_person": d["two_people"]["second_person_vs_person"],
            "reader_same_parts": d["two_people"]["reader_vs_person"],
            "hours": d["two_people"]["hours"], "of_hours": d["two_people"]["of_hours"]}


def js_file(prefix, obj):
    """'<prefix> = <json>;' as a script file (prefix is the assignment target)."""
    return ("// Generated by scripts/export_dashboard.py. Do not edit by hand.\n" + prefix + " = "
            + json.dumps(obj, separators=(",", ":"), ensure_ascii=False) + ";\n")


def unseen_site_note(vid, videos):
    """Scores page note on the held-back site (the round 3 freeze's test videos)."""
    test = json.loads(R3_FROZEN.read_text()).get("test", []) if R3_FROZEN.exists() else []
    if vid not in test:
        return None
    site = vid[0]
    sc = [videos[v]["methods"].get("detector_claude_reader", {}).get("scores") for v in test if v in videos]
    exam = ""
    if len(sc) == len(test) and all(sc):
        exam = (f" ({sum(x['timed_right'] for x in sc)} of {sum(x['true_fully_seen'] for x in sc)} lifts timed "
                f"right over {' and '.join(test)})")
    return (f"Site {site} was held back until the end. The picture reader's exam there is the \"Detector + VLM "
            f"reader\" row{exam}; the trained pipeline's is the \"final exam\" row. Each was frozen and run once. "
            f"For the trained pipeline site {site} is not untouched: earlier versions of its rules were scored on "
            f"it. The \"VLM reader\", \"VLM reader, lift starts when a worker climbs on\" and \"fixed after the exam\" rows came later and are not tests.")


def export(cfg, frames=True, out_dir=DASH):
    meth = methods(cfg)
    videos, checks = {}, []
    for vid in [v["video_id"] for v in data.videos()]:
        fid, _ = data.load_actions(vid)
        if len(list((data.FRAMES_FULL / vid).glob("*.jpg"))) != len(fid):
            continue                                    # no full set of frames to show
        probe, _ = export_video(vid, meth, cfg, frames=None)
        if not any(e["status"] == "ok" for e in probe["methods"].values()):
            continue                                    # nothing to compare on this video
        videos[vid], c = export_video(vid, meth, cfg, frames=frames)
        videos[vid]["original_size"] = original_frame_size(vid, fid)
        checks += c
    checks += pooled_detector_checks(videos, meth)

    example = hidden_by_share(videos, meth)
    dv, dm, why, dnote = default_view(videos, meth)
    order = [v for v in VIDEO_ORDER if v in videos] + sorted(v for v in videos if v not in VIDEO_ORDER)
    meta = {v["video_id"]: v for v in data.videos()}
    index = {
        "generated": time.strftime("%Y-%m-%d %H:%M"),
        "steps": STEPS,
        "videos": [{"id": v, "site": meta[v]["site"], "camera": meta[v]["camera_position"],
                    "seconds": videos[v]["seconds"],
                    "methods_run": [k for k, e in videos[v]["methods"].items() if e["status"] == "ok"],
                    "scores_note": unseen_site_note(v, videos)}
                   for v in order],
        "methods": [{k: m[k] for k in ("key", "name", "how", "caveat")} for m in meth],
        "human": human_reference(),
        "step_score": step_headline(),
        "share_can_hide": example,
        "not_run": NOT_RUN,
        "default_video": dv if dv in videos else (order[0] if order else None),
        "default_method": dm,
        "default_why": why,
        "default_note": dnote,
    }
    (out_dir / "data").mkdir(parents=True, exist_ok=True)
    (out_dir / "data" / "index.js").write_text(js_file("window.LIFTLOG_INDEX", index))
    for v in order:
        for e in videos[v]["methods"].values():
            e.pop("_labels", None)
            if isinstance(e.get("pooled_check"), tuple):
                e.pop("pooled_check")
        (out_dir / "data" / f"{v}.js").write_text(js_file(
            "(window.LIFTLOG_VIDEOS = window.LIFTLOG_VIDEOS || {})[" + json.dumps(v) + "]", videos[v]))
    # remove data files of videos no longer exported
    for p in (out_dir / "data").glob("*.js"):
        if p.stem not in ("index", "accuracy") and p.stem not in videos:
            p.unlink()
    return index, videos, checks


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--no-video", action="store_true", help="do not make missing replay videos")
    ap.add_argument("--check-video", action="store_true",
                    help="check video frame k = recorded second k (start, middle, end, after gaps)")
    ap.add_argument("--pin", action="append", default=[], metavar="METHOD=RUN[,RUN]",
                    help="only these run folders may stand for METHOD (e.g. gpt_staged=dev_v4_ref_idle,test_C_gpt)")
    a = ap.parse_args()
    t0 = time.time()
    if a.check_video:
        for p in sorted((DASH / "video").glob("*.mp4")):
            vid = p.stem
            fid, _ = data.load_actions(vid)
            n = len(fid)
            idxs = [0, 1, n // 2, n - 1]
            for g0, g1 in recording_gaps([int(f) for f in fid]):
                k = int(np.searchsorted(fid, g1))
                idxs += [k - 1, k]
            for k, f, best, err, extra in check_video(vid, sorted(set(idxs))):
                verdict = "OK" if best == k else ("can't tell: the scene is not changing here"
                                                  if extra < 0.1 else "MISMATCH")
                print(f"{vid} video frame {k} (frame id {f}): best match source position {best}"
                      f" {verdict} (mean abs diff {err}, frame {k} is {extra} worse)")
        return
    pin = {k: v.split(",") for k, v in (x.split("=", 1) for x in a.pin)}
    index, videos, checks = export({"pin": pin}, frames=not a.no_video)
    print(f"videos: {', '.join(v['id'] for v in index['videos'])}")
    for v in index["videos"]:
        e = videos[v["id"]]
        print(f"  {v['id']}: methods {', '.join(v['methods_run']) or '-'}; "
              f"true lifts match cycles.csv: {e['true']['matches_cycles_csv']}")
    for m in index["methods"]:
        ran = [f"{v['id']} ({videos[v['id']]['methods'][m['key']].get('run') or 'one run'}"
               f"{', ' + videos[v['id']]['methods'][m['key']]['role'] + ' run' if videos[v['id']]['methods'][m['key']].get('role') else ''})"
               for v in index["videos"] if m["key"] in v["methods_run"]]
        print(f"  method {m['key']} = {m['name']}: {', '.join(ran) if ran else NOT_RUN}")
    print(f"  opens on {index['default_video']} / {index['default_method']}: {index['default_why']}")
    for v in index["videos"]:
        q = videos[v["id"]].get("shapes_quality")
        print(f"  shapes {v['id']}: " + (f"load box in {q['load_share']:.1%} of {q['in_lift_seconds']} in-lift s, "
              f"typical jump {q['typical_jump']:.4f} of width" if q and q["load_share"] is not None else "none"))
    if index["share_can_hide"]:
        print(f"  high share hiding lift errors: {index['share_can_hide']}")
    print("checks against the methods' own score files:")
    for c in checks:
        print("  " + c)
    h = index["human"]
    print(f"second labeller: {h['share_right']:.4f} of {h['seconds']} s over {h['windows']} windows")
    files = list(DASH.rglob("*"))
    files = [p for p in files if p.is_file()]
    mb = sum(p.stat().st_size for p in files) / 1e6
    print(f"dashboard: {len(files)} files, {mb:.1f} MB; {time.time() - t0:.0f} s")


if __name__ == "__main__":
    main()
