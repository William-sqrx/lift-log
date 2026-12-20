# Lift log dashboard

A replay of saved answers: every step, lift and score on the page was computed beforehand
from the methods' saved answer files. Nothing runs live. Two pages:

**`index.html`, the front page**, is for a site manager. It opens on A2, the longest recording with the most lifts. From top to bottom:
the finding (minutes spent on slower-than-usual lifts), the site video with the step Claude read and a labelled bar of the whole
recording, every lift next to the typical one, where the crane's time went, and a box to turn the extra minutes into money with your
own hourly rate. "Typical" is the median length of the lifts filmed from start to end on that recording; "extra" adds up what the longer
ones took beyond it. With fewer than three such lifts it says so and shows no extra time. A strip
shows the lift count, crane speed and bottleneck (the step that takes most of the recorded time), and "Compare cranes" puts all recordings side by side.
`scripts/make_single_file.py` packs the front page with small videos into one HTML file. The boxes are RF-DETR's, for orientation only.

**`details.html`, accuracy and details**, is for checking the work against a person's labels. It has two views:

- **Replay** (opens first): one full-screen stage. The recorded site video plays sped up
  (30x, 60x or 120x) as a dark, grey backdrop. On top, drawn from the trained detector's
  own output only: a thin outline around the crane, the load as one filled shape, and the
  load's path during the current lift as a soft ribbon. Bottom centre: the current step
  (from the chosen method's saved answer), "Lift 3 · 6 min 44 s" or "Waiting", and five
  dots for the steps. Top corners: "Lift log" and the lifts finished so far. A hairline
  timeline at the bottom scrubs. Controls appear on pointer, tap or key. Everything else
  (video and method pickers, the honesty note, the truth switch with its marks, lift
  cards, events) is in **Details**. It is a replay of answers computed beforehand, not a
  live feed.
- **Scores** (from Details, "Scores and the full lift log"): first the main score, over all
  eight videos: seconds with the right step, step by step, next to how far two people agree
  (`results/step_scores.json`, written by `scripts/step_scores.py`). Then every method on the
  chosen video, and the lift log against the author's labels.

Shapes come from `results/detections_display/<video>.csv` (the tracked load) when that file
covers the whole video, else from the detector fold's `runs/*_steps.npz`. Videos without
detector output show no shapes and say so. The details page opens on a fixed choice, not on
the best score: B2 with Detector + Claude reader, the test run sealed before scoring
(`DEFAULT_VIEW` in the exporter). Details for that view also says how the same method did
on the other site B camera (B1).

"Lift timed right": a system lift that overlaps a true lift by at least half, with start
and end both within 60 s of the true ones, judged on true lifts seen from start to end.
With the switch on (in Details), the Replay marks invented lifts ("matches no true lift") and badly timed
ones ("start 16 min 53 s late") on the Details timeline and on the lift cards.

## Open it

Double-click `dashboard/index.html`, or open it in any browser. It works offline from the
file; no server and no internet needed. The video is silent.

The replay videos (`dashboard/video/*.mp4`, about 170 MB) are not in git (`*.mp4` is in
`.gitignore`). After a clone, this one command rebuilds them from the frames in
`data/frames_full/` (needs `ffmpeg` and Pillow; several minutes per video), together with
the page's data files:

    python3 -I scripts/export_dashboard.py

Without them the Scores page works and the Replay says the video is not made yet.

The page's data files (`dashboard/data/`) are in git. `--no-video` rewrites only them, in a few
seconds.

Keys on the Replay: space plays or pauses; left and right arrows move 10 s (with Shift,
1 s); Escape closes Details. Drag or click the bottom line to move.

Link to a view: `details.html#v=C2&m=detector_C_960&t=3000&speed=60&truth=1&play=0&details=1`
(video, method, seconds into the recording, speed, truth switch, start paused, Details
open; `tab=accuracy` opens the scores).

## Refresh the data

After a method writes new results, run from the project folder:

    python3 -I scripts/export_dashboard.py

Then reload the page. The script:

- reads the truth from `data/bundle/annotations/action/` and works out the true lifts with
  `src/liftlog/cycles.py` (and checks them against `data/bundle/metadata/cycles.csv`);
- picks up every method whose result files exist, and writes "not run yet" for the rest (the page
  offers only methods that have an answer on the chosen video);
- recomputes every number with the project's own scoring code and prints how it compares
  with each method's own score file;
- writes `dashboard/data/*.js`, and makes `dashboard/video/<video>.mp4` only for videos
  that do not have one yet (several minutes per video; 2 threads).

Options: `--no-video` skips making videos. `--check-video` checks that video frame k is
recorded second k (start, middle, end, and both sides of each recording gap).
`--pin gpt_staged=dev_v4_ref_idle,test_C_gpt` limits which run folders may stand for a
method (only needed if two runs qualify; the export stops and says so).

Which run stands for the frozen staged method: a run qualifies on a video only if its
`<video>_answer.json` carries exactly the settings in `results/gpt_only/FROZEN_gpt_only.json`
(plus `cfg_overrides` from `FROZEN_detector_gpt.json` for the detector rows). E1 and D1 are
the practice videos (the frozen file says the settings were chosen on them) and take only
`dev_*` folders, shown as "practice run"; other videos take only `test_*` folders, shown as
"test run". Folder names and dates play no part, so a new run cannot change a row silently.

Test: `python3 -I -m pytest -q -p no:cacheprovider tests/test_export_dashboard.py`

## What is in the folder

- `index.html`, `overview.js`: the front page. `details.html`, `app.js`: accuracy and details. No libraries.
- `data/accuracy.js`: lift times and steps with a time allowance, from `scripts/allowance_scores.py` (run it after the export).
- `data/`: one file per video plus `index.js` (methods, references, credits).
- `video/`: one silent MP4 per video, 1280x720, one frame per recorded second at 30
  frames per second (so playing at normal speed is 30x). A recording gap is not in the
  video; the page shows it as a gap event.
- `screenshots/`: older pictures of the details page. Not needed to publish it. The README demo is recorded from the front page by
  `scripts/record_dashboard.mjs`.

## Methods

| Method | Where the files come from | State |
| --- | --- | --- |
| GPT-6.3, one request | `results/vlm_astra/full/<video>_answer.json` | wired |
| GPT-6.3, staged | `results/gpt_only/dev_*` (practice) and `test_*` (test), frozen settings only | wired (E1, D1 practice; C1 test) |
| Claude, read in-session | `results/claude_insession/<run>/<video>_answer.json`, frozen settings and a scores file only | not run (never completed and scored) |
| Detector + Claude reader | `results/r3/FROZEN_r3.json`: site B from `results/r3_claude/r3_final/` (SHA-256 must match `results/r3/B_SEALED.json`), the other videos from its `final_practice_run`; settings must equal the frozen ones, else the export stops | wired |
| Detector + Claude reader, fixed after the exam | `results/r4_claude/r4_after_exam/`, every video labelled "after the exam, not a test"; never the opening view | wired |
| Claude | lifts from `results/r8/answers/<video>_answer.json`, steps from `results/sharp/answers/<video>_steps.json`, all eight videos, labelled "after the fact, not a test"; SHA-256 must match `results/r8/SEALED_r8.json` and `results/sharp/SEALED.json`, else the export stops; never the opening view. Write-up: `docs/PICTURE_READING.md`, round 8 | wired |
| Claude, lift starts when a worker climbs on | `results/r7/<video>_rule.json`, same label; label and round 6 input hashes must match `results/r7/FROZEN_r7.json`, else the export stops | wired |
| Trained detector + rules, final exam | `results/final_frozen/exam_B/steps_offline.npz` for the steps and `lift_log_offline.csv` for the lifts (the pipeline merges lifts without a new pick-up); checked against `per_video.csv` | wired |
| Claude, lift first | newest `results/r2/FROZEN_r2*.json`: practice videos from its `final_practice_run`, test videos (its `tests` list) from `results/r2_claude/*test*/`; answer settings must equal the frozen ones | wired |
| Trained detector + rules | `results/detector_fold_C_960/`, `runs/detector_fold_C_960_steps.npz` (feature set v3) | wired |
| Trained detector + rules, with picture-change clues | `results/detector_fold_C_v4_960/`, `runs/detector_fold_C_v4_960_steps.npz` (feature set v4_960, not the chosen version) | wired |
| Trained detector + GPT-6.3 | `results/gpt_only/test_*`, frozen settings plus `FROZEN_detector_gpt.json` overrides | wired; no answers yet |
| Trained detector + Claude | `results/claude_insession/`, same rule | row appears once answers exist |
| Site A full-size detector | not written yet | waiting: `adapter_site_a_zoom` |

Shapes on the replay are per video, not per method (see above). The detector `runs/*_steps.npz` files are also needed for the detector rows; if they are
missing those rows say "not run yet".

Data: MoCIV dataset, Byungjoo Choi, Ajou University, https://zenodo.org/records/24707712,
licence CC BY 4.0.
