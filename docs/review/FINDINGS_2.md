# Independent review 2: findings

Reviewer: independent agent, read-only except this file. Read on 20 Dec, 06:00 to 06:40
(local clock). `dashboard/` and `scripts/export_dashboard.py` were being edited during the
review. Dashboard items are reported only where a number or a definition is wrong; the rest
is marked "in progress".

How the numbers were checked: my own scorer (`$TMPDIR/rev/score.py`, not the project's code).
It has its own cycle rule (the bundle README's definition), greedy one-to-one IoU >= 0.5
matching, the 60 s "timed right" rule on fully observed lifts, accuracy and macro F1. Inputs:
`data/bundle/` CSVs and the saved answers and lift logs in `results/`. As a check, my cycle
rule reproduces `metadata/cycles.csv` exactly (41 of 41 rows). I also ran the counts table
and the human agreement from the raw CSVs.

Severity: **blocker** = fix before anyone outside reads it; **should fix**; **minor**.

---

## Blockers

### 1. The README says the site B run both happened and has not happened

- `README.md` line 24 (headline row "final run, once, frozen ... site B") and lines 30-35
  ("On the one frozen run on site B ...") report the run.
- `README.md` lines 74-76 then say: "a 'detector + rules' run on B is the only fresh test
  left. It has not been run."
- `docs/WALKTHROUGH.md` line 215 says: "A second fold (site B) was a bonus; it did not run."
- The WALKTHROUGH never mentions the B result. Lines 280-281 ("Together they doubled the
  lifts timed right") quote only development numbers.
- Fix:
  - Replace README lines 74-76 with one sentence: the B run was made once at 03:45 with
    det_final, and B is not untouched for the rules.
  - Update WALKTHROUGH 215 and add the B result next to 280-281.

### 2. The second method's headline is credited to the wrong model, and "no training" is false

- `docs/GPT_ONLY.md` line 1 is titled "Lift log with GPT-6.3 Astra only (no trained model)".
- The site B headline in its own summary (lines 14-22) is not a GPT-6.3 result:
  - Claude Code reader agents (`claude-opus-5-5`, as the agents themselves reported it)
    read the pictures during a working session (line 8-9).
  - The start window comes from a **trained detector** (det_final crane box, lines 528-531).
    `results/r3_claude/r3_final/B1_answer.json` field `hint_source` points to
    `results/detections_display/B1.csv`.
- The same wrong description appears in three more places:
  - `README.md` line 102: "asks a general vision model (no training)";
  - `docs/WALKTHROUGH.md` line 286: "with no training";
  - the dashboard screenshots: caption "steps computed beforehand by GPT-6.3"
    (`dashboard/screenshots/replay_desktop_3_hooking.png`; screenshots are stale, dashboard
    in progress).
- The README says the project was built with Claude Code. It does not say that the same
  kind of agents **are** the "picture reader" whose number is reported. A CV engineer will
  ask exactly this.
- Fix:
  - Retitle the document, for example "Picture-reading methods: GPT-6.3 (rounds 1) and
    Claude agents with a detector hint (rounds 2-4)".
  - Say in the first line that the B number comes from Claude agents in a working session
    plus a trained detector's crane box.
  - Fix README 102 and WALKTHROUGH 286 the same way.

### 3. "Sealed ... before the labels were opened" is not true as written

- The claim: `docs/GPT_ONLY.md` line 12: "The answers were sealed by hash at 05:51:59 before
  the labels were opened". `results/r3/B_SEALED.json` `sealed_by` says the same, about the
  reader agent.
- File times show B's labels and per-lift truth were on disk, in tracked files, while the
  reader method ran on B:

  | time | file | what it holds |
  |---|---|---|
  | 03:44:01 | `results/r3/FROZEN_r3.json` | reader method frozen |
  | 03:45:21 | `results/final_frozen/exam_B/lift_log_true.csv` | every B true lift, start and end frame |
  | 03:45:36 | `results/final_frozen/exam_B/per_lift.csv` | the same, with errors |
  | 03:46:20 | `docs/RESULTS.md` | lines 683-692 list B's true lifts (1-1823, 1840-3232, ...) |
  | 03:46-03:58 | B1 reader run | answers `B1_answer.json` 03:58:41 |
  | 03:59-04:14 | B2 reader run | answers `B2_answer.json` 04:14:21 |
  | 05:51:59 | `results/r3/B_SEALED.json` | seal written by a different agent (the coordinator) |
  | 05:52:29 | `*_scores.json` | scored |

- The reader agents had filesystem access. The only thing keeping them away from the labels
  was an instruction (`docs/GPT_ONLY.md` lines 370-371 state this for round 1, but round 3
  does not repeat it).
- The seal came 1 h 37 min after the last answer. It hashes files whose integrity before
  05:51 rests on file times only. There are no commits (`git log`: "does not have any commits
  yet").
- No sign of a leak: B1 found 0 of 4 lifts, which a leak would not produce. But "sealed
  before the labels were opened" overstates what can be shown.
- Fix: write what is true.
  - Method frozen and hashed at 03:44:01. Answers written 03:58 / 04:14 by agents told not to
    read labels.
  - B labels were already on disk (`exam_B`, `RESULTS.md`) at that time.
  - Sealed by hash at 05:51:59, then scored once.
  - Commit the freeze, seal and answers now, so later readers have a fixed point.

## Should fix

### 4. Buried failure: the frozen trained pipeline already failed its own practice check

- `results/final_frozen/practice_loso_summary.csv` holds the practice check of the frozen
  recipe (det_final boxes, A, C, D, E, pooled offline): timed right **0 of 2**, found
  **3 of 7**, invented **5**, start/end median 506 / 170 s.
- It appears only in `docs/STATUS.md` line 39-41.
- `README.md` lines 34-35 ("the same version timed 4 of 9 lifts right") and
  `docs/RESULTS.md` lines 696-698 ("The development numbers (4 of 9 timed right) did not carry
  over") quote det_C's development score. That makes B's 0 of 5 read as a surprise drop.
- With the detector actually frozen, the recipe was already at 0 of 2 before B.
- Fix: put the practice-check row in the README table and RESULTS section 8, and reword
  "did not carry over".

### 5. "Everything is causal" is false for the frozen version, and the "live" B rows are not live

- `README.md` lines 10-11: "Everything is causal (past seconds only) except the offline
  cleaner, which also has a live version."
- The adopted and frozen variant v5tL includes R2: `POST["v5tL"] = POST["v5L"]`
  (`scripts/dev_round.py` lines 86-87).
- R2 is "Offline only (pick-ups are seen 20 s or more after lift-off)"
  (`src/liftlog/track.py` lines 128-129). `docs/STATUS.md` line 128 says it too: "live_30s
  rows for v5L are not live".
- `scripts/final_exam.py` line 149 still applies R2 to the `live_30s` decode.
- Yet `docs/RESULTS.md` lines 673-675 and `docs/GPT_ONLY.md` lines 634-635 ("live (30 s) 0 of
  5, 5 of 8 found, 2 invented") report those rows as live.
- `docs/WALKTHROUGH.md` line 262 ("The rule is past-only, so it also works live") has the same
  problem for the round-3 tracker.
- Fix:
  - Label those rows "30 s lag cleaner + offline R2 (not live)".
  - Change README 10-11 to say the lift-merging rule looks ahead.

### 6. The headline table is ordered and labelled to read better than it is

- `README.md` line 18: the first row a reader sees is the oracle "best case", 25 of 28. The
  honest row comes last.
- The column is called "tested on", and that row says "each of 5 sites held out in turn". But:
  - the cleaner settings and v3 features were chosen on folds A, B, D, E;
  - the features were changed after scoring C (`docs/RESULTS.md` lines 477-490);
  - so these are development numbers.
- Round 0 "site C" (line 20) is after the fact for the same reason: v3 was made after looking
  at C. Only the Limits paragraph says so.
- The round-1 row (line 22) lost the caveat the first review asked for. It now reads
  "+ following the load"; "chosen among 3 tries on the same data" is gone, although
  `docs/STATUS.md` line 172 says it was fixed. 0.5 was picked over 0.3 and 1.0 on the same
  data; `results/after_review/round1_dev_t0.3` gives 4 of 9 timed right but 13 invented.
- Fix:
  - Put the B row (and the det_final practice row, finding 4) first.
  - Rename the column "scored on (status)", with values "test (partly clean)",
    "development", "after the fact".
  - Restore "3 tries" on the round-1 row.

### 7. No one-command reproduction of the headline numbers, and a fresh clone cannot get the data

- `scripts/reproduce.py` (JOBS, lines 31-58) re-runs the development tables only. It does
  not re-run the site B exam, the GPT runs or any Claude-reader result. Yet `README.md`
  line 117 says "re-run every table from saved detections".
- The B exam can be regenerated from tracked files. I did it in memory with a scratch
  script (`$TMPDIR/rev/rerun_b.py`: frozen `model.pkl` plus
  `results/detections/detections_final/B/`):
  - per-second steps were identical for offline and live_30s;
  - the records were the same 13 (offline) and 7 (live_30s);
  - but no documented command does this. `final_exam.py --run-b` would write to
    `results/final_exam_B/`.
- The Claude-reader numbers cannot be re-run at all without the same agent setup. The
  questions (packs with the pictures) were written outside the project folder
  (`docs/GPT_ONLY.md` lines 367-369, 392). Only the answers are in `results/`. Say this
  plainly.
- A fresh clone cannot fetch the data:
  - `scripts/fetch_site_full.sh` line 11 reads `data/download/SHA256SUMS.txt`, which is under
    the ignored `/data/`;
  - nothing says how to get the annotation bundle into `data/bundle/` (`docs/RESULTS.md`
    line 714 only says "unzipped to data/bundle/").
- `scripts/check_readme_numbers.py` lines 17-19 skip "Integers from 0 to 10". That covers
  every lift count in the headline ("0 of 5", "7 of 8", "6"). It also does not read
  `docs/GPT_ONLY.md`. It passed here ("all numbers traced"), but it cannot catch the errors
  that matter most. README line 118 oversells it ("fails if a README number is not in
  results/").
- Fix:
  - Add `scripts/reproduce.py --only exam_B`, which re-runs the exam into `_reproduce/` and
    compares.
  - Add a `scripts/score_answers.py` that rescores every `*_answer.json` from labels and
    compares with the docs.
  - Commit `SHA256SUMS.txt` and add a bundle download line.
  - Check the small integers in lift columns.

### 8. Evidence cited in the docs lives only in ignored folders

`.gitignore` excludes `/runs/` and `*.mp4`. These citations will be dead links in a clone:

- `docs/GPT_ONLY.md`:
  - line 65: request traces and the token ledger, `runs/gpt_only/...`;
  - lines 147-148: crash log and trace;
  - lines 339-340: monitor video and stills;
  - line 359: `runs/detections_C/`;
  - lines 392-393: `runs/claude_insession/` and the scratchpad packs;
  - line 471: `runs/r2_test_C2_attempt1_crash.log`, `runs/r2_claude/...`.
- `docs/VLM_COMPARISON.md` lines 20, 276: `runs/vlm_astra/...`.
- `dashboard/README.md` lines 19, 105-106, 111: `runs/*_steps.npz` (in progress). These moved
  to `results/steps/` (STATUS fix 15), but the dashboard README still points at `runs/`.
- `runs/gpt_only/STATUS.md`, which this review was asked to read, is itself ignored.
- Fix: either commit the small text traces and logs (no images, no keys) under `results/`,
  or mark each citation "(local only, not in the repository)".

### 9. Dashboard (in progress): wording that contradicts the docs, and a best-case default view

- Numbers: every B number in `dashboard/data/B1.js` and `B2.js` matches my recomputation, for
  `detector_claude_reader`, `..._after_exam` and `final_exam`, per video.
- Wrong or misleading:
  - The site B note: `scripts/export_dashboard.py` line 962 writes "Site B was the unseen
    site: each method below ran once on it" (`dashboard/data/index.js`).
    - For the trained pipeline B is not unseen (its own `role_note` says so).
    - "After the exam" is listed under "ran once".
    - This brings back finding 1 of the first review.
  - The default view is chosen by best score. `default_view()` (lines 799-823) ranks by
    "most lifts timed right, found minus invented, smaller start and end error", so the page
    opens on B2 (1 of 3, 4 of 4, 0 invented), not on B1 (0 of 4 found).
    - That is cherry-picking by design.
    - Open on a fixed view, or on site B as a whole.
  - The definition of "invented" is wrong: `dashboard/app.js` says "system lifts that
    overlap no true lift". The scored rule is "match no true lift". Example: the trained
    exam's invented B2 6288-7088 overlaps true lift 6918-8061.
  - `scripts/export_dashboard.py` line 487 says the reader uses "the trained detector's load
    track as a hint". `docs/GPT_ONLY.md` lines 528-530 says it is the last second the crane
    box was still moving.
  - The screenshots in `dashboard/screenshots/` are stale (GPT-6.3 captions, C2 "test run"
    with no round named).
  - `dashboard/video/*.mp4` is ignored, so the replay will not play from a clone.

### 10. No commit history: every protocol claim rests on file times and self-written hashes

- `git log` reports no commits. Every "frozen at" time is a local mtime or a time the agent
  wrote into its own JSON.
- `results/final_frozen/frozen.json` has no `frozen_at` field at all.
- The hashes I recomputed all match the current files:
  - every file in `results/final_frozen/frozen.json` (code plus `model.pkl`);
  - `results/r3/FROZEN_r3.json` (code, scoring and B hint files);
  - `results/r2/FROZEN_r2_1.json`;
  - `B_SEALED.json` (all 5 files).
- But nothing external fixes when any of them was written.
- The "run once" guard in `scripts/final_exam.py` (lines 131-132) checks for
  `results/final_exam_B/`. That folder was moved to `results/final_frozen/exam_B/`, so a
  second `--run-b` would now succeed.
- Fix:
  - Make the first commit now, with the freeze and seal files.
  - Say in the docs that the times are local file times.
  - Point the guard at the new folder.

### 11. Licence, attribution and disclosure gaps

- Attribution present: `README.md` lines 158-162 give the dataset name, Byungjoo Choi,
  DOI 10.5281/zenodo.24707712 and CC BY 4.0. `dashboard/README.md` lines 114-115 and
  `dashboard/index.html` lines 313, 351 do too.
- Missing:
  - a link to the licence text (https://creativecommons.org/licenses/by/4.0/);
  - a statement that changes were made (CC BY 4.0 section 3(a)(1)(B)).
- `LICENSE` says the dataset "is not part of this repository". But dataset-derived material
  is in the repository:
  - frames in `docs/img/monitor_C2_960.jpg` and the 20 PNGs in `dashboard/screenshots/`;
  - the per-second step labels of all 8 videos in `dashboard/data/*.js` (`"true": {"runs": ...}`).

  README line 161 lists only "result tables, the still image".
- AI disclosure: present (`README.md` line 168). Not stated: the docs are agent logs
  ("coordinator", "this agent", "William asleep", `docs/STATUS.md` line 192), and the reader
  method is itself Claude agents (see finding 2). One sentence in the README would remove the
  surprise.
- Code licence: "not chosen yet". The repository cannot be reused as published.

### 12. The explanation of the B1 failure is partly wrong

- `docs/GPT_ONLY.md` lines 611-617 say that on all four B1 lifts Hooking got zero length, so
  "the four correctly timed lift-offs and ends form no lift".
- In `results/r3_claude/r3_final/B1_answer.json`, lift 3 got a start fill at index 3536
  (`start_from_hint`), before its lift-off at 3580. So it has 44 s of Hooking (frames
  3537-3580).
- Lift 4 has no Hooking. Under the author's rule, lift 3's record therefore runs to the next
  Hooking or the end of the span: 3537-10038.
- That single record is the "1 invented" lift (IoU with true lift 3272-4952 is 0.22).
- So B1 lost lift 3 because lift 4 had no start. It was not lost because its own Hooking was
  empty.
- Fix: correct the paragraph. It also shows that one missing start can corrupt a
  neighbouring lift.

### 13. Items from the first review that are still open (checked, not assumed)

| first review | status now | evidence |
|---|---|---|
| 1 B "untouched" | fixed in README/RESULTS; **regressed** in dashboard and stale in WALKTHROUGH | findings 1, 9 |
| 2 GPT test attempts | fixed (table at `GPT_ONLY.md` 285-292) | |
| 3 fallback flaw reported | fixed (lines 120-126, 329-337) | |
| 4 lift columns first | fixed in README and dashboard | |
| 5 dashboard run pinning, names | partly: v4_960 is still offered (now captioned "not the chosen version") | `index.js` methods |
| 6 detector+GPT freeze | fixed (withdrawn) | `WITHDRAWN_FROZEN_detector_gpt.json` |
| 7 "step logic not the problem" | fixed | `RESULTS.md` 445-446 |
| 9 GPT_ONLY factual errors | fixed (caps, window size, 20 identical, 9 windows, 366 s, relay) | |
| 11 STATUS as pre-registration | moved and stamped; still no commits | finding 10 |
| 12 round-1 "3 tries" | **regressed** (gone from README row) | finding 6 |
| 14 `VLM_COMPARISON.md` line 28 "released frames ... 960x540" | **not fixed** (originals are 3840x2160) | lines 28-29 |
| 14 `VLM_COMPARISON.md` line 211 "trained pipeline starts lifts within about 2 s" | **not fixed** (dataset boxes only; on detector boxes at B the start median is 230 s) | line 211 |
| 14 `src/gptlog/frames.py` "gap is a cut" | not fixed | line 7 |
| 14 WALKTHROUGH "See README section 3" | README has no section 3 | `WALKTHROUGH.md` line 219 |
| 15 home path in `results/vlm_astra/full/*_usage.json` | not fixed | E1, D1 line 19 |
| 15 `scripts/train_detector.py` default path into another project | not fixed | line 33 |
| 15 `/opt/homebrew/bin/python3.11` in fetch scripts | not fixed | `fetch_site.sh`, `fetch_site_full.sh` line 9 |
| 16 duplication | not fixed (declared) | |
| 17 tests | now 91 pass | below |

### 14. A newcomer cannot tell in two minutes what the project's result is

- The first place a reader is misled: the first row of the README table (finding 6).
- The first place a reader gets lost: the README reports only the trained pipeline and calls
  the other method "owned and reported separately" (line 103-104). But:
  - `docs/GPT_ONLY.md` leads with a better-looking site B number (1 of 5 against 0 of 5);
  - the dashboard opens on that method.

  There are two "headlines" in two documents.
- `docs/GPT_ONLY.md` is hard to follow:
  - right after the summary, "Short version" (line 43) is about a different model and round
    (GPT-6.3, round 1, C1). Its rows say "frozen method, test";
  - "Rules followed" (line 67) still says "Development videos: E1 and D1 only (B1/B2 never
    became available). Test site: C", which is stale for rounds 2-4;
  - "frozen", "test", "practice" and "sealed" are used across four rounds and two model
    families.
- Fix:
  - Put one README paragraph above the table: two methods, one test site (B), the result
    of each, how clean each test is (see the protocol table below).
  - Move rounds 1-2 of `GPT_ONLY.md` under a "history" heading.
  - With n = 5, say plainly that 1 of 5 against 0 of 5 is not evidence that one method is
    better.

## Minor

### 15. Boundary table in `docs/GPT_ONLY.md` (lines 667-672)

- It quietly uses only complete true lifts (34 of 41). The text does not say so.
- With that restriction I get the start and lift-off rows exactly: 19 placed, 13 s, -3 s;
  32 placed, 16.5 s.
- For the end row I get median 9 s, signed -7 s, worst -435 s; the document has 10 / -8 /
  -436. That looks like a 0-based "second" compared with a 1-based frame id.
- So the summary line 26 "lift ends within 10 s" should be 9 s, or say which convention.
- With every reader lift (my literal reading of the caption) the start row is 23 placed,
  median 18 s.

### 16. Site B summary table in `docs/GPT_ONLY.md` (lines 16-22) compares unlike things

- Step accuracy is given per video for the reader (64%, 69%) and pooled for the trained
  pipeline (32%). Pooled for the reader: 65.9%.
- "Median start / end error (found lifts)" is over found **fully observed** lifts:
  - n = 3 for the reader (374 s is the middle of 19, 374, 743);
  - n = 4 for the trained pipeline.

### 17. The GPT round-1 freeze no longer holds

- `src/gptlog/api.py` now hashes to `c95f78...`, which differs from
  `results/gpt_only/FROZEN_gpt_only_v4_3.json`. It matches the round-2 and round-3 freezes.
- `docs/GPT_ONLY.md` lines 307-308 still promise "C2 ... will be run once with v4.3 ... No
  change to the frozen method will be made before that". C2 is now practice anyway (line 512).
- Fix: drop the promise.

### 18. Formatting and stale text in `docs/GPT_ONLY.md`

- A blank line at 291 breaks the attempts table (the C2 #3 row renders as a paragraph).
- Line 680: "The dashboard exporter ... reads only round 2 at present" is no longer true.

### 19. Small slips in `README.md`

- Line 121: `results/detections/` is "about 11 MB" and "in git". It is 21 MB, and nothing is
  in git yet.
- Line 57: "the round 1-4 development scores" should be 1-5.
- Line 27: "(9 windows, mostly Positioning)". Positioning is 48.1% of the 12,545 seconds,
  and 185 seconds are counted twice (two E1 windows overlap). Say "about half Positioning;
  185 s counted twice", as `GPT_ONLY.md` line 244 does.
- `docs/GPT_ONLY.md` line 52: "24 s / 204 s" are rounded from 23.5 and 203.5. Fine, but
  one decimal would match the table further down.

### 20. The dashboard's `human.balanced` (0.812) is macro F1

Balanced accuracy (mean per-step agreement) is 0.821.
`scripts/export_dashboard.py` lines 597 and 623 store `fs["macro_f1"]` under the name
"balanced". It is not shown in the page today, but the name will mislead the next person.

### 21. The owner's home folder appears in tracked result files

- Absolute `/Users/<owner>/Desktop/roboflow-crane-cycles/...` paths appear about 150 times
  in `results/r3_claude/**/*_answer.json` and `results/r4_claude/**/*_answer.json` (fields
  `hint_source`, `start_hint.source`).
- Also in `results/vlm_astra/full/{E1,D1}_usage.json` line 19, `scripts/train_detector.py`
  line 33, and `docs/review/FINDINGS.md` lines 269, 314.
- Fix: write paths relative to the project root.

### 22. `results/final_frozen/model.pkl` is a pickle in a public repository

Loading it runs arbitrary code. Say so, or store the tree as JSON.
`recognise.DecisionTree.rules()` already prints it.

### 23. The trained pipeline's lift log cannot be rebuilt from its step file alone

- Applying the dataset's lift rule to `results/final_frozen/exam_B/steps_offline.npz` gives
  17 records: 5 of 8 found and 12 invented.
- The reported log (`lift_log_offline.csv`, 13 records, 7 found, 6 invented) has R2 merges
  on top. For example, B1 2109-3255 and 3276-3361 become 2109-3361.
- That is by design, but say next to the files that the lift log is post-processed. Anyone
  who rescores the npz will otherwise get different numbers.

### 24. `runs/gpt_only/STATUS.md` ends with stray tool markup

Its last line is a closing tool-call tag. It is in an ignored folder, so not public, but it
is cited as a status file.

---

## Protocol: which reported number is what

| number | where | status | labelled correctly everywhere? |
|---|---|---|---|
| Trained pipeline, B: 0 of 5, 7 of 8, 6 invented | README 24, RESULTS 8, GPT_ONLY 20, dashboard | **test, partly clean**: det_final never saw B; code and model hashed 01:09:50 and unchanged; run once (no earlier B output found). But B's labels chose the cleaner settings and v3 features, and det_C trained on B frames | README row and RESULTS yes; README 74-76 and WALKTHROUGH 215 say "not run"; the dashboard says "unseen site"; the live_30s row is not live (finding 5) |
| Trained pipeline practice check with det_final: 0 of 2, 3 of 7, 5 | STATUS only | development | **buried** (finding 4) |
| Best case 25 of 28 | README 18 | development (folds used for choices; C after the fact) | labelled "best case", but the column says "tested on" (finding 6) |
| Round 0 site C 1 of 8 | README 20 | after the fact for the features | only in Limits |
| Rounds 1-5 (A, C, D, E) | README 21-23 | development | yes ("each held out in turn"; round 1 lost its "3 tries") |
| GPT-6.3 round 1, C1: 0 of 2, 3 invented | GPT_ONLY 54, 310-327 | **clean test** (frozen 23:12:42; crash re-freezes); scored before C2, against plan | yes |
| Claude round 2, C2: 2 of 6, 7 of 8, 1 | GPT_ONLY 474-483, dashboard | test (frozen 01:44:48, answers 02:12:47, scored 02:13:18); C2 frames had been read by round-1 readers (21 packs); separation by instruction | yes |
| Claude round 2, site A: 4 of 12, 14 of 17, 3 | GPT_ONLY 494-504 | test (same freeze, answers 02:31 / 03:08, scored 03:08:30); run after C2's score was seen, with no change in between | yes |
| Claude round 3 practice: 17 of 23 | GPT_ONLY 557-565 | development | yes |
| Claude round 3, B: 1 of 5, 4 of 8, 1 | GPT_ONLY 14-22, 600-609, dashboard | **test, clean code freeze (hashes match), but label separation by instruction only, and labels were on disk during the run** | "sealed before labels were opened" overstates it (finding 3); misattributed to GPT-6.3 (finding 2) |
| Hint-only variant on B | GPT_ONLY 619-624 | computed after the freeze, before scoring; not declared in the freeze | yes |
| "Take the edge" on B: 2 of 5, 8 of 8 | GPT_ONLY 626-630 | after the fact | yes |
| Round 4: 19 of 28, 38 of 41 | GPT_ONLY 637-658, dashboard | after the fact | yes |
| Boundary table (all 8 videos) | GPT_ONLY 667-672 | mixes practice and test, mostly practice | partly ("round 3 as frozen, all eight videos") |

## Checked and sound

- **Site B, trained pipeline (offline)**, scored from `lift_log_offline.csv` with my own
  matching: 0 of 5 timed right, 7 of 8 found, 6 invented, median start / end 230 / 75 s
  (start errors 48, 191, 269, 565; end errors 3, 21, 129, 708), accuracy 0.3169. **Matches**
  README, RESULTS, GPT_ONLY and the dashboard. Per video:
  - B1: 0 of 2, 3 of 4, 5 invented, 269 / 129 s;
  - B2: 0 of 3, 4 of 4, 1 invented, 191 / 21 s.
- **Site B, trained pipeline (live_30s)**: 0 of 5, 5 of 8, 2 invented, 159 / 385 s,
  accuracy 0.3185. Matches. The live_30s label is the problem, not the numbers (finding 5).
- **Site B, Claude round 3**, from the saved per-second labels with my own lift rule:
  1 of 5, 4 of 8, 1 invented, 374 / 12 s, accuracy B1 0.6360 and B2 0.6885. **Matches.**
  - The hint-only variant matches (B2 lift 4 +38/-14, 68.6%).
  - The post-hoc edge variant matches (2 of 5, 8 of 8, 0 invented, 64 / 10 s).
  - Round 4 matches (all eight 19 of 28, 38 of 41, 1).
- **Practice and other tables**, all matching:
  - GPT dev_v4_ref_idle E1, D1;
  - GPT C1 (0 of 2, 2 of 2, 3 invented, 512 / 373 s, 0.831, macro F1 0.713);
  - Claude round-2 practice round 4;
  - round-2 tests C2, A1, A2, including site A medians 78 / 19;
  - round 3 as frozen on six videos (17 of 23, 28 of 33, 1).
- **README development rows**: they equal `results/after_review/*/summary.csv`. These were
  not recomputed from raw outputs, because the dev rounds save no per-second predictions.
  - Best case: box_folds decision_tree pooled offline.
  - Round 0: detector_fold_C_960 decision_tree_noise.
  - Baseline: round1_dev v3.
  - Round 1: round1_dev_t0.5 v5.
  - Round 3: round3_dev v5tL.
- **Re-running the frozen B exam** in memory (scratch script, project code, tracked
  `model.pkl` and detections) reproduces both saved step files exactly, and the same lift
  records.
- **Counts table** (README 61-68): every number recomputed from the bundle.
- **Human agreement**, from `data/bundle/validation/`:
  - 10,936 of 12,545 = 87.17%;
  - per step 74.4 / 77.6 / 74.9 / 97.6 / 85.8%;
  - per window 72.2% to 98.1%;
  - 185 s counted twice;
  - boundary medians 4.5 / 1.5 / 29 / 3 / 0 / 12 s with n 6 / 8 / 9 / 11 / 5 / 2;
  - 23 unmatched boundaries (15 release-only, 8 re-annotation-only).

  All match `GPT_ONLY.md` 241-252 and the dashboard's 0.8717. The docs use it correctly: as a
  per-second figure, never next to an accuracy without the lift columns.
- **Freeze hashes**: all current files match `final_frozen/frozen.json` (10 code files and
  the model), `r3/FROZEN_r3.json` (10 code, 4 scoring, 2 hint files), `r2/FROZEN_r2_1.json`
  and `r3/B_SEALED.json`. Exception: `src/gptlog/api.py` against the GPT v4.3 freeze
  (finding 17).
- **The trained exam does not read B labels into the method**: `make_unit` loads the labels
  only for scoring, and R2 uses load events and frame ids (`dev_round.py` 42-50, 86). The
  frame ids come from the annotated stretches, as the README Limits say.
- **Tests**: `/Users/.../roboflow-terminal-trucks/.venv/bin/python -m pytest -q -p
  no:cacheprovider` printed "91 passed in 3.67s". Several tests skip without the bundle or
  frames (`tests/test_cycles.py` 89, `tests/test_vlm_astra.py` 53, 68,
  `tests/test_export_dashboard.py`).
- **Secrets**: none found.
  - I listed the 544 files git would track (`git ls-files --others --exclude-standard`).
  - I searched them for key-like patterns (`sk-`, `sk-ant-`, `AKIA`, `ghp_`, `github_pat_`,
    `AIza`, `xox?-`, `Bearer <long>`, private-key headers, and `api_key/secret/token/password = "<long>"`).
  - No hits. Keys are read from environment variables only (`scripts/vlm_astra.py` 704).
  - No `.env` or `.claude/` file is in the trackable list. No `.env` file was opened.
- **Images**: 21 trackable images (`docs/img/monitor_C2_960.jpg`, 20 PNGs in
  `dashboard/screenshots/`). I opened 5: the monitor still, `replay_desktop_3_hooking`,
  `replay_desktop_7_details_truth_on`, `accuracy_desktop_3_C2_lifts_first` and
  `replay_phone393_3_hooking`. All are full wide frames or tables, with workers small and
  far. No close-ups. The other 16 are the same replay views of the same videos. The videos
  (`dashboard/video/*.mp4`, about 150 MB) are ignored by `*.mp4`.
