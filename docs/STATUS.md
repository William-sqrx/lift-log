# STATUS (newest first)

Note on clock times (added 20 Dec 00:19, after the review): entries before 00:14 on 20 Dec
were stamped by hand. Two round-1 stamps were wrong (written "00:35" and "00:45" for runs
made at 00:02-00:04); they are corrected in place, from the result folders' file times.
From 00:14 on, every stamp comes from `date`.


## 00:43 Mon 21 Dec - the reader is now called "VLM reader" in the README, diagrams and dashboard
- Same method and same numbers. The model is named once, in README and ENGINEERING: Claude Opus 5.5.
- Run `scripts/allowance_scores.py` after every `scripts/export_dashboard.py`: it writes `dashboard/data/accuracy.js` from the exported data.

## 00:41 Mon 21 Dec - dashboard published as a web page
- Branch `gh-pages`: the dashboard with 854 x 480 copies of seven recordings, site E left out.

## 00:37 Mon 21 Dec - crane comparison, lift count and bottleneck; all designs scored by one rule on site B
- With 60 s allowed and lifting + positioning as one, on site B: trained pipeline 45.3%, sequence model 67.9%, Claude's first blind run 88.7%, Claude now 98.7%
  (after the fact), plain guess 58.0%. The strict test score of 66% is unchanged and stays in DETAILS and ENGINEERING.

## 20:45 Sun 20 Dec - lift times and steps with a time allowance; dark front page
- New measures, chosen after the strict score was known: lift time 98.6% right on a typical lift; steps 99.2% with 60 s allowed and lifting + positioning as one
  (a plain guess gets 76.5%). Strict 89.2% and the site B test (66%) are still shown. `scripts/allowance_scores.py`, run after `export_dashboard.py`.

## 20:16 Sun 20 Dec - dashboard front page for the site manager; README demo recorded from it
- `dashboard/index.html` is new: slow lifts, the extra crane minutes, cost with your own rate. The earlier page is now `dashboard/details.html`, same checks.
- `scripts/record_dashboard.mjs` records the demo. `make_readme_media.py` is gone. A2: 66 extra minutes in the log, 65 in the labels. After the fact, not a test.

## 20:08 Sun 20 Dec - short README, demo clip, diagrams and runbook
- README is now the short version; the long one with every table is `docs/DETAILS.md`. New: `docs/RUNBOOK.md`.
- Diagrams come from `scripts/make_readme_charts.py`; the numbers in them are in `results/readme_numbers.json`.

## 19:59 Sun 20 Dec - sharp reading adopted: 89.2% of seconds with the right step (was 83.3%)
- Claude read the steps again from uncut camera pixels. Sealed, then scored once. After the fact, not a test. Lift scores unchanged.
- Dashboard, README tables and `results/step_scores.json` now use `results/sharp/`. Waiting got worse (91% to 84%); so did D1 and E1.
- Detector clues for the reader: stopped before an answer, to limit token use.

## 19:30 Sun 20 Dec - the main score is now the step score
- William's decision, after all results were known: the main score is the share of seconds where a method gives the
  person's step. Lift timing stays as the second score; no lift number changed.
- Current reader: 83.3% of 73,240 s. On the nine stretches a second person labelled again: second person 87.2%, reader
  87.0%. Always saying Positioning: 50.0%. After the fact, not a test. Weakest step: Lifting, 57.4%.
- New: `src/liftlog/stepscore.py`, `scripts/step_scores.py` -> `results/step_scores.json` (reads the sealed answers only).
- README tables and the dashboard's scores page lead with it. The dashboard now shows the step-times layer's steps with
  round 8's lifts.

## 18:25 Sun 20 Dec - step-times layer sealed and scored once
- Frozen 18:02:57, run on all eight videos, sealed and scored 18:22:18. After the fact, not a test.
- Median error, 28 fully seen lifts: lift-off 16 -> 3 s (3 lifts without an answer), placed 203.5 -> 77.5 s,
  release 14 -> 3.5 s. Right step: 76.4% -> 83.3% of seconds. Lift starts and ends are not moved.
- Separate recheck from the raw labels: 84 step times compared, 0 differ.
- Weak spots are listed in docs/PICTURE_READING.md. The dashboard does not show this layer.
- Dashboard text corrected: round 8 does not use the general person detector (rounds 6 and 7 did).

## 18:10 Sun 20 Dec - V-JEPA 2 scored; dashboard, README and docs brought up to date
- V-JEPA 2: inner totals 64.5 (v6) and 63.5 (v7) against 76 for v2_dino. v6 took the 4th pooled test
  look: 7 of 28 timed right. v2_dino stays the headline. Details: docs/SEQUENCE_MODEL.md.
- Dashboard: round 8 is the current version (tied to its seal), round 7 is kept as the version before,
  every lift row shows its lift-off time, and only methods with an answer are listed.
- README: rounds 7 and 8 and the sequence model in a generated table, labelled as not a test.
- Home-folder paths removed from result files, except 17 whose SHA-256 is recorded in a seal or freeze
  file (rounds 3, 5 and 6). Changing those would break the seals.

## 06:14 Sun 20 Dec - review 2 (docs/review/FINDINGS_2.md): fixed in my files
No retuning; results, freezes and exam outputs unchanged.
 1  README and WALKTHROUGH now agree that the B run happened once at 03:45 (walkthrough 7e).
 2  "no training" / GPT-only wording replaced: links go to docs/PICTURE_READING.md; round 1
    GPT-6.3 via a relay, rounds 2-4 Claude agents, round 3 uses det_final's crane box.
 3  Seal wording as given by the coordinator (README, RESULTS 8): local file times only.
 4  Practice check of the frozen recipe (0 of 2, 3 of 7, 5 invented) is in the RESULTS
    first table, in section 8 and in the README.
 5  "Everything is causal" removed; live_30s rows of the B exam labelled "30 s lag + R2
    (not live)"; walkthrough says R2 looks ahead.
 6  README table is now site B only (both methods, status column, reader's after-the-fact
    fix marked); RESULTS first table has "scored on (status)", B and the practice check
    first, best case last, "3 tries" and "8 tries" back on the round rows.
 7  scripts/rerun_exam_b.py re-runs the frozen exam from files in git and compares: all 8
    outputs identical. print_tables.py --readme regenerates every doc table; the number
    check is described as a guard (skips integers up to 10). scripts/MoCIV_SHA256SUMS.txt
    tracked, fetch scripts read it; scripts/fetch_bundle.sh added (not run: no downloads).
    The picture reader cannot be re-run from the repo; README says so.
 8  My docs cite only tracked files (results/, docs/); runs/ citations removed earlier.
 10 results/final_exam_B/README.md kept as a guard so --run-b refuses a second run (the
    script itself is hashed, so it was not edited); docs say times are local file times.
 11 CC BY 4.0 link, "changes were made", list of derived material, agent-log and
    Claude-reader disclosure, pickle warning (22) added to README.
 13 walkthrough "README section 3" fixed; train_detector.py default now runs/weights/ in
    this project; fetch scripts use ${PYTHON:-python3}.
 19 README slips gone with the rewrite (116 lines). 21: no home paths in my docs/scripts.
 23 RESULTS 8 explains the 17-record vs 13-record difference (generated from the files).
Not mine: 9, 12, 14-18, 20, 24 (picture reader, dashboard); 21's answer.json paths and
FINDINGS.md lines. Disagree: 10 "make the first commit now" (commits not allowed here);
7 "check small integers" (the pool holds every small integer, so it would always pass;
stated as a limit instead); 16 duplication still declared, not fixed.

## 03:46 Sun 20 Dec - the frozen site B run (once, on the coordinator's word)
03:45 scripts/final_exam.py --run-b: hash check passed, ran once. Its output folder was then
moved into results/final_frozen/exam_B/ (coordinator: B scores only under final_frozen and
docs). Per video / per lift from saved outputs (scripts/exam_report.py).
Site B, offline: timed right 0 of 5, found 7 of 8, invented 6; start/end/length median
230 / 75 / 366 s; acc 32%, macro F1 0.35. B1: 0 of 2, 3 of 4, 5 invented. B2: 0 of 3, 4 of 4,
1 invented. live_30s: 0 of 5, 5 of 8, 2 invented.
Label: det_final never saw B's pictures, but earlier rule versions were scored on B as a
test fold and settings were chosen with those scores in view; not an untouched test for the
rules. No tuning after this; ideas are under "after the exam, not tested" in docs/RESULTS.md.

## 01:29 Sun 20 Dec - display files done (results/detections_display/, README there)
All 8 videos, full length: C1, C2 (det_C, never saw C); E1, D1, A1, A2 (det_C full-length
runs, written to results/detections/detections_C/full/; det_C trained on every 25th second
of the first 80% of these videos); B1, B2 (det_final, never saw B; not scored). Load = the
adopted tracker settings (0.3 candidates, 0.5 heights), with track ids.

## 01:10 Sun 20 Dec - final pipeline frozen; site B detections exist (not scored)
- det_final detections: results/detections/detections_final/valid/ (last 20% of A1, A2, C1,
  C2, D1, E1) and results/detections/detections_final/B/B1.csv, B2.csv (all 10,039 + 8,110
  seconds). Nothing on B was scored or looked at.
- scripts/final_exam.py --prepare (01:09): thresholds from det_final's validation seconds
  (crane 0.05, module 0.55), v5tL tree trained on 11,021 seconds of A, C, D, E; frozen in
  results/final_frozen/ with SHA-256 of model and code. Practice check of that recipe
  (det_final, last 20% of A, C, D, E only, 7 lifts, 2 seen start to end): offline timed
  right 0 of 2, found 3 of 7, invented 5; live_30s 0 of 2, 4 of 7, 4.
- The code files hashed in results/final_frozen/frozen.json must not change before the B
  run (final_exam.py --run-b refuses otherwise). Run only when the coordinator says so.

## 00:56 Sun 20 Dec - det_final trained (never saw site B)
Trained on the first 80% of A, C, D, E (1,765 images; 441 validation images from the last
20%), 6 epochs, 55.3 min, exit 0. Validation mAP50-95 by epoch: 0.774, 0.792, 0.833, 0.829,
0.836, 0.842 (results/datasets/det_final_training_metrics.csv). Kept checkpoint_best_total.pth
only (other checkpoints deleted, about 0.7 GB). Detection now running (about 9 frames/s):
last 20% of A, C, D, E, then all of B1, B2 into results/detections/detections_final/
(B not scored), then final_exam.py --prepare.

## 00:53 Sun 20 Dec - ROUND 5 result (results/round5_dev): NOT adopted; development stops here
v7 (sustained pick-up) pooled offline: timed right 1 of 9, found 9 of 15, invented 5,
start/end/length median 155.5 / 108 / 190 s (v5tL: 4 of 9, 11, 5, 26 / 12 s). Worse: a
module being carried does not stay detected for 10 s in a row, so real pick-ups come late
or never. Rounds 4 and 5 brought no gain; by the stopping rule the adopted version stays
v5tL (round 3).

## 00:53 Sun 20 Dec - ROUND 5 rule (fixed before the run), lift timing first
Per-lift look at the adopted v5tL (practice data): of the 5 fully seen lifts not timed
right, 3 come from pick-up errors: a false pick-up before the real lift-off splits A2's lift
(start +205 s), and a missed pick-up makes R2 glue C2's lifts 5990 and 7101 together. The
other 2 start 120-140 s early (Idling read as Hooking).
Rule: a pick-up needs the module to stay at least 0.5 of its height away from where it was
first seen for 10 seconds in a row while detected (a "sustained" pick-up), instead of one
second. Variant v7 = v5tL with this. Adopt if lifts timed right rises by at least 1 with
(found - invented) not falling, or (found - invented) rises by at least 1 with timed right
not falling. Reported either way.

## 00:53 Sun 20 Dec - disk space (coordinator: keep 6 GB free)
Free space was 6.4 GB; now 11 GB. Removed (all my own derived files, all rebuildable):
runs/det_smoke (smoke-test detector, 807 MB); runs/motion_960 (change maps from the deleted
960 copies, 1.0 GB); runs/det_C and runs/zoom_A: last.ckpt, last_ema.pth,
checkpoint_best_ema.pth (about 1.45 GB; checkpoint_best_total.pth kept, it is the one every
result used); data/det_holdout_C (det_C training images, 317 MB); data/zoom_A (zoom training
images, 842 MB); data/det_smoke (7 MB). runs/det_final untouched while it trains.
Consequence: detector_fold_C_v4_960, site_A_full and site_A_full_balanced can no longer be
re-run without rebuilding the maps; all three had already been re-run and matched
(results/after_review/). reproduce.py now skips them by default and says so.

## 00:52 Sun 20 Dec - check after the usage-limit pause
Nothing died: det_final training is in its last epoch (epoch 5 of 0-5); chain_final.sh and
chain_display.sh are waiting on it. Review fixes, display README and C1/C2 display files
were finished before the pause.

## 00:33 Sun 20 Dec - priorities from William (via coordinator) and running jobs
- Lead metric from now on: lift timing (timed right within 60 s, then median start / end /
  length error, then invented). Step accuracy is secondary and is not traded for timing.
  Round 3's adoption already followed this order.
- Display files for the dashboard: results/detections_display/ (README.md there). C1, C2
  written (det_C, never saw C). Queued: E1, D1, A1, A2 (det_C full-length runs, partly seen
  sites) and B1, B2 (det_final, never saw B; not scored).
- Running: det_final training (A, C, D, E) -> runs/chain_final.sh: detections on the last 20%
  of A, C, D, E and on all of B1, B2 (results/detections/detections_final/, B not scored),
  then scripts/final_exam.py --prepare (fit on A, C, D, E, freeze). Then runs/chain_display.sh.
- track.py gained load track ids (return_ids) for the display; reproduce.py shows round 1
  and round 3 numbers unchanged.

## 00:25 Sun 20 Dec - ROUND 3 result (results/round3_dev): v5t and v5tL ADOPTED by the lift rule
Pooled offline, LOSO A, C, D, E on det_C:
- v5   (round 1):        timed right 2 of 9, found 10 of 15, invented 10; start/end median 27/98 s; acc 61%, F1 0.55
- v5t  (track at 0.3):   timed right 4 of 9, found 13 of 15, invented 8;  start/end 26.5/17 s; acc 49%, F1 0.44
- v5tL (v5t + R2):       timed right 4 of 9, found 11 of 15, invented 5;  start/end 26/12 s;   acc 49%, F1 0.44
By the fixed rule v5t beats v5 (found-invented 0 -> 5, timed 2 -> 4) and v5tL beats v5t
(5 -> 6, timed equal): v5tL adopted. BUT per-second scores fell a lot, all at site A
(A: acc 13%, F1 0.16; C improved to 66% / 0.58): A's Positioning seconds become Returning
(2,920 s), Lifting and Hooking. The A-fold tree splits on "still modules in view", a count
that depends on the site's yard and on the tracking threshold. So the step SECONDS inside
lifts at A are wrong even where the lift times are right.

## 00:25 Sun 20 Dec - ROUND 4 rule (fixed before the run)
v6 = v5tL without the feature static_modules_now (a site-dependent count). Adopt if pooled
offline macro F1 rises by at least 0.01 over v5tL AND (found - invented) and timed right
do not fall. Reported either way.

## 00:25 Sun 20 Dec - ROUND 3 rule (fixed before any round-3 run)
Diagnosis (practice data, C2 only, pick-up events vs true lift-offs; no step or lift scores
looked at): with tracking candidates at the presence threshold (0.60) the tracker finds 5
pick-ups in C2 for 8 lifts; at 0.4 it finds most but stutters; at 0.3 it finds 8 events,
7 of them 17-150 s after a true lift-off. The moving module's score dips below 0.6, the
track breaks and its travel restarts from zero. Low-score association is standard in
trackers. Disclosed: 0.3 was picked after looking at C2's pick-ups (practice site).
Rule: track candidates at score >= 0.3 (box features unchanged, still at the presence
threshold). Variants: v5t (v5 features with this tracker) and v5tL (v5t + R2).
Same protocol as rounds 1-2. Adopt v5t if, pooled offline, (found - invented) rises by at
least 1 and timed right does not fall, against v5; same test for v5tL against the adopted one.

## 00:24 Sun 20 Dec - ROUND 2 result (results/round2_dev): R2 NOT adopted
Pooled offline, LOSO A, C, D, E on det_C (per-second scores unchanged by R2: acc 61%, F1 0.55):
- v5:  timed right 2 of 9, found 10 of 15, invented 10 (found - invented = 0)
- v5L: timed right 0 of 9, found 9 of 15, invented 5 (found - invented = 4)
Invented lifts halve, but timed right falls 2 -> 0, so by the rule it is not adopted.
Why: where the tracker misses a pick-up (6 of 8 C2 lifts, E1), R2 glues a real lift onto
the one before; and merged lifts keep the earlier piece's early start.
(live_30s rows for v5L are not live: R2 uses pick-ups seen after lift-off.)

## 00:24 Sun 20 Dec - ROUND 2 rule (fixed before any round-2 run)
Diagnosis behind it (practice data, round-1 v5 offline, looked at just before this entry): most invented lifts
are one true lift cut into pieces (C1's first lift -> 3 records; C2 2727-4598 -> 2; A1 -> 3),
and a new load (a module picked up, track.py) appears 20-220 s after each true lift-off in
A1, A2, C1, D1 and 2 of 8 C2 lifts; E1 never gets a load.
Rule R2 ("a new lift needs a new load"), offline post-step on our lift records: a load event
is a second where a module becomes the load (track.follow, 0.5 heights). Within a recording
span, a record of ours during which no load event happens is merged into the record just
before it if the gap between them is at most 60 s (start of the first, end of the second;
step seconds added, the gap counted as Idling); otherwise it is kept.
Scored as dev_round variant "v5L" (v5 tree + R2), LOSO A, C, D, E on det_C, same as round 1.
Adopt only if, pooled offline, (lifts found - lifts invented) rises by at least 1 AND lifts
timed right does not fall, against v5. Reported either way.

## 00:20 Sun 20 Dec - independent review (docs/review/FINDINGS.md): what I fixed, what I did not
Lift rule fixed by the coordinator at 00:15, before any further run: "lift found" = time
IoU >= 0.5 (as before); "lift timed right" = found AND start and end both within 60 s
(fully observed lifts only); "invented" = unmatched records. Lead with these, then median
start/end error, then step accuracy. Applied to every existing run by re-running it
(scripts/reproduce.py): all saved numbers came back identical, and the re-runs with the new
scores are kept in results/after_review/ (written once).
New numbers (offline cleaner):
- dataset boxes, 5 folds: timed right 25 of 28, found 40 of 41, invented 6
- detector, site C (round 0 tree): timed right 1 of 8, found 7 of 10, invented 9
- round 1 LOSO A,C,D,E: v3 timed 1 of 9, found 11 of 15, invented 8;
  v5 (load rule 0.5) timed 2 of 9, found 10 of 15, invented 10; v5 (0.3) 4 of 9, 10, 13.
  So on lifts round 1 is mixed, not a clear gain (per-second macro F1 0.52 -> 0.55).
- site A full-size test: timed right 0 of 3 for every variant.
Fixed (my files):
 1  B "sealed/untouched": removed from README and here; README now says no site is
    untouched for the trained pipeline, lists which choices used which sites. det_final
    (A, C, D, E only) is still unseen-B.
 4  README headline leads with lifts timed right / found / invented; 87.2% is shown only as
    a per-second figure with the lift columns beside it, and with "9 windows, mostly
    Positioning".
 7  "step logic is not the problem" removed from docs/RESULTS.md (2 places), replaced by
    what is shown; walkthrough had no such line.
 8  boundary table: one rule (one-to-one, closest first) for ours, misses counted in found
    lifts and in lifts not found (evaluate.pair_one_to_one, boundary_errors; tests added).
 11 STATUS moved to docs/STATUS.md (tracked); wrong hand stamps corrected; `date` from now.
 12 headline row says "best of 3 tries on the same data".
 13 the dev rule's flattery (same cameras, same day) is stated under the round-1 table.
 14 walkthrough "a tracker would add nothing" rewritten to agree with round 1; "what next"
    updated; mAP now given as crane 0.93 / module 0.66; README mentions GPT method and dashboard.
 15 cited evidence moved into git: results/detections/ (det_C and zoom_A detections),
    results/steps/ (per-second outputs), symlinked from runs/ so scripts still work;
    weights folder now LIFTLOG_WEIGHTS_DIR; requests/Pillow added to requirements; layout no
    longer claims "never overwritten" (detector_fold_C_960 was re-run once; reproduce shows
    its old rows identical; site_A_full and recognise.py likewise checked by reproduce).
 16 added as failure modes: the box-noise model is too kind (independent 9.2% drops filled
    by the 5 s hold); module_dy_10s keeps an "up in the picture" assumption; only annotated
    stretches are used (README limit). yolo.py docstring says it is only the label format.
 17 tests added: track (3), lift scores and boundary pairing (3), number check (2): 80 pass.
Not fixed / disagree:
 - 2, 3, 5, 6, 9, 10 concern the GPT method and dashboard (not my files).
 - 16 duplication (best_boxes vs best_with_score, spans vs spans_of): left; the twins live
   in other owners' code.
 - 17 site_a.py part scoring has no unit test (experiment, not in the main path).
 - Pre-registration before 20 Dec 00:14 cannot be proven from this file (no commits, by
   instruction). Only the reproduce check (same code -> same numbers) is offered.

## ROUND 1 started 00:00 Sun 20 Dec - protocol and rules (fixed before any run)
Protocol (coordinator, William asleep):
- Site C has been seen and tuned against: it is a PRACTICE site from now on.
- [CORRECTED 00:19 after review] This line first said "Site B is the SEALED final exam".
  That was wrong for the trained pipeline: B was a published test fold, one of the four
  sites used to choose the cleaner settings, the v3 features and the v4 decision, and
  det_C trained on B frames. No site is untouched for the trained pipeline. What still
  holds: det_final never sees B, and round 1 did not use B.
- Development: leave-one-site-out over A, C, D, E.
Detector models and what they saw:
- det_C (existing): first 80% of A, B, D, E (every 25th s). Used ONLY for development on
  practice sites; never run on B. Out-of-sample frames for it: all of C, last 20% of A, D, E.
- det_final (training now): first 80% of A, C, D, E (every 25th s), originals decoded at
  1/4 size. Never trained on B; the only detector whose B detections may be used for the
  "detector + rules" row on B.
Round-1 rule: the step recogniser is trained on the DETECTOR's outputs (out-of-sample
frames only). Development score = LOSO over A, C, D, E on det_C's out-of-sample frames
(train on three sites' out-of-sample frames, test on the fourth's), pooled per-second
macro F1 with the offline cleaner; lifts and boundaries reported too. A new variant is
adopted only if pooled macro F1 >= baseline + 0.01. Every variant is reported.
Baseline = tree v3 features on detector boxes ("detboxes").

### 00:02 round 1, run 1 (results/round1_dev), LOSO A,C,D,E on det_C out-of-sample seconds
Pooled offline macro F1: v3 0.522 (baseline), v5 (+load tracking) 0.465, v5m 0.464. Not adopted.
Per site v3/v5: A 0.525/0.379, C 0.503/0.467, D 0.378/0.786, E 0.159/0.318.
Diagnosis (practice data): the tracker needs 1.0 module heights of travel to call a module
"the load", but annotated lifts travel only 0.6 to 1.9 heights (A1 0.89, E1 0.61), so A1 and E1
never get a load; and once found, the load is held through the next idle/hook (false box 94-100% on C).
Rule fixed before run 2: same protocol, lift_travel 0.3 and 0.5 (two runs, both reported;
adopt only if pooled macro F1 >= 0.532).

### 00:04 round 1, run 2 (rule written 00:03, before the run) (results/round1_dev_t0.3, results/round1_dev_t0.5)
Pooled offline macro F1 (v3 baseline 0.522 in both):
- lift_travel 0.3: v5 0.535; acc 0.597; 23 records for 15 true lifts, 10 matched; start/end median 29/46 s
- lift_travel 0.5: v5 0.546; acc 0.606; 20 records for 15, 10 matched; start/end median 27/98 s
  (v3: acc 0.551, 19 records, 11 matched, start/end median 153/61 s); live_30s 0.489 vs 0.471
- per site v5(0.5): A 0.580, C 0.509, D 0.786, E 0.159 (E has 385 s and one partial lift)
ADOPTED: v5 with lift_travel 0.5 (+0.024 over the bar of +0.01). Caveat: 0.5 was picked over 0.3
on the same practice data, so the gain is slightly flattering. Lift counting did not improve
(10 matched vs 11); Idling F1 0.42, Positioning seconds still go to Lifting/Idling/Hooking.

# Status (updated by the agent as it works)

Last update: 19 Dec, ~20:00

## Done
- Answer-key check: cycle logic fed the true activity labels reproduces
  metadata/cycles.csv exactly (41 of 41 records, every field; 28 fully observed).
- Step recogniser on the DATASET's boxes (best case: module-box presence partly encodes
  the answer), leave-one-site-out, all 5 folds. Cleaner = order-of-work rule + Viterbi,
  switch cost 20, min step 20 s (chosen on dev folds A, B, D, E).
  - v1 features (frozen before C): site C offline accuracy 0.539, 16 records vs 10 true,
    start error median 306 s. Cause: two features assume "up in image = up in world";
    C1 is a ground-level camera. -> results/box_folds_v1/
  - v2 = v1 minus those two: C 0.716. Reading the v2 trees showed they mostly time the
    module ("Hooking for the first ~190 s"). -> results/box_folds_v2/
  - v3 (final) = v2 with the clock replaced by "distance travelled since the module
    appeared" (any direction). Chosen on dev folds only (dev offline acc v2 0.822 -> v3
    0.839). -> results/box_folds/
  - v3 pooled over 5 folds, decision tree, offline: step accuracy 0.846, macro F1 0.853,
    46 records vs 41 true, 40 matched (IoU >= 0.5); fully observed matched: start error
    median 3 s, end 12 s, cycle time 10 s (means are larger: one site-E lift with a 6-min
    idle inside, and one C1 lift split in two).
  - Baselines pooled: always-Positioning 50% accuracy, 0 lifts; hand rules ~46%.
- 28 pytest tests pass (cycle rules + answer key, features incl. "never uses the
  future", cleaner grammar/min-length/causality, scoring, tree).
- Detector code ready and smoke-tested (1 epoch on D, 1 min; MPS works; ~27 fps
  inference). Monitor video renderer tested on site E with dataset boxes.

## Running (21:15)
- Detector training, held-out site C: started 21:00:53. RF-DETR Nano, train A, B, D, E
  every 25th second (1,867 train / 466 valid images), 6 epochs, res 384, batch 2 x
  accum 4, MPS. ~9.8 min per epoch -> expected finish about 22:00.
  Free memory 23-34% (watchdog at 22%). Log: runs/logs/train_C.log
  Epoch 0 validation (A, B, D, E last 20%): mAP50-95 0.768.
- Frames: all sites done (C at ~21:12).

## WHERE THINGS STAND (23:45) - stopped at a clean point
Reported result for a new site = the 960 baseline at site C (README section 3).
Done tonight: 960 baseline C; v4 (960 clues) dev decision + C; tree trained on detector
boxes (dev-chosen, C: macro F1 0.39 -> 0.47, cycle-time median 191 -> 70 s, accuracy
46 -> 45%); full-size zoom design built, trained and scored end to end on site A (bad);
post-hoc balanced-threshold check (still bad); human-vs-human boundary table; README,
WALKTHROUGH, monitor replay + still; 71 tests pass; zero commits.
Not done / what remains:
- Full-size design on held-out site C: needs a zoom detector trained on A, B, D, E
  originals (~1 h) and site B originals (B2 stuck at 4,100 of 8,110 files).
- v4_full at site C (needs B change maps), second detector fold (B).
- The actual fix the results point to: keep hold of the module / lifting frame from lift
  to unhook (tracking) and train the step recogniser on detector boxes. Not started.
Results folders: results/detector_fold_C_960, detector_fold_C_v4_960, v4_dev,
box_folds_v4_960, site_A_full, site_A_full_balanced. Previews: runs/preview_full/.

## SITE A RESULT (23:37) - bad, reported as is
Chosen on validation: stage2_v4_full (validation macro F1 0.370). TEST: 23% of seconds
right, macro F1 0.14, 8 records for 4 true lifts, 1 matched. Every variant is poor on
test (best test accuracy 59%, stage1_v4_full). Causes found in the files:
- The module threshold chosen on validation is 0.05 for both stages: validation has a
  module box in ~95% of seconds and only 19 s of Idling, so "box present" F1 is highest
  when the detector almost always reports a module. With that, there is almost never
  "no module", so Returning / Idling get no evidence, and the cleaner cannot leave
  Positioning (it needs a Returning) -> long stretches called Lifting.
- The validation part (3 lifts) is not like the test part: 19 s of Idling vs 975 s.
Post-hoc check, rule fixed now (after seeing the test result, so labelled as such):
choose the threshold by balanced presence accuracy (mean of recall on present and on
absent seconds) on the same validation part; everything else unchanged ->
results/site_A_full_balanced/.

## v4 at site C (23:25): does not help
Dev decision (rule above): v3 0.555 vs v4_960 0.532 macro F1 -> v3 stays. Site C
reported anyway: v4_960 46% / 0.39, same as v3. Reason: the tree trains on dataset boxes,
which never show a module box on an idle module, so it cannot learn "box but nobody
moving = Idling". v4_full at C not run: site B originals incomplete (needed to train).

## Idea added 23:30, AFTER seeing the site C failure (disclose as such)
Train the tree on the detector's own boxes (validation parts of the training videos, which
the detector did not train on) instead of annotation boxes + noise. Rule fixed before
running: decided on dev sites only (leave-one-dev-site-out on those validation parts);
adopted for site C only if its best dev macro F1 is >= 0.01 above the best
annotation-trained variant. Site C reported either way if run.

## data/frames/ is GONE (23:20)
All 960 copies deleted (A, B, D, E at 22:20; C at 23:20). What still holds 960-size
images: data/det_holdout_C (the 960 detector's own train/valid/test images, hard links
that kept those files) and data/det_smoke. Scripts that need a 960 picture now decode the
original at 1/4 size (data.read_frame_960; mean difference to the old copies 3.3 grey
levels). 960 change maps (runs/motion_960/) were computed before deletion.
Monitor replay of the 960 run: runs/videos/monitor_C_offline.mp4 (166 s), still in
docs/img/monitor_C2_960.jpg (full wide frame).
B originals: B1 complete (10,039), B2 stuck at 4,100 of 8,110 files since ~22:50.

## Now (23:14)
- Site-A zoom detector trained 22:13-23:12 (58.4 min, 4 epochs; validation mAP50-95
  0.597, 0.637, 0.667, 0.658 on whole frames + windows of the validation part). Free
  memory went down to 23% during it (watchdog at 22%), no stop.
- Running: two-stage detection on A2 10690-23609 (~35 min), then scripts/site_a.py and
  box metrics on the test images. Site A result expected ~23:55.
- Change maps from originals done for A1, A2, C1, C2, D1, E1; B originals still arriving.

## 960 baseline, site C (done 22:12) -> results/detector_fold_C_960/
Primary (tree with measured noise, v3, offline): 46% of seconds right (always-Positioning
54%), macro F1 0.39, 16 records for 10 true lifts, 7 matched, cycle time median error
191 s. Same tree on dataset boxes at C: 88%. Cause, from the files: at C1 (ground camera)
the module is found in only 45% of Positioning seconds; and in Idling / Returning the
detector reports a module about half the time (yard / installed modules). Box mAP50-95
on C test images 0.792 (crane 0.925, module 0.658).
- data/frames/ 960 copies of A, B, D, E deleted at 22:20 (detections, change maps and
  previews done). C1, C2 960 copies kept for the 960 monitor replay; delete after.

## Now (22:12)
- 960 C-holdout detector trained: 59.1 min, 6 epochs, validation mAP50-95 per epoch
  0.768, 0.795, 0.833, 0.823, 0.839, (last in log). Chain running: site C test split,
  COCO box metrics, detections on validation parts + C1/C2, detector_fold (960 baseline)
  -> results/detector_fold_C_960/, expected ~22:40.
- Site A originals complete (.done_A 22:01, all 34,506 frames present).
- data/zoom_A built: train 1,243 whole + 1,243 windows; valid 390 + 390; test 522 + 522
  (every 20 s, every 5 s where no module box).
- Change maps: 960 copies done for all 8 videos; originals for A1, A2 running.
- Site-A zoom detector training started 22:13 (4 epochs, same memory settings,
  ~14 min per epoch) -> ~23:10; two-stage detection on A2 10690-23609 (~35 min)
  -> scripts/site_a.py -> site A result about 00:30. Cross-site C full-size after that
  (needs B, C, D, E originals + a second zoom detector trained on A, B, D, E): not tonight
  unless everything runs clean; the 960 baseline remains the reported site C result.

## ORDER CHANGE 21:35 (William): site A complete loop first, full-size zoom design
Site C cross-site with full-size comes after. The 960 C-holdout training finishes and is
scored as planned (results/detector_fold_C_960/).

### Site A split (fixed 21:35, before any site-A full-size result)
A1 and A2 are two different camera installation sessions (bundle README: "one video =
one camera installation session"; different positions; 5 vs 12 lifts at different
times, so not the same lifts from two cameras). No wall-clock times are given, so
"later in time" is only defined inside a video. Cuts at lift boundaries:
- train:      A1 all (frames 1-7168, 14558-21498; lifts 1-5) + A2 segment 1 (1-7477;
              lifts 1-5)                    = 10 lift records, 21,586 s
- validation: A2 10690-17358 (lifts 6-8)    =  3 lift records,  6,669 s
- test:       A2 17359-23609 (lifts 9-12)   =  4 lift records (3 fully observed, the 4th
              runs to the end of the recording), 6,251 s. Touched once.
The 960 C-holdout detector saw A2 frames up to frame 19530, so it is NOT used for site A;
everything for site A is trained on the train part only.
Caveat for the write-up: same site, same cameras, same crane, later in time -> flatters
the system vs a new site; 3-4 test lifts. Site C stays the honest "new site" number.

### Note on a code dry run (22:17)
scripts/site_a.py was run once with FAKE detections (annotation boxes plus small random
noise) to check that the code runs end to end. It printed validation and test numbers
for those fake boxes. No design choice was made from them and they are not results;
the outputs were deleted. The real run uses the trained detector's boxes.

### Zoom-stage previews (mechanics check, dataset boxes): runs/preview_full/
A1 seconds 120 (Hooking), 800 (Lifting), 3000 (Positioning), 4300 (Hooking), 5500
(Positioning); E1 150, 260, 400, 650. Left: 960 copy enlarged; right: original pixels.
Checked by eye: the window lands on the module, the lifting frame and the slings; the
cells that changed (red) sit on the moving lifting frame, cables and the people at the
module; full size shows more of them than the 960 copy. Work-area views only.

### Full-size zoom design (what I chose)
- ONE RF-DETR Nano (2 classes, 384 input, same memory settings), trained on two kinds of
  pictures from the train part: whole frames (stage 1) and 1280x720 full-resolution
  windows cut around the module (stage 2; boxes re-expressed in window coordinates,
  position jittered so the module is not always centred; also windows with no worked-on
  module). One model used twice is simpler than two and needs one training run.
  At 384 input a 1280-px window gives 3.3 original pixels per input pixel vs 10 for the
  whole frame: 3x more detail per side.
- At run time per second: stage 1 on the whole frame -> crane box, rough module box.
  Window centred on that module box (or, if stage 1 has none, on the last module position
  of the past 60 s); stage 2 on the window -> module box in full detail. Past only.
- Picture-change clues (v4_full) from the original pixels, as described below.
- Choices made on the validation part only: score thresholds, box noise for training the
  tree, stage 2 on/off, v3 vs v4_full features. Test part scored once at the end.

## PLAN CHANGE 21:30: full-size frames (William: no shrinking)
Originals (3840x2160) arriving in data/frames_full/ (coordinator runs the downloads).
1. 960 baseline: the training running now (960x540 frames) finishes untouched; site C is
   scored exactly as planned and saved as results/detector_fold_C_960/ ("960x540 frames").
2. Plain fact for the write-up: the detector resizes every input to 384 px, so feeding it
   originals instead of 960 copies changes nothing. Detail only helps where the system
   looks at full-resolution pixels.
3. What I chose for the full-size design (and why):
   - Stage 1 (whole frame, 384 px): the same detector -> crane box, module box.
   - Stage 2 (full resolution where the work is): frame-to-frame change computed on the
     ORIGINAL pixels, then summed into 24x24-pixel cells (160x90 grid). Clues read from
     the cells inside windows placed from stage 1: the module, a band above it (slings,
     lifting frame, hook), a wider window around it (people and things moving near the
     module: share of "active" cells), the crane box; minus the whole picture's median
     change (light, clouds, shake). Past seconds only.
   - Same clues computed from the 960 copies too ("v4_960"), so the effect of full size
     is measured on its own, not mixed with the effect of motion clues.
   - NOT doing (yet) a second "zoom" detector trained on full-res crops: another ~1 h
     of training at ~27% free memory, and the weak spot (Idling vs Hooking: is anyone
     working at this module?) is about activity, which the change clues measure directly.
     Decided on validation data: if the 960 detector's module boxes on the training sites'
     validation frames are already well placed, location is not the bottleneck.
   - Check mechanics first on E and D (first originals to arrive): stills of full-res work
     windows with boxes and clues drawn -> runs/preview_full/ (wide work-area shots only).
4. Selection rule (fixed now, development data only, never site C): trees trained
   leave-one-development-site-out on A, B, D, E (annotation boxes + measured noise),
   scored on DETECTOR boxes of the last 20% of each held-out development video; metric =
   pooled per-second macro F1, offline cleaner. A motion variant replaces v3 only if
   >= 0.01 higher; "full size helps" only if v4_full >= v4_960 + 0.01.
   Site C reported for v3 (960), v4_960 and v4_full whatever happens.
5. Human-vs-human gap (data/bundle/validation/activity_boundary_pairs.csv, matched pairs,
   |offset_sec|), recomputed: Idling>Hooking median 4.5 s (n 6, max 58); Hooking>Lifting
   1.5 s (n 8, max 24); Lifting>Positioning 29 s (n 9, max 224); Positioning>Returning 3 s
   (n 11, max 116). Also 23 boundaries only one of the two annotators placed.
6. Estimate: 960 baseline on site C ~22:40. Full-size result needs all originals
   (~23:00) + change maps (~30-40 min, 3 processes) -> v4 decision and site C ~00:30.
   data/frames/ (960 copies, 5.5 GB) deleted after the 960 baseline + 960 change maps.

## Plan for detector fold (decided before it runs)
- Primary result: recogniser = decision tree (v3) trained on annotation boxes with noise
  measured on validation frames (last 20% of training videos). Threshold also from
  validation. Secondary rows (tree without noise, hand rules, always-Positioning) for
  context only.
