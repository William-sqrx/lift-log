# Lift log: full method, scores and limits

The short version is the [README](../README.md). This page has every number and its status.

**What it does.** From one fixed camera on a modular construction site, it writes one
record per module the crane installs: when the lift started and ended, and the seconds
spent in each step (Hooking, Lifting, Positioning, Returning, Idling). Three methods were
built and compared: a trained pipeline (an RF-DETR detector finds the crane and modules, a
tracker follows the module being carried, rules turn that into steps and lifts), a
picture reader (AI agents read the frames and answer timing questions), and a small learned
sequence model over movement and picture features.

**How it was tested.** The data has 5 sites with 41 labelled lifts. The first two methods were
developed on practice sites, then frozen (code and model hashed), then run once on site B.
That run is the only test here. There are two scores:
- **Main score, the step score**: for how many seconds does the method give the same step as
  the person who labelled the video?
- **Second score, lift timing**: a lift is "timed right" when both its start and its end are
  within 60 s of the human labels.

Lift timing was the main score until 20 Dec 2026. It was changed after all the results below
were known, because one disagreement about where a lift ends makes the whole lift wrong even
when nearly every step matches. Both scores are shown everywhere, and no lift score was changed.

**In one line.** On the one site kept aside, the best method gave the right step for 66% of
seconds and timed 1 of 5 lifts right. After more work on the same videos the current version
gives the right step for 89% of seconds and times 26 of 28 lifts, but those numbers are not a
test: the method was adjusted on those videos. How it does on a new site is not known yet.

## Result on site B

<!-- tables:site_B -->
| method | status of this number | seconds with the right step | lifts timed right | lifts found | lifts invented | start / end error, median |
|---|---|---|---|---|---|---|
| Picture reader (Claude agents read the frames; start window from the trained detector's crane box) | test, once; method frozen 03:44:01; kept from B's labels by instruction only | 66% | 1 of 5 | 4 of 8 | 1 | 374 / 12 s |
| Trained pipeline (detector + load tracking + rules) | test, once; detector never saw B, but earlier rule versions were scored on B and settings chosen with that in view | 32% | 0 of 5 | 7 of 8 | 6 | 230 / 75 s |
| Picture reader, fix made after seeing the exam | not a test (after the fact) | 71% | 2 of 5 | 8 of 8 | 0 | 64 / 10 s |
| Always say Positioning | reference, no model | 25% | - | - | - | - |

Site B: 8 lifts, 5 seen from start to end. Timed right = found and both start and end within 60 s. With 5 lifts, 1 of 5 against 0 of 5 does not show that one method is better.
<!-- /tables:site_B -->

What these numbers can and cannot carry:
- **Neither test is perfectly clean.** The trained pipeline's detector (det_final) never
  saw B's pictures, but earlier versions of its rules were scored on B as a test fold, and
  settings were chosen with those scores in view. The picture reader was frozen at 03:44:01
  (local file time). The trained exam wrote B's true lift times into project files at about
  03:45. The reader ran on B from 03:46 to 04:14, kept away from those files by instruction
  only. Hashes of its answers were recorded at 05:51:59, before scoring. There were no git
  commits at the time, so file times are the only record.
- **The trained pipeline had already failed its own practice check.** Before the B run, the
  frozen recipe timed 0 of 2 lifts right on the practice sites' held-back seconds (3 of 7
  found, 5 invented); see [docs/RESULTS.md](RESULTS.md) section 8.

## After the exam: better scores, but not a test

After the site B run, work went on with all eight videos in view. These numbers show what the
current versions do on footage they were adjusted on. They cannot show how the methods do on
a new site, and they should be expected to drop there.

### Step by step (main score)

The current picture reader against the person's labels, over all eight videos:

<!-- tables:steps -->
| step | labelled by the person | reader gives the same step | when the reader says it, it is right | when it differs, the reader mostly says |
|---|---|---|---|---|
| Idling | 139 min | 84% | 91% | Returning |
| Hooking | 165 min | 93% | 94% | Lifting |
| Lifting | 247 min | 65% | 95% | Positioning |
| Positioning | 611 min | 100% | 87% | Lifting |
| Returning | 59 min | 82% | 78% | Idling |
| **all** | 1221 min | **89%** | | |

On the 9 stretches a second person labelled again (3.5 of 20.3 hours), the second person gives the first person's step for 87% of seconds and the reader for 91%. Always saying Positioning would get 50% over all videos. "Not sure" (0 s) counts as wrong. After the fact, not a test.
<!-- /tables:steps -->

On the stretches two people labelled, the reader agrees with the first person more often than the
second person does. That does not make it better than a person: its rules were written after looking
at mistakes against the first person's labels. Lifting is the weak step: the reader often says a
module has arrived while the person still calls it lifting.

**What changed last.** The reader used to get shrunken pictures. It now reads the steps from uncut
pieces of the 3840 x 2160 originals, with clearer definitions, and chooses where to zoom in. Every lift
was read again, right or wrong. The pictures, the definitions and the way of looking changed together,
so the gain cannot be put down to one of them. Two of the eight videos (D1 and E1) got worse.

### With a time allowance

Two people rarely press the button at the same second. So here a second also counts as right when the person gives the same step within a few
seconds of it. The same allowance is given to a plain guess, to show how much the allowance itself is worth. These measures were chosen after the
strict score was known. All eight videos, not a test.

| allowed at each change | five steps | always Positioning | lifting and positioning as one | always Positioning |
|---|---|---|---|---|
| none (strict) | 89.2% | 50.0% | 96.4% | 70.3% |
| 10 s | 91.1% | 51.1% | 97.8% | 71.3% |
| 30 s | 93.0% | 53.1% | 98.8% | 73.4% |
| 60 s | 94.3% | 56.3% | 99.2% | 76.5% |
| 180 s | 96.4% | 68.2% | 99.4% | 87.0% |

One minute is the longest allowance used in the README. Hooking up and lifting often last only a few minutes, so with three minutes even a plain guess does well and the
score says little.

**Lift times.** Over the 28 lifts filmed from start to end, the length is 18.5 s off on a typical lift, which is 98.6% right. The average is 96.6%, because two lifts are off
by more than a minute, the worst by 408 s.

### Every method

<!-- tables:later -->
| method | seconds with the right step | lifts timed right | lifts found | lifts invented | start / end error, median | what this number is |
|---|---|---|---|---|---|---|
| **Picture reader, current version (round 8 + sharp reading)** | 89% | 26 of 28 | 39 of 41 | 1 | 12.5 / 10 s | after the fact: adjusted on these same videos |
| Picture reader, the version before (round 7) | 73% | 23 of 28 | 38 of 41 | 2 | 20 / 10 s | after the fact: adjusted on these same videos |
| Simple baseline: round 7's lifts and ends, each start set to the end of the lift before | 64% | 15 of 28 | 35 of 41 | 5 | 54 / 11 s | after the fact: shows how much of the lift score needs no look at the start |
| **Learned sequence model (motion + DINOv2)** | 58% | 11 of 28 | 33 of 41 | 12 | 55 / 36.5 s | each site scored by a model that never trained on it; design choices saw every site |
| Same, motion only | 62% | 8 of 28 | 33 of 41 | 11 | 84 / 21 s | each site scored by a model that never trained on it; design choices saw every site |
| Same, with people detections | 60% | 8 of 28 | 31 of 41 | 13 | 62.5 / 18 s | each site scored by a model that never trained on it; design choices saw every site |
| Same, V-JEPA 2 in place of DINOv2 | 59% | 7 of 28 | 30 of 41 | 9 | 115 / 30 s | each site scored by a model that never trained on it; design choices saw every site |
| Same networks, settings chosen by the step score | 58% | 9 of 28 | 33 of 41 | 16 | 147 / 29.5 s | each site scored by a model that never trained on it; design choices saw every site; chosen after the main score changed |
| Always say Positioning | 50% | - | - | - | - | reference, no model |

All 8 videos: 41 lifts, 28 seen from start to end. With the start limit widened from 60 s to 90 s (end still 60 s), the current version times 26 of 28 right: 27 starts are within 60 s and 27 within 90 s. On the five videos not used for practice in rounds 5 and 6 it times 22 of 23 right; round 6 had 11 and round 7 had 20.
<!-- /tables:later -->

**Inside each lift.** A last layer on round 8 reads the moments between start and end more closely.
It was the step before the sharp reading, which now sets the steps in the tables above. Neither
moves any lift's start or end, so the lift scores are round 8's own.

<!-- tables:step_times -->
| moment | lifts | typical error, round 8 alone | with the step-times layer | within 30 s, before and after |
|---|---|---|---|---|
| start (hook-up begins) | 28 | 12.5 s | 12.5 s | 25 of 28, then 25 of 28 |
| lift-off (module leaves the truck) | 25 | 16 s | 3 s | 21 of 28, then 24 of 25 |
| placed (only fine work left) | 28 | 203.5 s | 77.5 s | 1 of 28, then 8 of 28 |
| release (empty frame leaves) | 28 | 14 s | 3.5 s | 27 of 28, then 27 of 28 |
| end (hook is back) | 28 | 10 s | 10 s | 25 of 28, then 25 of 28 |

Total waiting time over all videos: 139 min in the labels, 172 min from round 8 alone, 141 min with the layer. Seconds with the right step: 76.4%, then 83.3%. After the fact, not a test. Lift starts and ends are not moved by the layer.
<!-- /tables:step_times -->

Lift-off and release are now close. "Placed" is still weak. Three lifts have no lift-off time, because
the reader contradicted itself and the method does not guess. The waiting total is close to the labels
partly because errors cancel: slightly fewer waiting seconds are right than before.

What to know about these numbers:
- **What changed in the picture reader.** It no longer uses the trained detector's crane box.
  A lift now starts when the lifting frame has settled over the module *and* workers are at
  it, whichever comes later; the two are asked separately. Long stretches without a lift are
  looked at a second time in close-up. A start it cannot place is shown as "not placed", not
  as a made-up time.
- **What the two misses are.** In one, the labels count a second crane return minutes after
  the first, and the reader stops at the first. In the other, the module was raised, put down
  and raised again, and the reader starts from the second raising.
- **The learned sequence model gives the fairer number**, because no site's score comes from a
  model trained on that site. It does well on sites A and B and times nothing right on site C.
  Its weak spot is telling waiting from hooking. A video model (V-JEPA 2) did not fix that.

## What works and what does not

- **Lift ends are the easier part; starts are the hard part.** On the site B test the picture reader's
  lift ends are a median 12 s off, the trained pipeline's 75 s. Starts, the moment the
  lifting frame goes onto a module, are off by minutes for both (medians 374 s and 230 s).
  The version tested there often could not tell whether the frame rests on the module or hangs
  just above it; the trained pipeline only notices a lift once the module has moved.
- **Knowing which module is being worked on is the open problem.** The detector finds the
  crane well and modules less well (box mAP50-95 0.79 overall: crane 0.93, module 0.66). It
  loses the module while it is seated against the building, and it boxes modules nobody is
  working on. Following the carried module helped on the practice sites (lifts timed right
  1 -> 4 of 9) but did not carry over to B.
- **Given the dataset's own module boxes, the rules time 25 of 28 lifts right.** Those boxes
  exist only while a module is being worked on, so they carry part of the answer. This
  shows the rules work when told which module matters, not that the problem is solved.
- **The trained pipeline's lift log is post-processed.** A lift with no new pick-up is
  merged into the one before (rule R2). R2 looks ahead, so the version on B is offline only.

## Limits

- 41 lifts in total; site B has 8 (5 seen from start to end). One lift more or less moves
  every score.
- Daylight only, one country, 8 camera views, 1 frame per second, and only the stretches
  the annotator labelled (long waits were cut out).
- No site is untouched any more, for any method. A fair test needs new footage; the steps
  for running one are in [docs/NEW_FOOTAGE.md](NEW_FOOTAGE.md).

## How to run

Python 3.11 with `requirements.txt`. Run Python that reads `data/` with `python -I`.

```bash
scripts/fetch_bundle.sh                      # annotation bundle -> data/bundle/ (checksum-checked)
scripts/fetch_site_full.sh A                 # one site's original frames (A..E; all five about 15 GB)
python -I -m pytest -q                       # tests
python -I scripts/rerun_exam_b.py            # re-run the frozen site B exam from files in git, compare
python -I scripts/reproduce.py               # re-run the development tables from saved detections, compare
python -I scripts/step_scores.py             # the step score, from the sealed answers
python -I scripts/print_tables.py --readme   # regenerate every table in docs/DETAILS.md and docs/RESULTS.md
python -I scripts/check_readme_numbers.py    # flag numbers in the docs not found in results/
```

The first two need the network; the re-runs need only the bundle and files in git (no
frames, no GPU). The number check is a guard, not a proof: it skips integers up to 10 and
accepts any matching value in the results. The picture reader cannot be re-run from this
repository: its questions were built outside the project folder, and only its answers and
scores are in `results/`. Training and detection commands are in
[docs/RESULTS.md](RESULTS.md#how-to-run-every-stage).

## Where the details are

- [docs/RESULTS.md](RESULTS.md): every stage and table of the trained pipeline, with
  what each number is (development, after the fact, or test).
- [docs/PICTURE_READING.md](PICTURE_READING.md): the picture-reading method. Round 1
  was read by GPT-6.3 through a relay; later rounds by Claude agents (claude-opus-5-5) in a
  working session. The site B row uses round 3, which takes the trained detector's crane
  box as a hint for where the lift starts. The current version is round 8.
- [docs/SEQUENCE_MODEL.md](SEQUENCE_MODEL.md): the learned sequence model, with its plan
  and every look at a test score.
- [docs/NEW_FOOTAGE.md](NEW_FOOTAGE.md): how to run and score the current version on a
  video nobody has scored.
- [docs/WALKTHROUGH.md](WALKTHROUGH.md): every part in plain words.
- [docs/STATUS.md](STATUS.md): the working log, with rules written before each run.
- [docs/review/](review/): two independent reviews; STATUS lists what was fixed.
- `dashboard/`: a replay viewer, documented in its own README. Its videos are not in git; one
  command rebuilds them from the frames.

## Data, credit, privacy and how this was built

Data: **MoCIV - Modular Construction Installation Video dataset**, Byungjoo Choi, Zenodo
record 24707712, https://doi.org/10.5281/zenodo.24707712 (2026), licensed
[CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). The dataset is not included.
This repository contains material derived from it, with changes: result tables,
per-second step labels and detections in `results/` and `dashboard/data/`, one
wide frame and one sped-up clip (`docs/img/`).

Privacy: the footage shows construction workers from far away; faces were not blurred in
the dataset. Images here are full wide frames only, with no close-ups or crops of people.
One short clip is committed (`docs/img/demo.mp4`): one lift, whole wide frames, made smaller and sped up.
The live dashboard (branch `gh-pages`) shows small copies of seven recordings; site E is left out because a worker is close to that camera.

Built with an AI coding assistant (Claude Code). Most documents are working logs of AI
agents (a coordinator and several builders), and the picture reader is itself Claude
agents. `results/final_frozen/model.pkl` is a Python pickle: loading it runs code, so
load it only from a copy you trust (the same tree is printed in `tree_rules.txt`).

Licence: the code is under the MIT licence (see [`LICENSE`](../LICENSE)). Material derived from MoCIV (step
labels, the frames and the clip) stays under the dataset's CC BY 4.0 licence, with
credit to its author.
