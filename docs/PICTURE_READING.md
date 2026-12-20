# Timing crane lifts by reading pictures: GPT-6.3 (round 1) and Claude agents (rounds 2-8)

**Where to start.** The current version is round 8 (near the end of this file). Site B's exam is round 3
and is the only test; everything after it was done with all eight videos in view. The summary below
covers rounds 1 to 4.

## Summary (rewritten 20 Dec after the second review, `docs/review/FINDINGS_2.md`)

**Who read the pictures.** Round 1: GPT-6.3 Astra through the SoCheap relay. Rounds 2, 3
and 4: Claude reader agents (model `claude-opus-5-5`, as the agents reported it), started by
the agent writing this document, reading the pictures inside the same working session. The
relay had run out of quota. **Round 3, the one tested on site B, also uses a trained
detector's output**: the crane box from det_final (trained on sites A, C, D and E) sets the
window in which the start is searched. It is not a "no training" method.

**What was tested and how.** The reader looks at whole frames every 30 s to find lifts. It
then answers yes/no questions on full-size close-ups, narrowing down to the second, about
when the lift starts, when the module leaves the ground and when the empty hook is back.
Round 3 was tuned on six practice videos (E1, D1, C1, C2, A1, A2). It was frozen at 03:44:01,
with code hashes in `results/r3/FROZEN_r3.json`, then run once on site B (B1 and B2). Site B
had not been used for tuning it.

What can be shown about the separation from site B's labels, and no more:
- The B answers were saved at 03:58 (B1) and 04:14 (B2).
- B's true lift times already existed in other project files from about 03:45: the trained
  pipeline's exam output, `results/final_frozen/exam_B/`, and `docs/RESULTS.md`. The reader
  agents had filesystem access. They were kept from those files by instruction, not by a
  technical barrier.
- The coordinating session wrote the hashes of the answers at 05:51:59, after this agent was
  interrupted by a usage limit. The scores were computed after that, at 05:52:29.
- The repository has no commits, so local file times are the only record of when anything
  was written.
- An observation, not proof: B1 scored 0 of 4 lifts found, which is not what answers written
  with the labels in view would look like.

**Site B result (round 3 as frozen; the headline for this method; never replaced):**

| Site B, 8 lifts (5 seen from start to end) | This method (round 3) | Trained pipeline (its own frozen exam, offline) |
|---|---|---|
| Lifts timed right (start and end within 60 s) | 1 of 5 | 0 of 5 |
| Lifts found | 4 of 8 | 7 of 8 |
| Lifts invented | 1 | 6 |
| Median start / end error, over found lifts seen from start to end | 374 / 12 s (n = 3: starts 19, 374, 743 s) | 230 / 75 s (n = 4) |
| Step accuracy, B1 and B2 pooled | 65.9% | 31.7% |

With n = 5, 1 of 5 against 0 of 5 is not evidence that either method is better.

**What works.** The reader finds lifts in most camera views, and times the module leaving the
ground and the hook coming back. Over all eight videos (round 3 as frozen; mostly practice
videos, see the boundary table), placed lift-offs are within a median of 16.5 s and placed
lift ends within 10 s.

**What does not work.** The start of hooking. The reader often cannot tell whether the frame
is resting on the module or hanging just above it.
- On B1 the reader said the frame was already down at the first picture of every start
  window.
- The frozen fallback then put three starts at their lift-offs, so those three lifts had no
  Hooking.
- The fourth lift (lift 3) had 44 s of Hooking. But the lift-counting rule runs a lift until
  the next Hooking. Lift 4 had none, so lift 3's record ran on to the end of the video, and
  it is the 1 invented lift.
- So B1 found none of its 4 lifts, though their lift-offs and ends were close. One missing
  start can also spoil the lift before it.

**Practice did not carry over.** On the practice videos, 17 of 23 lifts were timed right.
That flatters the method, because it was tuned there. Site B gave 1 of 5. An offline fix
(round 4, below) finds 4 of 4 on B1 and times 1 of 2 right. It was made after the exam, with
all eight videos seen, so it is not a test.

# History: rounds 1 and 2

The sections from here to "Round 3" record how the method got there. Round 1 used GPT-6.3
through the relay, round 2 used Claude reader agents, and neither used a detector. The
original question for round 1 was how good a lift log GPT-6.3 Astra could produce on its own,
with no detector, no trained step classifier and no training on this data.

## Round 1 short version: GPT-6.3 through the relay (corrected 20 Dec 00:53 after the independent review, `docs/review/FINDINGS.md`)

Headline rule, fixed 20 Dec 00:15 for every method and added to this document after the
review: a lift is **found** if a reported lift overlaps it (IoU >= 0.5, one to one); it is
**timed right** if it is found, was seen from start to end, and both its start and its end
are within 60 s; **invented** = reported lifts that match no true lift.

| run | video | lifts timed right | found | invented | median start / end / length error | step accuracy |
|---|---|---|---|---|---|---|
| round 1 (GPT-6.3), practice | E1 | 1 of 2 | 3 of 3 | 0 | 24 s / 204 s / 196 s | 0.847 |
| round 1 (GPT-6.3), practice | D1 | 0 of 1 | 3 of 3 | 0 | 62 s / 27 s / 89 s | 0.883 |
| **round 1 (GPT-6.3), test** | **C1** | **0 of 2** | 2 of 2 | **3** | **512 s / 373 s / 884 s** | 0.831 |
| round 1 (GPT-6.3), test | C2 | not run (relay out of quota) | | | | |

On the one test video that ran, the lift log is wrong: no lift is timed within a minute,
one lift start is 17 minutes off, and 3 lifts are invented. The 83% of seconds that are
right come mostly from long Positioning stretches and do not mean the lift log is close to
a human one. Do not read the step accuracy without the lift columns.

Code: `src/gptlog/` (pipeline, prompts, frames, API client, scoring), command
`scripts/gpt_liftlog.py`, tables `scripts/gpt_summary.py`, offline tests
`tests/test_gptlog.py`. Answers and scores: `results/gpt_only/<run>/`. Request traces
(no image data, no key): `runs/gpt_only/<run>/`. Token ledger: `runs/gpt_only/usage_total.json`.
(Everything under `runs/` is local only and not in the repository; `.gitignore` excludes it.)

## Rules followed (round 1)

- Round 1 development videos: E1 and D1 only (B1/B2 were not available at the time). Round 1
  test site: C (C1, C2, 10 lifts). Rounds 2-4 changed this; see their sections. No site C frame was sent to the model, no site C label was read and no
  site C score was computed before the method below was frozen and time-stamped.
- Nothing from the labels reaches the model for the video being processed: no times, no
  step counts, no lift count. The model sees pictures, their times, and its own earlier
  answers about the same video.
- Pictures: the original 3840x2160 frames. Whole frames are reduced only for orientation
  (finding the site, coarse labels); every picture used to time a boundary is a crop at
  full camera resolution (or at most 1024 px wide when the crop is wider than that).
- Scoring is the same code as the main pipeline (`liftlog.evaluate`): per-second step
  accuracy and macro F1, lifts matched at IoU 0.5, start / end / cycle-time errors for
  fully observed true lifts only.
- The model is reached through a third-party OpenAI-compatible relay (SoCheap), not
  directly from OpenAI. The model name is as the relay reports it. Full-resolution crops
  of the site footage were sent to that relay; at a customer that needs their approval.
- Budget: caps on billed input tokens (8 M development, 12 M test, 20 M total) were
  enforced until 19 Dec 23:55; William then raised the total to 30 M and later removed
  the caps. Usage is still recorded per run; a run stops at 3x the tokens expected
  from the practice runs, as a guard against bugs.

## How it works (the frozen method)

The model is asked many small questions instead of one big one. Each request is a normal
Responses API call with pictures attached as `input_image` (detail high) and a strict JSON
schema for the answer. At most 3 requests run at a time.

1. **Site.** 8 whole frames spread over the video, reduced to 1280 px wide. The model
   describes the camera view and the crane and draws two boxes: where modules are hooked
   (pick-up zone) and where they are set down (installation zone). One request.
2. **Coarse steps.** Whole frames every 10 s, reduced to 768 px wide, in overlapping
   chunks (24 pictures per chunk plus 6 pictures of context on each side). For every
   picture the model names the step. Runs shorter than 2 samples are merged into their
   neighbours.
3. **Order of work.** Where the coarse labels skip a step (for example Hooking straight to
   Positioning), the missing step is inserted so that both of its boundaries get their
   own question. The intent was zero length, but **the frozen stitching gives every
   inserted step at least 1 s** (only the idle-probe steps below may stay empty). This is
   a flaw of the frozen method: on C1 it closed lifts that had not ended (see the C1
   result). Where the hook comes back and the next Hooking starts with no wait in between,
   an Idling step is inserted too; this one stays empty unless the model finds a stop in
   the boundary question (dev D1 had one such wait that the coarse pass missed).
4. **Where to look.** For each change between two steps, the model gets 3 reduced whole
   frames around it and draws one box around the place where the change can be seen. If
   that fails, the site zone is used.
5. **Boundary question.** For each change, a window of the 10 s coarse change plus 20 s
   on each side (about 50 s in all, for example 410-460 s):
   a full-resolution close-up of that box every 2 s, plus a reduced whole frame every 5th
   picture. Before them, one reference picture from earlier in the current step (same
   close-up plus a whole frame), so the model can compare "how it looked during the step"
   with the new pictures. The question names the current step and the next step and
   describes the physical event that marks the start of the next step. The answer is
   "in_window" plus the second, or "before_window" / "after_window" (the window is moved,
   at most twice) or "no_change". If there is no usable answer the midpoint of the coarse
   change is used. That fallback overrides the model: if it said "after this window"
   three times, the boundary is still put at the coarse midpoint, the one place it had
   ruled out. It fired 0 times in the frozen dev runs (1 of 13 in dev_v2 D1) but **13 of
   24 times on C1** (6 after three "before/after this window" answers in a row, 7 after
   "no change", mostly on inserted steps).
6. **Stitch.** Boundaries are put in time order (a later boundary is never allowed before
   an earlier one) and turned into a label per second. Lifts are then cut with the same
   rule as the main pipeline (`liftlog.cycles.find_cycles`).

All prompts are quoted in full at the end of this document.

### Frozen

- **Frozen at 2026-12-19 23:12:42 +08:00**, before any site C request.
- File: `results/gpt_only/FROZEN_gpt_only.json` (settings plus SHA-256 of every method
  file; the command refuses to run on site C if any of those files changed).
- Settings: zero-shot (no worked examples), reference picture on, order-of-work fill-in on,
  idle probe on, one answer per question, default reasoning effort.
- Test plan: C1 then C2, one run each, all runs kept, scored only after both runs are done.
- **Crash fix, re-frozen at 2026-12-19 23:23:09 +08:00** as
  `results/gpt_only/FROZEN_gpt_only_v4_1.json`. The first C1 run (23:13 to 23:21, 71
  requests) stopped with an `IndexError`: for the last change of the recording the model
  answered "after this window", and the code tried to move the window past the end of the
  video. Now that answer is taken at face value (the change is at the edge of the
  recording). No setting changed; nothing from site C labels or scores was looked at. The
  crashed run's log and trace are kept (`runs/gpt_only/test_C_gpt_C1_attempt1_crash.log`,
  `runs/gpt_only/test_C_gpt/C1_attempt1_crash_trace.jsonl`, (local only, not in the repository)); its tokens count against
  the test budget. C2 had already started under the v4 code when the crash was found; the
  fix only changes what happens in that crash case.
- **Second crash, re-frozen at 2026-12-19 23:41:11 +08:00** as
  `results/gpt_only/FROZEN_gpt_only_v4_2.json`. The C2 run under the v4 code (23:21 to
  23:40, 168 requests) hit the same error near the end of the recording. Its answers
  were only held in memory and were lost, so C1 and C2 both had to be run again. Two
  safety changes, no method change: every model answer is now also written to the
  trace (text only), and a boundary question that raises an error falls back to the
  coarse midpoint instead of stopping the whole video. The two crashed runs cost
  4,890,790 test input tokens and produced no result.

## What was tried on the development videos

All runs below are on E1 (32 min, 3 lifts, 2 fully observed) and D1 (61 min, 3 lifts, 1
fully observed). Runs marked "reuse" keep the site and coarse answers of `dev_v2` and only
redo the boundary questions, so the difference between them is only the boundary stage.

| run | what changed | video | step acc | macro F1 | lifts reported / true / matched | start err (s) | end err (s) | cycle err (s) | input tokens |
|---|---|---|---|---|---|---|---|---|---|
| dev_v1 | first version | E1 | 0.800 | 0.779 | 3 / 3 / 3 | -26, -35 | +20, -417 | +46, -382 | 719,330 |
| dev_v2 | sharper step wording (when Hooking and Positioning begin; waiting above the next module is Idling) | E1 | 0.848 | 0.838 | 3 / 3 / 3 | -16, -29 | +0, -407 | +16, -378 | 659,557 |
| dev_v2 | same | D1 | 0.822 | 0.799 | 3 / 3 / 3 | +60 | +63 | +3 | 755,836 |
| dev_v2_rep2 | v2 boundary questions asked again (reuse) | E1 | 0.847 | 0.837 | 3 / 3 / 3 | -16, -31 | +0, -407 | +16, -376 | 519,054 |
| dev_v2_rep2 | same | D1 | 0.822 | 0.799 | 3 / 3 / 3 | +62 | +61 | -1 | 546,576 |
| dev_v3_ref | + reference picture (reuse) | E1 | 0.875 | 0.861 | 3 / 3 / 3 | -16, -31 | +0, -407 | +16, -376 | 580,637 |
| dev_v3_ref | same | D1 | 0.852 | 0.838 | 3 / 3 / 3 | +60 | +83 | +23 | 615,327 |
| dev_v4_ref_idle | + idle probe (reuse) = **frozen method** | E1 | 0.847 | 0.837 | 3 / 3 / 3 | -16, -31 | +0, -407 | +16, -376 | 599,339 |
| dev_v4_ref_idle | same | D1 | 0.883 | 0.873 | 3 / 3 / 3 | +62 | -27 | -89 | 622,566 |
| dev_v4_ref_idle_fewshot | + worked examples from the other dev site (reuse) | E1 | 0.807 | 0.780 | 3 / 3 / 3 | -16, -31 | -24, -417 | -8, -386 | 623,011 |
| dev_v4_ref_idle_fewshot | same | D1 | 0.879 | 0.869 | 3 / 3 / 3 | +60 | -25 | -85 | 753,222 |

Reading the table:

- Every run found all 3 lifts on both videos and reported no extra lift. Timed right
  (start and end within 60 s): 1 of the 3 fully observed lifts in every run.
- The E1 end error of about -407 s is the same in every run. In E1's second lift the
  crane stops for 366 s (about 6 minutes) in the middle of the lift; the annotation keeps
  that wait inside the lift, the staged method ends the lift before it, and no prompt
  change moved it. The pictures can show it: the full-size single-request run kept that
  stop inside the lift (end error +37 s, `docs/VLM_COMPARISON.md`).
- dev_v1 to dev_v2: sharper wording of when Hooking and Positioning begin helped on E1
  (0.800 to 0.848). Kept.
- Reference picture: +2.8 points on E1 and +3.0 points on D1 against dev_v2. Kept. But
  see the spread below: one of the E1 gains came from a boundary that moved 52 s between
  two runs with the same settings.
- Idle probe: on D1 it found a real stop between the hook coming back and the next
  Hooking (end error +83 s became -27 s). On E1 it found nothing and changed nothing; the
  E1 drop from 0.875 to 0.847 is the run-to-run spread of one boundary (below). Kept.
- Worked examples (few-shot, 5 strips around true boundaries of the other dev site): -4.0
  points on E1, -0.4 on D1, more tokens. Dropped. A first attempt failed outright: with
  the examples, requests went over the API limit of 50 pictures per request; strips were
  then made sparser (one picture every 3 s) and the close-up step widens automatically if
  a request would still exceed 48 pictures.
- Not tested, for budget: higher reasoning effort on every question (the probe showed it
  is accepted), and the native `video_read` tool inside this staged method. The
  single-request baseline (`docs/VLM_COMPARISON.md`) used `video_read`; probes put a
  prefilled `video_read` picture at about 350 tokens and an `input_image` (detail high,
  768x432) at about 395 tokens, so cost is similar; `input_image` was kept because it
  lets the method choose exactly which crops the model sees.
- William's idea (walk in time order carrying the state, compare with a reference frame,
  constrain with the order of work, re-check without the state): built as the reference
  picture plus the order-of-work fill-in, with the coarse pass as the "cold" check that
  does not carry state. A strict second-by-second walk was not built; the boundary
  question already carries the state ("now it is Hooking; when does Lifting begin?").
  How often the state-carrying question disagreed with the cold pass, frozen method on dev:
  E1 15 changes and D1 14 changes; the model never answered "no change"; it said "the
  change is after this window" for 3 of 15 (E1) and 3 of 14 (D1), each time a
  Lifting>Positioning or Idling>Hooking change that the coarse pass had put 50-110 s too
  early; in all of those the moved window got a definite answer. The final boundary was
  more than 20 s from the coarse change for 5 of 15 (E1) and 4 of 14 (D1).

### Run-to-run spread (same settings, asked twice)

- Boundary questions, dev_v2 settings, 27 changes on E1 and D1 asked twice: 24 identical,
  3 moved by 2 s; largest difference 2 s.
- Boundary questions with the reference picture (dev_v3_ref vs dev_v4_ref_idle, 25
  changes in both): 20 identical, 3 moved by 2 s, 2 moved by 46 s and 52 s (D1
  Lifting>Positioning, E1 Idling>Hooking). Both were changes where the window had to be moved, which is where
  the model is least sure.
- Coarse pass, E1 asked twice: 188 of 193 samples got the same step (97.4%).
- Because plain repeats agree almost always, the frozen method asks each question once.
  Asking three times and taking the median would cost about 3x on the boundary stage
  and was not affordable on the development budget after the experiments above. The
  test did not bear this out: on C1 the questions that mattered were the uncertain ones.

### Development cost

About 7.5 M input tokens went into development (ledger, phase "dev"), plus about
1.0 M on the single-request baseline runs, which are outside this ledger.

## Reference numbers for comparison

**Two humans on the same footage.** A second person re-labelled 9 windows in 7 videos
(A2, B1, B2, C1, C2, D1, E1; `data/bundle/validation/activity_reannotation.csv`). Per
second, the two people agree on 10,936 of 12,545 seconds = **87.2%**; two E1 windows
overlap, so 185 of those seconds are counted twice. Most of it is Positioning. By the released
label: Idling 74.4%, Hooking 77.6%, Lifting 74.9%, Positioning 97.6%, Returning 85.8%.
Per window 72.2% to 98.1%. Boundary times between the two people (matched pairs in
`activity_boundary_pairs.csv`, median absolute difference): Idling>Hooking 4.5 s (6
pairs), Hooking>Lifting 1.5 s (8), Lifting>Positioning 29 s (9), Positioning>Returning
3 s (11), Returning>Idling 0 s (5), Returning>Hooking 12 s (2); 23 boundaries had no
partner at all. The lift start (Idling>Hooking) and the lift end (Returning>Idling) are
where two people agree within seconds; Lifting>Positioning is soft even for people. A
method's step accuracy must never be read against the 87% without its lift columns.

**Single request (the earlier test, `docs/VLM_COMPARISON.md`).** One request per video,
the model reads the video itself through `video_read`, full-size frames: E1 0.830 / F1
0.813, D1 0.808 / F1 0.780, all lifts matched. On D1 its 706 wrong seconds were
Lifting>Positioning 300, Idling>Returning 187, Hooking>Idling 126, Idling>Hooking 79,
other 14 (true>predicted). Only the last three groups move a lift's start or end.

**Trained pipeline (`results/box_folds/summary.csv`, `results/detector_fold_C_960/`).**
With the dataset's own boxes (not available on a new site): E 0.891, D 0.762; site C
0.88. With the trained detector's boxes on site C (960 px frames): 46.5% of seconds,
macro F1 0.39, 16 lifts reported for 10 true, 7 matched, cycle-time median error 191 s.

### Changes after 23:12, all crash or safety fixes

Checked by hash: `src/gptlog/prompts.py` and every setting are identical to the 23:12
freeze. Only these changed: `src/gptlog/api.py`, `src/gptlog/pipeline.py`,
`scripts/gpt_liftlog.py`.

| version | frozen at (+08:00) | what changed |
|---|---|---|
| v4 | 19 Dec 23:12:42 | the method |
| v4.1 | 19 Dec 23:23:09 | a window that cannot move past the start or end of the recording: the model's "before/after this window" is taken as the edge (was a crash) |
| v4.2 | 19 Dec 23:41:11 | the model's answer text is also written to the trace; a boundary question that raises an error falls back to the coarse midpoint instead of stopping the video |
| v4.3 | 19 Dec 23:59:17 | every answer saved to disk as it arrives and reused when the same run is restarted (same request, byte for byte; reuse is not a second look, it is the same answer); token caps removed at William's request, replaced by a per-run stop at 3x the expected tokens; the edge answer is also listed in the record |

Before each site C launch the whole command path is run offline with a stub model
(`scripts/gpt_dryrun.py`, on E1 and D1: site, coarse, fill-in, idle probe, window moves
past the recording edge, a question that raises, stitching, scoring). It passed for v4.3
and for the detector+GPT command.

### Site C runs, every attempt

| attempt | code | requests | input tokens | outcome |
|---|---|---|---|---|
| C1 #1 | v4 | 71 | 1,459,037 | crashed (recording edge) |
| C2 #1 | v4 | 168 | 3,431,753 | crashed (same), answers lost |
| C1 #2 | v4.2 | 82 | 1,744,380 | **complete, scored below** |
| C2 #2 | v4.2 | 10 | 84,637 (9 answered) | stopped: relay answered HTTP 403 "Insufficient member quota" |
| C2 #3 | v4.3 | 0 | 0 | not started: relay still answers HTTP 403 (checked 20 Dec 00:52 with one text-only request) |

Deviations from the written test plan, stated plainly:
- C1 was scored (23:59:22) before C2 had run, although the plan said to score only after
  both. The freeze files were written first (23:59:17), but the plan was not kept.
- C1 ran under v4.2 code and C2 will run under v4.3: the two halves of the test site come
  from two code versions (crash and safety fixes only, listed above).
- `results/gpt_only/test_C_gpt/C1_usage.json` was recomputed from that run's trace after
  the run, because the ledger key also held the crashed attempt (153 requests, 3.2 M
  tokens in the log; 82 requests, 1.74 M tokens for the scored run).
- The run guard (3x expected tokens per hour) was calibrated partly on the C1 test run.
- From round 2 on, C1 and C2 are practice videos (their answers and errors have been
  studied), so any later site C number is a development number. The GPT-6.3 method then
  has no held-out site left except A (next test) and B (sealed final exam).

C2 was never run to the end with GPT-6.3; the relay stayed out of quota. The round-1
freeze no longer holds either: `src/gptlog/api.py` was changed for round 2 (a unique name for
the temporary answer file, so that two identical questions asked at once cannot collide). It
no longer matches `results/gpt_only/FROZEN_gpt_only_v4_3.json`, though it matches the round-2
and round-3 freezes. C2 later became a round-2 test video and is a practice video from round
3 on.

## Round 1 site C result, GPT-6.3 (C1 only; headline columns added after the first review)

C1: 77 minutes, ground-level camera, 2 true lifts (both complete), both very long (45
and 31 minutes, mostly Positioning).

| | Round 1, GPT-6.3 (frozen) |
|---|---|
| lifts timed right (start and end within 60 s) | 0 of 2 |
| lifts found / invented | 2 of 2 / 3 |
| median start / end / length error | 512 s / 373 s / 884 s |
| boundaries not answered by the model (coarse midpoint used) | 13 of 24 |
| step accuracy | 0.831 |
| macro F1 | 0.713 (Idling 0.18, Hooking 0.97, Lifting 0.65, Positioning 0.95, Returning 0.82) |
| lifts reported / true / matched | 5 / 2 / 2 (3 invented) |
| lift start error | +1013 s, +11 s |
| lift end error | +1 s, -745 s |
| cycle-time error | -1012 s, -756 s |
| input tokens | 1,744,380 = 1.35 M per hour of video |

What went wrong, from the timeline and the frames (see the monitor video): in the first
lift the crane holds the module in the air for several minutes (labelled Lifting); the
coarse pass called that pause Idling. The order-of-work fill-in then inserted the
"missing" Positioning and Returning between Lifting and Idling, and the stitching gives
every inserted step at least one second, so a 1-second Positioning and Returning closed
a lift that had not ended. The same happened inside the second lift (a pause during
Positioning). So 2 of the 3 invented lifts, and both large timing errors, come from one
design flaw (fill-in steps get a second of length) plus one convention (a pause inside a
lift is not Idling). This is noted for the next round; nothing was changed.

Monitor replay (sped up, wide view only, no audio): `runs/gpt_only/monitor_test_C_gpt_C1.mp4`
and stills `runs/gpt_only/monitor_test_C_gpt_C1_still_*.jpg` (local only, not in the repository).

## Detector + GPT-6.3 (not run; freeze withdrawn)

Code: `src/gptlog/detector_aid.py`, `scripts/gpt_detector_liftlog.py`. The trained
detector's per-second boxes are used three ways at the boundary questions: to tighten the
close-up when the detected module boxes agree with the model's own choice of where to
look, drawn on the reduced whole frames, and as text hints (box centre, height,
confidence, movement since the reference picture).

It was frozen at 23:59 without its practice check (the relay was out of quota). That
freeze is **withdrawn** (file renamed `WITHDRAWN_FROZEN_detector_gpt.json`), because:
- it was never checked on the practice videos;
- its hint text ("the detector often loses a module that sits against the building, and
  sometimes boxes a module nobody is working on") comes from the site C error analysis
  of the trained pipeline, which was done against site C labels.
So site C is a practice site for this variant. It needs its practice check on E1, D1 (and
C) before a proper freeze, and its only clean test is site B with a detector that never
saw B. The hash list of a new freeze will include `src/liftlog/detect.py`, which it
imports. The detections used are the other agent's (`runs/detections_C/`, (local only, not in the repository); the same detections are now in
`results/detections/`), read-only.

## In-session fallback row ("Claude, read in-session"; stopped, not scored)

Because the relay is out of quota, the frozen method was also run with this Claude
session reading the pictures (reader agents, model `claude-opus-5-5` as each reader
reported it), as its own row, never mixed into the GPT-6.3 rows. Code:
`src/gptlog/packs.py`, `scripts/claude_liftlog.py`, `scripts/claude_packs_status.py`,
dry run `scripts/claude_dryrun.py`. Each question is written as a pack (pictures on
sheets at their own size, `question.md` with the frozen prompt and schema) outside the
project folder; a reader agent answers into `answer.json`; the answer is checked against
the schema and saved. The answers are kept away from the labels by instructions to the
readers, not by an API boundary.

What was measured before stopping (20 Dec 00:53):
- Answered: C1 90 packs (1,778 sheets), C2 21 packs (365 sheets); about 2,140 sheet
  reads by 27 reader agents, roughly 180-240 thousand tokens and 2-6 minutes per agent of
  about 100 sheets.
- Still needed to finish round 1: at least 760 sheets on C1 (the window moves keep adding
  questions) and about 420 coarse plus an estimated 3,000 boundary sheets on C2: about
  4,000 more reads. That is far more than the few hundred the coordinator set as the
  point to ask first, so the row was stopped here, with every answer saved (resumable).
- Two runner processes were accidentally started twice for the first 10 minutes; the
  duplicates were stopped, both wrote the same answers, and the trace has duplicate lines
  for that period (count by request hash).
- Readers keep context across the packs of one batch, unlike the stateless GPT calls;
  one reader rewrote two earlier answers after seeing later packs (the first written
  answer is the one that was used).
- A close-up of a boundary question needs one sheet each at full resolution, so a
  question costs about 30-45 reads. The frozen method is too picture-hungry to read
  in-session; round 2 is being built to ask far fewer, narrower questions.

**Round 1 in-session is left unscored, by the coordinator's call (20 Dec ~00:55).** Its
questions and answers are saved (scratchpad packs `r1a`, `r1b`; traces under
`runs/claude_insession/`, (local only, not in the repository)), but the run was never completed and is never scored: finishing
it would take about 4,000 more reads for a method with a known flaw (the grammar fill-in
that closes a lift during a pause). The partial answers are not scored and are not reused
in round 2. The 21 answered C2 packs from round 1 are a reader's answers about pictures,
not labels, and round 2 does not use them.

**C2 is still blind.** This agent has not read C2's labels or any C2 score at any point.
The only C2 file touched was its frame list (to know its length, 10,341 s) when the
round-1 runner loaded it.

## Round 2: lift first (in-session readers, `claude-opus-5-5`)

Built around William's priority, lift timing. Code: `src/gptlog/liftfirst.py`,
`src/gptlog/prompts_r2.py`, `scripts/r2_liftlog.py`, dry run `scripts/r2_dryrun.py`
(stub reader, real frames, full path including scoring). The same code runs with GPT-6.3
(`--reader gpt`) once the relay has quota again; it was probed at 00:55 (403).

Method:
1. Site: 6 reduced whole frames, same prompt as round 1: pick-up and installation areas.
2. Scan: reduced whole frames (512 px) every 30 s, 36 per question. For each picture,
   three visible facts: is a module hanging from the crane; where is the hook (pick-up,
   installation, between, unsure); is the lifting frame down on a module.
3. Lifts from the scan: a run of "module hanging" pictures, or the hook going from the
   pick-up area to the installation area (the small pictures can miss the module), is
   a carry. Two carries are one lift unless the hook was seen at the installation area
   and then away from it in between. A pause never ends a lift; only the hook seen
   leaving the installation area does.
4. Narrowing: for each lift, lift start (frame onto the module), lift-off, release
   (frame free of the installed module) and lift end (empty hook has finished coming
   back) are each searched with one yes/no question over close-ups (760 px, camera
   resolution) spread across the scan bracket, then over the smaller window between the
   last "no" and the first "yes", until pictures are 1 s apart (start, end) or 10 s
   apart (lift-off, release). If the answer is the same over the whole window, the
   window moves (start and release up to 4 times, end 3, lift-off 2, at least 60 s each).
   The 1-second start and end questions are asked a second time and the two answers
   averaged; the spread is reported. Placement (Positioning begins) is taken from the
   scan (middle of its 30 s bracket): people differ by 29 s on it anyway.
5. Steps are derived afterwards: Hooking start..lift-off, Lifting lift-off..placement,
   Positioning placement..release, Returning release..end, Idling elsewhere. Steps may
   have zero length.

Nothing overrides the reader silently. A moment the reader cannot place is marked
`not_found` (with why: all unsure, still no after the moves, too many rounds), counted in
the output, and only for the per-second labels filled from its bracket. One rule fills
an "unsure" from an earlier round: if the same second was answered yes or no earlier in
the same search, that answer is kept (counted as `filled_from_earlier`); a definite
answer is never replaced.

Practice (E1, D1, C1 only; C1's labels had been seen), four rounds, every one kept:

| Round (clock) | Change after looking at the previous round | C1 | E1 | D1 |
|---|---|---|---|---|
| 1 (01:07-01:24) | first version | 0/2 timed right, 1 found, 1 invented | 0/2, 2 of 3 found | not run |
| 2 (01:25-01:36) | release found from the scan (hook seen leaving the install area) instead of fixed-width moves; finish at the finest spacing when an "unsure" sits between no and yes | **2/2**, start -12/-30 s, end -4/-1 s | 0/2, 2 of 3 found | crashed (two identical questions at once wrote the same temp file; fixed) |
| 3 (01:37-01:41) | hook pick-up->install counts as a carry; earlier answer kept for a later "unsure" | 2/2 | **1/2**, 3 of 3 found, start -16, end -25 | 0/1, start +61, end +265 |
| 4 (01:42-01:44) | carries merged unless the hook reached the install area and left; "free" needs the hook seen away from it | 2/2 (93% of seconds) | 1/2 (76%) | 0/1, 2 of 3 found, start **+61**, end -10 (55%) |

Remaining misses on practice: E1's second lift is timed 564-1117 against a labelled lift
that runs to 1553 because the labels have a short Returning at 1504-1553 after 6 minutes
of Idling (the author's lift rule takes the last Returning); D1's start is 61 s late (the
reader sees the frame land at 915; the label starts Hooking at 854), one second over the
60 s bar. On C1 the labels start Hooking 30 s after the frame lands, so people time this
moment differently between videos; not tuned further.

Cost of practice: about 547 sheet reads (C1 162, E1 262, D1 about 123) by 10 reader
agents (one did nothing). Over the 350 budgeted for C1 + C2 together.

**Frozen 20 Dec 01:44:48 +08:00** (`results/r2/FROZEN_r2.json`: settings, SHA-256 of
every method file and of the scoring files). No C2 or site-A frame had been read in
round 2 at that time. Test 1 = C2 (one run), test 2 = A1, A2; site B sealed.

### Test 1: C2 (run 01:46-02:11, scored 02:13)

One run. It crashed at 02:11 after every question had been answered (an empty search
window at the recording edge: IndexError, no question lost). Crash fix only, refrozen
**02:12:39** as `results/r2/FROZEN_r2_1.json` (an empty window and any error in one moment
become `not_found`; settings and prompts unchanged). The same run was then finished from
its saved answers: 131 answers reused, 0 new questions. Crash log and trace kept
(`runs/r2_test_C2_attempt1_crash.log`, `runs/r2_claude/r2_test/C2_attempt1_crash_trace.jsonl`, (local only, not in the repository)).
Reads: 387 sheets (116 packs) by 1 reader agent.

| C2 (8 true lifts, 6 fully observed) | Round 2, claude-opus-5-5 |
|---|---|
| Lifts timed right (start and end within 60 s) | **2 of 6** |
| Lifts found | 7 of 8 |
| Lifts invented | 1 |
| Median start / end / length error (found, fully observed) | 131 s / 12 s / 149 s |
| Per-lift start, end error (s) | +1/-1; +10/-1; +196/-30; +131/-18; +238/-12 (partial lifts: 0/-443, -206/0) |
| Moments not found | 15 of 40 (filled from their scan bracket for labels only) |
| Repeat spread at 1 s | 0 s (4 pairs) |
| Step accuracy | 62.4% (macro F1 0.53) |

Ends are within 30 s on all five found, fully observed lifts. Three starts are 131-238 s
late; the reader often could not tell whether the frame rested on the module or hung
just above it, so the start search ended unsure.

C2 did not show the method to be clearly broken (1 lift invented, 7 of 8 found), so site A
followed with the same frozen method (r2.1, 02:12:39), one run each, with no change between.

### Test 2: site A (A1 run 02:13-02:31, A2 run 02:31-03:08, scored 03:08)

| | A1 (5 true lifts) | A2 (12 true lifts) | Site A |
|---|---|---|---|
| Lifts timed right (start and end within 60 s) | **3 of 3** | 1 of 9 | **4 of 12** |
| Lifts found | 5 of 5 | 9 of 12 | 14 of 17 |
| Lifts invented | 0 | 3 | 3 |
| Median start / end / length error (s) | 16 / 17 / 3 | 134 / 78 / 61 | 78 / 19 / 50 |
| Per-lift start/end error (s) | -6/-5; -16/-19; +33/-17; partial +59/0, -14/0 | -37/+7; +77/+78; -491/-15; +142/+77; +132/+188; +78/+146; +184/-10; +135/+161; partial +213/0 | |
| Moments not found | 3 of 25 | 27 of 60 | 30 of 85 |
| Repeat spread at 1 s | 0, 0 s | 0, 0, 2, 0, 0 s | |
| Step accuracy | 67.0% | 35.9% | |
| Sheet reads / reader agents | 252 / 1 | 361 / 1 | 613 / 2 |

A2's reader reported that the frame waits just above the next module at the same offset
it keeps while carrying one, so many "has hooking begun?" answers were "no" too long
(late starts), and that some readings of the same moment disagreed between packs.

# Current method: rounds 3 and 4 (Claude reader agents plus a trained detector's crane box)

## Round 3: lift starts fixed with a detector hint (practice E, D, C, A; B sealed)

From 03:09, C2, A1 and A2 are practice too (their labels and round-2 scores were read for
the error analysis). **Every round-3 choice was made on these six videos, so the practice
numbers below flatter the method; only site B can show how it does on unseen data.** The
relay was probed at 03:10: still 403, so no GPT-6.3 row.

Error analysis of round 2 (from the score files and the saved answers):
- Starts: the scan's "frame on a module" fact could not be seen in small pictures, so the
  start search began in the wrong place; then the close-up reader answered "no" while the
  frame hung just above the module, and the search ran out of moves. Lift-off was found well.
- A2: one "between" picture during positioning (the hook swings while a module is set)
  was taken as the frame coming free, ending lifts early; a lift cut by A2's recording
  gap was opened again after the gap (one invented lift, one lost end); and a bug wrapped
  a first-lift start bracket round to the end of the video (also C2's first lift).

Changes (code `src/gptlog/liftfirst_r3.py`, `src/gptlog/prompts_r3.py`, `scripts/r3_liftlog.py`,
dry run `scripts/r3_dryrun.py`; round-2 files unchanged):
1. **Start window from a detector hint.** Hint = the last second, before the reader's
   lift-off, at which the detector's crane box was still moving (the crane stops slewing over
   the next module). Window: hint - 30 s to lift-off - 20 s (no hint: lift-off - 300 s), never
   before the previous lift's release. Offline check on practice labels before any read:
   hint + 30 s was within 60 s of the true start for 18 of 23 lifts.
2. **Start question reworded**: a frame hanging just above the module while it is attached
   counts as "come down".
3. Start not placed by the reader: labels use hint + 30 s (no hint: lift-off - 187 s, the
   practice median Hooking length), counted as start_from_hint / start_from_prior.
4. Release needs the hook seen going back to the pick-up area, not one "between" picture.
5. A lift cut by a recording gap continues across the gap.
6. Bug fix: first-lift start bracket no longer wraps round.
Tried and switched off (no gain on practice): Returning straight into the next Hooking when
the next start is within 60 s (no lift gained, ends slightly worse); 4 window moves for the
start plus taking the edge the reader points to (C2 one more lift found, A2 one fewer timed
right).

Hint files (`results/detections_display/`, made by the other agent): C1, C2 from det_C,
which never saw site C; E1, D1, A1, A2 from det_C, which was trained on every 25th second of
the first 80% of those same videos, so the hints there are optimistic. For B: B1, B2 from
det_final (trained on A, C, D, E; never saw B). The B files are hashed in the freeze; their
contents have not been read.

Runs (round-2 answers reused for unchanged questions; only changed questions re-asked):
`r3_practice` 03:16-03:38 (472 new sheet reads, 3 reader agents), zero-read variants
`r3_practice_hint` (starts from the hint alone, reader not asked) and `r3_practice_nob2b`,
`r3_practice2` 03:40-03:43 (25 reads, 1 agent), `r3_practice3` = the frozen setting, replayed
from saved answers (0 reads). Round 3 total: 497 sheet reads, 4 reader agents.

| Video (all practice for round 3) | Round 2: timed right / found / invented / median start, end (s) | Round 3 (frozen setting), practice |
|---|---|---|
| E1 | 1 of 2 / 3 of 3 / 0 / 22.5, 230.5 | 1 of 2 / 3 of 3 / 0 / 28.5, 230.5 |
| D1 | 0 of 1 / 2 of 3 / 0 / 61, 10 | 0 of 1 / 2 of 3 / 0 / 61, 10 |
| C1 | 2 of 2 / 2 of 2 / 0 / 21, 2.5 | 2 of 2 / 2 of 2 / 0 / 21, 2.5 |
| C2 | 2 of 6 / 7 of 8 / 1 / 131, 12 | **4 of 6** / 6 of 8 / 0 / 26, 12 |
| A1 | 3 of 3 / 5 of 5 / 0 / 16, 17 | 3 of 3 / 5 of 5 / 0 / 2, 17 |
| A2 | 1 of 9 / 9 of 12 / 3 / 134, 78 | **7 of 9** / 10 of 12 / 1 / 10, 6 |
| All six | 9 of 23 / 28 of 33 / 4 | **17 of 23** / 28 of 33 / 1 |

Hint alone (reader not asked about starts, same other answers): 17 of 23 timed right too,
but larger errors (A2 median start 32 s against 10 s with the reader; C2 3 of 6). The
reader's start search is kept because it narrows the start to a second when it can.
Remaining misses: E1's labelled lift running to 1553 (see round 2), D1 start +61 s, C2 one
start -136 s, A2 one start -185 s, 2 lifts missed on C2 and A2.

**Frozen 20 Dec 03:44:01 +08:00** (`results/r3/FROZEN_r3.json`). Estimate for B1 + B2
(frame ids up to 10,039 and 8,110, 8 lifts): about 400-600 sheet reads, 2 reader agents.
Not run; waiting for the coordinator.

### Final exam: site B (round 3 as frozen 03:44:01)

Before any B frame was read (03:45): the freeze hashes were re-checked (match) and the
offline dry run passed on D1; no fix was needed. **Hints for B come only from det_final's
detections, `results/detections/detections_final/B/`** (trained on A, C, D, E; never on B).
The frozen code reads them through `results/detections_display/B1.csv`, `B2.csv`; before the
run, every crane box in those two files was checked to be identical to the best crane box
per frame in `detections_final/B` (10,039 and 8,110 of 10,039 and 8,110 seconds).
`results/final_frozen/` was not opened before B was scored.

Runs: B1 03:46-03:58 (149 sheet reads, 51 questions, 1 reader agent), B2 03:59-04:14 (205
reads, 65 questions, 1 reader agent): 354 reads in all. Both runs finished with every
question answered (51 of 51 and 65 of 65 packs answered, none open). At 04:14 the
starts-from-the-hint variant was replayed from the same saved answers (0 new questions),
before any B label was opened.

**Interruption and seal: what can be shown.**
- The method was frozen at 03:44:01, with its hashes in `results/r3/FROZEN_r3.json`.
- The B answers were written at 03:58 (B1) and 04:14 (B2).
- B's true lift times were already on disk in other project files from about 03:45: the
  trained pipeline's exam output in `results/final_frozen/exam_B/`, and `docs/RESULTS.md`.
  The reader agents and this agent were kept from them by instruction only. Nothing technical
  stopped them.
- This agent was cut off by a usage limit at about 04:15, after both answers were saved and
  before it could seal them.
- The **coordinating session** wrote `results/r3/B_SEALED.json` at **05:51:59**: the SHA-256 of
  the four B answer files and of `FROZEN_r3.json`.
- At 05:52 the four files were checked against the seal (all match). B's labels were then
  opened and scored once, at **05:52:29**. Nothing was rerun or re-asked.
- The repository has no commits; all of these times are local file times.
- An observation, not proof: B1 found 0 of 4 lifts, which argues against answers written with
  the labels in view.

| Site B, round 3, claude-opus-5-5 readers | B1 (4 lifts, 2 fully observed) | B2 (4 lifts, 3 fully observed) | Site B |
|---|---|---|---|
| Lifts timed right (start and end within 60 s) | 0 of 2 | 1 of 3 | **1 of 5** |
| Found | 0 of 4 | 4 of 4 | 4 of 8 |
| Invented | 1 | 0 | 1 |
| Median start / end / length error (s) | none found | 374 / 12 / 386 | 374 / 12 / 386 |
| Per-lift start/end error (s) | none found | partial 0/+38; -19/-14; +374/-12; +743/-8 | |
| Starts placed by the reader | 0 of 4 | 1 of 4 (1 cut by the recording start) | 1 of 8 |
| Start fallbacks | 4 from the detector hint | 2 from lift-off - 187 s | 6 |
| Step accuracy (macro F1) | 63.6% (0.46) | 68.9% (0.64) | |

Why B1 found no lift (corrected after the second review, finding 12):
- On all four lifts the reader answered "yes, the frame is down" at the first picture of
  every start window. With 2 window moves allowed, each search ended "already true at the
  window start".
- The frozen fill used hint + 30 s, kept no later than the lift-off. For lifts 1, 2 and 4
  that put the start at the lift-off, so those lifts had no Hooking.
- Lift 3 got a start at index 3536, 44 s before its lift-off at 3580. But the author's lift
  rule runs a lift until the next Hooking, and lift 4 had none. So lift 3's record ran from
  3537 to the end of the video (10038). That record is the 1 invented lift: its IoU with the
  true lift 3272-4952 is 0.22.
- The lift-offs were close (220, 2080, 3580 and 9220 against 191, 2073, 3575 and 9217), and so
  were the ends (within 10 s). Three lifts still formed no lift, and one missing start spoiled
  the lift before it.
- The fix tried on practice and switched off ("take the edge the reader points to") would
  have avoided this; see the after-the-fact line below and round 4.

**Detector hint alone (start_mode "hint")**: the option exists in the frozen code, but it was
**not declared as a variant in the 03:44:01 freeze**; it is an extra, computed at 04:14 from
the same answers before this agent opened the labels, and included in the seal. Site B: 1 of 5
timed right, 4 of 8 found, 1 invented, median start/end/length 374/12/386 s; B1 0 of 2, 0
found, 1 invented, 63.6%; B2 1 of 3, 4 found, 0 invented (partial 0/+38; +38/-14; +374/-12;
+743/-8), 68.6%.

**After the fact (labels already opened; not a result):** the same saved answers with the
switched-off "take the edge the reader points to" rule (0 new questions) give B1 1 of 2
timed right, 4 of 4 found (+37/-10, +64/-6, partials +139/-1, +43/-387) and B2 1 of 3, 4 of
4 found (partial 0/+38; -19/-14; +70/-8; +374/-12): site B 2 of 5 timed right, 8 of 8 found,
0 invented, median 64/10/70 s. Shown only to locate the failure.

Comparison, read after the scores above were on disk (`results/final_frozen/exam_B/`,
the trained pipeline's own frozen exam, det_final boxes, v5tL): offline 0 of 5 timed right,
7 of 8 found, 6 invented, median start/end 230/75 s, accuracy 31.7%; "live_30s" (a 30 s lag cleaner, but its lift-merging rule
looks ahead, so it is not live) 0 of 5, 5 of 8 found, 2 invented, 159/385 s, 31.9%.

## Round 4: offline start fix (after the exam, all eight videos seen, not a test)

No new picture reads: round 3's saved answers for all eight videos, replayed with two start
rules (`src/gptlog/liftfirst_r4.py`, `scripts/r4_replay.py`, which refuses any question that
was not asked before). These two rules were the only ones tried; there was no search.
1. Reader edge: when the reader says the frame is already down at the first picture of its
   earliest start window, the start is at or before that second, so the labels use that
   second (the same for "still no" at the last picture: its latest second).
2. A lift with a lift-off is always a lift: a fallback start is kept at least 1 s before the
   lift-off, so Hooking never has zero length.

| Video | Round 3 as frozen: timed right / found / invented / median start, end (s) | Round 4 |
|---|---|---|
| E1 | 1 of 2 / 3 of 3 / 0 / 28.5, 230.5 | same |
| D1 | 0 of 1 / 2 of 3 / 0 / 61, 10 | same |
| C1 | 2 of 2 / 2 of 2 / 0 / 21, 2.5 | same |
| C2 | 4 of 6 / 6 of 8 / 0 / 26, 12 | 4 of 6 / 7 of 8 / 0 / 26, 12 |
| A1 | 3 of 3 / 5 of 5 / 0 / 2, 17 | same |
| A2 | 7 of 9 / 10 of 12 / 1 / 10, 6 | 7 of 9 / 11 of 12 / 1 / 10, 7 |
| B1 | 0 of 2 / 0 of 4 / 1 / none | 1 of 2 / 4 of 4 / 0 / 50.5, 8 |
| B2 | 1 of 3 / 4 of 4 / 0 / 374, 12 | 1 of 3 / 4 of 4 / 0 / 70, 12 |
| All eight | 18 of 28 / 32 of 41 / 2 | 19 of 28 / 38 of 41 / 1 |

### Where the error is: each boundary the reader placed (round 3 as frozen, all eight videos)

**Status: mostly practice.** Six of the eight videos were practice videos for round 3, so
these numbers flatter the method; only B1 and B2 are test.

Coverage:
- The 40 lifts the reader reported, compared only with the **complete** true lifts: 33 of the
  41, by the complete flag of `liftlog.cycles.find_cycles`. (The second review counted 34
  with its own cycle rule.)
- 32 reader lifts have a placed lift-off inside one of those true lifts. They match 32
  different true lifts.
- 2 reader lifts have no placed lift-off. They are counted as "not placed" in every row.
- 6 reader lifts match no complete true lift and are left out.

A placed boundary is one the reader narrowed down itself. Errors are predicted minus true,
in seconds. A lift's end is compared as the frame id of its last Returning second, on both
sides, which is the scorer's convention.

| Boundary | Placed | Not placed | Median abs error | Median signed | Worst |
|---|---|---|---|---|---|
| Lift start (Idling>Hooking) | 19 | 15 | 13 s | -3 s | -185 s |
| Lift-off (Hooking>Lifting) | 32 | 2 | 16.5 s | +16.5 s (late) | +688 s |
| Lift end (Returning>Idling) | 23 | 11 | 10 s | -8 s | -436 s (E1's labelled lift running to 1553) |
| *Added after the exam, not the headline:* load in the air until the frame is free (lift-off to end) length | 23 | - | 29 s | -29 s | -696 s |

When the reader does place a start it is about as accurate as the other two boundaries. The
weakness is how often it cannot place it: 15 of 34 starts, against 2 of 34 lift-offs.

The second review got 9 s, -7 s and -435 s for the lift-end row. I recomputed it from the
files in the scorer's convention (frame id of the last Returning second, prediction against
truth) and get 10 s, -8 s and -436 s; comparing first Idling seconds gives the same. A 1 s
difference in the convention would explain the review's numbers. The table keeps the values
the scorer's convention gives.

Exported answers for the dashboard: round 4 in `results/r4_claude/r4_after_exam/<video>_answer.json`
(with `labels`) and `_scores.json`. Round 3 as frozen is in
`results/r3_claude/r3_practice3/` (practice) and `results/r3_claude/r3_final/` (site B). The
dashboard exporter is `scripts/export_dashboard.py` (another agent's file); check it for
which rounds it reads.

## Round 5: bracket, then narrow, ending on consecutive frames (20 Dec, 11:33-12:08)

**Label for every round-5 number: not a blind test.** Earlier methods were scored on these
videos and their failures (B1 above all) shaped this design. This method's own settings were
fixed on E1, D1, C1 before it ran on them. Site B stays reported as round 3's exam; round 5
does not replace it.

Code: `src/gptlog/liftfirst_r5.py`, `src/gptlog/prompts_r5.py`, `scripts/r5_liftlog.py`,
`scripts/r5_dryrun.py`, `tests/test_liftfirst_r5.py`. Readers: Claude reader agents
(`claude-opus-5-5`) in-session. The relay answered 403 at 11:33:40, so there is no GPT-6.3 row.
Blindness relies on instructions to the readers, not on a technical barrier.

**What changed from round 3.** Site, scan, lift-off, release and round 3's end search are
asked exactly as before, and their saved answers were reused. The start is new:
- Crop: the pick-up area, 15% wider, extended upwards by 0.6 of its height.
- Bracket: one strip at lift-off minus 20/40/80/160/320/640 s, then 1280/2560/... s if no
  picture says "not begun". It never goes before the previous lift's release. The detector
  hint is not used.
- Change signal, offline with no reads: the mean grey difference between every consecutive
  pair of 1-s frames of that crop, from the previous release to the lift-off. It only chooses
  where 3 of the 6 narrowing pictures go; it never decides.
- Narrowing: 6 pictures per question. Once the bracket is 8 s or less, one strip of every
  second in it is shown, with nothing skipped.
- Three reference strips from E1, C1 and D1 show the labelled start of hook-up. A video's own
  strip is never shown to it.
- No fallback: a start with no "not begun" answer is not placed and counted. A lift with a
  lift-off stays a lift, and its unplaced start sits 1 s before the lift-off in the labels.
  Ends round 3 did not place get the same bracket-and-narrow treatment, forward from the
  release.

**Practice (E1, D1, C1)**

| Run | Timed right | Found | Invented | Starts by the reader, error (s) |
|---|---|---|---|---|
| r5_practice (first design) | 3 of 5 | 7 of 8 | 0 | E1 −21, −40, −32; D1 +61, +83; C1 −25 |
| r5_practice2 (frozen) | 4 of 5 | 7 of 8 | 0 | E1 −22, −72, −20; D1 −7, +82; C1 +1 |
| round 3 as frozen, same videos | 3 of 5 | 7 of 8 | 0 | E1 −18, −61, −39; D1 +61, +82; C1 −30 |

What changed between the two practice runs:
- The start fact was reworded: the frame has come to rest at the module and workers are
  working on it. On D1 the frame hangs over the module for minutes before anyone works.
- The change signal and dense strips were added.
- D1 was added as a reference.

Frozen 2026-12-20 11:52:13 (`results/r5/FROZEN_r5.json`, with file hashes). Runs on C2, A1,
A2, B1, B2: one each, 11:53-12:07, test phase. No score was looked at before
`results/r5/SEALED.json` was written at 12:07:47 (answer hashes). Scored once, right after.

**Sealed runs (not a blind test, see the label above)**

| Video | Timed right | Found | Invented | Start errors of fully observed lifts (s), * = not placed |
|---|---|---|---|---|
| C2 | 3 of 6 | 7 of 8 | 1 | −10, −11, −8, −145, +326* |
| A1 | 2 of 3 | 5 of 5 | 0 | −4, −16 (recording edge), +154* |
| A2 | 1 of 9 | 10 of 12 | 2 | −5, +168, +218*, +166*, +201, +184*, +205, +178*, +157 |
| B1 | 0 of 2 | 4 of 4 | 0 | +202, +308 |
| B2 | 1 of 3 | 3 of 4 | 1 | +55, +560* |
| **Pooled** | **7 of 23** | **29 of 33** | **4** | median absolute start error 166 s, end 12 s, length 171 s |

Boundaries, pooled over the five videos:

| Boundary | Placed | Not placed | Unobserved |
|---|---|---|---|
| Start | 21 | 10 | 2 |
| Lift-off | 31 | 2 | 0 |
| End | 26 | 3 | 4 |

For comparison only, round 3 on the same five videos (C2, A1, A2 were its practice videos):
C2 4 of 6, A1 3 of 3, A2 7 of 9, site B 1 of 5 (its exam).

**Round 5 is worse than round 3 on C2, A1 and A2, and does not fix B1.** It finds more lifts
on site B (7 of 8 against 4 of 8), but times them no better. The starts are late, by 150 to
300 s:
- The reworded fact asks for the frame at rest *and* workers working.
- On A2, B1 and B2 the readers reported that the workers could not be seen at this size. The
  crop is shown at most 518 px wide, so A2's 3,502 px-wide pick-up area is shown at 15%.
- So they answered "no" until close to the lift-off, or "yes" in every picture when the frame
  already hung there right after the previous release. "Yes" everywhere leaves no bracket,
  hence 10 starts not placed.
- The D1-driven rewording fixed D1 on practice and broke the other sites: a convention tuned
  on three videos did not carry over.

**Answers the readers rewrote.** 26 pack answers were rewritten after the run had already
used them: A2 20, B2 3, B1 2, A1 1, C2 0. The readers changed their minds after later
packs; the A2 reader rewrote 20 hook-up answers to "yes" after seeing a module lifted from
the same frame height. The run uses the first answer of every pack. The list is in
`SEALED.json` (`rewritten_after_use`); nothing was re-run.

**Frames seen.** Pictures of the recording that the reader saw (scan plus close-ups), against
all seconds, and the frame pairs covered by the change signal:

| Video | Seen of total seconds | Pairs |
|---|---|---|
| C2 | 656 of 10,341 | 4,370 |
| A1 | 670 of 14,109 | 3,602 |
| A2 | 1,261 of 20,397 | 4,560 |
| B1 | 484 of 10,039 | 5,940 |
| B2 | 439 of 8,110 | 3,401 |

**Reads.** 518 sheets in all (173 packs on the five sealed videos):
- practice 66 + 78 sheets;
- C2 66, A1 75, A2 144, B1 55, B2 34.

Results:
- `results/r5_claude/r5_practice*/`
- `results/r5_claude/r5_test/` (`SCORED_ONCE.json`)
- `results/r5/`

## Round 6: the start is "a worker is on the module" (20 Dec, 12:10-14:21)

**Label for every round-6 number: after the fact, not a blind test.** The start question was changed
after round 5 was scored on these videos and after the coordinator looked at one B1 start. Site B
stays reported as round 3's exam.

Code: `src/gptlog/liftfirst_r6.py`, `src/gptlog/prompts_r6.py`, `src/gptlog/persons.py`,
`scripts/r6_liftlog.py`, `scripts/r6_dryrun.py`, `tests/test_liftfirst_r6.py`. Readers: Claude reader
agents (`claude-opus-5-5`) in-session, kept from the labels by instruction only.

**What changed from round 5.** Only the start:
- One question per lift asks for the box around the module that is lifted. The close-ups are cut
  around that box, at camera resolution, with small modules enlarged up to 2x. Wide crops are shrunk
  to 760 px (39 strips, 30 of them on A2).
- The fact is "a worker is on top of this module, or at its corners attaching slings".
- The generic COCO RF-DETR Nano counts people on the module every second and suggests where to look
  first. It covers at most the last 900 s before the lift-off, not the whole gap. It never places a
  boundary.

**What the labelled practice starts show.** The rule fits two of the three practice videos:
- D1: holds. A worker steps onto the roof 7 to 9 s before the label.
- C1: roughly holds. Workers are on the roof about 23 s before the label.
- E1: does not hold. Workers are at roof level 75 s or more before two labels, and first seen 45 s
  after the third.

**Practice (E1, D1, C1), frozen design:** 3 of 5 timed right, 7 of 8 found, 0 invented. Round 5's
frozen design had 4 of 5. Start errors: E1 +45, -75, +141 (not placed); D1 -7, -9; C1 -23, and -12 at
the recording edge.

Frozen 12:32:07 (`results/r6/FROZEN_r6.json`). A first launch at 12:32 failed before Python started
(`nohup` without a terminal), so no answer existed. The same frozen files were relaunched about 13:57,
one run per video. Sealed 14:20:41 (`results/r6/SEALED.json`), then scored once. No answer was
rewritten after use.

**Sealed runs.** Start errors are for fully observed lifts; * = not placed.

| Video | Timed right | Found | Invented | Median start / end error (s) | Starts placed / not placed | Start errors (s) |
|---|---|---|---|---|---|---|
| C2 | 1 of 6 | 7 of 8 | 1 | 271 / 12 | 3 / 5 | -10, -75, +271*, +326*, +320* |
| A1 | 3 of 3 | 5 of 5 | 0 | 19 / 19 | 4 / 0 | -16 (recording edge), -19, -47 |
| A2 | 3 of 9 | 10 of 12 | 2 | 168 / 8 | 3 / 9 | -11, -6, -16, +168*, +201*, +161*, +184*, +210*, +211* |
| B1 | 2 of 2 | 4 of 4 | 0 | 14 / 13 | 3 / 1 | -8, -20 |
| B2 | 2 of 3 | 4 of 4 | 0 | 46 / 28 | 3 / 0 | -46, -21, +375 |
| **Pooled** | **11 of 23** | **30 of 33** | **3** | **61 / 11** | **16 / 15** | |

Two more starts are at a recording edge. Median length error 45.5 s. Step accuracy 69.1%.

**Next to the earlier rounds, same five videos (timed right of 23):**

| Round | Timed right | Found | Invented | Status |
|---|---|---|---|---|
| Round 3 | 15 | 25 of 33 | 2 | C2, A1, A2 were its practice videos (14 of 18); site B was its exam (1 of 5) |
| Round 5 | 7 | 29 of 33 | 4 | not a blind test |
| Round 6 | 11 | 30 of 33 | 3 | after the fact, not a blind test |

**What it shows**
- When the reader places a start it is close: 12 placed starts of fully observed lifts, median error
  19.5 s, 10 of them within 60 s.
- Almost half the starts are not placed. In 14 of those 15 the reader said "yes" in every picture back
  to the search limit, so there was no "before". In the other one it said "no" in every picture.
- In 3 of the 14 the limit is the start of the recording, where the label starts too. One is a lift
  with no labelled start nearby.
- In the other 10 (C2 3, A2 7) workers were already on the next module when the previous lift let go
  of its load. The labels do not count hook-up until the previous lift has ended.

**Hindsight, not a result.** In all 10 the labelled start is within 60 s of the previous lift's end as
the reader placed it (median 23.5 s). A rule "hook-up starts when a worker is on the module and the
previous lift has ended" would therefore fit these lifts. It was found by looking at the labels of
these videos, so it needs footage nobody has scored to count as evidence.

**Frames seen (scan plus close-ups) of all seconds:** C2 635 of 10,341; A1 632 of 14,109; A2 1,109 of
20,397; B1 465 of 10,039; B2 460 of 8,110.

**Reads:** 440 sheets: practice 106; C2 91, A1 47, A2 86, B1 50, B2 60.

Close-ups of workers are kept only in the scratch folder; none is in the repository or in this
document.

## Round 7: one offline start rule on round 6's answers (20 Dec, 14:22-14:24)

**Label for every round-7 number: after the fact, not a test: the rule was written after round 6 was scored on these videos and after
the gap between lifts was looked at in the labels.** Site B's exam
stays round 3's 1 of 5.

**The score was foreseeable.** Round 6 had already shown that in the 10 lifts this rule changes, the
labelled start is within 60 s of the previous end as the reader placed it. So the gain shows that the
rule fits these eight videos. It does not show how it would do on new footage.

Code: `src/gptlog/startrule_r7.py`, `scripts/r7_replay.py`, `tests/test_startrule_r7.py`. No picture
was read. Frozen 14:24:13 (`results/r7/FROZEN_r7.json`), then scored once within the same second
(`results/r7/SCORED_ONCE.json`). No second variant was run. Without the rule, the script rebuilds
round 6's labels exactly.

**Rule.** One crane does one lift at a time, so a lift cannot start before the previous one has ended.
When the reader said workers were already on the module all the way back, the start goes 1 s after the
previous lift's end as the reader placed it. Placed starts stay. If the previous end was not placed,
the start stays not placed. The first lift of a video is left alone.

**Baseline.** Same lifts and ends, but every start is set to the previous end + 1 s and the reader's
start answers are ignored. The first lift of a video keeps the reader's start.

| Video | Rule: timed right | Found | Invented | Median start / end / length error (s) | Starts not placed | Baseline: timed right |
|---|---|---|---|---|---|---|
| C2 | 4 of 6 | 7 of 8 | 1 | 26 / 12 / 25 | 2 | 3 of 6 |
| A1 | 3 of 3 | 5 of 5 | 0 | 19 / 19 / 14 | 0 | 2 of 3 |
| A2 | 9 of 9 | 11 of 12 | 1 | 11 / 8 / 13 | 2 | 6 of 9 |
| B1 | 2 of 2 | 4 of 4 | 0 | 14 / 13 / 9 | 1 | 1 of 2 |
| B2 | 2 of 3 | 4 of 4 | 0 | 46 / 28 / 28 | 0 | 0 of 3 |
| **Five videos** | **20 of 23** | **31 of 33** | **2** | **19.5 / 11 / 16** | **5** | **12 of 23** |
| E1 | 0 of 2 | 3 of 3 | 0 | 108 / 230.5 / 263.5 | 1 | 0 of 2 |
| D1 | 1 of 1 | 2 of 3 | 0 | 7 / 10 / 3 | 0 | 1 of 1 |
| C1 | 2 of 2 | 2 of 2 | 0 | 17.5 / 2.5 / 15 | 0 | 2 of 2 |
| **All eight** | **23 of 28** | **38 of 41** | **2** | **20 / 10 / 18** | **6** | **15 of 28** |

Round 6 without the rule: 11 of 23 on the five videos, 14 of 28 on all eight. E1, D1 and C1 were round
6's practice videos; the rule changes nothing on them. Medians are over fully observed lifts found.
Two more starts on the five videos (three on all eight) are at a recording edge.

**What the reader adds.** The baseline gets 12 of 23, the rule 20 of 23. The baseline fails where the
crane waits between lifts (start up to 729 s early), and there the reader's placed starts are needed.

**Lifts still timed wrong (fully observed, all eight videos):**

| Video, labelled start | Gap | Reason |
|---|---|---|
| E1, 85 s | start 141 s late, not placed | First lift of the video, so the rule does not apply. Workers were at roof level in every picture back to second 0. |
| E1, 594 s | start 75 s early, end 436 s early | The reader saw a worker on the roof 75 s before the label. It called the hook back at 1,117 s; the label runs to 1,553 s. |
| C2, 7,101 s | start 75 s early | The reader saw a worker climbing onto the module 75 s before the label. This start was placed, so the rule left it alone. |
| C2, 8,608 s | not found | The 30 s scan saw no lift between 8,490 and 10,050 s. |
| B2, 4,949 s | start 375 s late | The reader saw the module still being set down on its slings at the pick-up spot, so it put hook-up after that, at 5,323 s. |

**Still not placed, all eight videos:** 6 starts. Three are first lifts of a video (C2, A2, B1), as is
E1's above. The other two are the invented lifts: C2 at 1,200 s ("no" in every picture) and A2 at
10,739 s (the previous end fell in a recording gap).

## Round 8: the start as two facts, and a second scan (20 Dec, 14:49-15:08)

**Label for every round-8 number: after the fact, not a test: designed after these videos were scored
and after their labels and frames were looked at.** The start definition came from looking at E1 and B1,
and the second scan from looking at the C2 lift that was missed. Site B's exam stays round 3's 1 of 5.
Only footage nobody has scored can show how good this is.

Code: `src/gptlog/liftfirst_r8.py`, `src/gptlog/prompts_r8.py`, `scripts/r8_liftlog.py`,
`scripts/r8_dryrun.py`, `tests/test_liftfirst_r8.py`. Readers: Claude reader agents
(`claude-opus-5-5`), one per video, kept from the labels by instruction only.

**What changed**
- **Start.** The first second at which both hold: (a) the lifting frame is back over the module and has
  come to rest, and (b) a worker is on the module, at its corners, or beside its roof in a lift basket,
  or the slings are already attached. They are asked separately and the later one decides. (b) is asked
  only from (a)'s moment on, because an earlier (b) cannot be the later one.
- **Second scan.** Any stretch over 600 s without a lift is looked at again in close-ups of the pick-up
  area, every 20 s.
- **Starts with no "before".** Round 7's rule stays. If both facts are already true at the first second
  of a recording, the start is "before the recording". The end of an unfilmed lift's return counts as a
  previous lift's end; no video needed this, because E1's return now shows up in (a).
- **Not placed means not placed.** The lift table shows no time for it, and it can never count as timed
  right.

**The definition checked first on E1, D1 and C1.** It holds within 60 s at all 8 labelled starts; C1's
first is at the recording edge. By eye:
- E1: the frame settles about 15, 31 and 5 s before the labels, with workers already there.
- D1: workers step on about 7 and 9 s before the first and third labels. At the second, the frame
  settles within about 15 s of the label.
- C1's second: the frame stops turning about 5 s before the label.
- One wording point: at D1's first lift the frame comes down again about 50 s after the label. So (a)
  means "has first come to rest", and later lowering does not undo it.

**Why the scan missed C2's lift at 8,607 s.** The module was raised just clear of its truck, hung low
while the truck drove out, and was put down on the same spot. Small whole-frame pictures do not show
that at any time step, so close-ups were needed. The 20 s step was chosen over 15 s to pay for larger
pictures.

Frozen 14:59:13 (`results/r8/FROZEN_r8.json`, with the rule for choosing between rounds 7 and 8),
run once, sealed 15:07:54, scored once 15:08:01 (`results/r8/SCORED_ONCE_r8.json`). Lift-off, release
and end answers are round 6's. No answer was changed after use.

| Video | Timed right | Found | Invented | Median start / end / length error (s) | Starts not placed | Round 7: timed right |
|---|---|---|---|---|---|---|
| C2 | 6 of 6 | 8 of 8 | 1 | 3.5 / 9.5 / 10 | 1 | 4 of 6 |
| A1 | 3 of 3 | 5 of 5 | 0 | 3 / 17 / 3 | 0 | 3 of 3 |
| A2 | 9 of 9 | 11 of 12 | 0 | 17 / 8 / 25 | 0 | 9 of 9 |
| B1 | 2 of 2 | 4 of 4 | 0 | 19.5 / 13 / 32.5 | 0 | 2 of 2 |
| B2 | 2 of 3 | 4 of 4 | 0 | 52 / 28 / 27 | 0 | 2 of 3 |
| **Five videos** | **22 of 23** | **32 of 33** | **1** | **8 / 10 / 19** | **1** | **20 of 23** |
| E1 | 1 of 2 | 3 of 3 | 0 | 21.5 / 230.5 / 209 | 0 | 0 of 2 |
| D1 | 1 of 1 | 2 of 3 | 0 | 12 / 10 / 2 | 0 | 1 of 1 |
| C1 | 2 of 2 | 2 of 2 | 0 | 18.5 / 2.5 / 18 | 0 | 2 of 2 |
| **All eight** | **26 of 28** | **39 of 41** | **1** | **12.5 / 10 / 18.5** | **1** | **23 of 28** |

Medians are over fully observed lifts that were found. Round 7 on all eight: 38 of 41 found, 2 invented,
median start error 20 s. **Chosen for new footage: round 8**, by the rule written before scoring.

**Fully observed lifts still timed wrong**

| Video, labelled start | Gap | Reason |
|---|---|---|
| E1, 593 s | start 28 s early, end 436 s early | The reader ends the lift when the hook first comes back, at 1,117 s. The labels have a second Returning at 1,504-1,552 s, and the lift runs to the last one. |
| B2, 4,948 s | start 377 s late | The module was raised at about 5,200 s, put down again by 5,340 s without being let go, and raised for good at 5,878 s. The start was searched from the second raising. The second scan saw the first raising but dropped it, because it ran into the next lift. |

Also not found: two partly filmed lifts (D1 at 1,940 s, A2 at 23,477 s). The invented lift is C2 at
1,200-1,226 s, and its start is the one not placed.

**Limits**
- With this many rounds on the same eight videos, a score this high is expected to drop on new footage.
- Readers answered several questions about the same seconds in one session, so their answers are not
  independent of each other.
- Some moments are judgement calls of a few pixels, and the readers said so. On B1 the frame already
  hung over the area long before the moment the reader chose.

**Reads:** 463 sheets: 193 for the second scan (C2 20, A1 35, A2 7, B1 63, B2 37, E1 9, D1 22, C1 0)
and 270 for starts and the lifts the second scan found.

How to run it on a new video: `docs/NEW_FOOTAGE.md`.

## Step times: a layer on round 8 (20 Dec, practice 15:15-18:02, frozen 18:02:57)

**Label for every number here: after the fact, not a test: designed after these videos were scored and
their errors looked at.** The layer never moves a lift's start or end, so round 8's score is unchanged.

Code: `src/gptlog/steptimes.py`, `src/gptlog/prompts_steptimes.py`, `scripts/step_times.py`. Readers:
Claude reader agents, one per video, kept from the labels by instruction only.

**Why.** Round 8 places lift starts and ends well, but the moments inside a lift came from the rough
scan. Lifting time was far too short and waiting time far too long.

**What it does**
- Reads three moments closely in each lift, down to the second: lift-off (the module begins to go up),
  placed (the big movements are over) and release (the empty frame begins to leave).
- Looks again at every stretch outside the lifts that is longer than 2 minutes or touches a recording
  edge, and asks which step is under way. "Not sure" stays its own answer.
- Lists work at a recording edge that belongs to no lift as "partly filmed".

**Practice on E1, D1 and C1 only (5 lifts seen from start to end).** Two rounds, same code, different
wording of the questions. Median size of the error, in seconds:

| Moment | Round 8 alone | Practice 1 | Practice 2 |
|---|---|---|---|
| lift-off | 7 | 5 | 3 |
| placed | 87 | 29 | 45 (one lift 212 s late) |
| release | 4 | 1 | 1 |

**Choice before the freeze.** Practice 2's wording, except the "placed" question, which went back to
practice 1's. This mix was not practised as a whole. It was chosen from five lifts, so the difference
between the two wordings may be chance. Then frozen (`results/steptimes/FROZEN.json`) and run once on
all eight videos.

**Result (sealed and scored once, 18:22:18; a separate recheck from the raw labels agrees on all 84 step
times).** Median size of the error on the 28 lifts seen from start to end:

| Moment | Round 8 alone | With the layer | Within 30 s, before and after |
|---|---|---|---|
| lift-off | 16 s | 3 s (25 lifts; 3 have no answer) | 21 of 28, then 24 of 25 |
| placed | 203.5 s | 77.5 s | 1 of 28, then 8 of 28 |
| release | 14 s | 3.5 s | 27 of 28, then 27 of 28 |

Round 8 alone is also 16 s off on the 25 lifts that have a lift-off in both, so the gain is not from dropping
the three. Seconds with the right step, all eight videos: 76.4% before, 83.3% with the layer.

What is still weak:
- **Placed** is better but not good. It is mostly called too early: the module hangs near its spot for minutes, and
  the labels go by when only fine work is left.
- **Three lift-offs on C2 have no answer.** The reader said "no" to the earliest picture in one strip and "yes"
  to the same picture in the next. The rule then gives no time, and does not guess.
- **The waiting total looks better than it is.** Labels 138.8 min, round 8 alone 171.6, with the layer 140.7.
  But the waiting seconds it gets right went down a little, from 131.8 to 126.0 min: some errors cancel. B2 got
  worse (labels 411 s, 761 before, 173 after), because the reader says "hooking" as soon as workers are at the
  next module while the labels still say waiting.
- **One lift keeps a large error:** B2 at 4,948 s, lift-off 680 s late. It is one of round 8's two misses (the
  module was raised, put down and raised again).

Reader notes, left as they were because answers are written once: on A2 the reader wrote two answers (q0068,
q0069) from memory, 2 s later than it had first noted. Most one-second steps rest on a few pixels. Packs on the
same lift were read by the same reader, so they are not independent.

## Sharp reading: the steps read again from uncut camera pixels (plan written 19:38, 20 Dec, before any reading)

**Label for every number here: after the fact, not a test: rereading designed after these videos were scored and
their errors looked at.**

**Why.** The step-times layer showed the reader pictures 510 px wide. Its crops were 1,268 to 3,840 px wide, so most were
shrunk 2.5 to 7.5 times. In A2 the "close-up" of the pick-up area was the whole scene, and a worker was about 10 px tall.
The layer also marked everything between hook-up and lift-off as hooking without asking.

**What changes**
- Pictures are cropped from the 3840 x 2160 originals and saved lossless. 24 random crops were compared with the originals:
  no pixel differs. A reduced whole picture is allowed only to find where to look.
- The reader picks its own boxes and times, and answers which step is under way for every second of a window.
- Two wordings are new, both written after looking at errors: a module put down on the way, still attached and with nobody
  at it, is still lifting; and positioning begins when someone works on the module at its place, or it is being seated.

**Rules**
- Windows are fixed without the labels: every lift from hook-up to release, and every stretch outside the lifts that the layer had
  asked about. All are read again, right or wrong. Readers are not told which were wrong, or what was answered before.
- One reading, sealed, then scored once. No choosing window by window: the new steps replace the old ones everywhere or nowhere.
  They replace them if the share of seconds with the right step over all eight videos is higher. Both scores are reported.
- Lift starts and ends stay round 8's. Code: `scripts/sharp_steps.py`; guide, tool and hashes in `results/sharp/`.

**Result (sealed, then scored once, 20 Dec).** Seconds with the right step: 83.3% before, 89.2% after; 5,721 s fixed, 1,387 s newly
wrong, so by the rule above the new steps replace the old ones everywhere. Per step, before and after: waiting 90.8 / 84.1%, hooking
83.1 / 93.5%, lifting 57.4 / 65.2%, positioning 92.9 / 99.5%, returning 75.0 / 82.3%. Six videos better (C2 most: 76.7 to 91.6%),
two worse (D1 90.0 to 86.2%, E1 83.8 to 82.4%). Pictures, wording and way of looking changed together, so the gain cannot be split.
Two jumps in the recordings (A1 at 7,168 and D1 at 2,126) were missing from the task lists; the readers noticed them. The A2 reader
opened the reduced whole picture 72 times; it was not checked change by change that every A2 decision came from a sharp crop.

## Detector clues for the reader (plan written 19:44, 20 Dec, before these readings; William's idea)

**Label for every number here: after the fact, not a test.** The labels of all videos had been seen before.

**Question.** Does the trained RF-DETR detector make Claude's steps more accurate when its measurements are handed to the reader?

**Fair detectors only.** Practice on C (det_C never trained on C). Confirmation on B (det_final never trained on B). On A, D and E
the detector trained on every 25th second of the same videos, so a gain there would look too good.

**Found on C's labels first:** the person's change from lifting to positioning mostly falls near the module's first arrival within 40 to 90
pixels of its final place, not when it stops moving. A rule from the detector alone (crane and module within 100 px for 60 s, the best
of 63 settings on C) took C from 83.0% to 84.8%; the median of the 63 settings was 81.5%.

**Readings, same windows and same uncut pictures as the sharp reading**

| | no detector clues | with clues (movement chart, table, outlines, people count) |
|---|---|---|
| wording of the sharp reading | V0 (the sharp reading itself) | V1 |
| "positioning begins at the first arrival" (wording written from C) | V3 | V2 |

**Rules.** All four are compared on C (C1 + C2). The best one is then read on B (B1 + B2) and compared with V0 there. It counts as
improved only if it is better on C and on B. One reader reads each time, so small differences may be chance. Everything is reported,
also what did not help.

**Stopped before an answer (20 Dec).** The readers were stopped to limit token use. V1 was stopped with nothing written and V2
before it was finished (its drafts are not scored), so whether detector clues help is **not known**, and nothing was read on B. On C,
V0 got 93.3% and V3 91.6%: the arrival wording alone did not help.

## Prompts in full

(Round 1 prompts. The quoted file header below still names `docs/GPT_ONLY.md`, the old name of
this document; `src/gptlog/prompts.py` is not edited because it is in the frozen hashes.)

These are copied from `src/gptlog/prompts.py` as frozen (the file is in the frozen hash
list). Placeholders in braces are filled per request: `{site}` is built from the model's
own site answer for the same video, as "What the camera shows (from an earlier look at
this recording): <camera_view> Crane: <crane> Modules are picked up at: <pick-up zone
description> Modules are installed at: <installation zone description>". `{t0}`, `{t1}`,
`{step}` are times in seconds from the start of the video, `{a}`/`{b}` the two step names,
`{event}` the matching line of `EVENTS`, `{zone_name}` is always "the place where this
change happens". `{gap_note}` is always empty (chunks and windows never cross a gap in
the recording; each unbroken stretch is handled on its own). Each picture is preceded by a text line "t = <seconds> s". The
answer format is forced with the JSON schemas shown (strict mode). `EXAMPLE_INTRO` is only
used by the few-shot variant, which was dropped.

```python
"""Every prompt the GPT-only lift log sends, in one place (quoted in full in docs/GPT_ONLY.md).

Nothing here depends on the video being processed except the timestamps, the frame
pictures and the model's own earlier answers about the same video (site description).
"""

STEP_NAMES = ["Idling", "Hooking", "Lifting", "Positioning", "Returning"]

SITE_INTRO = (
    "These pictures come from a fixed camera on a construction site where a crane installs "
    "prefabricated building modules (modular construction: whole room-sized boxes are brought in, "
    "usually on trucks, and lifted into place one by one). The camera takes one picture per second.")

STEPS_TEXT = """The five steps of the installation work:
- Idling: no installation work is being done (for example breaks, or waiting for a module to arrive).
- Hooking: the crew connects the crane's lifting frame to a module that is sitting on a truck or in the yard.
- Lifting: the crane hoists the rigged module up and moves it to where it will be installed.
- Positioning: the module's position is adjusted, it is set down in its final place, and the lifting frame is disconnected from it.
- Returning: once the lifting frame is disconnected, the crane swings its boom and brings the hook (and lifting frame) back for the next module.
A lift normally goes Hooking, then Lifting, then Positioning, then Returning. Idling can happen between lifts and sometimes inside a lift."""

# ---------------------------------------------------------------- stage 1: the site

SITE_PROMPT = SITE_INTRO + """

Here are {n} whole-frame pictures taken at different times of the same recording (times are seconds from the start). They are reduced in size, for orientation only.

Describe the site so that later questions can zoom in on the right places. Give boxes as [x0, y0, x1, y1] on a 0-1000 scale of the picture width and height (0,0 is the top left corner).
- pickup_zone: where modules wait (on a truck or in the yard) while the crew connects the lifting frame. Include the module, the lifting frame when it is there, and the space where the workers stand.
- install_zone: where modules are set down on the building or foundation. Include the final position of the module, the space just above it, and the workers there.
If you are unsure, make the box larger rather than smaller. If you cannot see a module waiting or being installed in any picture, give your best guess from where the crane hook goes.
"""

SITE_SCHEMA = {
    "type": "object", "additionalProperties": False,
    "required": ["camera_view", "crane", "pickup_zone", "install_zone", "notes"],
    "properties": {
        "camera_view": {"type": "string"},
        "crane": {"type": "string"},
        "pickup_zone": {"type": "object", "additionalProperties": False, "required": ["box", "description"],
                        "properties": {"box": {"type": "array", "items": {"type": "number"}},
                                       "description": {"type": "string"}}},
        "install_zone": {"type": "object", "additionalProperties": False, "required": ["box", "description"],
                         "properties": {"box": {"type": "array", "items": {"type": "number"}},
                                        "description": {"type": "string"}}},
        "notes": {"type": "string"},
    },
}

# ---------------------------------------------------------------- stage 2: coarse labels

COARSE_PROMPT = SITE_INTRO + """

{site}

""" + STEPS_TEXT + """

Below are whole-frame pictures from {t0} s to {t1} s, one every {step} seconds, each labelled with its time. They are reduced in size; the crane, the hook and a module hanging from it are usually still visible. {gap_note}

For every picture, say which step is happening at that moment. Once the hook is back and the crane has stopped, waiting time is Idling, even if the hook hangs above the next module; Hooking starts when the lifting frame is lowered onto the module and the workers attach it. Use the whole sequence: what happens before and after a picture tells you what is going on in it (for example, a module that later hangs from the hook was being hooked before it left the ground; a hook travelling back with nothing on it after a module was set down is Returning). Answer for every time listed, in order.
"""

COARSE_SCHEMA = {
    "type": "object", "additionalProperties": False, "required": ["labels", "notes"],
    "properties": {
        "labels": {"type": "array", "items": {
            "type": "object", "additionalProperties": False, "required": ["t", "step"],
            "properties": {"t": {"type": "integer"}, "step": {"type": "string", "enum": STEP_NAMES}}}},
        "notes": {"type": "string"},
    },
}

# ---------------------------------------------------------------- stage 3a: where to look

FOCUS_PROMPT = SITE_INTRO + """

{site}

Here are {n} reduced whole-frame pictures from {t0} s to {t1} s. Around this time the work changes from the step "{a}" to the step "{b}" ({event}).

Give one box, on a 0-1000 scale of the picture width and height as [x0, y0, x1, y1], that contains where this change can be seen in all these pictures: the module involved, the lifting frame or hook, and the workers next to them. Keep it as tight as you can while still containing them in every picture.
"""

FOCUS_SCHEMA = {
    "type": "object", "additionalProperties": False, "required": ["box", "what"],
    "properties": {"box": {"type": "array", "items": {"type": "number"}}, "what": {"type": "string"}},
}

# ---------------------------------------------------------------- stage 3b: one boundary

# What to look for at each kind of boundary (the moment the new step begins).
EVENTS = {
    "Hooking": ("hooking begins: the lifting frame has been lowered onto the module (it rests on or right at the "
                "module's top) and the workers start attaching it. Bringing the hook and frame over to the module, "
                "or holding it above the module while waiting, is not Hooking yet"),
    "Lifting": "the rigged module is hoisted: it leaves the truck or the ground",
    "Positioning": ("the module has been brought down to its final place: it is at the height where it will be set, "
                    "touching or about to touch the structure or foundation, and the final adjustments begin. "
                    "Moving and lowering the module towards that place is still Lifting"),
    "Returning": "the lifting frame has been disconnected from the installed module and the crane starts bringing the hook back",
    "Idling": ("installation work stops: the crane and hook stand still and nobody is working on a module "
               "(this includes waiting with the hook already back above the next module)"),
}

BOUNDARY_PROMPT = SITE_INTRO + """

{site}

""" + STEPS_TEXT + """

The pictures below cover {t0} s to {t1} s, one every {step} seconds. For each time there is a close-up at full camera resolution of {zone_name}, and every few pictures a reduced whole frame for orientation. {gap_note}

At the start of this stretch the work is most likely in the step "{a}". Later it is most likely in the step "{b}".
Question: at which second does "{b}" begin, that is, when does {event}?

Answer with the time of the first picture in which "{b}" has begun. If "{b}" has already begun in the first picture, answer "before_window". If it has not begun by the last picture, answer "after_window". If you see no change from "{a}" to "{b}" at all, answer "no_change". Give the second only for "in_window" (otherwise -1).
"""

BOUNDARY_SCHEMA = {
    "type": "object", "additionalProperties": False, "required": ["answer", "second", "evidence"],
    "properties": {
        "answer": {"type": "string", "enum": ["in_window", "before_window", "after_window", "no_change"]},
        "second": {"type": "integer"},
        "evidence": {"type": "string"},
    },
}

REFERENCE_TEXT = """For comparison, here is a picture from earlier, at t = {t} s, when the work was clearly in the step "{a}" (a reduced whole frame and the same close-up)."""

EXAMPLE_INTRO = """First, a worked example from a different construction site, so you can see where the person who labelled these videos puts this boundary. The example pictures are shown the same way. In the example, "{b}" begins at {answer} s (the step before it was "{a}"). The example is only to show the convention; its site, crane and timing have nothing to do with the question that follows."""
```
