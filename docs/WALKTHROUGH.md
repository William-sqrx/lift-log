# Walkthrough: every part in plain words

This is for the person presenting the project. For each part: what it does, why it is
built that way, and what could go wrong. File names point to the code.

## 0. The question

On a modular construction site a crane lifts one finished room-sized module at a time
from a truck to its place on the building. Each lift goes through the same steps:

1. **Hooking**: workers attach the lifting frame to the module on the truck.
2. **Lifting**: the crane hoists and swings the module to the building.
3. **Positioning**: workers guide it onto its exact spot, seat it, unhook it.
4. **Returning**: the crane swings the empty hook back.
5. **Idling** (between lifts, or inside a lift during a long stop): no installation work.

The time of one lift (start of Hooking to end of Returning) is the "cycle time". Crane
and crew time is expensive, and today cycle time is measured with a stopwatch or not at
all. The goal: from a fixed camera, write one record per lift with its start, end, and
seconds in each step. We call that list the **lift log**.

## 1. The data (MoCIV)

- 8 videos from 5 sites (A to E) in Korea, daylight, one fixed camera per video.
- Frames at **1 per second**. So "frame N" means "second N of that video".
- Every second has a step label (the 5 steps above), made by a person.
- Every second has a crane box and, while a module is being worked, a module box. These
  boxes were drawn at keyframes and **held until the next visible change**, so they sit
  perfectly still between keyframes and are a little loose.
- The author's own list of 41 lifts is in `metadata/cycles.csv`.
- Some videos have gaps in their frame numbers (unlabelled waiting time, and one 87 s
  recording gap in D1). Nothing may be joined across a gap.

What could go wrong: 41 lifts is very few. Site D has 1 fully observed lift, site E 2.
One person labelled the steps; the author's own re-labelling check shows step boundaries
can differ by seconds between two annotators.

## 2. Cycle logic (`src/liftlog/cycles.py`)

**What:** takes a step per second and returns the lift records. No machine learning.

**Rule** (copied from the dataset author so we can check against their list):
- Split the seconds into "spans" wherever the frame number jumps.
- A lift starts on the first second of a Hooking run, and runs until the second before the
  next Hooking starts (or the end of the span).
- If Lifting, Positioning and Returning all happen inside, the lift is **complete** and
  ends at its last Returning second.
- If it starts on the first second of a span, its true start was not seen
  (`start_observed = False`). If it ends on the last second of a span, its end was cut off
  (`end_observed = False`). Only lifts that are complete and observed at both ends are
  used to judge timing.

**Answer-key check:** fed the people's step labels, our code reproduces the author's 41
records exactly, every field (`tests/test_cycles.py::test_answer_key_reproduces_dataset_cycles`).
This proves the counting rule is right before any model is involved.

What could go wrong: the rule is strict. One wrong second of "Hooking" in the middle of a
lift starts a new lift. That is why the cleaner (part 5) exists.

## 3. Features from boxes (`src/liftlog/features.py`)

**What:** for every second, a handful of numbers computed only from the crane box and the
module box, looking only at the past:

| feature | meaning |
|---|---|
| module_now | is there a module box now |
| module_share_30s | share of the last 30 s with a module box |
| since_module_s | seconds since a module box was last seen |
| module_travel | how far the module is from where it first appeared, in module heights |
| module_max_travel | the largest such distance so far |
| module_dy_10s | how far it moved up in the last 10 s, in module heights |
| module_move_10s, _30s | how far its centre moved in the last 10 or 30 s, in module heights |
| crane_change_10s, _30s | 1 minus the overlap (IoU) of the crane box now and 10 or 30 s ago |

Movements are measured in "module heights" so a near camera and a far camera give
similar numbers.

**Track cleaning first** (`clean_track`): a module box only counts once seen 3 seconds in a
row, and only counts as gone after more than 5 seconds missing (the last box is held
meanwhile). Both rules look only backwards, so they work live; the price is that a module
is noticed 2 s late and its disappearance 5 s late.

**Why these:** they match how a person would tell the steps apart. Module there, still,
and not yet moved away from where it appeared: Hooking. Module moving: Lifting. Module
far from where it appeared and hardly moving: Positioning. No module, crane moving soon
after the module left: Returning. No module, nothing moving: Idling.

**Feature sets v1, v2, v3** (all in `FEATURE_SETS`, all results kept):
- v1 also had "how far the module has risen" and "module height inside the crane box".
  Both assume that up in the picture means up in the world. At site C one camera is at
  ground level, eye height; those two features sent the model wrong there (site C
  accuracy 54%).
- v2 dropped them. Its trees then leaned on "seconds since the module appeared": Hooking
  for the first ~190 s, Lifting until 15 minutes, then Positioning. A stopwatch.
- v3 (final) replaced that clock with "distance travelled from where the module appeared",
  which does not care about direction or about how long each step usually takes.

Both changes came **after** looking at site C (see docs/RESULTS.md), so site C is no longer an
untouched test of the design. v3 was picked over v2 on the four other sites only.

What could go wrong: the **leakage**. In the dataset, the module box exists only while a
person judged the module to be "the one being worked". So "module present" is partly the
answer written down by the labeller. A detector has to work that out from pixels, which is
much harder. That is why the detector run is the honest headline, and the dataset-box run
is a best case.

## 4. Step recogniser (`src/liftlog/recognise.py`)

Three of them, so the learned one has something to beat:

- **Always Positioning**: half of all seconds are Positioning, so this gets about 50%
  per-second accuracy and finds zero lifts. It shows why accuracy alone is a poor score.
- **Hand rules**: about six if/else lines written before seeing any result.
- **Decision tree**: a standard CART tree (written in numpy, about 100 lines), depth 4, so at
  most 16 leaves. It prints as if/else rules (`results/box_folds/tree_rules_test*.txt`).
  Steps are weighted equally during training so Positioning does not drown the rest.

**Why a tree:** small, fast, easy to read and explain line by line. With 41 lifts, a big
model would mostly learn the five sites by heart.

**Evaluation:** leave-one-site-out. Train on four sites, test on the fifth, five times. The
dataset ships these splits (`splits/leave_one_site_out/`), and we assert that no test-site
video is in training.

## 5. The cleaner (`src/liftlog/smooth.py`)

**What:** turns flickering per-second guesses into a clean step sequence.

**How, in words:** the work always goes in the same order
(Hooking, Lifting, Positioning, Returning, then Idling or the next Hooking; sometimes Idling
then Returning). The cleaner picks the sequence of steps that

- agrees as much as possible with the tree's per-second guesses,
- pays a fixed penalty for each change of step (`switch_cost` = 20),
- never makes a change that was not seen in the training sites' labels, and
- keeps each step at least 20 seconds.

Finding the cheapest such sequence is a shortest-path problem through a small grid
(5 steps x seconds). This is the Viterbi algorithm, about 60 lines of numpy.

**Offline vs live:**
- *Offline* (end-of-day report): uses the whole video, so the step at second t can depend on
  what happened after t. It looks into the future.
- *Live, 30 s late*: the step for second t is decided at second t + 30 from data up to t + 30.
  So the screen is 30 seconds behind real time, but never uses more than that.
- *Live, no delay*: decided at second t from data up to t. Changes show up late, which you
  see in the start and end errors.

`tests/test_smooth_and_scores.py` checks that the live versions really ignore everything
after t + lag.

**Settings** (switch cost 20, minimum step 20 s) were chosen on the four development
sites (A, B, D, E) with the dataset's boxes, before site C was scored.

What could go wrong: if the tree is confidently wrong for a long stretch (say it calls a
long pause mid-lift "Positioning"), the order rule can force a detour through Returning
and Hooking, which creates an extra lift. We count these.

## 6. Scoring (`src/liftlog/evaluate.py`)

- **Per second:** accuracy, F1 per step, and a confusion matrix (rows = person's label,
  columns = ours). Macro F1 = average of the five step F1s.
- **Per lift:** our records and the true records of the same video are paired one to one,
  best time overlap first, and only if overlap / union >= 0.5. Then: how many true lifts,
  how many we wrote, how many paired, how many extra. For paired lifts that are fully
  observed in the truth: start error, end error, cycle-time error, in seconds.
- "Extra (flagged)": extra records that our own log already marks as "start not observed"
  because they start on the first second of a recording. They come from recordings that
  open in the middle of a lift.

What could go wrong: medians hide outliers; the tables show median and mean. One true lift
at site E contains a 366-second idle followed by a second Returning; our log ends that lift
at the first Returning, so its end error is large. By the dataset's rule the lift ends at
the last Returning; whether a crane that idles six minutes is still "in the lift" is a
definition question for the site, not a vision question.

## 7. Detector (`scripts/make_detector_dataset.py`, `scripts/train_detector.py`, `src/liftlog/detect.py`)

**What:** RF-DETR Nano (open-source, Apache 2.0), starting from its COCO-pretrained
weights, fine-tuned for two classes: crane and module. Workers are left out: after
resizing they are about 8 x 12 pixels.

**Data:** held-out site C. Training images are every 25th second of the videos of sites A,
B, D, E: the first 80% of each video for training, the last 20% for validation (picking
the best epoch, the score threshold and the noise level). Test images are every 10th second
of site C. Labels are the dataset's held boxes.

**Settings:** resolution 384, batch 2 with gradient accumulation 4, multi-scale off,
Apple GPU (MPS), 4 CPU threads; a watchdog stops training if free memory drops under 22%.
These come from an earlier run on this laptop where batch 4 ran out of memory.

**No tracker in round 0:** per second we kept the best-scoring crane box and the
best-scoring module box (if above a threshold), and the track cleaning in part 3 smoothed
over time. That assumed one module in view at a time, and it was wrong: several modules
are often in view (some waiting, some already installed), and the worked one is lost
against the building. Round 1 adds a simple tracker (`src/liftlog/track.py`, section 7 of
docs/RESULTS.md): it follows every module and holds on to the one that was carried. It
helped a little; it did not fix the problem.

**Threshold and noise from validation, not from the test site:** on the validation frames
we pick the score threshold where "module box present" agrees best with the annotation
(F1), and we measure how much the detector's module box wobbles from second to second and
how often it misses. The tree is then trained on the training sites' annotation boxes with
that much wobble and that many misses added at random. Reason: annotation boxes are held
perfectly still between keyframes, detector boxes never are, and a tree trained on still
boxes learns "exactly zero movement", which never happens with a detector.

What could go wrong:
- The module class means "the module being worked", not "any module". Modules waiting in
  the yard or already installed are deliberately unlabelled. The detector has to learn that
  role from context; it can fire on other modules.
- Box metrics (mAP) are computed against loose, held boxes, so they are approximate, and
  neighbouring frames are near-duplicates.
- One held-out site is one test. Site B was later used for one run of the frozen version
  with a detector that never saw B (section 7e).

What did go wrong at site C (960 run): the module was lost while being positioned at the
ground-level camera (it blends into the building), and the detector also found modules
nobody was working on in about half of the idle seconds. See docs/RESULTS.md section 3.

## 7b. Full-size frames (`src/liftlog/zoom.py`, `src/liftlog/motion.py`)

**The plain fact first:** the detector shrinks every picture to 384 px. Giving it the 4K
original instead of the 960 copy changes nothing. Detail only helps if some part of the
system looks at original pixels.

**Stage 2, the zoom window:** cut a 1280 x 720 window of original pixels around the module
and run the same detector on it. The window is placed from stage 1's module box in this
second, or the last one seen in the past 60 seconds (never the future). In the window a
module is three times larger per side than in the whole frame at 384 px. One model does
both jobs: it is trained on whole frames and on windows (the windows are cut around the
annotation's module box, shifted at random, plus windows with no worked-on module).

**Picture-change clues (feature set v4):** subtract last second's picture from this
second's, on the original pixels, and add up the change in 24 x 24-pixel cells. Then ask:
how much changed inside the module box, in a band above it (lifting frame, slings, hook),
around it (share of cells that changed: people and tools moving), in the crane box, and
in the whole picture (subtracted, so a cloud or a light change does not count). Why this
helps: a module waiting in the yard is still, with nobody near it; a module being hooked
has people and a lifting frame moving around it. The same clues are also computed from the
960 copies (v4_960), so we can see whether the full size itself adds anything.

**Site A, one site end to end:** cut by time at lift boundaries: train on A1 and the first
recording of A2, choose on the next three lifts, test on the last four. Everything
(detector, thresholds, noise, tree, which variant) comes from train and validation; the
test part is scored once. This is "same site, later in time", easier than a new site.

What could go wrong:
- If stage 1 never sees the module, no window is placed and stage 2 cannot help.
- Change clues react to anything that moves: a truck passing, people walking by, wind on
  a tarp. Subtracting the whole picture's median only removes changes that are everywhere.
- Validation has three lifts; choosing among six variants on it can pick a lucky one.

## 7c. Following the load (`src/liftlog/track.py`, round 1)

Each second the detector gives a few module boxes. The tracker links them from one second
to the next (boxes that overlap enough are the same module). A module becomes "the load"
once it has moved at least half its own height from where it was first seen: it was
picked up. From then on we hold on to it, even through seconds where the detector loses
it against the building, until another module is picked up. Modules that never move are
only counted ("still modules in view"). The tree then gets clues such as "seconds since the
load last moved". The tracker itself uses only past seconds. The rule added later that
merges lift records without a new pick-up (below) looks ahead, so the final version
is offline only.

Why half a height: measured on the annotation, a lifted module moves less than one of its
own heights in the picture in 13 of 31 lifts (the camera is far, the module is tall), so a
one-height rule missed whole lifts. Result: a small gain per second, mixed on lifts
(docs/RESULTS.md section 7).

Two later changes made the tracker useful for counting lifts: (1) it also links module
boxes with low detector scores (down to 0.3), because a module being carried often scores
under the usual threshold and the track broke; (2) a new lift record is only allowed when a
new module is picked up; a piece with no pick-up is joined to the lift before it. Together
they took the lifts timed right on the development sites from 2 to 4 of 9, but made the
seconds per step worse at one site (A). On site B they did not help (section 7e).

## 7d. Scores used from 20 Dec

"Lift found" (our record overlaps the true one by at least half) turned out to be lenient:
a 40-minute lift can be "found" with its start many minutes off. So the main score is now
"lift timed right": found, and both start and end within 60 s of the true ones. Next to it:
lifts found, and lifts invented (our records that match nothing). Per-second step accuracy
came after those.

**Changed later the same day, after all results were known:** the main score is now the step
score, the share of seconds where a method gives the same step as the person. Lift timing is
the second score and none of its numbers changed. Why: one disagreement about where a lift
ends makes the whole lift wrong even when nearly every step matches. What to watch: half of
all seconds are Positioning, so always saying Positioning already gets 50%, and a high step
score can still hide a badly timed lift. That is why both are shown.

## 7e. The one run on site B

The version above was frozen (model, thresholds and code hashed) and run once on site B
with det_final, a detector trained on A, C, D, E only. Result: no lift timed right (0 of 5
seen from start to end), 7 of 8 found, 6 invented, starts late by a median of 230 s. The
same frozen recipe had already timed 0 of 2 right on the practice sites' held-back seconds,
so this was foreseeable. B is not a clean test for the rules: earlier rule versions were
scored on B and settings were chosen with those scores in view. Details: docs/RESULTS.md
section 8.

## Other parts of this repository

`src/gptlog/` and [PICTURE_READING.md](PICTURE_READING.md) are the other method, the
picture reader: AI agents look at the frames and answer timing questions. Round 1 was read
by GPT-6.3 through a relay; later rounds by Claude agents (claude-opus-5-5) in a working
session. Round 3, the one run on site B, uses the trained detector's crane box as a hint
for where a lift starts, so it is not free of training. The current version is round 8:
1. Look over the video coarsely and say where modules are lifted. Look again, in close-up, at
   long stretches where no lift was found.
2. For each lift, ask yes/no questions on short strips of pictures ("has the module left its
   resting height?") and narrow down until the last "no" and the first "yes" are a second apart.
3. The start is the later of two moments: the lifting frame has settled over the module, and
   a worker is at it. Waiting workers alone do not start a lift.
4. If both were already true all the way back, the start is one second after the previous
   lift ended, because one crane does one lift at a time.

What could go wrong: round 8 was adjusted on the same eight videos it is scored on, so its
score says little about a new site. The answers come from an AI model looking at pictures, so
a second run can give slightly different times.

`src/seqmodel/` and [SEQUENCE_MODEL.md](SEQUENCE_MODEL.md) are the third method. Every second
is turned into numbers (how much moves and where, plus features from a general picture model,
DINOv2, that was never trained on these sites). A small network reads several minutes around
each second and gives a probability for each step; a cleaner like the one in part 5 turns that
into lifts. Each site is scored by a model trained only on the other four.

What could go wrong: five sites is very little to learn from. It fails completely on site C,
and it mixes up waiting and hooking, because both look like a still load with people nearby.

`dashboard/` is a replay viewer with its own README.

## 8. Monitor video (`scripts/make_monitor_video.py`, `src/liftlog/monitor.py`)

A replay of the held-out site: the wide camera view with the detector's boxes, our step vs
the person's step, a timeline strip for the whole video (top row the person's labels, bottom
row ours), and the lift log so far. Sped up, no audio, full wide frames only (workers are
small and far; faces in this dataset are not blurred, so no close-ups or crops anywhere).

## 9. What would change at a real site

- **Night, rain, fog, glare:** all training data is daylight. Expect the detector to fail
  first. You would collect and label some footage of each condition.
- **A new camera position:** the v1 to v2 story above is exactly this risk. Every new site
  needs a short labelled check before the numbers are trusted.
- **Check against the site's own records:** crane logs, delivery tickets, or a foreman's
  sheet of installed modules give an independent count of lifts per day.
- **More than 1 frame per second** is not needed for cycle times of about 8 to 70 minutes, but a
  camera that drops out or restarts creates the "recording opens mid-lift" cases.
- **People:** a fixed camera on a site records workers. Agree what is kept, for how long,
  and who sees it, before installing.
