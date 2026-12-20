# Method 3: a learned sequence model over motion and picture features

Plan written **2026-12-20 11:31 CST**, before any test-fold score was computed. Results and
the log of every pooled test look are appended below the plan; the plan itself is not edited
after the first look (changes are recorded in the log with their time).

## What it is

Humans label the steps by watching movement. This method gives a model movement and
pictures over time, and lets it learn the step for every second.

1. **Per-second features, no site-specific training.**
   - *Motion map*: |frame(t) - frame(t-1)| on grey frames decoded at half size
     (1920 x 1080), averaged into a 160 x 90 grid (12 x 12 px cells). From it, scalar
     features that do not depend on where things are in the picture: overall change
     (median, mean, high quantiles), share of active cells at several thresholds above the
     picture's median, size / place / spread of the largest connected moving region, and how
     that region moves (horizontal, vertical, speed) over the last seconds.
   - *Where the action is*: a decaying heat map of recent change (short memory, about 20 s;
     long memory, about 3 min), its peak tracked over time. Two crops are cut around these
     peaks (the action is small in a 4K frame): a tight one (one third of the picture's
     height) around the short-memory peak and a wider one (half the height) around the
     long-memory peak. Only the current and past seconds set the crops.
   - *Picture features*: DINOv2 ViT-B/14 (`facebook/dinov2-base`, generic self-supervised
     pretraining, never fine-tuned on these sites; fetched with the owner's approval) on the
     whole frame (224 x 392) and on both crops (224 x 224): class token, mean patch token, and
     for the crops the mean of the central patch tokens. Stored float16.
   - Not used, ever: the dataset's module / crane boxes (they exist only while a module is
     worked on, so they leak the answer) and the project's fine-tuned detectors (det_C,
     det_final saw the other sites' pictures and boxes).
2. **Per fold, fitted on the training sites only**: per-video centring of the picture
   features (label-free, uses the video's own frames, so offline), PCA of each picture
   stream to a few dozen dimensions, feature scaling.
3. **Temporal model**: a small bidirectional temporal convolution network (dilated 1-D
   convolutions, receptive field of several minutes) over the per-second feature sequence,
   five outputs per second. Loss: cross-entropy with class balancing and extra weight on the
   seconds near the lift start (first Hooking second) and the lift end (last Returning
   second). Small (tens of thousands of parameters), dropout, trained on random windows of
   the training videos. Offline: it looks ahead, as the earlier methods' offline cleaners do.
4. **Decode**: the project's order-of-work cleaner (`liftlog.smooth.offline`, Viterbi with
   allowed transitions read from the training sites' labels, a switch cost and a minimum run
   length), then the dataset author's lift rule (`liftlog.cycles.find_cycles`).
5. **Score**: `liftlog.evaluate.cycle_scores` and `frame_scores`, unchanged: found = time
   IoU >= 0.5, one to one; timed right = found, the true lift seen from start to end, start
   and end both within 60 s; invented = our lifts that match nothing.

## Fold protocol

- **Leave one site out**, five outer folds (A, B, C, D, E). In each fold, everything fitted
  or chosen from data (PCA, scaling, network weights, number of training epochs, switch
  cost, minimum run, any variant choice) uses only the four training sites.
- **Inner hold-out**: inside an outer fold, each of the four training sites is held out in
  turn (train on three, score the fourth); choices are made on the pooled inner scores. The
  final model of the fold is then retrained on all four training sites with the chosen
  settings and scored once on the test site.
- **Development** (designing features, architecture, loss weights) is done on inner-fold
  scores only. The design choices I make by hand look at inner scores pooled over all outer
  folds, and every site is an inner hold-out in some outer fold, so my hand choices have
  been informed by every site's labels in that indirect way. Stated plainly next to the
  numbers.
- **Pooled test looks**: at most 5, each logged below with time, what changed, and all the
  numbers, not just the best.
- **Site-adapted mode, reported separately**: for each test video, additionally train on that
  video's first complete lift and the seconds before it, then score only the seconds after
  that lift's end. Never mixed with the leave-one-site-out numbers.

## What this evaluation is and is not

Every site has been looked at during earlier work on this project (both earlier methods
were developed and tested on these sites, and the people choosing this design know them).
No site is blind. Cross-validation keeps each fold's model and fitted choices away from its
test site's labels, which is the standard and the best this dataset allows, but it is not a
sealed exam. This applies to every number below.

## Human reference

A second annotator agrees with the released per-second labels on 87.2% of 12,545
re-annotated seconds. That is a per-second figure, not a lift score.

## Working log (appended; times CST, 20 Dec 2026)

- 11:31 Plan above written. No test-fold score computed yet.
- 11:33 Feature extraction started (`scripts/seq_extract.py`, about 95 s per 1000 seconds of
  video; DINOv2 on Metal). Metal is not reachable from the command sandbox, so the GPU jobs
  run outside it.
- 12:10 The coordinator passed on an observation made by looking at **site B** frames around
  one lift start (B1, Hooking from 3272): the truck stops and a worker climbs on the module;
  the lifting frame hangs still the whole time. Added as a **new variant** (v3, people and
  vehicles in the activity crops from the COCO RF-DETR Nano on disk), not a change to v1/v2.
  Because the idea came from looking at a site-B lift start, v3's design is informed by site
  B; its B number is less clean than v1/v2's. The dataset's small third-class boxes in
  `annotations/detection/` are labels and are not used.
- 12:55-13:10 Development on inner hold-outs of outer fold A only (sites B-E, each predicted
  by a model trained on the other three of B-E; site A's features were not ready yet). 16
  fully seen lifts, 24 lifts. Findings, all inner scores:
  - The temporal network alone (motion + picture change, the project's Viterbi cleaner):
    1 of 16 timed right, about 40% of seconds right. With DINOv2 features: 1 of 16, 29%.
    Trained and scored on one video (E1) it reaches 99.9%: it memorises, and does not carry
    over well.
  - Per-video robust scaling, a smaller network and no class weights: worse (0 of 16).
  - A context network (small MLP on features averaged over the last / next 10, 60, 300 s):
    similar (0-2 of 16, 35-42% of seconds), trains in seconds.
  - Looking at one timeline (C2): lifting and returning are placed roughly right; Hooking is
    mostly called Positioning (both: load still, people working). So an explicit-duration
    cleaner was written (`src/seqmodel/hsmm.py`): order of work + step durations fitted on
    the training labels, with an option to let the durations decide between the still steps.
  - Averaging the two networks found more lifts (up to 22 of 24) and timed 2 of 16 right.
  Decision: the variants average a temporal network and a context network; the cleaner
  (project Viterbi or explicit durations) and its settings are chosen per outer fold on its
  inner hold-outs.
- 13:15-13:25 More inner work on outer fold A (same 16 / 24 lifts; differences of one or two
  lifts are noise):
  - Label-free self-training on the held-out video (pseudo-labels from the decoded
    predictions): no gain (3 of 16 either way). Not used.
  - Motion features as percentile ranks within the video (label-free, removes camera
    distance): alone 1 of 16 timed but 22 of 24 found with 4 invented; averaged with the
    unranked one 3 of 16 and 18 found. Added as a third member.
  - Predictions for E1 and D1 (a camera close to the load, and D1) come out as Lifting most
    of the time: scale differs a lot between cameras.
- 13:30 Variants fixed for the test looks (each averages its members; decoder per fold from
  inner hold-outs):
  - **v1_motion**: motion maps + place of activity only (temporal network + two context
    networks, one with ranked features). No picture backbone: the on-disk-only baseline.
  - **v2_dino**: v1 + DINOv2 features and their change over time (temporal + context network).
  - **v3_people**: like v2, with people / vehicle detections added to the DINOv2 members.
- 13:33-13:38 Machine limits broken twice, briefly: the people job read decoded crops ahead
  without limit, memory use passed 80% (up to 88%) and swap files took the free disk down to
  about 160 MB. The job was stopped at once, read-ahead is now bounded (64 frames), and the
  picture features were removed from the raw cache once they were safely in the block cache.
  Free disk back above 6 GB from 13:40.
- 13:45 Inner scores of the two first variants (sum over 5 outer folds x 4 inner hold-outs;
  a lift counts once per fold it is held out in; decoder chosen on the same inner scores, so
  these are optimistic):
  - v1_motion: 26 of 112 timed right, 122 of 164 found, 36 invented, 56% of seconds right.
  - v2_dino: 33 of 112 timed right, 125 of 164 found, 39 invented, 59% of seconds right.
  Folds whose training includes site A (half of all seconds) do much better than fold A's
  inner hold-outs, which never see A. In B1 the starts come out about 390 s early while
  lift-off is within a few seconds: waiting before the lift is taken for hooking.

### Pooled test looks (every one, in order; leave one site out; not a sealed exam, see above)

| look | time | variant | lifts timed right | found | invented | median start / end / length error | seconds right | macro F1 | site A | site B | site C | site D | site E |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 1 | 13:55 | v1_motion (motion only, no picture backbone) | 8 of 28 | 33 of 41 | 11 | 84 / 21 / 108 s | 62.5% | 0.48 | 6 of 12 | 2 of 5 | 0 of 8 | 0 of 1 | 0 of 2 |
| 2 | 13:56 | v2_dino (+ DINOv2 ViT-B/14 features) | 11 of 28 | 33 of 41 | 12 | 55 / 36 / 96 s | 58.3% | 0.46 | 8 of 12 | 3 of 5 | 0 of 8 | 0 of 1 | 0 of 2 |
| 3 | 14:45 | v3_people (v2's DINOv2 members + people / vehicles in the crops) | 8 of 28 | 31 of 41 | 13 | 62 / 18 / 74 s | 60.3% | 0.45 | 6 of 12 | 2 of 5 | 0 of 8 | 0 of 1 | 0 of 2 |
| 4 | 18:00 | v6_vjepa (V-JEPA 2 clip features in place of DINOv2; addendum below) | 7 of 28 | 30 of 41 | 9 | 115 / 30 / 119 s | 59.4% | 0.43 | 4 of 12 | 3 of 5 | 0 of 8 | 0 of 1 | 0 of 2 |
- 14:18 Inner check, v2 with three random starts of the DINOv2 temporal network instead of
  one: 31 of 112 timed right, 118 found, 38 invented, against 33 / 125 / 39 for v2. No gain,
  not used, no test look spent on it.
- 14:42 Inner checks: v3_people 30 of 112 timed right, 121 found, 33 invented, 58% of seconds;
  v5_all (v2 + the people members) 33 / 117 / 39, 60%. The people features do not clearly
  help on the inner hold-outs.
- 14:43 **Headline rule, fixed now, before looks 3 and later, but after v1 and v2 had already
  been scored on the test folds (looks 1 and 2, 13:55 and 13:56):** the headline variant is the
  one with the best inner total score (lifts timed right + half of lifts found - half of
  lifts invented, summed over the 20 inner hold-outs): v1 69, v2 76, v2s 71, v3 74, v5 72.
  So **v2_dino is the headline**, whatever the later looks say. v3 gets one test look because
  the people idea was asked for; v5 gets none (no inner gain).

- 14:55 Site-adapted mode trained and scored for v2 (its own table below); the same seconds
  re-scored with the stored leave-one-site-out predictions (`scripts/seq_adapt_baseline.py`)
  so the two can be compared.
- 14:57 Stopped. Three pooled test looks used.

## Result (headline: v2_dino, chosen by the inner rule fixed at 14:43)

Leave one site out, pooled over the five held-out sites. Every site was looked at during
earlier work, so this is cross-validation, not a sealed exam. The decoder and its settings
were chosen per fold on inner hold-outs; the headline variant was chosen on inner scores
pooled over all folds.

| | lifts timed right | found | invented | median start / end / length error | seconds right | macro F1 |
|---|---|---|---|---|---|---|
| **v2_dino, all 5 sites** | **11 of 28** | 33 of 41 | 12 | 55 / 36 / 96 s | 58.3% | 0.46 |
| site A | 8 of 12 | 14 of 17 | 4 | 28 / 17 / 22 s | 73.3% | 0.51 |
| site B | 3 of 5 | 8 of 8 | 3 | 20 / 27 / 21 s | 49.4% | 0.49 |
| site C | 0 of 8 | 6 of 10 | 4 | 457 / 209 / 557 s | 36.2% | 0.30 |
| site D | 0 of 1 | 3 of 3 | 0 | 332 / 47 / 379 s | 59.3% | 0.56 |
| site E | 0 of 2 | 2 of 3 | 1 | 82 / 170 / 228 s | 43.4% | 0.37 |

Per video (timed right, found, invented, seconds right): A1 2 of 3, 4 of 5, 3, 63%;
A2 6 of 9, 10 of 12, 1, 80%; B1 1 of 2, 4 of 4, 1, 36%; B2 2 of 3, 4 of 4, 2, 66%;
C1 0 of 2, 2 of 2, 1, 36%; C2 0 of 6, 4 of 8, 3, 36%; D1 0 of 1, 3 of 3, 0, 59%;
E1 0 of 2, 2 of 3, 1, 43%.

For scale: the human second annotator agrees on 87.2% of seconds (a per-second figure, not
a lift score). On site B the two earlier methods timed 1 of 5 (picture reader) and 0 of 5
(trained detector + rules) right; this method timed 3 of 5, on a site no method is blind to.

### Where the lift start goes wrong (v2, the 28 fully seen lifts)

24 of 28 found; of those, start within 60 s: 13, lift end within 60 s: 17, both: 11.
- When the hook comes straight back to the next module (Returning, then Hooking), the start
  is nearly always right at A2, because the end of Returning is visible movement.
- When the crane waits first (Idling, then Hooking), the start is often called early: 8 of
  the 11 misses are early, by 80 to 780 s. Waiting time before the lift looks like hooking:
  load still, people about. Hooking against Idling is the step pair the model cannot tell.
- Site C fails as a whole: there even lift-off and lift end are minutes off.

### Site-adapted mode (separate; never mixed with the numbers above)

Each test video's first complete lift (and the seconds before it) is added to the training
data; only the seconds after that lift are scored. The right-hand column is the plain
leave-one-site-out model scored on the same seconds.

| | site-adapted | leave one site out, same seconds |
|---|---|---|
| lifts timed right | 8 of 22 | 10 of 22 |
| found / invented | 28 of 33 / 4 | 26 of 33 / 10 |
| median start / end / length error | 84 / 24 / 122 s | 30 / 36 / 62 s |
| seconds right / macro F1 | 68.2% / 0.59 | 58.6% / 0.47 |

Per site (adapted, timed right): A 5 of 10, B 1 of 5, C 2 of 6, D no fully seen lift left,
E 0 of 1. One labelled lift makes the step labels steadier (fewer invented lifts, more
seconds right) but did not make lift timing better; with 22 lifts the 8 against 10 is
noise either way.

### What limits it

1. Telling waiting from hooking before a lift, from a fixed camera at 1 frame per second.
   Adding people detections (v3) did not help on the held-out sites.
2. Only 5 sites. The model can memorise a video (99.9% on E1 when trained on E1) but does not carry
   over evenly: A and B work, C does not. Folds trained without site A (half the data) do
   far worse on the inner hold-outs.
3. 28 lifts: one lift is 3.6 points; differences between the variants above are within
   noise, and v2's lead over v1 and v3 may be too.

## Addendum: V-JEPA 2 test (plan written 20 Dec, 15:05 CST, before any V-JEPA 2 feature was computed)

William approved testing a video model. Question: do features from a video model separate
waiting (Idling) from hooking on sites it was not trained on, better than single-picture
DINOv2 features?

- **Model**: `facebook/vjepa2-vitl-fpc64-256`, encoder only, frozen, never trained on these
  sites. Fetched by the coordinator with William's approval; loaded offline.
- **Clips**: 16 consecutive labelled seconds (16 frames at 1 per second), one after another
  without overlap inside a recording span; the last clip of a span is moved back to end with
  the span and only fills the seconds not yet covered. The encoder gives one time step per 2
  frames, so features change every 2 seconds. Features see up to 15 s ahead (offline).
- **Crops**: the same two label-free activity crops as DINOv2 (one third and one half of the
  picture's height), but held still for a clip, at the place of the clip's 9th second, so
  that movement in the clip is real movement. Resized to 256 x 256, no centre cut.
- **Stored** per time step and crop: mean of all patch features and mean of the central 8 x 8
  patches, float16. Speed test with random weights: about 0.6 s a clip, so about 90 minutes
  for both crops over all videos.
- **How they join**: per-video centring, 8 principal components per stream fitted on the
  training sites, plus change over 2, 10 and 60 s, next to the same motion and place features;
  the same two network types and settings as the DINOv2 members (`tcn_j`, `mlp_j`).
- **Variants**, averages of members as before: **v6_vjepa** = v2_dino with tcn_j, mlp_j in
  place of tcn_d, mlp_d. **v7_both** = v2_dino plus tcn_j, mlp_j.
- **Choice and looks**: same folds, inner hold-outs, decoder choice and inner total score.
  Baseline v2_dino: 76. Exactly one pooled test look (the 4th), on whichever of v6 and v7 has
  the better inner total, logged whatever it shows. If neither beats 76, v2_dino stays the
  headline.
- **Direct measure**: share of true Idling seconds called Hooking and of true Hooking seconds
  called Idling, decoded output, on the test folds (v2_dino against the looked-at variant)
  and on the inner hold-outs. Also, on the inner hold-outs only, how well p(Hooking) /
  (p(Idling) + p(Hooking)) ranks Hooking seconds above Idling ones (AUC, 0.5 = chance).
- **Known limit, stated beforehand**: the model was trained on normal-speed video; here
  consecutive frames are 1 second apart, so movement looks many times faster and jumpy.

### V-JEPA 2 result (20 Dec, inner scores about 17:57, test look about 18:00 CST)

**V-JEPA 2 did not help. v2_dino stays the headline**, by the rule written above.

Inner hold-outs (sum over 5 folds x 4 hold-outs; inner total = timed right + half of found - half of
invented):

| variant | timed right | found | invented | seconds right | inner total |
|---|---|---|---|---|---|
| **v2_dino (baseline)** | 33 of 112 | 125 of 164 | 39 | 59.2% | **76** |
| v6_vjepa (V-JEPA 2 in place of DINOv2) | 28 of 112 | 115 of 164 | 42 | 58.3% | 64.5 |
| v7_both (both) | 27 of 112 | 119 of 164 | 46 | 58.5% | 63.5 |

Neither beats 76. v6 had the better inner total of the two, so it took the one pooled test look (the 4th):
7 of 28 timed right, 30 of 41 found, 9 invented, median start / end / length error 115 / 30 / 119 s, against
v2's 11 of 28, 33 of 41, 12 and 55 / 36 / 96 s. No V-JEPA 2 variant was scored on the test folds apart from v6.

Waiting (Idling) against hooking, the question this test was about:

| | v2_dino | v6_vjepa | v7_both |
|---|---|---|---|
| inner hold-outs: how well p(Hooking) ranks hooking above waiting (AUC, 0.5 = chance) | 0.74 | 0.72 | 0.73 |
| inner: waiting seconds called Hooking / hooking seconds called Idling | 16% / 9% | 15% / 11% | 16% / 11% |
| test folds: waiting seconds called Hooking / hooking seconds called Idling | 21% / 10% | 15% / 10% | not looked at |
| test folds: hooking seconds called Hooking | 37% | 26% | not looked at |

V-JEPA 2 calls less waiting "Hooking" on the test folds, but only because it says Hooking less often overall: it
also finds fewer of the true hooking seconds. One likely reason was written down beforehand: the model was trained
on normal-speed video, and here its frames are a second apart. This test cannot separate that from the other
possible reasons (few sites, frozen features).

Four of the five allowed pooled test looks are now used. Files: `results/seq/v6_vjepa_inner.json`,
`v7_both_inner.json`, `v6_vjepa_test.json`, `wait_vs_hook.json`.

## Addendum: settings chosen for the step score (plan written 20 Dec, 19:27 CST, before scoring)

The main score became "seconds with the right step" on 20 Dec. The networks were trained on the
step labels from the start, but the cleaner's settings and the headline variant were chosen by the
lift score. This re-chooses them by the new score. **No retraining**: the saved predictions are
reused, and the networks still carry their extra training weight near lift starts and ends.

- **Rule.** For each outer fold, take the pair (variant, cleaner setting) with the largest share of
  seconds right on that fold's four inner hold-outs. Variants: v1_motion, v2_dino, v3_people, v5_all,
  v6_vjepa, v7_both; the same 18 cleaner settings as before. Then score the held-out site once.
- This is pooled test look 5, the last one the plan allows. It is kept whatever it shows.
- Not a sealed exam: every site had been looked at, and the new main score was itself chosen after
  the results were seen.

**Result of look 5 (scored once, kept as it came out).** Choosing by the step score did not help:
57.8% of seconds right, against 58.3% for the headline model chosen by the lift score. Lifts:
9 of 28 timed right (11 before), 33 of 41 found, 16 invented (12 before). Per site, seconds right:
A 65.1%, B 49.5%, C 53.8%, D 53.6%, E 44.1%. The four inner hold-outs had promised 50% to 70%, so
settings that look best on four sites do not carry over to the fifth. The headline model is
unchanged. Not tried: retraining without the extra weight near lift starts and ends.
Source: `results/seq/step_choice_test.json`.
