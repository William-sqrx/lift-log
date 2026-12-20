# Detailed results and history

The trained pipeline in full. Every table between `<!-- tables:... -->` markers is written
by `scripts/print_tables.py --readme` from the files in `results/`. Times are local file
times on the author's laptop; there are no git commits, so nothing external fixes them.

## Every stage at a glance, with what each number is

"Development" = the sites were used to make choices; "after the fact" = the design was
changed after looking at that site; "test" = run once after freezing.

<!-- tables:headline -->
| what | boxes from | scored on (status) | lifts timed right | lifts found | lifts invented | start / end error, median | step accuracy | macro F1 |
|---|---|---|---|---|---|---|---|---|
| **frozen round-3 version, run once** | det_final (never saw B) | site B (test, partly clean: see note) | 0 of 5 | 7 of 8 | 6 | 230 / 75 s | 32% | 0.35 |
| same frozen recipe, practice check before the B run | det_final | last 20% of A, C, D, E (development) | 0 of 2 | 3 of 7 | 5 | 506 / 170 s | 63% | 0.47 |
| round 3: + low-score tracking + one pick-up per lift (chosen after 8 tries on the same data) | det_C | A, C, D, E, each held out in turn (development) | 4 of 9 | 11 of 15 | 5 | 26 / 12 s | 49% | 0.44 |
| round 1: + following the load (chosen after 3 tries on the same data) | det_C | A, C, D, E (development) | 2 of 9 | 10 of 15 | 10 | 27 / 98 s | 61% | 0.55 |
| rounds 1-5 baseline: boxes only | det_C | A, C, D, E (development) | 1 of 9 | 11 of 15 | 8 | 153 / 61 s | 55% | 0.52 |
| round 0: tree on our detector's boxes | det_C | site C (after the fact: features changed after looking at C) | 1 of 8 | 7 of 10 | 9 | 81 / 73 s | 46% | 0.39 |
| say Positioning every second | - | site C | 0 of 8 | 0 of 10 | 0 | - / - s | 54% | 0.14 |
| best case: the dataset's own boxes (they carry part of the answer) | dataset annotation | 5 sites, each held out in turn (development: settings chosen on these folds) | 25 of 28 | 40 of 41 | 6 | 3 / 12 s | 85% | 0.85 |

Site B note: det_final never saw B's pictures, but earlier versions of the rules were scored on B as a test fold and settings were chosen with those scores in view, so B is not an untouched test for the rules. 
Offline cleaner, plus (rounds 2-3 and the frozen version) rule R2, which looks ahead. Lift found = our record overlaps the true lift by at least half (time IoU >= 0.5); lenient. Lift timed right = found, and both start and end within 60 s (only lifts seen from start to end). Invented = our records that match no true lift. For scale, a second annotator agrees with the released step labels on 87.2% of 12,545 re-annotated seconds (about half Positioning; 185 s counted twice); that is a per-second figure and says nothing about lifts.
<!-- /tables:headline -->

## Results by stage

### 1. Answer-key check: the cycle rule

Fed the people's step labels, `src/liftlog/cycles.py` reproduces the dataset's own 41
lift records (`metadata/cycles.csv`) exactly: start, end, complete, start_observed,
end_observed, all 41 rows (`tests/test_cycles.py`). So any error later comes from
recognising the steps, not from counting lifts.

### 2. Step recogniser on the dataset's boxes (best case), 5 folds

Leave-one-site-out with the dataset's own split files: train on four sites, test on the
fifth, all five folds. Pooled over the five held-out sites (73,240 seconds, 41 lifts).
"Matched" = paired one-to-one with a true lift at time overlap (IoU) >= 0.5. Timing errors
are over matched lifts that are fully observed in the truth; median / mean of the absolute
error. "Extra (flagged)": extra records, and how many of them our own log already marks
as "start not observed" (they begin where a recording opens in the middle of a lift).

<!-- tables:box_pooled -->
| test site | recogniser | cleaner | step accuracy | macro F1 | lifts true / ours | matched | extra (flagged) | start error | end error | cycle-time error |
|---|---|---|---|---|---|---|---|---|---|---|
| all 5 (pooled) | always_positioning | raw | 50% | 0.13 | 41 / 0 | 0 | 0 (0) | - | - | - |
| all 5 (pooled) | hand_rules | raw | 45% | 0.50 | 41 / 89 | 38 | 51 (0) | 3 / 160.5 s | 52.5 / 134 s | 158 / 251.2 s |
| all 5 (pooled) | hand_rules | offline | 46% | 0.51 | 41 / 58 | 41 | 17 (5) | 3 / 120.4 s | 26 / 70.9 s | 25.5 / 173.8 s |
| all 5 (pooled) | hand_rules | live_30s | 45% | 0.49 | 41 / 67 | 40 | 27 (6) | 3 / 153.9 s | 36 / 89 s | 96 / 201.7 s |
| all 5 (pooled) | decision_tree | raw | 82% | 0.84 | 41 / 81 | 40 | 41 (0) | 4 / 88.9 s | 13 / 23.5 s | 46 / 92.9 s |
| all 5 (pooled) | decision_tree | offline | 85% | 0.85 | 41 / 46 | 40 | 6 (3) | 3 / 41.7 s | 12 / 27 s | 10 / 61.3 s |
| all 5 (pooled) | decision_tree | live_30s | 84% | 0.85 | 41 / 45 | 41 | 4 (4) | 3 / 4.9 s | 11.5 / 30.3 s | 8.5 / 28.5 s |

Errors: median / mean of the absolute error, seconds.
<!-- /tables:box_pooled -->

Per held-out site, decision tree:

<!-- tables:box_per_site -->
| test site | recogniser | cleaner | step accuracy | macro F1 | lifts true / ours | matched | extra (flagged) | start error | end error | cycle-time error |
|---|---|---|---|---|---|---|---|---|---|---|
| A | decision_tree | offline | 84% | 0.85 | 17 / 19 | 17 | 2 (2) | 3 / 5.5 s | 10 / 12.3 s | 8 / 10.2 s |
| A | decision_tree | live_now | 83% | 0.81 | 17 / 18 | 16 | 2 (0) | 8 / 8.2 s | 27 / 27.3 s | 19 / 19.1 s |
| A | decision_tree | live_30s | 84% | 0.84 | 17 / 19 | 17 | 2 (2) | 3 / 5.5 s | 10 / 12.2 s | 8 / 10.1 s |
| B | decision_tree | offline | 84% | 0.84 | 8 / 9 | 7 | 2 (0) | 2.5 / 2.5 s | 9.5 / 11.2 s | 9 / 9.8 s |
| B | decision_tree | live_now | 82% | 0.82 | 8 / 10 | 8 | 2 (0) | 4 / 122 s | 22 / 18 s | 18 / 115.6 s |
| B | decision_tree | live_30s | 83% | 0.84 | 8 / 8 | 8 | 0 (0) | 2 / 2.4 s | 7 / 10.4 s | 9 / 9.6 s |
| C | decision_tree | offline | 88% | 0.86 | 10 / 11 | 10 | 1 (0) | 9.5 / 130.6 s | 11.5 / 15.6 s | 9 / 135.8 s |
| C | decision_tree | live_now | 84% | 0.82 | 10 / 10 | 10 | 0 (0) | 5 / 8.2 s | 24 / 84.8 s | 13.5 / 78.5 s |
| C | decision_tree | live_30s | 86% | 0.86 | 10 / 10 | 10 | 0 (0) | 6 / 6.5 s | 14.5 / 78.5 s | 10.5 / 76.2 s |
| D | decision_tree | offline | 76% | 0.75 | 3 / 4 | 3 | 1 (1) | 2 / 2 s | 5 / 5 s | 3 / 3 s |
| D | decision_tree | live_now | 71% | 0.68 | 3 / 5 | 3 | 2 (0) | 4 / 4 s | 28 / 28 s | 24 / 24 s |
| D | decision_tree | live_30s | 78% | 0.77 | 3 / 4 | 3 | 1 (1) | 2 / 2 s | 5 / 5 s | 3 / 3 s |
| E | decision_tree | offline | 89% | 0.87 | 3 / 3 | 3 | 0 (0) | 2 / 2 s | 203 / 203 s | 203 / 203 s |
| E | decision_tree | live_now | 82% | 0.79 | 3 / 4 | 3 | 1 (0) | 4.5 / 4.5 s | 28 / 28 s | 23.5 / 23.5 s |
| E | decision_tree | live_30s | 91% | 0.89 | 3 / 4 | 3 | 1 (1) | 2 / 2 s | 8.5 / 8.5 s | 8.5 / 8.5 s |
| all 5 (pooled) | decision_tree | offline | 85% | 0.85 | 41 / 46 | 40 | 6 (3) | 3 / 41.7 s | 12 / 27 s | 10 / 61.3 s |
| all 5 (pooled) | decision_tree | live_now | 82% | 0.82 | 41 / 47 | 40 | 7 (0) | 5 / 28.9 s | 25 / 42.7 s | 19 / 55.1 s |
| all 5 (pooled) | decision_tree | live_30s | 84% | 0.85 | 41 / 45 | 41 | 4 (4) | 3 / 4.9 s | 11.5 / 30.3 s | 8.5 / 28.5 s |

Errors: median / mean of the absolute error, seconds.
<!-- /tables:box_per_site -->

Confusion matrix, decision tree + offline cleaner, pooled (rows = labeller, columns =
ours, seconds):

<!-- tables:box_confusion -->
| labeller \ ours | Idling | Hooking | Lifting | Positioning | Returning |
|---|---|---|---|---|---|
| Idling | 7,869 | 0 | 0 | 0 | 458 |
| Hooking | 152 | 9,535 | 172 | 0 | 30 |
| Lifting | 0 | 448 | 9,072 | 5,279 | 40 |
| Positioning | 0 | 768 | 3,446 | 32,416 | 11 |
| Returning | 183 | 24 | 5 | 234 | 3,098 |

Per-step F1: Idling 0.95, Hooking 0.92, Lifting 0.66, Positioning 0.87, Returning 0.86.
<!-- /tables:box_confusion -->

<!-- tables:box_steps -->
Seconds per step, over the 27 matched fully observed lifts:

| step | median absolute error | mean signed error (ours minus true) |
|---|---|---|
| Hooking | 4 s | +4 s |
| Lifting | 58 s | -124 s |
| Positioning | 57 s | +86 s |
| Returning | 10 s | +5 s |
| Idling | 0 s | -16 s |
<!-- /tables:box_steps -->

Reading it: the tree mixes up **Lifting and Positioning** most (a module hanging still
mid-lift looks like one being seated). Idling, Hooking and Returning are mostly right,
but remember those rely on "module box present", which is where the leakage is.

### 3. Detector and full pipeline on held-out site C

RF-DETR Nano (open-source `rfdetr` package, COCO-pretrained weights), fine-tuned for two
classes, crane and module, on sites A, B, D and E only: every 25th second of the first
80% of each video (1,867 images), checked on the last 20% (466 images). 6 epochs at 384 px input, batch 2
with 4-step gradient accumulation, on the Mac's GPU: 59 minutes. Site C's frames were never used for training, threshold choice or noise
measurement. No tracker: each second we keep the highest-scoring crane box and module
box above the threshold, and the same track cleaning as before.

What was decided on validation frames (training sites, frames not trained on):

<!-- tables:detC_calib -->
- Score threshold, chosen on validation frames of the training sites (best F1 of "box present" against the annotation): crane 0.05, module 0.60 (module presence F1 there 0.93).
- Module box wobble measured there: 0.006 of the box size per second (robust spread, 7,427 pairs of seconds); module missed in 9.2% of annotated seconds.
- COCO box scores on site C test images (every 10th second, reference = the dataset's held boxes): mAP50 0.958, mAP50-95 0.792; AP50-95 crane 0.925, module 0.658.
<!-- /tables:detC_calib -->

How the detector's boxes compare with the dataset's boxes on site C, second by second:

<!-- tables:detC_agreement -->
| video | seconds | module present: precision | recall | F1 | module IoU (median, both present) | crane found | crane IoU (median) |
|---|---|---|---|---|---|---|---|
| C1 | 4,643 | 0.97 | 0.64 | 0.77 | 0.86 | 100.0% | 0.94 |
| C2 | 10,341 | 0.91 | 0.82 | 0.86 | 0.89 | 100.0% | 0.96 |
<!-- /tables:detC_agreement -->

When does the detector see a module? By labelled step:

<!-- tables:detC_by_step -->
| video | Idling | Hooking | Lifting | Positioning | Returning |
|---|---|---|---|---|---|
| C1 | 42% | 100% | 99% | 45% | 42% |
| C2 | 53% | 65% | 93% | 85% | 51% |

Share of seconds in which the detector reports a module (score above the threshold), by the labelled step. At site C the dataset boxes a module in 98-100% of Hooking, Lifting and Positioning seconds and in 0-2% of Idling and Returning seconds.
<!-- /tables:detC_by_step -->

Full pipeline on every labelled second of site C (C1 and C2). The **primary result**,
named before the run: `decision_tree_noise` (feature set v3, trained on the annotation
boxes of A, B, D, E with the measured detector wobble added), offline cleaner. Other rows
are for comparison; `decision_tree_detboxes` was added after this result (section 3b).

<!-- tables:detC_lifts -->
| test site | recogniser | cleaner | step accuracy | macro F1 | lifts true / ours | matched | extra (flagged) | start error | end error | cycle-time error |
|---|---|---|---|---|---|---|---|---|---|---|
| C | always_positioning | raw | 54% | 0.14 | 10 / 0 | 0 | 0 (0) | - | - | - |
| C | hand_rules | live_30s | 16% | 0.12 | 10 / 16 | 7 | 9 (1) | 292 / 401.6 s | 97 / 161.4 s | 325 / 384.2 s |
| C | hand_rules | offline | 18% | 0.18 | 10 / 8 | 4 | 4 (1) | 362 / 506 s | 25 / 144.7 s | 337 / 372.7 s |
| C | decision_tree_clean | live_30s | 29% | 0.23 | 10 / 21 | 7 | 14 (2) | 180.5 / 200.2 s | 66 / 89.3 s | 228.5 / 258.2 s |
| C | decision_tree_clean | offline | 29% | 0.23 | 10 / 15 | 8 | 7 (2) | 81 / 115.6 s | 70 / 82.1 s | 170 / 183.1 s |
| C | decision_tree_noise | live_30s | 46% | 0.39 | 10 / 23 | 8 | 15 (2) | 184 / 200.3 s | 61 / 85.3 s | 223.5 / 263.7 s |
| C | decision_tree_noise | offline | 46% | 0.39 | 10 / 16 | 7 | 9 (2) | 81 / 122.6 s | 73 / 80.6 s | 191 / 196.6 s |
| C | decision_tree_noise | raw | 45% | 0.38 | 10 / 65 | 7 | 58 (0) | 311.5 / 314 s | 35.5 / 55.5 s | 337.5 / 356.5 s |
| C | decision_tree_detboxes | live_30s | 44% | 0.44 | 10 / 20 | 7 | 13 (0) | 106 / 174.2 s | 21.5 / 99.8 s | 201.5 / 236 s |
| C | decision_tree_detboxes | offline | 45% | 0.47 | 10 / 13 | 8 | 5 (0) | 90 / 99.3 s | 22 / 22.1 s | 70 / 89.4 s |

Errors: median / mean of the absolute error, seconds.
<!-- /tables:detC_lifts -->

<!-- tables:detC_confusion -->
| labeller \ ours | Idling | Hooking | Lifting | Positioning | Returning |
|---|---|---|---|---|---|
| Idling | 37 | 349 | 48 | 20 | 382 |
| Hooking | 328 | 1,738 | 220 | 20 | 263 |
| Lifting | 36 | 204 | 1,656 | 793 | 105 |
| Positioning | 1,522 | 2,493 | 70 | 3,224 | 711 |
| Returning | 23 | 111 | 114 | 204 | 313 |

Per-step F1: Idling 0.03, Hooking 0.47, Lifting 0.68, Positioning 0.53, Returning 0.25.
<!-- /tables:detC_confusion -->

<!-- tables:detC_steps -->
Seconds per step, over the 7 matched fully observed lifts:

| step | median absolute error | mean signed error (ours minus true) |
|---|---|---|
| Hooking | 180 s | +47 s |
| Lifting | 114 s | -33 s |
| Positioning | 211 s | -343 s |
| Returning | 40 s | +95 s |
| Idling | 0 s | +221 s |
<!-- /tables:detC_steps -->

**Reading it: on the detector's boxes the pipeline does badly at the new site.** 46% of
seconds right, below "always Positioning" (54%); 16 lift records for 10 true ones, 7
matched; cycle time off by a median of 191 s on the matched lifts. The same tree on the
dataset's boxes gets 88% at site C (section 2). That shows the step rules work when a box
already says which module is being worked on (the dataset's box exists only then); it does
not show the rules are sound on their own. The open problem is knowing which module is
being worked on and keeping hold of it. The per-step table shows the two ways it goes wrong:

1. **The module is lost while it is being positioned** at the ground-level camera (C1:
   found in 45% of Positioning seconds). Against the building it blends in. Every time
   it is lost and found again it looks like a new module that has not moved yet, so the
   tree says Hooking (2,493 Positioning seconds) or, while it is missing, Idling (1,522).
2. **The detector also sees modules nobody is working on** (waiting in the yard or
   already installed): it reports one in about half of all Idling and Returning seconds,
   which the dataset never boxes. Idling F1 is 0.03.

Both are what the full-size work below is aimed at.

**How far off are the step boundaries, next to two people labelling the same video?** The
dataset includes a re-annotation check: a second person labelled parts of the videos
again. People disagree most on when Lifting ends and Positioning begins (median 29 s).
With the dataset's boxes our boundaries are a few seconds from the labels for most kinds
and about twice the people's gap for Lifting to Positioning. With the detector at site C,
every Idling>Hooking boundary is missed and most Returning>Idling ones too; where it does
place a boundary it is often tens of seconds off. (Its Lifting>Positioning median looks
better than the people's, but it covers only the 7 lifts it found, with 2 more in lifts it
did not find.) Since the 20 Dec review both sides are paired one to one and misses are
counted (`results/after_review/`); the earlier version of this table paired each label
with our nearest boundary and left misses out.

<!-- tables:human_gap -->
| boundary | two labellers: median (paired, placed by one only) | ours, dataset boxes, 5 folds: median (paired, missed in found lifts, in lifts not found) | ours, our detector, site C: median (paired, missed in found lifts, in lifts not found) |
|---|---|---|---|
| Idling>Hooking | 4.5 s (6, 4) | 2.0 s (23, 7, 1) | - (0, 7, 1) |
| Returning>Hooking | 12.0 s (2, 5) | 3.0 s (14, 2, 0) | 73.0 s (3, 0, 2) |
| Hooking>Lifting | 1.5 s (8, 1) | 7.0 s (38, 0, 1) | 29.0 s (7, 0, 3) |
| Lifting>Positioning | 29.0 s (9, 0) | 52.0 s (35, 0, 1) | 24.0 s (7, 0, 2) |
| Positioning>Returning | 3.0 s (11, 1) | 5.5 s (32, 0, 1) | 58.0 s (7, 0, 2) |
| Returning>Idling | 0.0 s (5, 7) | 12.0 s (21, 9, 1) | 605.0 s (3, 5, 1) |

Seconds between the two boundaries, absolute. Both sides are paired one to one, closest first. Labellers: the dataset's re-annotation check (`validation/activity_boundary_pairs.csv`). Ours: inside each found lift; a labelled boundary with no partner of ours is missed, and boundaries of lifts we did not find are counted separately. Small n: read the counts, not only the medians.
<!-- /tables:human_gap -->

A second detector fold (holding out site B) was not run as such; the round-1 detector
det_final (trained on A, C, D, E) plays that role.

### 3b. Picture-change clues at site C (feature set v4, William's idea)

By eye it is usually clear whether a module is hooked and whether it moves. So v4 adds
clues from the difference between one second and the next (described in section 4):
change inside the module box, above it, around it, in the crane box. Rule, fixed before
any v4 number: decide on the development sites only (trees trained on three of A, B, D,
E, scored on the detector's boxes of the fourth's validation part), v4 must beat v3 by
0.01 macro F1 to replace it; site C reported either way.

<!-- tables:v4_dev -->
| feature set | step accuracy | macro F1 (decides) | macro F1 before cleaner | macro F1 per held-out dev site | per-step F1 |
|---|---|---|---|---|---|
| v3 | 59.7% | 0.555 | 0.550 | A 0.47, B 0.74, D 0.52, E 0.15 | Idl 0.75, Hoo 0.47, Lif 0.39, Pos 0.68, Ret 0.48 |
| v4_960 | 57.9% | 0.532 | 0.525 | A 0.42, B 0.73, D 0.52, E 0.15 | Idl 0.70, Hoo 0.47, Lif 0.40, Pos 0.68, Ret 0.41 |
| v3_detboxes | 77.4% | 0.696 | 0.611 | A 0.63, B 0.84, D 0.50, E 0.31 | Idl 0.77, Hoo 0.53, Lif 0.71, Pos 0.89, Ret 0.58 |
| v4_960_detboxes | 58.1% | 0.506 | 0.405 | A 0.28, B 0.81, D 0.50, E 0.31 | Idl 0.56, Hoo 0.44, Lif 0.44, Pos 0.73, Ret 0.36 |

`_detboxes`: tree trained on the detector's own boxes (validation parts of the other development sites) instead of the annotation boxes with noise.

Rule: a v4 variant replaces v3 only if its macro F1 is at least 0.01 higher. Chosen: v3_detboxes. Full size helps (v4_full at least 0.01 above v4_960): not tested (site B originals incomplete). 11,653 seconds (last 20% of each development video).
<!-- /tables:v4_dev -->

Site C, same detector, same everything except the features:

<!-- tables:v4_site_c -->
| test site | recogniser | cleaner | step accuracy | macro F1 | lifts true / ours | matched | extra (flagged) | start error | end error | cycle-time error |
|---|---|---|---|---|---|---|---|---|---|---|
| C | tree_noise v3 | offline | 46% | 0.39 | 10 / 16 | 7 | 9 (2) | 81 / 122.6 s | 73 / 80.6 s | 191 / 196.6 s |
| C | tree_noise v3 | live_30s | 46% | 0.39 | 10 / 23 | 8 | 15 (2) | 184 / 200.3 s | 61 / 85.3 s | 223.5 / 263.7 s |
| C | tree_noise v4_960 | offline | 46% | 0.39 | 10 / 16 | 7 | 9 (2) | 81 / 122.6 s | 73 / 80.6 s | 191 / 196.6 s |
| C | tree_noise v4_960 | live_30s | 46% | 0.39 | 10 / 23 | 8 | 15 (2) | 184 / 200.3 s | 61 / 85.3 s | 223.5 / 263.7 s |

Errors: median / mean of the absolute error, seconds.
<!-- /tables:v4_site_c -->

**v4 does not help, and the reason is structural.** The tree learns from the dataset's
boxes, and there a module box exists only while someone works on that module. So in
training it never sees "a module box, but nobody moving near it", and cannot learn that
this means Idling; the change clues end up in two minor splits. On the detector's boxes
the idle modules are exactly the problem (section 3).

**So: train the tree on the detector's own boxes** (`_detboxes` rows above: the detector's
boxes on the validation parts of the training videos, frames it did not train on). This
idea came after seeing the site C failure; it was adopted only because it won on the
development sites (macro F1 0.70 vs 0.56). At site C (`decision_tree_detboxes` in the
section 3 table) it gives fewer extra lifts (13 records for 10, 8 matched) and a smaller
cycle-time error (median 70 s instead of 191 s), but per-second accuracy stays at 45%:
Positioning seconds where the module is lost now become Idling instead of Hooking.

With the dataset's boxes (the leaky best case), pooled over the 5 folds:

<!-- tables:v4_box -->
| test site | recogniser | cleaner | step accuracy | macro F1 | lifts true / ours | matched | extra (flagged) | start error | end error | cycle-time error |
|---|---|---|---|---|---|---|---|---|---|---|
| C | tree v3 | offline | 88% | 0.86 | 10 / 11 | 10 | 1 (0) | 9.5 / 130.6 s | 11.5 / 15.6 s | 9 / 135.8 s |
| all 5 (pooled) | tree v3 | offline | 85% | 0.85 | 41 / 46 | 40 | 6 (3) | 3 / 41.7 s | 12 / 27 s | 10 / 61.3 s |
| C | tree v4_960 | offline | 88% | 0.86 | 10 / 11 | 10 | 1 (0) | 9.5 / 130.6 s | 11.5 / 16.1 s | 9 / 136 s |
| all 5 (pooled) | tree v4_960 | offline | 84% | 0.85 | 41 / 46 | 40 | 6 (3) | 3 / 41.7 s | 12 / 28 s | 10 / 62.2 s |

Errors: median / mean of the absolute error, seconds.
<!-- /tables:v4_box -->

### 4. Full-size frames, one site end to end (site A)

The first runs used 960x540 copies of the frames. The originals are 3840x2160, and the
difference matters exactly where the work happens: people, cables, the lifting frame,
the module's edges against the building. But **swapping in the originals alone changes
nothing for a whole-frame detector**: RF-DETR Nano resizes every input to 384 px, so it
sees the same picture either way. Detail only helps where the system looks at original
pixels. So the full-size design adds two things:

- **Stage 2, a zoom window.** The same detector is also run on a 1280x720 window of
  original pixels around the module (3.3 original pixels per input pixel instead of 10).
  The window is placed from stage 1's module box, or the last one in the past 60 s.
  One model does both stages: it is trained on whole frames and on windows.
- **Picture-change clues (feature set v4).** The difference between this second and the
  previous one, computed on the original pixels and summed into 24x24-pixel cells. Read
  inside the module box, in a band above it (lifting frame, slings, hook), in a window
  around it (share of cells that changed: people and things moving near the module),
  and in the crane box; minus the whole picture's median change (light, clouds, shake).
  The same clues are also computed from the 960 copies (v4_960), so the effect of full
  size is measured on its own.

Example of the zoom window (`runs/preview_full/`, not in the repository): left, the 960 copy
of the same area enlarged; right, the original pixels; red cells changed since one second
before. During Hooking the moving lifting frame and the cables show up in the original
pixels much more than in the copy.

**Site A only, split by time.** William asked for one site done completely first. Site A
has the most lifts (17). The cut points were fixed before any full-size result, at lift
boundaries (A1 and A2 are two different camera sessions; the test part is the last part
of A2's recording):

<!-- tables:siteA_split -->
| part | recording ranges | seconds | lift records (complete / fully observed) |
|---|---|---|---|
| train | A1 1-21498, A2 1-7477 | 21,586 | 10 (7 / 6) |
| valid | A2 10690-17358 | 6,669 | 3 (3 / 3) |
| test | A2 17359-23609 | 6,251 | 4 (3 / 3) |
<!-- /tables:siteA_split -->

Everything is trained on the train part only: the detector (whole frames and windows,
every 20th second, every 5th where no module is boxed; 1,243 whole frames and 1,243
windows, 4 epochs, 58 minutes)
and the step recogniser. Thresholds,
box noise and the choice between six variants (module box from stage 1 or stage 2;
features v3, v4_960 or v4_full) were made on the validation part. The test part was scored
once.

**What this number means:** same site, same cameras, same crane, later in time. That
flatters the system compared with a new site, and the test part holds 4 lift records.
The honest "new site" number is still site C (section 3).

Decided on the validation part:

<!-- tables:siteA_calib -->
- Crane score threshold 0.05.
- Module from stage 1 (whole frame): threshold 0.05; box wobble 0.007 of box size per second; missed 0.4% of annotated seconds. Presence F1 vs annotation: validation 0.97 (precision 0.94, recall 1.00), test 0.87 (precision 0.78, recall 1.00); median IoU when both present: validation 0.68, test 0.72.
- Module from stage 2 (full-resolution window): threshold 0.05; box wobble 0.006 of box size per second; missed 13.4% of annotated seconds. Presence F1 vs annotation: validation 0.90 (precision 0.94, recall 0.87), test 0.81 (precision 0.75, recall 0.87); median IoU when both present: validation 0.87, test 0.91.
- COCO box scores on the test part's images (whole frames and windows together): mAP50 0.837, mAP50-95 0.694; AP50-95 crane 0.910, module 0.479.
<!-- /tables:siteA_calib -->

<!-- tables:siteA_valid -->
| variant | module box from | features | validation macro F1 (decides) | validation step accuracy |
|---|---|---|---|---|
| **stage2_v4_full** | full-res window | v4_full | 0.370 | 69.0% |
| stage2_v4_960 | full-res window | v4_960 | 0.367 | 69.1% |
| stage1_v4_full | whole frame | v4_full | 0.347 | 79.9% |
| stage2_v3 | full-res window | v3 | 0.335 | 62.5% |
| stage1_v4_960 | whole frame | v4_960 | 0.131 | 28.1% |
| stage1_v3 | whole frame | v3 | 0.113 | 23.9% |
<!-- /tables:siteA_valid -->

Test part, scored once (the variant chosen on validation first):

<!-- tables:siteA_test -->
| test site | recogniser | cleaner | step accuracy | macro F1 | lifts true / ours | matched | extra (flagged) | start error | end error | cycle-time error |
|---|---|---|---|---|---|---|---|---|---|---|
| A test | stage2_v4_full | live_30s | 22% | 0.13 | 4 / 7 | 0 | 7 (0) | - | - | - |
| A test | stage2_v4_full | offline | 23% | 0.14 | 4 / 8 | 1 | 7 (0) | 112 / 112 s | 86 / 86 s | 26 / 26 s |
| A test | stage1_v3 | live_30s | 29% | 0.14 | 4 / 1 | 0 | 1 (0) | - | - | - |
| A test | stage1_v3 | offline | 20% | 0.08 | 4 / 2 | 0 | 2 (0) | - | - | - |
| A test | stage1_v4_960 | live_30s | 38% | 0.19 | 4 / 1 | 0 | 1 (0) | - | - | - |
| A test | stage1_v4_960 | offline | 29% | 0.14 | 4 / 2 | 0 | 2 (0) | - | - | - |
| A test | stage1_v4_full | live_30s | 59% | 0.26 | 4 / 1 | 0 | 1 (0) | - | - | - |
| A test | stage1_v4_full | offline | 59% | 0.27 | 4 / 5 | 3 | 2 (0) | 257 / 189.3 s | 123 / 145 s | 201 / 179 s |
| A test | stage2_v3 | live_30s | 26% | 0.16 | 4 / 9 | 0 | 9 (0) | - | - | - |
| A test | stage2_v3 | offline | 27% | 0.16 | 4 / 9 | 2 | 7 (0) | 191.5 / 191.5 s | 110 / 110 s | 81.5 / 81.5 s |
| A test | stage2_v4_960 | live_30s | 27% | 0.16 | 4 / 8 | 0 | 8 (0) | - | - | - |
| A test | stage2_v4_960 | offline | 27% | 0.16 | 4 / 9 | 2 | 7 (0) | 191.5 / 191.5 s | 113 / 113 s | 78.5 / 78.5 s |

Errors: median / mean of the absolute error, seconds.
<!-- /tables:siteA_test -->

<!-- tables:siteA_confusion -->
| labeller \ ours | Idling | Hooking | Lifting | Positioning | Returning |
|---|---|---|---|---|---|
| Idling | 0 | 0 | 975 | 0 | 0 |
| Hooking | 0 | 0 | 675 | 0 | 0 |
| Lifting | 0 | 0 | 852 | 314 | 0 |
| Positioning | 402 | 1,311 | 555 | 614 | 140 |
| Returning | 0 | 27 | 386 | 0 | 0 |

Per-step F1: Idling 0.00, Hooking 0.00, Lifting 0.37, Positioning 0.31, Returning 0.00.
<!-- /tables:siteA_confusion -->

<!-- tables:siteA_steps -->
Seconds per step, over the 1 matched fully observed lifts:

| step | median absolute error | mean signed error (ours minus true) |
|---|---|---|
| Hooking | 169 s | -169 s |
| Lifting | 33 s | -33 s |
| Positioning | 291 s | +291 s |
| Returning | 63 s | -63 s |
| Idling | 0 s | +0 s |
<!-- /tables:siteA_steps -->

**Reading it: the full-size loop runs end to end, and on site A it does badly.** On the
test part the variant chosen on validation gets 23% of seconds right and writes 8
records for 4 true lifts, 1 matched. No variant is good on the test part.
Two reasons, both visible in the files:

1. **The threshold rule broke on this split.** The validation part has a module box in
   about 95% of its seconds and only 19 seconds of Idling (the test part has 975). The
   threshold with the best "box present" F1 is then the lowest one (0.05): the detector
   almost always reports a module, so Returning and Idling get no evidence, and the
   cleaner, which needs a Returning to leave Positioning, holds long stretches as Lifting.
2. **The same failure as at site C: the module is lost while it is being positioned.**
   A post-hoc run (rule chosen after seeing the test result, so not a clean test) picks
   the threshold by balanced accuracy instead (mean of recall on present and on absent
   seconds). The thresholds become sensible (0.15 and 0.55), but the test part is still
   poor:

<!-- tables:siteA_balanced -->
| test site | recogniser | cleaner | step accuracy | macro F1 | lifts true / ours | matched | extra (flagged) | start error | end error | cycle-time error |
|---|---|---|---|---|---|---|---|---|---|---|
| A valid | stage2_v4_960 | offline | 50% | 0.39 | 3 / 10 | 2 | 8 (1) | 97 / 97 s | 13 / 13 s | 91 / 91 s |
| A test | stage2_v4_960 | offline | 35% | 0.37 | 4 / 9 | 2 | 7 (0) | 88 / 88 s | 358 / 358 s | 272 / 272 s |

Errors: median / mean of the absolute error, seconds.
<!-- /tables:siteA_balanced -->

<!-- tables:siteA_by_step -->
| part | module from | Idling | Hooking | Lifting | Positioning | Returning |
|---|---|---|---|---|---|---|
| valid | stage1 | 84% (19 s) | 100% (479 s) | 88% (1,151 s) | 77% (4,659 s) | 64% (361 s) |
| valid | stage2 | 68% (19 s) | 100% (479 s) | 82% (1,151 s) | 70% (4,659 s) | 21% (361 s) |
| test | stage1 | 98% (975 s) | 100% (675 s) | 96% (1,166 s) | 63% (3,022 s) | 60% (413 s) |
| test | stage2 | 18% (975 s) | 52% (675 s) | 87% (1,166 s) | 25% (3,022 s) | 6% (413 s) |

Share of seconds with a module box (balanced thresholds), by labelled step; seconds of that step in brackets.
<!-- /tables:siteA_by_step -->

One thing did work as intended: the full-resolution window rejects modules nobody is
working on far better than the whole frame (on the test part a module is reported in 18%
of Idling seconds by stage 2, against 98% by stage 1). But the window detector finds the
module in only a quarter of the test part's Positioning seconds; the rest look like "no
module" (Idling) or "a new module that has not moved" (Hooking). With the dataset's boxes
the same step logic gets 76-89% per held-out site (section 2), but those boxes already say
which module is being worked on, so this does not clear the step logic. What is shown:
**the system needs to know which module is being worked on and keep hold of it from lift
to seated**, which a per-second "best box" does not do, and neither the detector alone
nor the rules alone solve that. What I would try next: track the
module (or the lifting frame, which stays attached and visible until it is unhooked)
from the moment it leaves the ground, instead of re-finding it every second; and train the
step recogniser on detector boxes (section 3b), which needs detector output on frames the
detector did not train on.

### 5. Monitor replay

`scripts/make_monitor_video.py` replays held-out site C (960 run, decision tree with
noise, offline cleaner): the wide camera view with the detector's boxes, our step next to
the labeller's, a timeline strip (top: labeller, bottom: ours) and the lift log as it
grows. One frame per second, every 3rd second shown at 30 frames per second, so 4 hours
of site C play in 166 seconds; no audio. The video (`runs/videos/`) is not committed;
this is one frame of it (C2, 27 minutes in), full wide view only:

![Monitor replay, site C2](img/monitor_C2_960.jpg)

In this frame both say Lifting, but the timeline shows the failure described in section 3:
long orange (Hooking) stretches in our row where the labeller has green (Positioning).

### 6. Side test: a general video model

A separate side test asked a general video model, with no training, to write the lift
log for sites D and E; the method, cost and scores are in
[VLM_COMPARISON.md](VLM_COMPARISON.md). The picture-reading method that also ran on site B
(AI agents reading frames, with the trained detector's crane box as a start hint in round 3)
is in [PICTURE_READING.md](PICTURE_READING.md).

## What changed after looking at site C

The settings of the cleaner (switch cost 20, minimum step 20 s) and the first feature set
(v1) were chosen on the four development folds (test sites A, B, D, E). Then site C was
scored for the first time:

<!-- tables:history -->
| feature set | when | dev sites A, B, D, E: step accuracy | site C step accuracy | site C lifts true / ours | site C start error (median) | all 5 sites: step accuracy |
|---|---|---|---|---|---|---|
| v1 | frozen on A, B, D, E before C was scored | 82.6% | 54% | 10 / 16 | 306 s | 77% |
| v2 | after the first look at C | 82.2% | 72% | 10 / 11 | 9.5 s | 80% |
| v3 | chosen over v2 on A, B, D, E only; final | 83.9% | 88% | 10 / 11 | 9.5 s | 85% |

Dataset boxes, decision tree, offline cleaner.
<!-- /tables:history -->

1. **v1 failed at site C.** Two features assumed that "higher in the picture" means
   "higher in the world" (how far the module rose; how high it sits inside the crane box).
   One site C camera is at ground level, eye height, where that does not hold.
2. **v2** dropped those two. Site C improved, but this was decided after seeing site C.
3. Reading the v2 trees (`results/box_folds_v2/tree_rules_test*.txt`) showed they lean on
   a **clock**: every one splits on "seconds since the module appeared" (2 to 4 of its
   14 or 15 splits). The site C tree, for example, says Hooking for the first 190 s while
   the module is still, then Lifting, then Positioning after 15 minutes. That is a
   stopwatch, not vision. **v3** replaces the clock with "how far the module has
   travelled from where it appeared, in any direction". v3 was compared with v2 on the
   development sites only (the "dev sites" column) and then run on all five.
4. A correctness fix in the same period: the track cleaning first looked a few seconds
   ahead, which contradicted the "live" claim. It now only looks back (tested).

All three result sets are kept: `results/box_folds_v1/`, `results/box_folds_v2/`,
`results/box_folds/` (v3), and each can be re-run with `--feature-set`.

## What went wrong, and known failure modes

- **The detector loses the module while it is seated** against the building (site C1,
  site A test part) and **finds modules nobody is working on** (half of site C's idle
  seconds). Every result on detector boxes is limited by this (sections 3, 3b, 4).
- **Tiny validation parts mislead.** Site A's validation part had 19 s of Idling; the
  threshold chosen there was the lowest one (section 4).

- **Long pauses mid-lift.** If the module hangs still for minutes during Lifting, the tree
  says Positioning; when it moves again, the cleaner may only explain that by a detour
  through Returning and Hooking, which splits one lift into two (site C1's first lift,
  site B2's third lift).
- **Recordings that open mid-lift.** Six recording spans start inside a lift. A module
  already in view looks like a fresh Hooking, so we write an extra record. The log marks
  these "start not observed", the same flag the dataset uses, so they can be filtered.
- **Definition edge cases.** One site E lift has Returning, a 6-minute idle, then a second
  Returning. By the dataset rule the lift ends after the second one; ours ends after the
  first, a large end error from that one lift (it dominates site E's end error in section
  2). That is a site-definition question.
- **The box-noise model is too kind.** Training with noise drops a detector box in 9.2%
  of seconds, each second on its own; the 5-second hold in the track cleaning fills almost
  all of these, so the tree never sees the long losses that break site C.
- **One "up in the picture" clue is left.** v3 keeps `module_dy_10s` (vertical move, + =
  up), the same "up in the picture = up in the world" assumption that v1 to v2 removed two
  features for.
- **Decision tree thresholds at exactly zero movement** on the dataset's boxes (for
  example `crane_change_10s <= 7.2e-16`). Only keyframe-held boxes stand perfectly still;
  this is why the detector run trains the tree with measured box noise.

## What I would do next at a real site

- Check the counts against the site's own records (crane log, delivery tickets, the
  foreman's list of installed modules) for a few days before trusting cycle times.
- Collect and label footage from night, rain, fog and low sun; expect the detector to fail
  there first.
- Every new camera position needs a short labelled check; v1 at site C shows why.
- Agree with the site how footage of workers is handled (retention, access) before
  installing a camera.
- More data before more model: 41 lifts cannot support anything bigger than a small tree.
- Both "train the step recogniser on the detector's own boxes" (section 3b) and "follow the
  carried module" (section 7) have now been tried; each helped a little. Next: find the
  hook or lifting frame (it stays attached and visible until unhooked) as its own class, and
  label which module is being worked on directly, so the detector learns "the worked
  module" instead of "any module".


## 7. Rounds 1-5: following the load, on the development sites (20 Dec)

Protocol (fixed before the runs, see [STATUS.md](STATUS.md)): site B is not used. (The
round-1 log first called B a "sealed" exam; that was wrong and is corrected: B was a test
fold and a tuning site in round 0, so no site is untouched for the trained pipeline.) The step
recogniser is trained on our detector's own outputs, and only on seconds the detector never
trained on (det_C: all of C, the last 20% of A, D and E). Leave-one-site-out over A, C, D,
E: train on three, score the fourth, pool the four. A change is adopted only if pooled macro
F1 rises by at least 0.01 over the boxes-only baseline.

The new part, `src/liftlog/track.py`: every module box above the threshold is followed
from second to second (box overlap). A module becomes "the load" once it has travelled at
least half its own height from where it was first seen (it was picked up). The load keeps
its identity until another module is picked up, and while the detector loses it (seated
against the building) its last box is held. New clues: load seen now, seconds since seen,
seconds since it last moved, its travel, and how many still modules are in view.

<!-- tables:rounds -->
| run | load rule (heights) | tracking score | variant | lifts timed right | lifts found | lifts invented | start / end error, median | step accuracy | macro F1 | macro F1 per held-out site A / C / D / E |
|---|---|---|---|---|---|---|---|---|---|---|
| round1_dev | - | - | v3 | 1 of 9 | 11 of 15 | 8 | 153 / 61 s | 55% | 0.52 | 0.52 / 0.50 / 0.38 / 0.16 |
| round1_dev | 1.0 | presence | v5 | 0 of 9 | 11 of 15 | 8 | 291.5 / 134 s | 54% | 0.46 | 0.38 / 0.47 / 0.79 / 0.32 |
| round1_dev | 1.0 | presence | v5m | 0 of 9 | 11 of 15 | 8 | 291.5 / 134 s | 54% | 0.46 | 0.38 / 0.47 / 0.79 / 0.32 |
| round1_dev_t0.3 | - | - | v3 | 1 of 9 | 11 of 15 | 8 | 153 / 61 s | 55% | 0.52 | 0.52 / 0.50 / 0.38 / 0.16 |
| round1_dev_t0.3 | 0.3 | presence | v5 | 4 of 9 | 10 of 15 | 13 | 29 / 46 s | 60% | 0.53 | 0.58 / 0.49 / 0.78 / 0.16 |
| round1_dev_t0.5 | - | - | v3 | 1 of 9 | 11 of 15 | 8 | 153 / 61 s | 55% | 0.52 | 0.52 / 0.50 / 0.38 / 0.16 |
| round1_dev_t0.5 | 0.5 | presence | v5 | 2 of 9 | 10 of 15 | 10 | 27 / 98 s | 61% | 0.55 | 0.58 / 0.51 / 0.79 / 0.16 |
| round2_dev | - | - | v3 | 1 of 9 | 11 of 15 | 8 | 153 / 61 s | 55% | 0.52 | 0.52 / 0.50 / 0.38 / 0.16 |
| round2_dev | 0.5 | presence | v5 | 2 of 9 | 10 of 15 | 10 | 27 / 98 s | 61% | 0.55 | 0.58 / 0.51 / 0.79 / 0.16 |
| round2_dev | 0.5 | presence | v5L | 0 of 9 | 9 of 15 | 5 | 52 / 134 s | 61% | 0.55 | 0.58 / 0.51 / 0.79 / 0.16 |
| round3_dev | 0.5 | 0.3 | v5t | 4 of 9 | 13 of 15 | 8 | 26.5 / 17 s | 49% | 0.44 | 0.16 / 0.58 / 0.38 / 0.16 |
| round3_dev | 0.5 | 0.3 | v5tL | 4 of 9 | 11 of 15 | 5 | 26 / 12 s | 49% | 0.44 | 0.16 / 0.58 / 0.38 / 0.16 |
| round4_dev | 0.5 | 0.3 | v6 | 4 of 9 | 11 of 15 | 5 | 26 / 12 s | 49% | 0.44 | 0.16 / 0.58 / 0.38 / 0.16 |
| round5_dev | 0.5 | 0.3 | v7 | 1 of 9 | 9 of 15 | 5 | 155.5 / 108 s | 56% | 0.44 | 0.38 / 0.41 / 0.53 / 0.16 |

Leave-one-site-out over A, C, D, E on det_C's out-of-sample seconds (all of C, last 20% of A, D, E); offline cleaner. det_C was trained on the first 80% of the A, D, E videos, so their last 20% are the same cameras and day: easier than a new site. v3 = boxes only; v5 = v3 + following the load; v5m = v5 + picture change at the load box; v5L = v5 + rule R2 (a lift record with no pick-up in it is merged into the one before); v5t / v5tL = v5 / v5L with tracking candidates down to score 0.3 (presence threshold 0.6); v6 = v5tL without the still-module count; v7 = v5tL with a pick-up only after 10 s in a row away from the start. Adopted in turn: v5 (round 1), v5tL (round 3).
<!-- /tables:rounds -->

Reading it: the first rule (a full module height of travel) never found a load in the
scored parts of A1 and E1, and it hurt. Measured on the annotation
(`scripts/lift_travel.py`, `results/round1_lift_travel.csv`): during Lifting a module
moves less than one of its own heights in 13 of the 31 lifts at A, C, D, E (the camera is
far and the module tall), and less than half a height in 2. Half a height works: macro F1 0.52 -> 0.55, Positioning
held better, cycle-time error down. Lift counting did not improve (10 matched against 11).
Half a height was picked over 0.3 on the same practice data, so the gain is slightly
flattering, and on the lift rule added after the review it is mixed: lifts timed right 1 -> 2
of 9, lifts found 11 -> 10, invented 8 -> 10. Adding picture change measured at the load
box (v5m) added nothing. These are development numbers in another way too: det_C was
trained on the first 80% of the A, D and E videos, so their last 20% (scored here) show
the same cameras on the same day.

Round 2 (rule R2, "a new lift needs a new load"): most invented lifts were one true lift cut
into pieces, so a lift record with no pick-up in it is merged into the one before. Invented
lifts halved (10 -> 5) but lifts timed right fell (2 -> 0): where the tracker misses a
pick-up, R2 glues a real lift onto the one before. Not adopted.

Round 3 (tracking candidates down to score 0.3): the moving module's score often dips under
the presence threshold (0.6), the track breaks and its travel restarts, so pick-ups were
missed (C2: 5 events for 8 lifts at 0.6). At 0.3 the tracker sees most pick-ups, and R2
then works: timed right 4 of 9, found 11, invented 5, start/end median 26 / 12 s. Adopted
by the lift rule. The cost is in the seconds: at site A, Positioning seconds turn into
Returning, Lifting and Hooking (A: 13% of seconds right), so pooled accuracy falls to 49%.
0.3 was picked after looking at C2's pick-ups (not at its scores).

Lift by lift, adopted version (v5tL, offline; `scripts/lift_by_lift.py`):

<!-- tables:lifts_v5tL -->
| video | true lift (frames) | seen start to end | ours | start error | end error | timed right |
|---|---|---|---|---|---|---|
| A1 | 19401-21498 | no | 19686-21498 | +285 s | +0 s | - |
| A2 | 20541-23439 | yes | 20746-23609 | +205 s | +170 s | no |
| A2 | 23478-23609 | no | not found | - | - | - |
| C1 | 13-2691 | yes | 1-2692 | -12 s | +1 s | yes |
| C1 | 2722-4597 | yes | 2713-4619 | -9 s | +22 s | yes |
| C2 | 1-1253 | no | 1-1249 | +0 s | -4 s | - |
| C2 | 1254-2581 | yes | 1270-2584 | +16 s | +3 s | yes |
| C2 | 2727-4598 | yes | 2605-4604 | -122 s | +6 s | no |
| C2 | 4599-5973 | yes | 4625-5985 | +26 s | +12 s | yes |
| C2 | 5990-7046 | yes | not found | - | - | - |
| C2 | 7101-8564 | yes | not found | - | - | - |
| C2 | 8608-9574 | yes | 8467-9671 | -141 s | +97 s | no |
| C2 | 10077-10341 | no | 10193-10341 | +116 s | +0 s | - |
| D1 | 3183-3765 | no | 3030-3628 | -153 s | -137 s | - |
| E1 | 1614-1923 | no | not found | - | - | - |

Invented (5): A1 18677-19685; A2 19530-20745; C2 6006-8281; C2 9753-10108; E1 1832-1923.
<!-- /tables:lifts_v5tL -->

Round 4 (drop the still-module count, a site-dependent feature, to fix A): no change at all;
the A-fold tree finds another split. Not adopted.

Round 5 (a pick-up only after the module stays half a height away for 10 s in a row, to
stop the false pick-up that splits A2's lift): worse on lifts (timed right 1 of 9, found 9,
invented 5); a carried module is not detected 10 s in a row often enough. Not adopted.

Rounds 2, 4 and 5 brought nothing; round 3 brought lift times but cost step seconds.
Development stopped after two rounds in a row without gain. What is
still wrong, and why: the step seconds at a site whose trees transfer badly (A), and the
lifts the tracker never sees picked up (E1, one at A2). Both come back to the same root:
the detector does not know which module is being worked on. The adopted version is frozen
in `scripts/final_exam.py` for the one run on site B with the detector that never saw B.

## 8. The one frozen run on site B (20 Dec, 03:45)

What it is: the round-3 version, frozen in `results/final_frozen/` at 01:09 (thresholds and
tree fitted on A, C, D, E only, SHA-256 of model and code checked before the run), run once
with `scripts/final_exam.py --run-b`; the breakdown is from its saved outputs
(`scripts/exam_report.py`). Outputs: `results/final_frozen/exam_B/`.

How to read it: the detector used here (det_final) never saw B's pictures, but earlier
versions of the rules were scored on B as a test fold and settings were chosen with those
scores in view, so B is not an untouched test for the rules.

<!-- tables:exam_B -->
| site B | cleaner | lifts timed right | lifts found | lifts invented | start / end error, median | step accuracy | macro F1 | length error, median |
|---|---|---|---|---|---|---|---|---|
| B1 + B2 | offline | 0 of 5 | 7 of 8 | 6 | 230 / 75 s | 32% | 0.35 | 366 s |
| B1 | offline | 0 of 2 | 3 of 4 | 5 | 269 / 129 s | 21% | 0.23 | 140 s |
| B2 | offline | 0 of 3 | 4 of 4 | 1 | 191 / 21 s | 45% | 0.44 | 562 s |
| B1 + B2 | 30 s lag + R2 (not live) | 0 of 5 | 5 of 8 | 2 | 159 / 385 s | 32% | 0.34 | 544 s |
| B1 | 30 s lag + R2 (not live) | 0 of 2 | 2 of 4 | 1 | 159 / 385 s | 22% | 0.24 | 544 s |
| B2 | 30 s lag + R2 (not live) | 0 of 3 | 3 of 4 | 1 | 301.5 / 213 s | 44% | 0.41 | 466.5 s |
<!-- /tables:exam_B -->

Lift by lift (offline):

<!-- tables:exam_B_lifts -->
| video | true lift (frames) | seen start to end | ours | start error | end error | length error |
|---|---|---|---|---|---|---|
| B1 | 1-1823 | no | 1-1458 | +0 s | -365 s | -365 s |
| B1 | 1840-3232 | yes | 2109-3361 | +269 s | +129 s | -140 s |
| B1 | 3272-4952 | yes | not found | - | - | - |
| B1 | 8910-10039 | no | 9192-10039 | +282 s | +0 s | -282 s |
| B2 | 1-3138 | no | 1-3308 | +0 s | +170 s | +170 s |
| B2 | 3270-4867 | yes | 3835-4870 | +565 s | +3 s | -562 s |
| B2 | 4949-6767 | yes | 4901-6059 | -48 s | -708 s | -660 s |
| B2 | 6918-8061 | yes | 7109-8082 | +191 s | +21 s | -170 s |

Invented, offline (6): B1 3431-3810; B1 4473-6634; B1 6851-7728; B1 8043-8183; B1 8432-8973; B2 6288-7088.
<!-- /tables:exam_B_lifts -->

Reading it: no lift is timed right. 7 of 8 lifts are found, but starts come late (median
230 s), and 6 lifts are invented, 5 of them at B1. This was foreseeable: the same frozen
recipe, checked on the practice sites' held-back seconds with det_final before the B run,
had timed 0 of 2 lifts right (3 of 7 found, 5 invented; first table of this document and
`results/final_frozen/practice_loso_summary.csv`). The better development figure (4 of 9)
came from det_C, on seconds from the same cameras and days it was trained on.

The "live_30s" rows are not live: they use the 30 s lag cleaner, but rule R2 then merges
lift records using pick-ups seen after lift-off, which looks ahead.

<!-- tables:exam_B_raw -->
Why rescoring the saved per-second steps gives different lift counts: applying the dataset's lift rule to `steps_offline.npz` alone gives 17 records (5 of 8 found, 12 invented), while the reported lift log (`lift_log_offline.csv`, 13 records) is that list after rule R2 merged records with no new pick-up into the one before. The tables use the lift log, because R2 is part of the frozen method; the per-second steps are an intermediate.
<!-- /tables:exam_B_raw -->

Seal: the frozen files (model, thresholds, code hashes) have the local file time 01:09:50;
`frozen.json` has no time field of its own. The run wrote B's true lift times into
`results/final_frozen/exam_B/` at about 03:45. The picture-reading method, run on B
from 03:46 to 04:14, was kept from those files by instruction only (see
[PICTURE_READING.md](PICTURE_READING.md)).

Re-run check: `python -I scripts/rerun_exam_b.py` re-runs this exam from files in git
(frozen model, det_final detections of B, the bundle) into `results/_reproduce/` and
compares every output: identical (20 Dec, after review 2). `results/final_exam_B/` is
kept as a guard so that `--run-b` refuses a second real run.

After the exam, not tested (no change was made to the result):
- On B our starts are mostly late (+191 to +565 s on the fully seen lifts), the opposite of
  the early starts on the development sites; a lift start placed from the pick-up backwards
  (the last time the crane stood still over that module) might help.
- B1's invented lifts sit between real lifts; requiring a pick-up for every lift (R2 merges
  but never drops) would remove those with no pick-up at all.

## How to run every stage

Python 3.11 with the packages in `requirements.txt`. Everything that reads `data/` is run
with `python -I`. The detector steps use the Apple GPU (training also takes `--device cuda`)
and must run outside a restricted macOS sandbox.

```bash
# 0. data: the annotation bundle unzipped to data/bundle/, original frames per site
scripts/fetch_site_full.sh A       # stream, check SHA-256, keep 3840x2160 (A..E)
scripts/fetch_site.sh A            # optional: 960x540 copies (used by the 960 runs)

# 1. tests (cycle rule + answer key, features, cleaner, scores, calibration)
python -I -m pytest -q

# 2. step recogniser on the dataset's boxes, 5 folds (no images needed, ~10 s)
python -I scripts/box_folds.py                       # v3 -> results/box_folds/
python -I scripts/box_folds.py --feature-set v1 --out results/box_folds_v1
python -I scripts/box_folds.py --feature-set v2 --out results/box_folds_v2

# 3. detector, held-out site C
python -I scripts/make_detector_dataset.py --test-site C --every 25   # decodes the originals at 1/4 size
nice -n 10 python -I scripts/train_detector.py --dataset data/det_holdout_C --out runs/det_C --epochs 6
python -I scripts/eval_detector.py --checkpoint runs/det_C/checkpoint_best_total.pth \
    --dataset data/det_holdout_C --out results/detector_fold_C_960/detector_metrics.json
python -I scripts/detect_frames.py --checkpoint runs/det_C/checkpoint_best_total.pth \
    --videos A1 A2 B1 B2 D1 E1 --valid-part --out results/detections/detections_C/valid
python -I scripts/detect_frames.py --checkpoint runs/det_C/checkpoint_best_total.pth \
    --videos C1 C2 --out results/detections/detections_C/test
python -I scripts/detector_fold.py --test-site C      # -> results/detector_fold_C_960/

# 3b. picture-change clues (v4) and the tree trained on detector boxes, decided on A, B, D, E
python -I scripts/motion_maps.py --source 960       # (or --source full, from the originals)
python -I scripts/experiments/v4_dev.py                         # -> results/v4_dev/
python -I scripts/detector_fold.py --test-site C --feature-set v4_960
python -I scripts/box_folds.py --feature-set v4_960 --out results/box_folds_v4_960

# 4. full-size zoom design, site A split by time (src/liftlog/zoom.py)
python -I scripts/experiments/make_zoom_dataset.py --every 20   # -> data/zoom_A (whole frames + windows)
nice -n 10 python -I scripts/train_detector.py --dataset data/zoom_A --out runs/zoom_A --epochs 4
python -I scripts/experiments/zoom_detect.py --checkpoint runs/zoom_A/checkpoint_best_total.pth \
    --video A2 --first 10690 --last 23609 --out results/detections/zoom_A_detections
python -I scripts/motion_maps.py --source full --videos A1 A2
python -I scripts/experiments/site_a.py                         # -> results/site_A_full/
python -I scripts/experiments/site_a.py --threshold-rule balanced --out results/site_A_full_balanced \
    --steps results/steps/site_A_full_balanced_steps.npz     # post-hoc check
python -I scripts/experiments/preview_full.py --video A1 --seconds 120 800 3000   # zoom-window stills

# 7. round 1 (practice sites A, C, D, E; site B never read)
python -I scripts/dev_round.py --out round1_dev                       # load rule 1.0 heights
python -I scripts/dev_round.py --out round1_dev_t0.5 --lift-travel 0.5 --variants v3 v5
python -I scripts/dev_round.py --out round2_dev --lift-travel 0.5 --variants v3 v5 v5L
python -I scripts/dev_round.py --out round3_dev --lift-travel 0.5 --track-score 0.3 --variants v5t v5tL
python -I scripts/dev_round.py --out round4_dev --lift-travel 0.5 --track-score 0.3 --variants v6
python -I scripts/dev_round.py --out round5_dev --lift-travel 0.5 --track-score 0.3 --sustain-s 10 --variants v7
python -I scripts/lift_by_lift.py --variant v5tL --lift-travel 0.5 --track-score 0.3 --out round3_lifts_v5tL
python -I scripts/final_exam.py --prepare          # fit on A, C, D, E with det_final, freeze
python -I scripts/final_exam.py --run-b            # once (20 Dec 03:45); output then moved into
                                                   # results/final_frozen/exam_B/
python -I scripts/rerun_exam_b.py                  # re-run it from files in git and compare
python -I scripts/exam_report.py                   # per video and per lift, from saved outputs
python -I scripts/make_detector_dataset.py --test-site B --no-test --every 25 --out data/det_final
nice -n 10 python -I scripts/train_detector.py --dataset data/det_final --out runs/det_final --epochs 6

# 5. replay video and the README tables
python -I scripts/make_monitor_video.py --site C --kind offline --every 3 --still 1650 --still-video C2
python -I scripts/print_tables.py --readme
```

