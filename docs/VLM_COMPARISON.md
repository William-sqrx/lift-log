# Can a general video model write the lift log with no training?

A small side test. The question: if we give a general-purpose video model the same
instructions a human annotator had, and no training at all, how close does its lift log
come to the truth? It is scored with the same code as the main pipeline.

## What was tested

- **Model:** `gpt-6.3-astra` (OpenAI Responses API, built-in `video_read` tool). It was
  reached through an OpenAI-compatible gateway, not directly at api.openai.com, so the
  model identity is the one the gateway reports. Every response reported `gpt-6.3-astra`.
  Reasoning effort and other settings were left at the API defaults.
- **Videos:** E1 (1,923 s, 3 true lift records) and D1 (3,678 s, 3 true lift records).
  These are the two sites whose frames were ready. Site C, the main pipeline's held-out
  test site, was not downloaded yet, so it was not run.
- **Runs:** one scored run per video (see "Re-runs" below for the failed attempts).
- **Code:** `scripts/vlm_astra.py`, offline checks in `tests/test_vlm_astra.py`.
  Outputs: `results/vlm_astra/<video>_answer.json`, `_scores.json`, `_usage.json`. Every
  call the model made, with token counts per request, is in
  `runs/vlm_astra/<video>_trace.jsonl` (no images, no key; local only, not in the repository).

### How the video was given to the model

The tool runs in "client" mode: the model asks for the video's metadata and for time
ranges at a frame rate, size and crop of its choice, and our script answers with JPEG
frames from disk.

- The frames sent in this pass are the 1-per-second frames reduced to 960x540 (the
  originals are 3840x2160). Metadata given: duration = number of frames, 960x540, source
  fps 1, no audio.
- Frames are presented as one continuous video in file order: video second k is the
  (k+1)-th frame. For E1 that is the real clock. D1 has an 87 s recording gap (frames
  1-2126, then 2214-3765); the gap is not shown and the model was not told about it.
  For scoring, each video second is mapped back to its frame number, so the lift rule
  splits at the gap exactly as it does for the truth.
- Requests above 1 fps get the frames that exist, with their true whole-second
  timestamps. Crops are applied in source pixels, then resized to the requested size
  (no size given: crop size). JPEG quality 80.
- Caps: a single read over 300 frames would get a "please ask for less" text reply. Per
  video: 2,000,000 input tokens, 60 requests, 40 minutes. Neither video came near any of
  these limits, and no read was refused.

### Scoring

Same as the main pipeline (`src/liftlog/evaluate.py`, `src/liftlog/cycles.py`, imported
read-only):

- The model's timeline gives one step per second. The lift records are then built from
  that step sequence with the dataset author's cycle rule (`find_cycles`), the same way
  as the pipeline's records. A lift starts at the first second of Hooking and ends at the
  last second of the final Returning.
- Predicted and true lifts are matched one to one by time overlap (IoU >= 0.5). Start,
  end and cycle-time errors are predicted minus true, in seconds. They are counted only
  for true lifts that are complete and fully observed (E1: 2, D1: 1).
- Per-second step accuracy, macro F1 and a confusion matrix are computed over every
  labelled second.
- As a secondary check, the lifts the model listed itself are also matched, using start
  and end only. They agree with the step-derived lifts except in one D1 case, described
  below.

Scoring check by hand (E1, first lift): the model's Hooking starts at video second 70,
which is frame 71. The true start is frame 85, so the error is -14 s. Its Returning ends
at second 568 (end-exclusive), so the last frame is 568. The true end is 538, so the
error is +30 s. Cycle time is 498 s against 454 s (+44 s). IoU = 454 / 498 = 0.91. All of
these match `E1_scores.json`.

## The prompt (sent once, unchanged for both videos)

The model was given no labels, no timing hints and no number of lifts.

```
This video is a time-lapse from a fixed camera on a construction site where a crane installs prefabricated building modules (modular construction: whole room-sized boxes are brought in, usually on trucks, and lifted into place one by one). The video has one frame per second of real time, so one second of video is one second of real time. Timestamps are seconds from the start of the video. There is no audio.

Your task is to write a lift log for this video: for every second, which step of the installation work is happening, and the list of lifts.

The five steps (use exactly these names):
- Idling: no installation work is being done (for example breaks, or waiting for a module to arrive).
- Hooking: the crew connects the crane's lifting frame to a module that is sitting on a truck or in the yard.
- Lifting: the crane hoists the rigged module up and moves it to where it will be installed.
- Positioning: the module's position is adjusted, it is set down in its final place, and the lifting frame is disconnected from it.
- Returning: once the lifting frame is disconnected, the crane swings its boom and brings the hook (and lifting frame) back for the next module.

A lift (one installation cycle) normally goes Hooking, then Lifting, then Positioning, then Returning. A lift starts at the first second of its Hooking and ends at the last second of its Returning. Idling can happen inside a lift (for example a long stop before the hook comes back). If the video starts partway through a lift (the first thing you see is Lifting, Positioning or Returning), label those seconds with their steps but do not count them as a lift, because the start of that lift was not recorded. If the video ends before a lift has finished its Returning, still list that lift, with its end at the end of the video and "complete": false.

Use the video_read tool to look at the video. Look at as much of it as you need, at whatever frame rate, size and crop you need, so that the start and end of each step are as accurate as you can make them.

When you are done, reply with only one JSON object and no other text, in this format:
{
  "duration_seconds": <length of the video in seconds>,
  "timeline": [
    {"start": <seconds>, "end": <seconds>, "step": "<Idling|Hooking|Lifting|Positioning|Returning>"}
  ],
  "lifts": [
    {"start": <seconds>, "end": <seconds>, "complete": <true|false>}
  ],
  "notes": "<one or two sentences on anything you were unsure about>"
}

Rules for the JSON:
- Every interval covers the seconds t with start <= t < end.
- The timeline segments are in time order, do not overlap, and together cover the whole video from 0 to duration_seconds, so every second has exactly one step. The idle intervals are the timeline segments whose step is Idling.
- Each lift starts where its first Hooking segment starts, and ends where its last Returning segment ends (or at the end of the video if it was cut off). The steps inside a lift are the timeline segments between its start and end.
```

The step definitions paraphrase the dataset README. Both answers were valid JSON on the
first try, and every second was covered.

## Results

| | E1 Astra (no training) | E1 main pipeline* | D1 Astra (no training) | D1 main pipeline* |
|---|---|---|---|---|
| Step accuracy (per second) | 0.807 | 0.891 | 0.758 | 0.762 |
| Step macro F1 | 0.783 | 0.874 | 0.714 | 0.748 |
| Lifts: reported / true | 3 / 3 | 3 / 3 | 3 / 3 | 4 / 3 |
| Lifts matched (IoU >= 0.5) | 3 | 3 | 3 | 3 |
| Fully observed lifts timed | 2 | 2 | 1 | 1 |
| Start error, median abs | 19.5 s (-14, -25) | 2 s | 116 s (-116) | 2 s |
| End error, median abs | 225 s (+30, -420) | 203 s | 1 s (-1) | 5 s |
| Cycle-time error, median abs | 219.5 s (+44, -395) | 203 s | 115 s (+115) | 3 s |

\* Main pipeline = `results/box_folds/summary.csv`, decision tree, "offline" smoothing,
leave-one-site-out (the site was not used for training). **It reads the dataset's own
crane and module boxes, not a detector run on the pixels.** That is a best case for the
pipeline, so this is not a like-for-like comparison. Astra worked from the raw frames.
With 1 or 2 timed lifts per video, a "median" here is one or two numbers. Those numbers
are shown in brackets.

Per-step F1, Astra:

| Step | E1 | D1 |
|---|---|---|
| Idling | 0.83 | 0.58 |
| Hooking | 0.84 | 0.84 |
| Lifting | 0.70 | 0.53 |
| Positioning | 0.85 | 0.85 |
| Returning | 0.69 | 0.77 |

Confusion matrices (rows = true, columns = predicted, order Idling, Hooking, Lifting,
Positioning, Returning; seconds):

```
E1                          D1
[365 100   0   0  41]       [377 341   0    0 188]
[  0 427  17   0   0]       [  0 871   0    0   0]
[  0   0 173 130   0]       [  0   2 195  343   0]
[  0   0   0 444   5]       [  0   0   0 1006   3]
[  5  49   0  25 142]       [  9   1   0    4 338]
```

Lift by lift (frame numbers, inclusive):

| Video | True lift | Astra lift (from its steps) | IoU | Note |
|---|---|---|---|---|
| E1 | 85-538, complete | 71-568, complete | 0.91 | start 14 s early, end 30 s late |
| E1 | 594-1553, complete, contains 366 s of Idling | 569-1133, complete | 0.55 | Astra ended the lift before the long stop and called the stop Idling between lifts. The true lift's Returning comes after the stop, so the end is 420 s early |
| E1 | 1614-1923, cut off by end of video | 1504-1923, cut off | 0.74 | started 110 s early (not timed: incomplete) |
| D1 | 855-1861, complete | 739-1860, complete | 0.90 | start 116 s early, end 1 s early |
| D1 | 1941-2126, cut off by the recording gap | 1861-2126, cut off | 0.70 | not timed |
| D1 | 3183-3765, cut off by end of video | 3037-3765, cut off | 0.80 | started 146 s early (not timed) |

## How the model looked at the video

| | E1 | D1 |
|---|---|---|
| Requests (round trips) | 29 | 24 |
| Reads | 27 (+1 metadata) | 34 (+1 metadata) |
| Frames returned | 504 | 547 |
| Distinct seconds seen | 406 of 1,923 (21%) | 482 of 3,678 (13%) |
| Input tokens, summed over requests | 334,994 (301,832 cached) | 340,510 (289,941 cached) |
| Output tokens (of which reasoning) | 2,715 (381) | 3,158 (228) |
| Input tokens of the last request | 21,371 | 22,118 |
| Wall time | 318 s | 240 s |

The pattern was the same on both videos:

1. A first skim of the whole video at very low rate and small size: 1 frame every 40 s
   at 256x144 (E1), or every 60 s at 240x135 (D1).
2. After that, mostly small crops around the truck and hook area, at 0.05 to 1 fps.
   E1 crops were 46-250 px wide (most about 100 px) out of 960. D1 crops were 80-400 px
   wide. It zoomed to 1 fps only for short windows (3-13 s) near the step boundaries it
   was unsure of.
3. Then it answered. It never came near any limit.

Because the frames were small, the whole conversation stayed at about 21-22k tokens of
context, even though it was replayed on every request (stateless mode). Most of the
summed input was cached. **No cost figure is given.** We have no real price for this
model through this gateway, and the gateway's bill was not read.

On D1, the model noticed the recording gap without being told. Its notes said there is
"a visible recording discontinuity at 2126 seconds", and that is the right second. It
still listed one lift running across the gap (its own lift list, 1860-2746). The lift
built from its steps splits at the gap and matches. Its own listed lift does not
(declared-lift check: 2 of 3 matched on D1, 3 of 3 on E1).

## What it got right and wrong

Right:

- **Lift count.** It found every lift on both videos, with no extra lifts and none
  missed. All six lifts matched at IoU >= 0.5. It also correctly left out the partial
  lift that each video opens with.
- **Order of work.** The step order is always Hooking, Lifting, Positioning, Returning.
- **Hooking and Positioning** are recognised well (F1 0.84-0.85 on both videos).

Wrong:

- **Lifting is cut short.** It switches to Positioning too early. 130 s (E1) and 343 s
  (D1) of true Lifting were labelled Positioning. Lifting recall was 0.57 (E1) and 0.36
  (D1).
- **Idle time before Hooking** was often called Hooking. That is 100 s on E1 and 341 s
  on D1, so lifts start early (14 s, 25 s, 116 s on the timed lifts). With the dataset's
  own boxes the trained pipeline starts lifts within about 2 s on these development
  videos. With detector boxes on site B, its median start error is 230 s.
- **Idle time after Returning** was called Returning on D1 (188 s).
- **A long stop inside a lift.** It treated this as the end of the lift (E1, -420 s).
  The main pipeline also gets this lift's end wrong, by 203 s with dataset boxes.

Overall, with no training, the model gets the structure right (how many lifts, and
roughly where). Its boundaries are tens to hundreds of seconds off. The trained pipeline,
reading the dataset's boxes, is within a few seconds on starts.

## Limits of this test

- **Very few lifts.** 6 true records, of which only 3 are fully observed and can be
  timed. The timing rows are 1 or 2 numbers each, not statistics.
- **One scored run per video.** The model chooses what to look at, so a second run can
  give a different answer. Run-to-run spread was not measured.
- **The input is a 1 fps source at 960x540,** not the original 24 fps 4K video. The
  model asked for small crops, so it never needed more pixels than it had. Finer timing
  is not possible from this source.
- **Not like-for-like.** The pipeline numbers come from the dataset's annotation boxes
  (a best case for the pipeline), not from detector boxes. The detector-based pipeline
  had not been run on D or E when this was written.
- **Site C** (the main held-out site) was not run, because its frames were not
  available.
- **Gateway.** The model was reached through an OpenAI-compatible gateway, and the
  identity is as reported by the gateway. No cost figure is given.
- **D1's gap** was presented as a cut in a continuous video. That is one reasonable way
  to show it, not the only one.

## Re-runs and fixes (all outputs kept)

The first attempts failed on transport problems, before any answer was produced. None
of the fixes changes what the model sees or how answers are scored. The prompt was never
changed.

| Attempt | Files (`*_attemptN_*`) | What happened | Fix |
|---|---|---|---|
| E1 #1 | `E1_attempt1_relay400_*` | HTTP 400 `upstream_error`: "The video tool is not enabled for this organization" on the first request. In a test, 1 of 6 identical small requests got this, so the gateway spreads requests over upstream accounts and some lack the tool. | Retry this specific 400 (it is logged in the trace as a retry). |
| E1 #2 | `E1_attempt2_idreplay400_*` | After 2 requests: HTTP 400 `invalid_request_error`, "Invalid 'input[1].id' ... Expected an ID that begins with 'vmc'". The gateway sometimes returns tool-call items with the id prefix rewritten to `fc_`. | Dropping the id (attempt 3) was rejected ("Missing required parameter: 'input[5].id'"). The fix puts the right prefix back (`fc_<x>` becomes `vrc_<x>` / `vmc_<x>`). |
| E1 #3 | `E1_attempt3_idmissing400_*` | That missing-id error, after 3 requests. | As above. |
| E1 #4 | `E1_*` (scored) | Completed. | |
| D1 #1 | `D1_attempt1_fps400_*` | After 8 requests: HTTP 400, "Invalid 'input[14].frames.fps': max decimal places exceeded" (the model's own fps 0.03333333333333333 has 17 decimals, and replaying it is rejected). | Numbers in replayed read calls are rounded to 12 decimals. |
| D1 #2 | `D1_*` (scored) | Completed. | |

All failed attempts used the same prompt, and the model's opening moves were the same.
The scored E1 run is the fourth attempt. So "one run per video" means one run that
reached an answer, not one request sequence.

## Second run: original 3840x2160 frames (19 Dec)

**Why:** in the first run every frame came from our 960x540 copies, and the model's own
notes said the attachment points were partly hidden. William decided nothing may be
shrunk. So the same test was run again, serving the original 3840x2160 frames
(`data/frames_full/`).

**What changed:** only the frame source.
- The metadata now reports 3840x2160, and crops are in full-size pixels.
- When the requested output is at least 2x smaller than the region, decoding uses PIL
  `draft`. This only makes decoding faster; the output is the size the model asked for.
- New per-read caps: at most 60 megapixels returned per read, and at most 150 MB of
  images in one conversation. Neither was reached, and no read was refused.

**What did not change:** the prompt, the scoring and the limits are the same. There was
one scored run per video and no failed attempts.

Files:
- `results/vlm_astra/full/`, `runs/vlm_astra/full/` (this run; `runs/` is local only, not in the repository)
- `results/vlm_astra/E1_*`, `D1_*` (the 960x540 run, unchanged)

Command:

```
python -I scripts/vlm_astra.py --video E1 --frames-root data/frames_full --out-subdir full
```

### Scores, side by side

| | E1 960x540 | E1 full size | D1 960x540 | D1 full size |
|---|---|---|---|---|
| Step accuracy | 0.807 | 0.830 | 0.758 | 0.808 |
| Macro F1 | 0.783 | 0.813 | 0.714 | 0.780 |
| Lifts reported / true / matched | 3 / 3 / 3 | 3 / 3 / 3 | 3 / 3 / 3 | 3 / 3 / 3 |
| Lowest IoU of a matched lift | 0.55 | 0.93 | 0.70 | 0.70 |
| Start error per timed lift | -14, -25 s | -16, -38 s | -116 s | +52 s |
| End error per timed lift | +30, -420 s | +17, +37 s | -1 s | -1 s |
| Cycle-time error per timed lift | +44, -395 s | +33, +75 s | +115 s | -53 s |

Per-step F1:

| Step | E1 960 | E1 full | D1 960 | D1 full |
|---|---|---|---|---|
| Idling | 0.83 | 0.83 | 0.58 | 0.76 |
| Hooking | 0.84 | 0.90 | 0.84 | 0.88 |
| Lifting | 0.70 | 0.69 | 0.53 | 0.62 |
| Positioning | 0.85 | 0.85 | 0.85 | 0.87 |
| Returning | 0.69 | 0.80 | 0.77 | 0.78 |

Confusion matrices for the full-size run (rows = true, columns = predicted; order
Idling, Hooking, Lifting, Positioning, Returning):

```
E1 full                     D1 full
[366  77   0   0  63]       [640  79   0    0 187]
[  0 426  18   0   0]       [126 744   1    0   0]
[  0   0 169 134   0]       [  0   0 240  300   0]
[  0   0   0 445   4]       [  0   0   0 1004   5]
[  7   0   0  24 190]       [  7   1   0    0 344]
```

### Timing errors next to the human-vs-human gap

The dataset ships a check in which a second annotator re-labelled nine windows blind
(`data/bundle/validation/activity_boundary_pairs.csv`). Boundaries of the same type are
paired nearest first, one to one. The table uses the same pairing rule for the model's
boundaries against the released labels, over the whole video. It shows absolute
offsets in seconds. The human column is the median over matched pairs (n = number of
pairs), recomputed from that file. Source: `results/vlm_astra/boundary_offsets.json`
(`python -I scripts/vlm_astra.py --boundary-report`).

| Boundary | Human vs human, median (n) | E1 960 | E1 full | D1 960 | D1 full |
|---|---|---|---|---|---|
| Idling > Hooking (lift start after a wait) | 4.5 s (6) | 110 | none paired* | 116, 146 | 52, 74 |
| Hooking > Lifting | 1.5 s (8) | 2, 3, 12 | 3, 7, 8 | 0, 2 | 0, 1 |
| Lifting > Positioning | 29 s (9) | 28, 48, 54 | 27, 50, 57 | 75, 126, 142 | 55, 107, 138 |
| Positioning > Returning | 3 s (11) | 2, 3 | 1, 3 | 0, 3, 4 | 0, 2, 3 |
| Returning > Idling | 0 s (5) | 5 | 6 | 9, 47 | 7, 46 |

\* In the full-size E1 run the model never used Idling right before Hooking. Every lift
starts straight after Returning, so this boundary type has no pair. Its lift starts were
still 16 s and 38 s early.

Human samples are small (5 to 11 pairs per type), and humans also disagree a lot on
Lifting > Positioning (pairs range from 2 s to 224 s).

How to read it:
- On **Hooking > Lifting** and **Positioning > Returning**, the model is within a few
  seconds, close to the human gap, in both runs.
- On **Lifting > Positioning** it is about 30-140 s late. On E1 that is around the human
  spread; on D1 it is well beyond it.
- **Lift starts**, the end of a wait before Hooking, are its weakest boundary. They are
  50-150 s off, against a human gap of 4.5 s.

### How the model looked

| | E1 960 | E1 full | D1 960 | D1 full |
|---|---|---|---|---|
| Requests | 29 | 15 | 24 | 31 |
| Reads | 27 | 29 | 34 | 29 |
| Frames returned | 504 | 539 | 547 | 466 |
| Distinct seconds seen | 406 (21%) | 480 (25%) | 482 (13%) | 423 (12%) |
| First skim of whole video | 256x144, every 40 s | 384x216, every 60 s | 240x135, every 60 s | 288x162, every 60 s |
| Output width per frame, median (range) | 148 px (46-256) | 180 px (100-384) | 180 px (80-336) | 180 px (84-448) |
| Region width in full-size pixels, median | 456 | 395 | 700 | 800 |
| Full-size pixels per output pixel, median (min) | 4.0 (4.0) | 3.2 (1.25) | 6.0 (4.0) | 6.6 (2.0) |
| Input tokens (cached) | 334,994 (301,832) | 209,431 (161,500) | 340,510 (289,941) | 441,436 (392,920) |
| Output tokens | 2,715 | 2,836 | 3,158 | 2,912 |
| Image data sent | not logged | 6.0 MB | not logged | 4.8 MB |
| Wall time | 318 s | 190 s | 240 s | 356 s |

**The model kept asking for small outputs, even with 4K frames available.** It cropped
regions in full-size pixels but asked for outputs only about 100-450 px wide. So the
detail it actually received went up only a little: a median of 3.2 full-size pixels per
output pixel instead of 4.0 on E1, and no gain on D1 (6.6 vs 6.0). Its best detail went
up more: down to 1.25 and 2.0 full-size pixels per output pixel, against a floor of 4.0
before. Its notes still said the attachment points were "partly obscured".

### Did sharper frames change the timing?

- **Scores:** step accuracy went up on both videos (E1 0.807 to 0.830, D1 0.758 to
  0.808), and so did macro F1.
- **E1:** the largest error from the first run went away. The full-size run kept the
  6-minute stop inside the second lift, so that lift's end error went from -420 s to
  +37 s.
- **D1:** the timed lift's start moved from 116 s early to 52 s late. The end stayed
  1 s early.
- **Small timing changes:** E1 lift starts were slightly worse (-16 and -38 s against
  -14 and -25 s).
- **What stayed the same:** in both runs the model was weakest on lift starts after a
  wait, and on when Lifting ends.

**I can't say whether the sharper frames caused the gain.** This is one run per video,
with 3 lifts per video (3 timed in total). The model chooses what to look at, and the
same request can give a different answer. The model also hardly used the extra
resolution. The differences above are within what a second run of the same setup could
produce, so they may be noise. Run-to-run spread was not measured in this test.
