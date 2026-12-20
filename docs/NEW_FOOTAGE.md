# Running the frozen method on a new video

The method is round 8, frozen 20 Dec 14:59:13 (`results/r8/FROZEN_r8.json`). Run it unchanged. The
command refuses to start if a frozen file has changed, and allows one run per video.

## What the video needs

- **One fixed camera.** No panning, zooming or cuts. A recording gap is fine if the frame numbers skip it.
- **One crane lifting room-sized modules** with a lifting frame, one lift at a time.
- **In view:** the pick-up spot with room above it for the frame, the module's roof and corners, and
  the hook on its way back.
- **Workers large enough to see.** In the videos tested they were roughly 30 pixels tall or more.
- **Resolution:** only 3840 x 2160 has been tested. Smaller runs, but its accuracy is unknown.
- **Frame rate:** any rate of 1 frame per second or more. The method uses 1 per second.
- **Real speed.** A time-lapse gives wrong times.
- At least one lift filmed from start to end, or nothing can be timed.

## 1. Mark the lifts by hand, before the run

Someone who has not seen the method's output watches the video and writes `marks/N1.csv`:

```
start_s,end_s,whole_lift_visible
84,537,yes
```

- Times are whole seconds from the start of the video.
- **Start:** the first second at which the empty lifting frame has settled over the module and
  workers are on it, at its corners, or beside its roof in a lift basket.
- **End:** the second the empty hook has come back from the installed module and stopped.
- **whole_lift_visible:** `no` if the start or the end is outside the recording. Such a lift counts for
  "found", never for "timed right".

Save the file's hash and the time before starting the run: `shasum -a 256 marks/N1.csv; date`.
If a second person marks the same video, keep both files. Their difference shows how exact a mark can be.

## 2. Make the frames

```
mkdir -p data/frames_full/N1
ffmpeg -i video.mp4 -vf fps=1 -q:v 2 data/frames_full/N1/N1_%06d.jpg
```

Picture 1 is second 0. Use a neutral name such as `N1`. Allow about 1 MB a picture at 4K.

## 3. Run

```
python -I scripts/r8_liftlog.py run --video N1 --code n1
```

The command writes questions as picture folders and waits for answers. Once the first folder exists,
start one Claude reader agent with `scripts/readers/PROMPT.md`, replacing CODE with `n1` and REPO with
this folder's path. Readers stop after 3 empty polls. They are kept from the marks by instruction only,
so do not put the marks' numbers in any prompt.

Cost: an offline check on a 32-minute video with 3 lifts made 85 sheets to read. Long waits without
a lift add about 12 to 17 sheets per 1,000 s.

## 4. Read the result and score it

- `results/r8/new_r8/N1_lifts.csv` has one row per lift. A moment the reader could not place says
  "not placed"; no time is filled in.
- `python -I scripts/r8_liftlog.py marks --video N1 --marks marks/N1.csv`

**Timed right** means found, filmed from start to end, start and end both placed, and both within
60 s of the marks. **Found** means the two time spans overlap by at least half of their union.

Report the first run, good or bad. If the method is changed afterwards, that video is no longer a test.
