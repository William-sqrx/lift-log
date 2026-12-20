# What the system sees, per second (for the dashboard)

One CSV per video, written by `scripts/export_detections_display.py` from saved detector
outputs. No labels are read and nothing is scored. Boxes are in normalised image
coordinates (centre x, centre y, width, height; 0 to 1).

| column | meaning |
|---|---|
| second | index in the video's frame list (0, 1, 2, ...) |
| frame_id | the dataset's frame id (1 frame per second; recordings have gaps, so ids can jump) |
| crane_cx .. crane_h, crane_score | best crane box above the crane threshold chosen on validation frames |
| load_cx .. load_h | the module the pipeline treats as the load (the one that was picked up, `src/liftlog/track.py`) |
| load_score | detector score of the load this second; empty when the box is held |
| load_seen | 1 = detected this second, 0 = not detected, box held at its last position |
| load_track_id | the load's identity; a new id = a new module picked up |
| module_count | module boxes with score >= 0.3 this second (load included) |

Empty load columns = no module has been picked up yet in this recording span.

## Which model made each file, and whether it had seen that site

`_sources.json` has the same per file, plus the exact seconds covered.

| video | model | trained on this site? |
|---|---|---|
| C1, C2 | det_C (trained on A, B, D, E) | no |
| E1, D1, A1, A2 | det_C | partly: every 25th second of the first 80% of the same video was a training image; the boxes on those seconds are optimistic |
| B1, B2 | det_final (trained on A, C, D, E) | no; B results are not scored or inspected |

