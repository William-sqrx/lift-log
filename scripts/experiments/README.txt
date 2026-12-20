Experiments that were tried, measured and NOT adopted. Kept so their results can be
re-run; they are not part of the main path (detect -> track -> features -> tree ->
cleaner -> cycle rule). Results and reasons: docs/RESULTS.md sections 3b and 4.

v4_dev.py            picture-change clues (v4) and trees on detector boxes, decided on A, B, D, E
                     (run before site B was sealed; reads site B; do not re-run)
make_zoom_dataset.py full-size zoom design, site A: detector dataset (whole frames + windows)
zoom_detect.py       full-size zoom design: two-stage detection on A2
site_a.py            full-size zoom design: end-to-end scoring on site A split by time
preview_full.py      stills of the zoom window next to the 960 view
