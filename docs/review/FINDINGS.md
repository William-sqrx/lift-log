# Independent review: findings

Reviewer: independent agent, read-only (this file is the only thing written).
Read between 19 Dec 23:59 and 20 Dec 00:11 (Asia/Shanghai clock). Three builders were editing
during the review. The README was rewritten at 00:06 (most of it moved to `docs/RESULTS.md`).
`docs/RESULTS.md`, `scripts/reproduce.py`, `scripts/check_readme_numbers.py`, `scripts/dev_round.py`,
`scripts/claude_*.py`, `src/gptlog/packs.py` and `src/liftlog/track.py` appeared during the review
and were only skimmed. Where a finding cites the old README, the same text now lives in
`docs/RESULTS.md`.

Recomputations used my own throwaway code (scratch folder, own cycle rule, own IoU matching,
own F1), reading only `data/bundle/` CSVs, `results/*` JSON and `runs/*_steps.npz`.

Severity: **E** = would not stand up to questions, **M** = misleading, **F** = fragile,
**P** = polish. Owner: **T** = trained pipeline, **G** = GPT method, **D** = dashboard.

---

## 1. "Site B is untouched / sealed final exam" is not true (E, T)

- Where: `README.md` (00:06 version) "Limits": "Only site B is untouched"; headline row
  "final exam ... site B (sealed)"; `runs/logs/STATUS.md` round-1 protocol "no result on B is
  looked at".
- Evidence: site B labels and boxes were used throughout round 0:
  - B is a test fold in the dataset-box runs, and its scores are published
    (`results/box_folds/summary.csv`, B offline 84%, B rows in `docs/RESULTS.md`).
  - The cleaner settings (switch cost 20, minimum step 20 s) and the v3 feature set were
    chosen on "dev folds A, B, D, E" (`src/liftlog/pipeline.py` docstring lines 3-7,
    STATUS "Done" section).
  - The v4 decision used B ("B 0.74" in the v4_dev table) and `det_C` was trained on B frames.
- So the step logic and its settings were tuned with B's labels. The new detector not having
  seen B is true; "untouched" is not.
- Fix: say "B was not used to train the final detector or to tune round 1, but B's labels were
  used in round 0 to pick the cleaner settings and the feature set, and its dataset-box
  scores are published". Drop the word "sealed", or define it narrowly.

## 2. The GPT test plan was broken quietly, and site C is no longer a test for GPT (E, G)

- Where: `docs/GPT_ONLY.md` "Frozen" (test plan: "C1 then C2, one run each ... scored only
  after both runs"); `results/gpt_only/test_C_gpt/`; `runs/gpt_only/STATUS.md` (00:05).
- Evidence:
  - `C1_scores.json` was written at 23:59:22, five seconds after the v4.3 and detector+GPT
    freezes (23:59:17). C2 has no answer (relay HTTP 403 "Insufficient member quota" at
    23:50). So C1 was scored before C2 ran. Freezing first was the right order, but it
    departs from the written plan.
  - The quota failure is a third C2 attempt (`runs/gpt_only/test_C_gpt_C2_attempt2_quota.log`,
    10 requests, 84,637 tokens). `GPT_ONLY.md` mentions only two crashed attempts.
  - C1 ran under v4.2 code. C2 will run under v4.3 (different `pipeline.py`, `api.py` and
    `gpt_liftlog.py` hashes). The two halves of the test site will come from two code versions.
  - STATUS 00:05 plans "round 2 ... practice on E1, D1, C1, C2" with changes taken from the
    C1 failure ("fill-in steps must be allowed zero length"). After that, any GPT number on
    site C is a development number.
- Fix: the write-up must list every C attempt (C1 #1 crash, C1 #2 scored; C2 #1 crash, C2 #2
  quota, C2 #3 pending) and which code version each used. It must state that C1 was scored
  before C2, and that round 2 turns C into practice. The GPT method then has no held-out
  site left except B.

## 3. GPT fallback ignores the model's own answer and creates phantom lifts (E, G)

- Where: `src/gptlog/pipeline.py` lines 385-394 (fallback to the coarse midpoint) and lines
  437-450 (`stitch`: every non-probed inserted run gets at least 1 s).
- Evidence (C1, `results/gpt_only/test_C_gpt/C1_answer.json`): 13 of 24 boundaries were not
  answered by the model.
  - Five of the 13 are "after_window" or "before_window" three times in a row. Example:
    Lifting>Positioning, coarse 540-550. The model said "after" for windows up to 680 s. The
    code still puts the boundary at 545, the one place the model had ruled out.
  - Seven are "no_change" on steps that the order-of-work fill-in inserted. They are not left
    empty: each gets at least 1 s.
  - Result: a 33-second "lift" at 666-698, and 5 lifts reported for 2 true ones. My
    recomputation matches `C1_scores.json`: accuracy 0.831, macro F1 0.713, 5 / 2 lifts,
    both true lifts "matched", start errors +1013 s and +11 s, end errors +1 s and -745 s.
- The docs say otherwise:
  - `GPT_ONLY.md` steps 3 and 5 say inserted steps have "zero length" and that the midpoint
    fallback "never happened in the final dev runs".
  - On test it happened 13 times out of 24, and the frozen code never allows zero length.
- Fix: do not change the frozen method before C2 runs. Report this as a known flaw of the
  frozen method, with the fallback count per video. A fixed version is a new method, frozen
  again, and its site C numbers are development numbers.

## 4. Per-second accuracy and the 87% human figure will read as "near human" when the lift log is wrong (E, G/T/D)

- Where: the README headline note "a second annotator agrees ... 87.2%"; `GPT_ONLY.md` lines
  182-183 ("a step accuracy around 87% is about where two careful people land"); the
  dashboard's "A second human labeller" row.
- Evidence:
  - GPT on C1 gets 83.1% of seconds right but invents 3 lifts and misses a lift start by 17
    minutes.
  - The 87.2% figure is correct: I get 10,936 of 12,545 seconds. But it covers 9 chosen windows
    and is mostly Positioning (Positioning 97.6% agreement, the other steps 74-86%).
  - The IoU >= 0.5 rule counts a lift as "matched" even with a +1013 s start error (IoU 0.62),
    because lifts last 30-45 minutes.
- Fix:
  - Lead with lift-level numbers: records written per true lift, matched, and the start and
    end errors.
  - Show the per-second accuracy after those.
  - Never put a method's accuracy next to 87% without the lift columns beside it.
  - Consider also reporting matches at a stricter rule, such as a start within 60 s.

## 5. Dashboard shows the wrong GPT run, internal names, and will mislabel the test run (M, D)

- Where: `scripts/export_dashboard.py` lines 136-152 (`_staged_run`), 244-251 (method names),
  `dashboard/app.js` line 630; data written 23:26.
- Evidence:
  - "GPT-6.3, staged" on E1 and D1 is `dev_v4_ref_idle_fewshot`. That is the few-shot variant
    `GPT_ONLY.md` says was dropped, not the frozen method (`dev_v4_ref_idle`). The rule picks
    the run with the most answers and breaks ties by the latest name.
  - Once `test_C_gpt` has C1 and C2 it will win the tie by name. E1 and D1 will then say "not
    run yet", and site C will carry the caveat "Practice run: tuned on these same videos".
  - The viewer sees internal names: "Trained detector + rules (C_960)" and "(C_v4_960)"
    (screenshot `replay_desktop_6`), "one run (dev_v4_ref_idle_fewshot)", and file paths in
    the notes.
  - v4_960 is offered as a method although the dev rule rejected it.
  - The detector caveat "Site C was never seen in training" leaves out that the features were
    changed twice after looking at site C.
- Fine: "not a live feed" is stated (`app.js` line 153). Missing methods show "not run yet".
  Every figure I traced comes from the exporter, which rescores from saved labels.
- Fix:
  - Pin the run explicitly in the exporter (`--staged-run`) and show plain method names.
  - Drop rejected variants from the method list.
  - Write the site C caveat in full.

## 6. Detector+GPT was frozen untested and its prompt carries what the site C labels taught (E, G)

- Where: `results/gpt_only/FROZEN_detector_gpt.json` ("dev_check: NOT DONE ... Untested
  settings"); `src/gptlog/detector_aid.py` lines 32-40 (`DETECTOR_NOTE`).
- Evidence:
  - The prompt tells the model the detector "often loses a module that sits against the
    building, and it sometimes boxes a module nobody is working on". Both facts were found by
    scoring site C against its labels (`docs/RESULTS.md` section 3, "C1: found in 45% of
    Positioning seconds").
  - The variant was frozen at 23:59, ten minutes after the GPT-only C1 answers existed.
- Fix: if it runs on C, label it as development. Say that the prompt uses knowledge from the
  site C error analysis.

## 7. "The step logic is not the problem" is an overclaim (E, T)

- Where: `docs/RESULTS.md` (old README section 3 reading, "so the loss is in the module box,
  not in the step logic"; section 4, "so the step logic is not the problem").
- Evidence: the dataset's module box exists only while a module is being worked (Hooking
  98.9%, Lifting 99.9%, Positioning 99.9%, Idling 0.0%, Returning 1.9%, recomputed). The 88%
  shows that the step logic works when it is given an oracle for "the worked module". It does
  not show that the step logic is sound.
- The obvious question will be: "isn't that signal the step itself?"
- Fix: say "the step logic works if something tells it which module is being worked; getting
  that from pixels is the unsolved part".

## 8. The human-vs-ours boundary table compares unlike things and hides misses (M, T)

- Where: `docs/RESULTS.md` `tables:human_gap`; `src/liftlog/evaluate.py` lines 115-139.
- How the two sides are measured:
  - Humans: one-to-one nearest pairs inside a window, unmatched boundaries excluded.
  - Ours: only inside matched lifts, each true boundary against our nearest boundary of the
    same kind. One of our boundaries can serve several true ones, and misses are dropped from
    the median.
- Evidence from `details.json`:
  - Detector at C, Idling>Hooking shows "-" but is 7 of 7 missed.
  - Returning>Idling has 4 missed next to n = 4.
  - The detector's Lifting>Positioning, 24 s (n = 7), looks better than both the humans
    (29 s) and the dataset-box best case (52 s). That is an artefact of the pairing rule, and
    William would have to explain it.
- `GPT_ONLY.md` / `gptlog/score.py` use yet another rule: one-to-one, over the whole video.
- Fix: add a "missed" column, use one pairing rule everywhere, and footnote small n.

## 9. Factual errors in `docs/GPT_ONLY.md` (M, G; read 23:59, file dated 23:41)

| Line(s) | What it says | What is true |
|---|---|---|
| 28-29 | Caps of 8 M / 12 M / 20 M, enforced | Caps removed (`src/gptlog/api.py` lines 25-27); the ledger shows `caps: null` |
| 53 | Boundary window "about 40 s on each side" | `refine_margin` 20 around a 10 s coarse gap gives 50 s windows, about 25 s each side (C1 windows are [410, 460] etc.) |
| 157-160 | "25 changes ... 23 identical, 2 moved" | Recomputed: 20 identical, 3 moved by 2 s, 2 moved by 46 s and 52 s |
| 175 | "12,545 seconds over 8 videos" | 9 windows over 7 videos (A2, B1, B2, C1, C2, D1, E1); V01 and V02 overlap by 185 s, so 185 s are counted twice |
| 119-122 | E1 stop of "about 7 minutes"; the end-of-lift convention is one "the pictures cannot show" | It is 366 s (about 6 min). The full-size single-request run kept that stop inside the lift (end error +37 s, `docs/VLM_COMPARISON.md`), so the pictures can show it |

Also missing:
- The gateway is never mentioned. The model is reached through a third-party
  OpenAI-compatible relay (the 403 "member quota" error comes from it), so the model's
  identity is "as reported".
- Full-resolution crops of site footage were sent to that relay. At a customer, this is the
  first question a security team asks.

## 10. GPT freeze: what the hash does and does not prove (F, G)

- Fine:
  - The first site C request (23:14:08) came after the freeze (23:12:42).
  - `prompts.py` is unchanged since 22:23.
  - The settings blocks of all four freeze files are identical.
  - Nothing in the C traces or code sends labels, counts or times of the video under test.
- Not provable: there are no commits or old copies, so the "crash fixes only" claim cannot be
  checked by diff. Of the v4.1-v4.3 changes I can read in the current code:
  - the edge rule (lines 374-380): a crash fix that changes behaviour in that case;
  - the error fallback in `refine()` (lines 406-416): catches `IndexError`, `ValueError`,
    `KeyError`, `TypeError` and `RuntimeError`, so failures become midpoints silently, though
    they are counted in the log;
  - the answer cache;
  - removal of the token caps;
  - a run guard calibrated on the C1 test run (`scripts/gpt_liftlog.py` line 29 calls C1 a
    "practice run").
- The hash list leaves out `liftlog/detect.py`, which `detector_aid.py` imports.
- `results/gpt_only/test_C_gpt/C1_usage.json` was edited after the run: the log shows 153
  requests and 3.2 M tokens; the file shows 82 and 1.74 M, with a hand note. The note is
  correct, but result files should be machine-written.

## 11. The STATUS log cannot serve as pre-registration evidence (M, T)

- Where: `runs/logs/STATUS.md` (read 00:11).
- Evidence:
  - The round-1 entries are stamped "00:35" and "00:45", but at 00:11 the results they
    describe already exist (`results/round1_dev*` files dated 00:02-00:03).
  - "Rule fixed before run 2" therefore cannot be shown from the timestamps.
  - The file is under `runs/`, which `.gitignore` excludes, yet the README points readers to
    it.
- Fix: use real clock times, commit the log, or use git commits as timestamps.

## 12. Round-1 headline is the better of two settings, chosen on the same practice data (M, T)

- Where: README headline row "round 1: + load tracking 61% / 0.55 / 15 / 20 (10) / 173 s".
- Evidence: these numbers match `results/round1_dev_t0.5/summary.csv`. That setting was picked
  over 0.3 on the same 15 practice lifts after run 1 (0.465) failed. STATUS admits "slightly
  flattering"; the README headline does not.
- On these numbers, lift matching got worse (11 matched to 10) and records went up (19 to 20).
- Fix: add "chosen among 3 tries on the same data" to the row.

## 13. Development scores on detector boxes are flattered (M, T)

- `v4_dev` and round 1 score "detector boxes on the dev sites' last 20%".
- The detector (`det_C`) was trained on the first 80% of those same videos: same cameras,
  same day. Site C (new cameras) is harder.
- Evidence: the trees trained on detector boxes reach 0.70 macro F1 on the dev sites against
  0.47 at C (`v4_dev` table).
- Fix: say so where the dev rule is described.

## 14. Readability, contradictions and stale text (M/P, T/G)

- Contradiction:
  - `docs/WALKTHROUGH.md` lines 193-196: "No tracker ... A tracker would add nothing here".
  - The README and round 1 say tracking the module is the fix.
  - William will be asked which is true.
- `WALKTHROUGH.md` does not mention the GPT method, the dashboard or round 1.
- The README (00:06) does not mention the GPT-only method, `GPT_ONLY.md` or the dashboard;
  `src/gptlog/` and `dashboard/` are missing from "Repository layout".
- "What I would do next" (`docs/RESULTS.md`) still lists "train the step recogniser on the
  detector's own boxes", which section 3b already did.
- The README says the detector "finds the crane and modules well (box mAP50-95 0.79)". Module
  AP50-95 is 0.66; 0.79 is pulled up by the crane (0.93).
- `docs/VLM_COMPARISON.md`:
  - Line 28, "The released frames are ... 960x540": false. The originals are 3840x2160; the
    960 copies are ours.
  - Line 211, "The trained pipeline starts lifts within about 2 s": dataset boxes only, but
    the caveat is not in that sentence.
- `src/gptlog/frames.py` docstring says the D1 gap is "a cut". `pipeline.py` says gaps show as
  a jump in time, which is what the code does.
- Colours: the README still image uses Positioning green and Returning purple; the dashboard
  uses Positioning purple and Returning teal.
- `docs/RESULTS.md` is about 616 lines. The v4 site C table repeats v3's rows digit for digit.
  Fine for an appendix; the README should stay one screen.

## 15. Reproducibility and repository hygiene (F, all)

- Nothing is committed (`git log`: no commits). `.gitignore` excludes `runs/` and `*.mp4`.
- Things the docs rely on that will not be in a clone:
  - `runs/*_steps.npz`, which the dashboard exporter needs and which are the only per-second
    outputs of the detector runs;
  - all GPT traces, crash logs and the token ledger cited in `GPT_ONLY.md`;
  - `STATUS.md`;
  - the dashboard videos (`dashboard/video/*.mp4`, 68 MB). The dashboard README says
    "double-click index.html", but there will be no video.
- `dashboard/screenshots/` (about 7.6 MB of PNG) will be committed.
- Hard-coded machine paths:
  - `scripts/train_detector.py` line 30: `<other project>/runs/weights`,
    another project's folder;
  - `/opt/homebrew/bin/python3.11` in the fetch scripts and the dashboard README;
  - the username path inside `results/vlm_astra/full/*_usage.json` line 19.
- `requirements.txt` does not list `requests` or `Pillow`, which `src/gptlog` imports.
- Results may not match the current code:
  - `results/site_A_full/details.json` has no `threshold_rule` key, so it was written by an
    older `site_a.py`;
  - `results/detector_fold_C_960/` was overwritten at 23:26 (re-run with the detector-box
    tree added). The layout's "results ... never overwritten" is not accurate;
  - `src/liftlog/recognise.py` was edited at 00:01, after all round-0 results.
- One-command regeneration:
  - With only the bundle (no frames, no GPU, no key): `scripts/box_folds.py` (dataset-box
    folds) and `scripts/print_tables.py` (tables from `results/`).
  - Everything else needs the 15 GB of frames and the GPU (detector), an API key and the relay
    (GPT), or the `runs/` files.
- `LICENSE`: "no license is granted". Acceptable for now, odd for a public repo.

## 16. Correctness and code quality, smaller items (F/P)

- Silent defaults: all counted or logged somewhere, but easy to miss.
  - GPT coarse labels missing from an answer take the nearest answered sample, or "Idling" if
    none (`pipeline.py` lines 181-183).
  - A failed focus box falls back to the site zone (lines 291-292).
  - The exporter and `vlm_astra.py` score uncovered seconds as Idling (0 uncovered in every
    saved answer, checked).
- Duplication:
  - Boundary pairing is written three times (`evaluate.boundary_errors`,
    `gptlog/score.boundary_offsets`, `vlm_astra.py`).
  - `answer_to_labels` is copied into the exporter.
  - `best_boxes` and `best_with_score`; `spans` and `spans_of`.
  - Two different functions named `clamp_box` (`liftlog/yolo.py`, `gptlog/frames.py`).
  - The site-description text is built twice in `pipeline.py`.
  - `liftlog/yolo.py` writes YOLO-format labels in an RF-DETR project. Expect "why YOLO?".
- The box-noise model (`calibrate.add_noise`) drops boxes independently each second (9.2%).
  The 5-second hold in `clean_track` erases almost all of these drops, so training never shows
  the tree the long dropouts that actually break site C. This is worth saying.
- v3 keeps `module_dy_10s` (vertical move, "+ = up"). That is the same "up in the picture =
  up in the world" assumption the v1-to-v2 story removed two features for.
- Every method sees only the annotated ranges. The annotator cut out long waiting stretches
  (bundle README: "missing ranges are waiting time ... not annotated"). Real footage would
  include them, which makes Idling and extra lifts more likely. Not stated as a limit.

## 17. Tests

- Run: `<other project>/.venv/bin/python -I -m pytest -q -p no:cacheprovider`
  at 00:06. 75 passed in 3.3 s. The `nice` wrapper failed to lower priority; the tests ran
  anyway.
- Not covered:
  - `site_a.py` part scoring (lifts assigned to a part by midpoint);
  - `detector_fold.py`, `v4_dev.py`, `print_tables.py`;
  - the exporter's run selection (finding 5);
  - the GPT fallback when the window is exhausted (finding 3);
  - the `--frozen` hash refusal;
  - the human-gap pairing.
- Several tests skip without the bundle or frames, so a clone without data tests less than
  "75 passed" suggests.

---

## Checked and sound

- Dataset counts table: recomputed every number, the 8-69 min lift range, 50% / 54%
  Positioning, and 6 partial sequences. My own cycle rule reproduces `metadata/cycles.csv`,
  41 of 41 rows.
- Human agreement: 87.2% (10,936 / 12,545), the per-step and per-window figures, and the
  boundary medians and n (23 unmatched).
- Every README table as of 23:59 equals the output of `scripts/print_tables.py` run against
  `results/` (only `detC_detboxes_confusion` is printed but not used).
- Site C detector run: recomputed from `runs/detector_fold_C_960_steps.npz` plus the labels.
  Matches exactly:
  - accuracy, macro F1, records, matched, flagged, and the start / end / cycle medians and
    means for raw, offline, live_30s and the detector-box tree;
  - the confusion matrix;
  - module presence by step;
  - precision, recall and F1 against dataset boxes.
- Site A: recomputed from the saved steps using the midpoint rule. Matches the test table,
  the confusion matrix, the balanced post-hoc rows and the variant choice.
- Dataset-box pooled confusion: consistent with 85% and Lifting F1 0.66.
- GPT dev table (12 runs): accuracy, macro F1, lifts and per-lift errors all match my
  recomputation. Coarse repeat 188 / 193 matches.
- Single-request runs (960 and full size): accuracy, F1, IoUs and errors match.
- GPT C1 score (finding 3) matches.
- The live decoders only use seconds up to t + lag. Features and track cleaning use only the
  past. Nothing joins across recording gaps (cycles, cleaner, features, GPT windows, dashboard
  runs).
- No key-like strings (`sk-...`, `Bearer ...`) in `src`, `scripts`, `tests`, `docs`,
  `results`, `dashboard`, `README.md`, `runs/gpt_only`, `runs/vlm_astra` or `runs/logs`
  (file-name search only).
- No close-ups of people in `docs/img` or the dashboard screenshot I opened: wide frames only.
- The AI-assistant disclosure is present (README line 129, 00:06 version).

## Could not check

- A wider secret scan (including `.env*` and `.claude/`): blocked by the auto-mode classifier.
- Whether the cleaner settings and hand rules were really fixed before results: no sweep
  file or commit.
- Old versions of the GPT code, so the "crash fixes only" claim cannot be checked by diff.
- Whether any builder read site C labels before the GPT freeze.
- The dataset-box folds save no per-second outputs. Checked through tables and confusion
  only, not recomputed.
- New files after 00:06 (`docs/RESULTS.md` beyond the moved sections, `reproduce.py`,
  `check_readme_numbers.py`, `dev_round.py`, `track.py`, round-1 code, `claude_*`, `packs.py`).
- The dashboard in a browser (not launched, by instruction). Only one screenshot was opened.
