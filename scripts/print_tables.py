"""Build the README's result tables (markdown) straight from results/, so every number in
the README can be traced to a file written by a real run.

  python -I scripts/print_tables.py            print all tables
  python -I scripts/print_tables.py --readme   also rewrite docs/DETAILS.md and docs/RESULTS.md between the markers
                                               <!-- tables:NAME --> and <!-- /tables:NAME -->
"""

import argparse
import csv
import json
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import numpy as np  # noqa: E402

from liftlog import STEPS, data  # noqa: E402
from liftlog.cycles import find_cycles, fully_observed  # noqa: E402

RES = ROOT / "results"


def load(path):
    with open(path, newline="") as f:
        return list(csv.DictReader(f))


def fmt(x, pct=False):
    if x in ("", None):
        return "-"
    v = float(x)
    if pct:
        return f"{v:.0%}" if v < 0.995 else f"{v:.1%}"
    return f"{v:.0f}" if v == int(v) else f"{v:.1f}"


def err(r, k):
    if r[f"{k}_med_abs_s"] in ("", None):
        return "-"
    return f"{fmt(r[k + '_med_abs_s'])} / {fmt(r[k + '_mean_abs_s'])} s"


def lift_table(rows):
    out = ["| test site | recogniser | cleaner | step accuracy | macro F1 | lifts true / ours | matched | extra (flagged) | start error | end error | cycle-time error |",
           "|---|---|---|---|---|---|---|---|---|---|---|"]
    for r in rows:
        out.append(f"| {r['test_site'].replace('pooled:ABCDE', 'all 5 (pooled)')} | {r['model']} | {r['smoothing']} | "
                   f"{fmt(r['accuracy'], True)} | {float(r['macro_f1']):.2f} | {r['true_records']} / {r['pred_records']} | "
                   f"{r['matched']} | {r['extra_pred']} ({r['extra_pred_flagged']}) | {err(r, 'start')} | "
                   f"{err(r, 'end')} | {err(r, 'duration')} |")
    out.append("\nErrors: median / mean of the absolute error, seconds.")
    return "\n".join(out)


def counts_table():
    out = ["| site | videos | labelled seconds | lift records | complete | fully observed |",
           "|---|---|---|---|---|---|"]
    tot = [0, 0, 0, 0]
    for site in "ABCDE":
        vids = [v["video_id"] for v in data.videos() if v["site"] == site]
        n, recs = 0, []
        for v in vids:
            f, lab = data.load_actions(v)
            n += len(f)
            recs += find_cycles(f, lab, v)
        row = [n, len(recs), sum(r["complete"] for r in recs), sum(fully_observed(r) for r in recs)]
        tot = [a + b for a, b in zip(tot, row)]
        out.append(f"| {site} | {', '.join(vids)} | {row[0]:,} | {row[1]} | {row[2]} | {row[3]} |")
    out.append(f"| all | 8 videos | {tot[0]:,} | {tot[1]} | {tot[2]} | {tot[3]} |")
    return "\n".join(out)


def confusion_table(block):
    cm = block["frames"]["confusion"]
    out = ["| labeller \\ ours | " + " | ".join(STEPS) + " |", "|---" * (len(STEPS) + 1) + "|"]
    for name, row in zip(STEPS, cm):
        out.append(f"| {name} | " + " | ".join(f"{x:,}" for x in row) + " |")
    out.append("\nPer-step F1: " + ", ".join(f"{k} {v['f1']:.2f}" for k, v in block["frames"]["per_step"].items()) + ".")
    return "\n".join(out)


def step_seconds(block):
    cs = block["cycles"]
    out = [f"Seconds per step, over the {cs['matched_fully_observed']} matched fully observed lifts:\n",
           "| step | median absolute error | mean signed error (ours minus true) |", "|---|---|---|"]
    for name in STEPS[1:] + STEPS[:1]:
        st = cs[f"{name.lower()}_s_error"]
        if st["n"]:
            out.append(f"| {name} | {st['median_abs_s']:.0f} s | {st['mean_signed_s']:+.0f} s |")
    return "\n".join(out)


def dev_accuracy(folder, sites="ABDE", key="decision_tree/offline"):
    """Step accuracy pooled over the development folds, from the per-fold confusion matrices."""
    d = json.load(open(RES / folder / "details.json"))
    right = total = 0
    for s in sites:
        cm = d["folds"][s][key]["frames"]["confusion"]
        right += sum(cm[k][k] for k in range(len(cm)))
        total += sum(map(sum, cm))
    return right / total


def history_table():
    out = ["| feature set | when | dev sites A, B, D, E: step accuracy | site C step accuracy | site C lifts true / ours | site C start error (median) | all 5 sites: step accuracy |",
           "|---|---|---|---|---|---|---|"]
    for name, folder, when in (("v1", "box_folds_v1", "frozen on A, B, D, E before C was scored"),
                               ("v2", "box_folds_v2", "after the first look at C"),
                               ("v3", "box_folds", "chosen over v2 on A, B, D, E only; final")):
        rows = [r for r in load(RES / folder / "summary.csv")
                if r["model"] == "decision_tree" and r["smoothing"] == "offline"]
        c = next(r for r in rows if r["test_site"] == "C")
        p = next(r for r in rows if r["test_site"].startswith("pooled"))
        out.append(f"| {name} | {when} | {dev_accuracy(folder):.1%} | {fmt(c['accuracy'], True)} | {c['true_records']} / {c['pred_records']} | "
                   f"{fmt(c['start_med_abs_s'])} s | {fmt(p['accuracy'], True)} |")
    out.append("\nDataset boxes, decision tree, offline cleaner.")
    return "\n".join(out)


def detector_sections(site):
    folder = RES / f"detector_fold_{site}_960"
    if not (folder / "summary.csv").exists():
        return None
    d = json.load(open(folder / "details.json"))
    secs = {}
    v = d["validation"]
    noise = v["noise"]
    lines = [f"- Score threshold, chosen on validation frames of the training sites (best F1 of "
             f"\"box present\" against the annotation): crane {v['crane_threshold'][0]:.2f}, "
             f"module {v['module_threshold'][0]:.2f} (module presence F1 there {v['module_threshold'][1]:.2f}).",
             f"- Module box wobble measured there: {noise['sigma']:.3f} of the box size per second "
             f"(robust spread, {noise['pairs']:,} pairs of seconds); module missed in "
             f"{noise['miss_rate']:.1%} of annotated seconds."]
    m = folder / "detector_metrics.json"
    if m.exists():
        dm = json.load(open(m))["metrics"]
        lines.append(f"- COCO box scores on site C test images (every 10th second, reference = the "
                     f"dataset's held boxes): mAP50 {dm['test/mAP_50']:.3f}, mAP50-95 {dm['test/mAP_50_95']:.3f}; "
                     f"AP50-95 crane {dm.get('test/AP/crane', float('nan')):.3f}, module "
                     f"{dm.get('test/AP/module', float('nan')):.3f}.")
    else:
        lines.append("- COCO box scores: not run.")
    secs[f"det{site}_calib"] = "\n".join(lines)
    agr = ["| video | seconds | module present: precision | recall | F1 | module IoU (median, both present) | crane found | crane IoU (median) |",
           "|---|---|---|---|---|---|---|---|"]
    for vid, a in d["test_box_agreement"].items():
        agr.append(f"| {vid} | {a['seconds']:,} | {a['module_presence_precision']:.2f} | {a['module_presence_recall']:.2f} | "
                   f"{a['module_presence_f1']:.2f} | {a['module_median_iou_when_both']:.2f} | "
                   f"{a['crane_found_share']:.1%} | {a['crane_median_iou']:.2f} |")
    secs[f"det{site}_agreement"] = "\n".join(agr)
    rows = load(folder / "summary.csv")
    order = ["always_positioning", "hand_rules", "decision_tree_clean", "decision_tree_noise", "decision_tree_detboxes"]
    keep = lambda r: (r["smoothing"] == "raw") if r["model"] == "always_positioning" else (  # noqa: E731
        r["smoothing"] in ("offline", "live_30s") or (r["model"] == "decision_tree_noise" and r["smoothing"] == "raw"))
    rows = sorted([r for r in rows if keep(r)], key=lambda r: (order.index(r["model"]), r["smoothing"]))
    secs[f"det{site}_lifts"] = lift_table(rows)
    npz = ROOT / "runs" / f"detector_fold_{site}_960_steps.npz"
    if npz.exists():
        z = np.load(npz)
        out = ["| video | " + " | ".join(STEPS) + " |", "|---" * (len(STEPS) + 1) + "|"]
        for vid in d["test_videos"]:
            fid, lab = data.load_actions(vid)
            dm = z[f"boxes/{vid}/module"]
            out.append(f"| {vid} | " + " | ".join(f"{np.mean(~np.isnan(dm[lab == k, 0])):.0%}"
                                                  for k in range(len(STEPS))) + " |")
        out.append("\nShare of seconds in which the detector reports a module (score above the "
                   "threshold), by the labelled step. At site C the dataset boxes a module in 98-100% of "
                   "Hooking, Lifting and Positioning seconds and in 0-2% of Idling and Returning seconds.")
        secs[f"det{site}_by_step"] = "\n".join(out)
    secs[f"det{site}_confusion"] = confusion_table(d["results"]["decision_tree_noise/offline"])
    secs[f"det{site}_steps"] = step_seconds(d["results"]["decision_tree_noise/offline"])
    if "decision_tree_detboxes/offline" in d["results"]:
        secs[f"det{site}_detboxes_confusion"] = confusion_table(d["results"]["decision_tree_detboxes/offline"])
    return secs


def v4_sections():
    secs = {}
    dev = RES / "v4_dev" / "details.json"
    if dev.exists():
        d = json.load(open(dev))
        out = ["| feature set | step accuracy | macro F1 (decides) | macro F1 before cleaner | macro F1 per held-out dev site | per-step F1 |",
               "|---|---|---|---|---|---|"]
        for fs in [k for k in ("v3", "v4_960", "v4_full", "v3_detboxes", "v4_960_detboxes", "v4_full_detboxes") if k in d]:
            r = d[fs]
            per = ", ".join(f"{S} {r['folds'][S]['macro_f1']:.2f}" for S in "ABDE")
            steps = ", ".join(f"{k[:3]} {v['f1']:.2f}" for k, v in r["pooled_offline"]["per_step"].items())
            out.append(f"| {fs} | {r['pooled_offline']['accuracy']:.1%} | {r['pooled_offline']['macro_f1']:.3f} | "
                       f"{r['pooled_raw']['macro_f1']:.3f} | {per} | {steps} |")
        dec = d["decision"]
        out.append("\n`_detboxes`: tree trained on the detector's own boxes (validation parts of the other "
                   "development sites) instead of the annotation boxes with noise.")
        out.append(f"\nRule: a v4 variant replaces v3 only if its macro F1 is at least {dec['margin']} higher. "
                   f"Chosen: {dec['chosen']}. Full size helps (v4_full at least {dec['margin']} above v4_960): "
                   f"{'not tested (site B originals incomplete)' if dec['full_size_helps'] is None else dec['full_size_helps']}. {d['v3']['pooled_offline']['seconds']:,} seconds "
                   f"(last 20% of each development video).")
        secs["v4_dev"] = "\n".join(out)
    rows = []
    for fs, folder in (("v3", "detector_fold_C_960"), ("v4_960", "detector_fold_C_v4_960"), ("v4_full", "detector_fold_C_v4_full")):
        f = RES / folder / "summary.csv"
        if f.exists():
            for r in load(f):
                if r["model"] == "decision_tree_noise" and r["smoothing"] in ("offline", "live_30s"):
                    rows.append(dict(r, model=f"tree_noise {fs}"))
    if rows:
        secs["v4_site_c"] = lift_table(rows)
    rows = []
    for fs, folder in (("v3", "box_folds"), ("v4_960", "box_folds_v4_960"), ("v4_full", "box_folds_v4_full")):
        f = RES / folder / "summary.csv"
        if f.exists():
            rows += [dict(r, model=f"tree {fs}") for r in load(f) if r["model"] == "decision_tree"
                     and r["smoothing"] == "offline" and r["test_site"] in ("C", "pooled:ABCDE")]
    if len(rows) > 2:
        secs["v4_box"] = lift_table(rows)
    return secs


def human_gap():
    """Labeller vs labeller (the dataset's own re-annotation check) next to ours, misses shown."""
    rows = load(ROOT / "data" / "bundle" / "validation" / "activity_boundary_pairs.csv")
    people, one_only = {}, {}
    for r in rows:
        if r["status"] == "matched":
            people.setdefault(r["transition"], []).append(abs(float(r["offset_sec"])))
        else:
            one_only[r["transition"]] = one_only.get(r["transition"], 0) + 1
    ours = [("dataset boxes, 5 folds", json.load(open(AR / "box_folds" / "details.json"))
             ["pooled"]["decision_tree/offline"]["cycles"]["boundary_summary"]),
            ("our detector, site C", json.load(open(AR / "detector_fold_C_960" / "details.json"))
             ["results"]["decision_tree_noise/offline"]["cycles"]["boundary_summary"])]
    head = ("| boundary | two labellers: median (paired, placed by one only) | "
            + " | ".join(f"ours, {n}: median (paired, missed in found lifts, in lifts not found)" for n, _ in ours) + " |")
    out = [head, "|---" * (2 + len(ours)) + "|"]
    for k in ("Idling>Hooking", "Returning>Hooking", "Hooking>Lifting", "Lifting>Positioning",
              "Positioning>Returning", "Returning>Idling"):
        v = people.get(k, [])
        cells = [(f"{np.median(v):.1f} s" if v else "-") + f" ({len(v)}, {one_only.get(k, 0)})"]
        for _, b in ours:
            x = b.get(k, {"n": 0, "missed": 0, "in_missed_lifts": 0, "median_abs_s": None})
            med = f"{x['median_abs_s']:.1f} s" if x["n"] else "-"
            cells.append(f"{med} ({x['n']}, {x['missed']}, {x.get('in_missed_lifts', 0)})")
        out.append(f"| {k} | " + " | ".join(cells) + " |")
    out.append("\nSeconds between the two boundaries, absolute. Both sides are paired one to one, closest "
               "first. Labellers: the dataset's re-annotation check (`validation/activity_boundary_pairs.csv`). "
               "Ours: inside each found lift; a labelled boundary with no partner of ours is missed, and "
               "boundaries of lifts we did not find are counted separately. Small n: read the counts, not "
               "only the medians.")
    return "\n".join(out)


def site_a_sections():
    from liftlog import zoom
    secs = {}
    out = ["| part | recording ranges | seconds | lift records (complete / fully observed) |", "|---|---|---|---|"]
    for part in ("train", "valid", "test"):
        n, recs = 0, []
        for v, a, b in zoom.SITE_A[part]:
            fid, lab = data.load_actions(v)
            m = (fid >= a) & (fid <= b)
            n += int(m.sum())
            recs += [c for c in find_cycles(fid, lab, v) if a <= c["start_frame"] <= b]
        out.append(f"| {part} | " + ", ".join(f"{v} {a}-{b}" for v, a, b in zoom.SITE_A[part]) +
                   f" | {n:,} | {len(recs)} ({sum(c['complete'] for c in recs)} / {sum(fully_observed(c) for c in recs)}) |")
    secs["siteA_split"] = "\n".join(out)
    f = RES / "site_A_full" / "details.json"
    if not f.exists():
        return secs
    d = json.load(open(f))
    v = d["validation"]
    lines = [f"- Crane score threshold {v['crane_threshold'][0]:.2f}."]
    for st, name in ((1, "stage 1 (whole frame)"), (2, "stage 2 (full-resolution window)")):
        b = v[f"stage{st}"]
        a = b["box_agreement"]
        lines.append(f"- Module from {name}: threshold {b['module_threshold'][0]:.2f}; box wobble "
                     f"{b['noise']['sigma']:.3f} of box size per second; missed {b['noise']['miss_rate']:.1%} of annotated "
                     f"seconds. Presence F1 vs annotation: validation {a['valid']['module_presence_f1']:.2f} "
                     f"(precision {a['valid']['precision']:.2f}, recall {a['valid']['recall']:.2f}), test "
                     f"{a['test']['module_presence_f1']:.2f} (precision {a['test']['precision']:.2f}, recall "
                     f"{a['test']['recall']:.2f}); median IoU when both present: validation "
                     f"{a['valid']['module_median_iou_when_both']:.2f}, test {a['test']['module_median_iou_when_both']:.2f}.")
    m = RES / "site_A_full" / "detector_metrics.json"
    if m.exists():
        dm = json.load(open(m))["metrics"]
        lines.append(f"- COCO box scores on the test part's images (whole frames and windows together): "
                     f"mAP50 {dm['test/mAP_50']:.3f}, mAP50-95 {dm['test/mAP_50_95']:.3f}; AP50-95 crane "
                     f"{dm.get('test/AP/crane', float('nan')):.3f}, module {dm.get('test/AP/module', float('nan')):.3f}.")
    secs["siteA_calib"] = "\n".join(lines)
    ch = d["chosen_on_validation"]
    out = ["| variant | module box from | features | validation macro F1 (decides) | validation step accuracy |", "|---|---|---|---|---|"]
    for name, f1 in sorted(ch["validation_macro_f1"].items(), key=lambda kv: -kv[1]):
        st, fs = name.split("_", 1)
        acc = d["results"][f"{name}/offline/valid"]["frames"]["accuracy"]
        out.append(f"| {'**' + name + '**' if name == ch['variant'] else name} | "
                   f"{'whole frame' if st == 'stage1' else 'full-res window'} | {fs} | {f1:.3f} | {acc:.1%} |")
    secs["siteA_valid"] = "\n".join(out)
    rows = [r for r in load(RES / "site_A_full" / "summary.csv")
            if r["test_site"] == "A test" and r["smoothing"] in ("offline", "live_30s")]
    rows.sort(key=lambda r: (r["boxes"] != ch["variant"], r["boxes"], r["smoothing"]))
    secs["siteA_test"] = lift_table([dict(r, model=r["boxes"]) for r in rows])
    secs["siteA_confusion"] = confusion_table(d["results"][f"{ch['variant']}/offline/test"])
    fb = RES / "site_A_full_balanced" / "summary.csv"
    if fb.exists():
        db = json.load(open(RES / "site_A_full_balanced" / "details.json"))
        chb = db["chosen_on_validation"]["variant"]
        rows = [r for r in load(fb) if r["smoothing"] == "offline" and r["boxes"] == chb]
        secs["siteA_balanced"] = lift_table([dict(r, model=r["boxes"]) for r in rows])
    npz = ROOT / "runs" / "site_A_full_balanced_steps.npz"
    if npz.exists():
        z = np.load(npz)
        fid, lab = z["frame_ids"], z["labels"]
        out = ["| part | module from | " + " | ".join(STEPS) + " |", "|---" * (len(STEPS) + 2) + "|"]
        for part in ("valid", "test"):
            pm = zoom.part_mask(part, "A2", fid)
            for st in ("stage1", "stage2"):
                dm = z[f"boxes/{st}/module"]
                out.append(f"| {part} | {st} | " + " | ".join(
                    f"{np.mean(~np.isnan(dm[pm & (lab == k), 0])):.0%} ({int(np.sum(pm & (lab == k))):,} s)"
                    for k in range(len(STEPS))) + " |")
        out.append("\nShare of seconds with a module box (balanced thresholds), by labelled step; "
                   "seconds of that step in brackets.")
        secs["siteA_by_step"] = "\n".join(out)
    secs["siteA_steps"] = step_seconds(d["results"][f"{ch['variant']}/offline/test"])
    return secs


def round_table(folders):
    """Development rounds on A, C, D, E (scripts/dev_round.py), lift columns first."""
    out = [f"| run | load rule (heights) | tracking score | variant | {LIFT_HEAD} | macro F1 per held-out site A / C / D / E |",
           "|---" * 11 + "|"]
    for folder in folders:
        d = json.load(open(RES / folder / "details.json"))
        rows = load((AR if (AR / folder).exists() else RES) / folder / "summary.csv")
        for var in d["variants"]:
            off = [r for r in rows if r["model"] == var and r["smoothing"] == "offline"
                   and r["test_site"].startswith("pooled")][0]
            site = {r["test_site"]: float(r["macro_f1"]) for r in rows
                    if r["model"] == var and r["smoothing"] == "offline" and len(r["test_site"]) == 1}
            travel = d.get("lift_travel", 1.0) if var != "v3" else "-"
            tscore = (d.get("track_score") or "presence") if var != "v3" else "-"
            cells = lift_cells(off) if "timed_right" in off else "(not re-run)"
            out.append(f"| {folder} | {travel} | {tscore} | {var} | {cells} | " + " / ".join(f"{site[k]:.2f}" for k in "ACDE") + " |")
    out.append("\nLeave-one-site-out over A, C, D, E on det_C's out-of-sample seconds (all of C, last 20% "
               "of A, D, E); offline cleaner. det_C was trained on the first 80% of the A, D, E videos, "
               "so their last 20% are the same cameras and day: easier than a new site. "
               "v3 = boxes only; v5 = v3 + following the load; v5m = v5 + picture change at the load box; "
               "v5L = v5 + rule R2 (a lift record with no pick-up in it is merged into the one before); "
               "v5t / v5tL = v5 / v5L with tracking candidates down to score 0.3 (presence threshold 0.6); "
               "v6 = v5tL without the still-module count; v7 = v5tL with a pick-up only after 10 s in a row "
               "away from the start. Adopted in turn: v5 (round 1), v5tL (round 3).")
    return "\n".join(out)


def lifts_table(name):
    rows = load(RES / f"{name}.csv")
    out = ["| video | true lift (frames) | seen start to end | ours | start error | end error | timed right |",
           "|---|---|---|---|---|---|---|"]
    for r in rows:
        if r["kind"] == "true lift":
            ours = f"{r['our_start']}-{r['our_end']}" if r["found"] == "1" else "not found"
            e = (lambda k: f"{int(r[k]):+d} s" if r[k] else "-")  # noqa: E731
            tr = {"1": "yes", "0": "no"}.get(r["timed_right"], "-")
            out.append(f"| {r['video_id']} | {r['true_start']}-{r['true_end']} | "
                       f"{'yes' if r['seen_start_to_end'] == '1' else 'no'} | {ours} | {e('start_error_s')} | "
                       f"{e('end_error_s')} | {tr} |")
    inv = [f"{r['video_id']} {r['our_start']}-{r['our_end']}" for r in rows if r["kind"] == "invented"]
    out.append(f"\nInvented ({len(inv)}): " + "; ".join(inv) + ".")
    return "\n".join(out)


EXAM = RES / "final_frozen" / "exam_B"


def exam_sections():
    """The one frozen run on site B (scripts/final_exam.py --run-b, scripts/exam_report.py)."""
    if not (EXAM / "summary.csv").exists():
        return {}
    out = [f"| site B | cleaner | {LIFT_HEAD} | length error, median |", "|---" * 9 + "|"]
    allr = load(EXAM / "summary.csv") + load(EXAM / "per_video.csv")
    for r in sorted(allr, key=lambda r: (r["smoothing"] != "offline", len(r["test_site"]) > 1, r["test_site"])):
        cleaner = "offline" if r["smoothing"] == "offline" else "30 s lag + R2 (not live)"
        out.append(f"| {r['test_site'].replace('B', 'B1 + B2') if r['test_site'] == 'B' else r['test_site']} | "
                   f"{cleaner} | {lift_cells(r)} | {fmt(r['duration_med_abs_s'])} s |")
    lifts = ["| video | true lift (frames) | seen start to end | ours | start error | end error | length error |",
             "|---|---|---|---|---|---|---|"]
    inv = []
    for r in load(EXAM / "per_lift.csv"):
        if r["kind"] != "offline":
            continue
        if r["record"] == "invented":
            inv.append(f"{r['video_id']} {r['our_start']}-{r['our_end']}")
            continue
        e = (lambda k: f"{int(r[k]):+d} s" if r[k] else "-")  # noqa: E731
        ours = f"{r['our_start']}-{r['our_end']}" if r["our_start"] else "not found"
        lifts.append(f"| {r['video_id']} | {r['true_start']}-{r['true_end']} | "
                     f"{'yes' if r['seen_start_to_end'] == '1' else 'no'} | {ours} | {e('start_error_s')} | "
                     f"{e('end_error_s')} | {e('length_error_s')} |")
    lifts.append(f"\nInvented, offline ({len(inv)}): " + "; ".join(inv) + ".")
    # the lift rule applied to the saved per-second steps alone (before rule R2)
    from liftlog import evaluate
    from liftlog.cycles import find_cycles
    st = np.load(EXAM / "steps_offline.npz")
    T, P = [], []
    for v in ("B1", "B2"):
        f, lab = data.load_actions(v)
        T += find_cycles(f, lab, v)
        P += find_cycles(f, st[v], v)
    cs = evaluate.cycle_scores(T, P)
    n_log = len(load(EXAM / "lift_log_offline.csv"))
    raw = (f"Why rescoring the saved per-second steps gives different lift counts: applying the "
           f"dataset's lift rule to `steps_offline.npz` alone gives {len(P)} records ({cs['matched']} of "
           f"{cs['true_records']} found, {cs['extra_pred']} invented), while the reported lift log "
           f"(`lift_log_offline.csv`, {n_log} records) is that list after rule R2 merged records with no "
           f"new pick-up into the one before. The tables use the lift log, because R2 is part of the "
           f"frozen method; the per-second steps are an intermediate.")
    return {"exam_B": "\n".join(out), "exam_B_lifts": "\n".join(lifts), "exam_B_raw": raw}


def round_sections():
    folders = sorted(p.name for p in RES.glob("round*_dev*") if (p / "details.json").exists())
    secs = {"rounds": round_table(folders)} if folders else {}
    if (RES / "round3_lifts_v5tL.csv").exists():
        secs["lifts_v5tL"] = lifts_table("round3_lifts_v5tL")
    return secs


def human_agreement():
    """Share of seconds where the second annotator (validation/activity_reannotation.csv)
    gives the same step as the released labels, over all re-annotated windows."""
    same = total = 0
    for r in load(data.BUNDLE / "validation" / "activity_reannotation.csv"):
        fid, lab = data.load_actions(r["video_id"])
        m = (fid >= int(r["start_frame"])) & (fid <= int(r["end_frame"]))
        same += int(np.sum(lab[m] == STEPS.index(r["activity"])))
        total += int(m.sum())
    return same / total, total


def facts():
    """Single numbers quoted in the text: where the dataset's module box exists, by step."""
    have = np.zeros(len(STEPS))
    tot = np.zeros(len(STEPS))
    for v in data.videos():
        fid, lab = data.load_actions(v["video_id"])
        _, mod = data.load_tracks(v["video_id"], fid)
        for k in range(len(STEPS)):
            m = lab == k
            tot[k] += m.sum()
            have[k] += (m & ~np.isnan(mod[:, 0])).sum()
    share = ", ".join(f"{name} {h / t:.1%}" for name, h, t in zip(STEPS, have, tot))
    return f"Seconds with a module box in the dataset's annotation, by step (all 8 videos): {share}."


AR = RES / "after_review"   # re-runs with the lift-timing scores added 20 Dec (scripts/reproduce.py)


def lift_cells(r):
    """Lift-level first (the 20 Dec rule), then seconds."""
    return (f"{r['timed_right']} of {r['true_fully_observed']} | {r['matched']} of {r['true_records']} | "
            f"{r['extra_pred']} | {fmt(r['start_med_abs_s'])} / {fmt(r['end_med_abs_s'])} s | "
            f"{fmt(r['accuracy'], True)} | {float(r['macro_f1']):.2f}")


LIFT_HEAD = ("lifts timed right | lifts found | lifts invented | start / end error, median | "
             "step accuracy | macro F1")


def _reader_site_b(folder):
    """The picture-reading method's site B result, pooled from its own score files
    (results/r3_claude/<folder>/B?_scores.json, written by that method's scorer)."""
    from liftlog import evaluate
    t, p, sec, right = [], [], 0, 0.0
    for v in ("B1", "B2"):
        d = json.load(open(RES / "r3_claude" / folder / f"{v}_scores.json"))
        t += d["true_records"]
        p += d["pred_records"]
        sec += d["steps"]["seconds"]
        right += d["steps"]["accuracy"] * d["steps"]["seconds"]
    cs = evaluate.cycle_scores(t, p)
    return {"timed_right": cs["timed_right"], "true_fully_observed": cs["true_fully_observed"],
            "matched": cs["matched"], "true_records": cs["true_records"], "extra_pred": cs["extra_pred"],
            "start_med_abs_s": cs["start_error"]["median_abs_s"], "end_med_abs_s": cs["end_error"]["median_abs_s"],
            "accuracy": right / sec}


def site_b_table():
    """README: site B, both methods, the step score first, each with its status."""
    out = ["| method | status of this number | seconds with the right step | lifts timed right | lifts found | "
           "lifts invented | start / end error, median |", "|---" * 7 + "|"]

    def row(name, status, r):
        out.append(f"| {name} | {status} | {fmt(r['accuracy'], True)} | {r['timed_right']} of {r['true_fully_observed']} | "
                   f"{r['matched']} of {r['true_records']} | {r['extra_pred']} | "
                   f"{fmt(r['start_med_abs_s'])} / {fmt(r['end_med_abs_s'])} s |")

    if (RES / "r3_claude" / "r3_final" / "B1_scores.json").exists():
        row("Picture reader (Claude agents read the frames; start window from the trained detector's crane box)",
            "test, once; method frozen 03:44:01; kept from B's labels by instruction only", _reader_site_b("r3_final"))
    if (EXAM / "summary.csv").exists():
        row("Trained pipeline (detector + load tracking + rules)",
            "test, once; detector never saw B, but earlier rule versions were scored on B and settings chosen with that in view",
            [r for r in load(EXAM / "summary.csv") if r["smoothing"] == "offline"][0])
    if (RES / "r3_claude" / "r3_final_posthoc_edge" / "B1_scores.json").exists():
        row("Picture reader, fix made after seeing the exam", "not a test (after the fact)",
            _reader_site_b("r3_final_posthoc_edge"))
    out.append(f"| Always say Positioning | reference, no model | {fmt(step_json()['always_positioning']['site_B'], True)} | - | - | - | - |")
    out.append("\nSite B: 8 lifts, 5 seen from start to end. Timed right = found and both start and end "
               "within 60 s. With 5 lifts, 1 of 5 against 0 of 5 does not show that one method is better.")
    return "\n".join(out)


def step_json():
    """The main score, written by scripts/step_scores.py from the sealed answers."""
    return json.load(open(RES / "step_scores.json"))


def steps_table():
    """README: the main score step by step, and how far two people agree."""
    d = step_json()
    a, two = d["all_eight"], d["two_people"]
    names = list(STEPS) + ["not sure"]
    out = ["| step | labelled by the person | reader gives the same step | when the reader says it, it is right | when it differs, the reader mostly says |",
           "|---" * 5 + "|"]
    for s, x in a["per_step"].items():
        out.append(f"| {s} | {x['true_seconds'] / 60:.0f} min | {x['same']:.0%} | {x['right_when_said']:.0%} | {names[x['mostly_mixed_with']]} |")
    out.append(f"| **all** | {a['seconds'] / 60:.0f} min | **{a['share_right']:.0%}** | | |")
    out.append(f"\nOn the {two['windows']} stretches a second person labelled again ({two['hours']:.1f} of {two['of_hours']:.1f} hours), the second "
               f"person gives the first person's step for {two['second_person_vs_person']:.0%} of seconds and the reader for "
               f"{two['reader_vs_person']:.0%}. Always saying Positioning would get {d['always_positioning']['all_eight']:.0%} over all videos. "
               f"\"Not sure\" ({a['not_sure_seconds']} s) counts as wrong. After the fact, not a test.")
    return "\n".join(out)


def later_table():
    """README: everything done after site B's exam, over all eight videos. None of it is a test."""
    def row(name, note, share, timed, full, found, true, inv, s, e):
        return (f"| {name} | {share:.0%} | {timed} of {full} | {found} of {true} | {inv} | {fmt(s)} / {fmt(e)} s | {note} |")

    def over_videos(per_video):
        n = [len(data.load_actions(x["video"])[0]) for x in per_video]
        return sum(x["step_accuracy"] * k for x, k in zip(per_video, n)) / sum(n)
    out = ["| method | seconds with the right step | lifts timed right | lifts found | lifts invented | start / end error, median | what this number is |",
           "|---" * 7 + "|"]
    r8 = json.load(open(RES / "r8" / "SCORED_ONCE_r8.json"))["rounds"]
    r7 = json.load(open(RES / "r7" / "SCORED_ONCE.json"))["modes"]
    tuned = "after the fact: adjusted on these same videos"
    for name, note, share, a in (("**Picture reader, current version (round 8 + sharp reading)**", tuned,
                           step_json()["all_eight"]["share_right"], r8["round 8"]["all_eight"]),
                          ("Picture reader, the version before (round 7)", tuned, over_videos(r8["round 7"]["per_video"]), r8["round 7"]["all_eight"]),
                          ("Simple baseline: round 7's lifts and ends, each start set to the end of the lift before",
                           "after the fact: shows how much of the lift score needs no look at the start",
                           over_videos(r7["baseline"]["per_video"]),
                           r7["baseline"]["pooled_all_eight"])):
        out.append(row(name, note, share, a["timed_right"], a["fully_observed"], a["found"], a["true_lifts"], a["invented"],
                       a["median_start"], a["median_end"]))
    fold = "each site scored by a model that never trained on it; design choices saw every site"
    for name, f in (("**Learned sequence model (motion + DINOv2)**", "v2_dino"), ("Same, motion only", "v1_motion"),
                    ("Same, with people detections", "v3_people"), ("Same, V-JEPA 2 in place of DINOv2", "v6_vjepa")):
        p = json.load(open(RES / "seq" / f"{f}_test.json"))["pooled"]
        out.append(row(name, fold, p["accuracy"], p["timed_right"], p["fully_observed"], p["found"], p["true_lifts"], p["invented"],
                       p["start_med"], p["end_med"]))
    f = RES / "seq" / "step_choice_test.json"
    if f.exists():
        p = json.load(open(f))["pooled"]
        out.append(row("Same networks, settings chosen by the step score", fold + "; chosen after the main score changed", p["accuracy"],
                       p["timed_right"], p["fully_observed"], p["found"], p["true_lifts"], p["invented"], p["start_med"], p["end_med"]))
    out.append(f"| Always say Positioning | {step_json()['always_positioning']['all_eight']:.0%} | - | - | - | - | reference, no model |")
    L = [x for v in r8["round 8"]["per_video"] for x in v["lifts"] if x["fully_observed"] and x["found"] and x["start_placed"]]
    n60, n90 = (sum(abs(x["start_err_s"]) <= k for x in L) for k in (60, 90))
    both = sum(abs(x["start_err_s"]) <= 90 and abs(x["end_err_s"]) <= 60 for x in L)
    five = r8["round 8"]["five"]
    out.append(f"\nAll 8 videos: {a['true_lifts']} lifts, {a['fully_observed']} seen from start to end. With the start limit "
               f"widened from 60 s to 90 s (end still 60 s), the current version times {both} of {a['fully_observed']} right: "
               f"{n60} starts are within 60 s and {n90} within 90 s. On the five videos not used for practice in "
               f"rounds 5 and 6 it times {five['timed_right']} of {five['fully_observed']} right; round 6 had "
               f"{r7['unchanged']['pooled_five']['timed_right']} and round 7 had {r8['round 7']['five']['timed_right']}.")
    return "\n".join(out)


def step_times_table():
    """README: each moment inside a lift, before and after the step-times layer (results/steptimes)."""
    f = RES / "steptimes" / "SCORED_ONCE.json"
    if not f.exists():
        return None
    d = json.load(open(f))
    names = {"start": "start (hook-up begins)", "liftoff": "lift-off (module leaves the truck)",
             "placed": "placed (only fine work left)", "release": "release (empty frame leaves)", "end": "end (hook is back)"}
    out = ["| moment | lifts | typical error, round 8 alone | with the step-times layer | within 30 s, before and after |", "|---" * 5 + "|"]
    for k, name in names.items():
        b, a = d["pooled"][k]["before"], d["pooled"][k]["after"]
        out.append(f"| {name} | {a['n']} | {fmt(b['median_size'])} s | {fmt(a['median_size'])} s | {b['within_30']} of {b['n']}, then {a['within_30']} of {a['n']} |")
    W = d["waiting"]
    t, b, a = (sum(w[k] for w in W) / 60 for k in ("true_s", "before_s", "after_s"))
    n = [len(data.load_actions(w["video"])[0]) for w in W]
    sb, sa = (sum(w[k] * m for w, m in zip(W, n)) / sum(n) for k in ("steps_right_before", "steps_right_after"))
    out.append(f"\nTotal waiting time over all videos: {t:.0f} min in the labels, {b:.0f} min from round 8 alone, {a:.0f} min with the "
               f"layer. Seconds with the right step: {sb:.1%}, then {sa:.1%}. After the fact, not a test. Lift starts and ends are not moved by the layer.")
    return "\n".join(out)


def headline():
    """docs/RESULTS.md: every stage, lift timing first, with what each number is."""
    out = [f"| what | boxes from | scored on (status) | {LIFT_HEAD} |", "|---" * 9 + "|"]

    def pick(folder, model, site_prefix, smoothing="offline"):
        return [r for r in load(AR / folder / "summary.csv") if r["model"] == model
                and r["smoothing"] == smoothing and r["test_site"].startswith(site_prefix)][0]

    if (EXAM / "summary.csv").exists():
        rb = [r for r in load(EXAM / "summary.csv") if r["smoothing"] == "offline"][0]
        out.append("| **frozen round-3 version, run once** | det_final (never saw B) | site B (test, partly clean: see note) | "
                   + lift_cells(rb) + " |")
    if (RES / "final_frozen" / "practice_loso_summary.csv").exists():
        rp = [r for r in load(RES / "final_frozen" / "practice_loso_summary.csv")
              if r["smoothing"] == "offline" and r["test_site"].startswith("pooled")][0]
        out.append("| same frozen recipe, practice check before the B run | det_final | last 20% of A, C, D, E (development) | "
                   + lift_cells(rp) + " |")
    if (RES / "round3_dev").exists():
        r3 = [r for r in load(RES / "round3_dev" / "summary.csv") if r["model"] == "v5tL"
              and r["smoothing"] == "offline" and r["test_site"].startswith("pooled")][0]
        out.append("| round 3: + low-score tracking + one pick-up per lift (chosen after 8 tries on the same data) "
                   "| det_C | A, C, D, E, each held out in turn (development) | " + lift_cells(r3) + " |")
    if (AR / "round1_dev_t0.5").exists():
        out.append("| round 1: + following the load (chosen after 3 tries on the same data) | det_C | A, C, D, E (development) | "
                   + lift_cells(pick("round1_dev_t0.5", "v5", "pooled")) + " |")
        out.append("| rounds 1-5 baseline: boxes only | det_C | A, C, D, E (development) | "
                   + lift_cells(pick("round1_dev_t0.5", "v3", "pooled")) + " |")
    out.append("| round 0: tree on our detector's boxes | det_C | site C (after the fact: features changed after looking at C) | "
               + lift_cells(pick("detector_fold_C_960", "decision_tree_noise", "C")) + " |")
    out.append("| say Positioning every second | - | site C | " + lift_cells(pick("detector_fold_C_960", "always_positioning", "C")) + " |")
    out.append("| best case: the dataset's own boxes (they carry part of the answer) | dataset annotation | "
               "5 sites, each held out in turn (development: settings chosen on these folds) | "
               + lift_cells(pick("box_folds", "decision_tree", "pooled")) + " |")
    agree, n = human_agreement()
    out.append("\nSite B note: det_final never saw B's pictures, but earlier versions of the rules were "
               "scored on B as a test fold and settings were chosen with those scores in view, so B is not "
               "an untouched test for the rules. "
               "\nOffline cleaner, plus (rounds 2-3 and the frozen version) rule R2, which looks ahead. Lift "
               "found = our record overlaps the true lift by at least half (time IoU >= 0.5); lenient. Lift "
               "timed right = found, and both start and end within 60 s (only lifts seen from start to end). "
               "Invented = our records that match no true lift. "
               f"For scale, a second annotator agrees with the released step labels on {agree:.1%} of "
               f"{n:,} re-annotated seconds (about half Positioning; 185 s counted twice); that is a "
               "per-second figure and says nothing about lifts.")
    return "\n".join(out)


def build():
    secs = {"counts": counts_table()}
    box = load(RES / "box_folds" / "summary.csv")
    secs["box_pooled"] = lift_table([r for r in box if r["test_site"].startswith("pooled")
                                     and r["smoothing"] in ("raw", "offline", "live_30s")
                                     and not (r["model"] == "always_positioning" and r["smoothing"] != "raw")])
    secs["box_per_site"] = lift_table([r for r in box if r["model"] == "decision_tree"
                                       and r["smoothing"] in ("offline", "live_30s", "live_now")])
    details = json.load(open(RES / "box_folds" / "details.json"))
    secs["box_confusion"] = confusion_table(details["pooled"]["decision_tree/offline"])
    secs["box_steps"] = step_seconds(details["pooled"]["decision_tree/offline"])
    secs["history"] = history_table()
    secs["human_gap"] = human_gap()
    for site in "CB":
        s = detector_sections(site)
        if s:
            secs.update(s)
    secs.update(v4_sections())
    secs.update(site_a_sections())
    secs.update(round_sections())
    secs.update(exam_sections())
    secs["headline"] = headline()
    secs["site_B"] = site_b_table()
    secs["steps"] = steps_table()
    secs["later"] = later_table()
    st = step_times_table()
    if st:
        secs["step_times"] = st
    secs["facts"] = facts()
    return secs


DOCS_WITH_TABLES = ["docs/DETAILS.md", "docs/RESULTS.md"]


def update_readme(secs):
    for rel in DOCS_WITH_TABLES:
        path = ROOT / rel
        if not path.exists():
            continue
        text = path.read_text()
        for name, body in secs.items():
            pat = re.compile(rf"(<!-- tables:{name} -->\n).*?(\n<!-- /tables:{name} -->)", re.S)
            text, n = pat.subn(lambda m: m.group(1) + body + m.group(2), text)
            if n:
                print(f"{rel}: updated {name}")
        path.write_text(text)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--readme", action="store_true")
    args = ap.parse_args()
    secs = build()
    for name, body in secs.items():
        print(f"\n### {name}\n\n{body}")
    if args.readme:
        update_readme(secs)


if __name__ == "__main__":
    main()
