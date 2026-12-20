"""Flatten scores into CSV rows and write lift logs (shared by the scripts)."""

import csv

LOG_KEYS = ["video_id", "cycle_index", "start_frame", "end_frame", "duration_s", "complete",
            "start_observed", "end_observed", "hooking_s", "lifting_s", "positioning_s",
            "returning_s", "idling_s"]


def summary_row(site, boxes, model, smoothing, fs, cs):
    r = {"test_site": site, "boxes": boxes, "model": model, "smoothing": smoothing,
         "accuracy": round(fs["accuracy"], 4), "macro_f1": round(fs["macro_f1"], 4)}
    for name, v in fs["per_step"].items():
        r[f"f1_{name.lower()}"] = round(v["f1"], 4)
    for k in ("true_records", "true_complete", "true_fully_observed", "pred_records",
              "pred_complete", "matched", "matched_fully_observed", "missed_true", "extra_pred",
              "extra_pred_flagged"):
        r[k] = cs[k]
    for k, short in (("start_error", "start"), ("end_error", "end"), ("duration_error", "duration")):
        st = cs[k]
        r[f"{short}_med_abs_s"] = st["median_abs_s"]
        r[f"{short}_mean_abs_s"] = None if st["mean_abs_s"] is None else round(st["mean_abs_s"], 1)
        r[f"{short}_mean_signed_s"] = None if st["mean_signed_s"] is None else round(st["mean_signed_s"], 1)
    r["timed_right"] = cs["timed_right"]   # added 20 Dec (after review), last so older files still compare
    return r


def write_csv(path, rows):
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)


def write_log(path, cycles):
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=LOG_KEYS, extrasaction="ignore")
        w.writeheader()
        w.writerows(cycles)
