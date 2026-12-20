"""Turn a per-frame step sequence into lift records ("cycles"). Pure Python, no ML.

The rule is the dataset author's (bundle README, "Cycle-level analysis"):
  * Split the frames into contiguous spans: a new span begins wherever frame_id jumps
    by more than 1 (unlabelled waiting time, or the D1 recording gap). Cycles never
    cross a span boundary.
  * A cycle starts on the first frame of a Hooking run and runs to the frame before the
    next Hooking start in the same span, or to the end of the span.
  * complete = Lifting, Positioning and Returning all occur inside the cycle. A
    complete cycle ends on the last frame of its final Returning run; an incomplete one
    ends at the end of its stretch (the frame before the next Hooking, or the span end).
  * start_observed = False when the cycle starts on the first frame of its span (the
    Hooking may have begun before the recording did).
  * end_observed = False when the cycle ends on the last frame of its span (cut off).
  * Frames before the first Hooking of a span belong to no cycle.

Durations: start_frame and end_frame are inclusive and one frame is one second, so
duration_s = end_frame - start_frame + 1. Per-step seconds count the frames of each
step between start_frame and end_frame (Idling inside a cycle is counted separately).
"""

from . import HOOKING, LIFTING, POSITIONING, RETURNING, STEPS


def spans(frame_ids):
    """Index ranges [(i0, i1), ...] (i1 exclusive) of runs of consecutive frame ids."""
    out, start = [], 0
    for i in range(1, len(frame_ids)):
        if frame_ids[i] != frame_ids[i - 1] + 1:
            out.append((start, i))
            start = i
    if len(frame_ids):
        out.append((start, len(frame_ids)))
    return out


def runs(labels):
    """Runs of equal labels: [(label, i0, i1), ...] with i1 exclusive."""
    out, start = [], 0
    for i in range(1, len(labels) + 1):
        if i == len(labels) or labels[i] != labels[start]:
            out.append((int(labels[start]), start, i))
            start = i
    return out


def find_cycles(frame_ids, labels, video_id=""):
    """Lift records from one video's per-frame steps.

    frame_ids: increasing ints (1 frame per second); labels: step ids (0..4), same length.
    Returns a list of dicts, one per cycle, in time order.
    """
    frame_ids = [int(f) for f in frame_ids]
    labels = [int(x) for x in labels]
    assert len(frame_ids) == len(labels)
    cycles = []
    for s0, s1 in spans(frame_ids):
        hook_starts = [i for i in range(s0, s1)
                       if labels[i] == HOOKING and (i == s0 or labels[i - 1] != HOOKING)]
        for k, c0 in enumerate(hook_starts):
            c1 = hook_starts[k + 1] if k + 1 < len(hook_starts) else s1  # exclusive
            seen = set(labels[c0:c1])
            complete = {LIFTING, POSITIONING, RETURNING} <= seen
            if complete:
                last = max(i for i in range(c0, c1) if labels[i] == RETURNING)
            else:
                last = c1 - 1
            rec = {
                "video_id": video_id,
                "cycle_index": len(cycles) + 1,
                "start_frame": frame_ids[c0],
                "end_frame": frame_ids[last],
                "complete": complete,
                "start_observed": c0 != s0,
                "end_observed": last != s1 - 1,
                "duration_s": frame_ids[last] - frame_ids[c0] + 1,
            }
            for step, name in enumerate(STEPS):
                rec[f"{name.lower()}_s"] = sum(1 for i in range(c0, last + 1) if labels[i] == step)
            cycles.append(rec)
    return cycles


def fully_observed(rec):
    return rec["complete"] and rec["start_observed"] and rec["end_observed"]
