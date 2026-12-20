"""Follow the load through the lift (round 1, after the site C / site A failures).

Problem it answers: a per-second "best module box" loses the module once it is seated
against the building (it blends in), and it also boxes modules nobody is working on.
Fix: follow every detected module over time, and call a module "the load" once it has
travelled at least LIFT_TRAVEL of its own height from where it was first seen (it was
picked up). The load keeps its identity until another module becomes the load or the
recording span ends; seconds where the detector loses it are bridged with its last box.
Modules that never move stay "static" and are only counted.

Only the current and past seconds are used (live-capable). Pure numpy, no tracker library.
"""

import numpy as np

from .cycles import spans
from .features import iou

MATCH_IOU = 0.3       # a detection continues a track if IoU with its last box >= this
DROP_AFTER_S = 30     # a non-load track not seen for this long is forgotten
LIFT_TRAVEL = 0.5     # module heights travelled from its first position -> it is the load
                      # (round 1: 1.0 missed lifts that travel 0.6-0.9 heights; 0.5 chosen on practice sites)
MOVED = 0.1           # module heights in 10 s that count as "moving"
CAP_S = 900

LOAD_FEATURES = [
    "load_active",        # 1 once a load exists in this span (held or seen)
    "load_seen_now",      # 1 if the load was matched to a detection this second
    "load_since_seen_s",  # seconds since the load was last seen (0 if now)
    "load_since_moved_s", # seconds since the load last moved MOVED heights within 10 s
    "load_travel",        # distance of the load from where it was first seen (heights)
    "static_modules_now", # other modules seen now that never moved (yard / installed)
]


class _Track:
    _next = 0

    def __init__(self, i, box):
        _Track._next += 1
        self.id = _Track._next
        self.first, self.box, self.last_i, self.hist = box.copy(), box.copy(), i, {i: box.copy()}
        self.max_travel = 0.0
        self.away_s = 0          # consecutive seen seconds at >= lift_travel from the start

    def update(self, i, box):
        self.box, self.last_i = box.copy(), i
        self.hist[i] = box.copy()
        h = max(self.first[3], 1e-3)
        d = float(np.hypot(*(box[:2] - self.first[:2])) / h)
        self.max_travel = max(self.max_travel, d)
        self.last_d = d


def follow(frame_ids, candidates, lift_travel=LIFT_TRAVEL, return_events=False, return_ids=False,
           sustain_s=0):
    """candidates: list (one per second) of (K, 4) arrays of module boxes (cx, cy, w, h).
    Returns (load_boxes (N, 4) NaN when no load, features (N, len(LOAD_FEATURES))), and with
    return_events also the frame ids where a module becomes the load (a pick-up), and with
    return_ids also the load's track id per second (0 = no load; ids count up per call).
    sustain_s > 0 (round 5): a pick-up needs the module to stay >= lift_travel away from its
    first position for sustain_s detected seconds in a row; 0 = one second at any time."""
    _Track._next = 0
    n = len(frame_ids)
    ids = np.zeros(n, dtype=int)
    load_boxes = np.full((n, 4), np.nan)
    X = np.zeros((n, len(LOAD_FEATURES)))
    events = []
    for s0, s1 in spans(np.asarray(frame_ids)):
        tracks, load, last_moved = [], None, None
        for i in range(s0, s1):
            dets = [np.asarray(b, float) for b in candidates[i]]
            # greedy association by IoU, best pairs first
            pairs = []
            for t_k, t in enumerate(tracks):
                for d_k, d in enumerate(dets):
                    o = float(iou(t.box[None], d[None])[0])
                    if o >= MATCH_IOU:
                        pairs.append((o, t_k, d_k))
            used_t, used_d = set(), set()
            for o, t_k, d_k in sorted(pairs, reverse=True):
                if t_k in used_t or d_k in used_d:
                    continue
                used_t.add(t_k)
                used_d.add(d_k)
                tracks[t_k].update(i, dets[d_k])
            for d_k, d in enumerate(dets):
                if d_k not in used_d:
                    tracks.append(_Track(i, d))
            # a track that has been carried far enough becomes the load
            if sustain_s:
                for t in tracks:
                    if t.last_i == i:
                        t.away_s = t.away_s + 1 if getattr(t, "last_d", 0.0) >= lift_travel else 0
                movers = [t for t in tracks if t.away_s >= sustain_s and t is not load and t.last_i == i]
            else:
                movers = [t for t in tracks if t.max_travel >= lift_travel and t is not load and t.last_i == i]
            if movers:
                load, last_moved = max(movers, key=lambda t: t.max_travel), i
                events.append(int(frame_ids[i]))
            tracks = [t for t in tracks if t is load or i - t.last_i <= DROP_AFTER_S]
            static = sum(1 for t in tracks if t is not load and t.last_i == i and t.max_travel < lift_travel)
            X[i, 5] = static
            if load is None:
                continue
            seen = load.last_i == i
            if seen:
                back = [k for k in load.hist if i - 10 <= k < i]
                if back:
                    b = load.hist[min(back)]
                    if np.hypot(*(load.box[:2] - b[:2])) / max(load.box[3], 1e-3) >= MOVED:
                        last_moved = i
            load_boxes[i] = load.box
            ids[i] = load.id
            X[i, 0] = 1
            X[i, 1] = float(seen)
            X[i, 2] = min(i - load.last_i, CAP_S)
            X[i, 3] = min(i - last_moved, CAP_S)
            X[i, 4] = float(np.hypot(*(load.box[:2] - load.first[:2])) / max(load.first[3], 1e-3))
    out = (load_boxes, X) + ((events,) if return_events else ()) + ((ids,) if return_ids else ())
    return out


def merge_without_new_load(cycles, events, frame_ids, max_gap_s=60):
    """Round-2 rule R2 ("a new lift needs a new load"), on our lift records of one video.
    A record during which no pick-up (event) happens is merged into the record just before
    it, if both are in the same recording span and the gap is at most max_gap_s; the gap is
    counted as Idling. Otherwise it is kept. Offline only (pick-ups are seen 20 s or more
    after lift-off)."""
    from .cycles import spans
    span_of = {}
    for k, (s0, s1) in enumerate(spans(np.asarray(frame_ids))):
        span_of[k] = (int(frame_ids[s0]), int(frame_ids[s1 - 1]))

    def span(f):
        return next(k for k, (a, b) in span_of.items() if a <= f <= b)

    ev = np.asarray(sorted(events))
    out = []
    for c in cycles:
        has_event = np.any((ev >= c["start_frame"]) & (ev <= c["end_frame"])) if len(ev) else False
        prev = out[-1] if out else None
        if (not has_event and prev is not None and span(prev["end_frame"]) == span(c["start_frame"])
                and c["start_frame"] - prev["end_frame"] - 1 <= max_gap_s):
            gap = c["start_frame"] - prev["end_frame"] - 1
            m = dict(prev)
            m["end_frame"] = c["end_frame"]
            m["end_observed"] = c["end_observed"]
            m["complete"] = prev["complete"] or c["complete"]
            m["duration_s"] = m["end_frame"] - m["start_frame"] + 1
            for k in ("hooking_s", "lifting_s", "positioning_s", "returning_s", "idling_s"):
                m[k] = prev[k] + c[k]
            m["idling_s"] += gap
            out[-1] = m
        else:
            out.append(dict(c))
    for k, c in enumerate(out, 1):
        c["cycle_index"] = k
    return out


def candidates_from(dets, frame_ids, threshold, cls=1):
    """Per second, all module boxes scoring >= threshold (from detect.read_detections)."""
    return [np.array([d[2:] for d in dets.get(int(f), []) if d[0] == cls and d[1] >= threshold]).reshape(-1, 4)
            for f in frame_ids]
