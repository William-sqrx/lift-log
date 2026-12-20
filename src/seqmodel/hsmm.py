"""Explicit-duration cleaner (hidden semi-Markov Viterbi) for the per-second step guesses.

Like liftlog.smooth.offline (order of work from the training labels, Viterbi), but each
step also has a duration distribution fitted on the training sites' labels: a Hooking
run is typically 2-5 minutes, a Returning run 1-3 minutes, and so on. Leaving a step after d
seconds costs -log hazard(d); staying costs -log(1 - hazard(d)). Durations above a cap
continue with a constant hazard (geometric tail). Idling uses only a geometric duration.

Cost of saying step s at second t: alpha * -log p_t(s). One span at a time (a span is a
stretch of consecutive frame ids); a span may open in the middle of any step, so the first
run's duration is free (it starts in the tail state).
"""

import numpy as np

from liftlog.cycles import runs, spans

N = 5
P_MIN = 1e-3
CAPS = (1, 900, 1500, 3000, 400)      # Idling, Hooking, Lifting, Positioning, Returning


def run_lengths(label_lists, frame_id_lists):
    """Per step, the lengths of complete runs (not touching a span edge) in the given videos."""
    out = {s: [] for s in range(N)}
    for lab, fid in zip(label_lists, frame_id_lists):
        for s0, s1 in spans(list(fid)):
            rs = runs(np.asarray(lab)[s0:s1])
            for k, (s, a, b) in enumerate(rs):
                if 0 < k < len(rs) - 1:
                    out[s].append(b - a)
    return out


def hazards(lengths, caps=CAPS, smooth=0.25):
    """Per step, an array h[d-1] = P(leave after exactly d s | stayed d - 1 s), d = 1..cap.
    The duration law is a log-normal fitted to the run lengths, widened by `smooth` in log
    space so a few training runs do not make it too narrow. The last entry is the
    constant tail hazard (1 / mean remaining length beyond the cap)."""
    out = []
    for s in range(N):
        L = np.asarray(lengths[s], float)
        cap = caps[s]
        if cap == 1 or len(L) < 2:
            m = L.mean() if len(L) else 300.0
            out.append(np.array([1.0 / max(m, 1.0)]))
            continue
        mu, sd = np.log(L).mean(), np.sqrt(np.log(L).var() + smooth ** 2)
        d = np.arange(1, cap + 1, dtype=float)
        from math import erf, sqrt
        cdf = np.array([0.5 * (1 + erf((np.log(x) - mu) / (sd * sqrt(2)))) for x in d])
        pmf = np.diff(np.concatenate([[0.0], cdf]))
        surv = 1.0 - np.concatenate([[0.0], cdf[:-1]])
        h = np.clip(pmf / np.maximum(surv, 1e-12), 1e-6, 1 - 1e-6)
        tail_mean = max(np.exp(mu + sd ** 2 / 2) - cap, 60.0)
        h[-1] = 1.0 / tail_mean
        out.append(h)
    return out


def decode(frame_ids, proba, allowed, hz, alpha=1.0, switch_cost=0.0):
    """Cheapest step sequence; returns int labels, one per second."""
    cost_all = alpha * -np.log(np.clip(np.asarray(proba, float), P_MIN, 1.0))
    out = np.zeros(len(cost_all), dtype=int)
    stay = [-np.log(1 - h) for h in hz]
    leave = [-np.log(h) for h in hz]
    trans = np.where(allowed & ~np.eye(N, dtype=bool), float(switch_cost), np.inf)
    for s0, s1 in spans(list(frame_ids)):
        cost = cost_all[s0:s1]
        T = s1 - s0
        D = [np.full(len(h), np.inf) for h in hz]
        for s in range(N):
            D[s][-1] = cost[0, s]                      # open in the tail: no duration cost
        back_enter = np.zeros((T, N), dtype=np.int32)   # previous step when entering s at t
        back_dur = np.zeros((T, N), dtype=np.int32)     # its duration index when leaving
        tail_from = np.zeros((T, N), dtype=bool)        # tail state reached from tail (else from cap-1)
        for t in range(1, T):
            exit_cost = np.array([np.min(D[s] + leave[s]) for s in range(N)])
            exit_arg = np.array([int(np.argmin(D[s] + leave[s])) for s in range(N)])
            enter = exit_cost[:, None] + trans                 # from (row) -> to (column)
            frm = np.argmin(enter, axis=0)
            ent = enter[frm, np.arange(N)]
            back_enter[t] = frm
            back_dur[t] = exit_arg[frm]
            newD = []
            for s in range(N):
                h = D[s]
                nd = np.empty_like(h)
                if len(h) == 1:
                    stay_c = h[0] + stay[s][0]
                    tail_from[t, s] = stay_c <= ent[s]
                    nd[0] = min(stay_c, ent[s])
                else:
                    nd[0] = ent[s]
                    nd[1:-1] = h[:-2] + stay[s][:-2]
                    a, b = h[-1] + stay[s][-1], h[-2] + stay[s][-2]
                    tail_from[t, s] = a <= b
                    nd[-1] = min(a, b)
                newD.append(nd + cost[t, s])
            D = newD
        # trace back
        s = int(np.argmin([D[k].min() for k in range(N)]))
        d = int(np.argmin(D[s]))
        lab = np.zeros(T, dtype=int)
        t = T - 1
        while t >= 0:
            lab[t] = s
            if t == 0:
                break
            L = len(hz[s])
            if L == 1:
                if tail_from[t, s]:
                    t -= 1
                    continue
                s, d = int(back_enter[t, s]), int(back_dur[t, s])
                t -= 1
                continue
            if d == 0:
                s, d = int(back_enter[t, s]), int(back_dur[t, s])
            elif d == L - 1 and tail_from[t, s]:
                pass
            else:
                d -= 1
            t -= 1
        out[s0:s1] = lab
    return out
