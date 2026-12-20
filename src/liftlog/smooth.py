"""Clean up per-second step guesses before the cycle logic reads them.

Why: raw per-second guesses flicker, and the cycle rule is strict (one stray second of
Hooking starts a new lift). The work itself follows a fixed order, which the true
labels obey without exception:

    Idling -> Hooking -> Lifting -> Positioning -> Returning -> (Idling or Hooking)
    (and Idling -> Returning: the hook is brought back after a pause)

We do not hard-code that list: allowed_transitions() reads it from the training
sites' labels, so a fold never sees its test site.

The cleaner picks the step sequence that
  * agrees as much as possible with the per-second guesses
    (saying step s at second t costs -log p(s), p from the recogniser),
  * pays a fixed `switch_cost` for every change of step,
  * only makes changes that are in the allowed list, and
  * keeps every step for at least `min_run` seconds (except the first step of a span,
    which may have started before the recording).
Finding the cheapest such sequence is a shortest-path problem solved second by second
(the Viterbi algorithm). To enforce the minimum duration, each step is split into
`min_run` sub-states "1 s in, 2 s in, ..., min_run or more s in".

Two ways to read the answer, one span (stretch of consecutive frame ids) at a time:
  offline(...)  Uses the whole span: forward pass, then trace the cheapest path back.
                The step at second t can depend on seconds after t (it looks ahead).
  live(...)     Step for second t decided at second t + lag, from seconds <= t + lag
                only. lag = 0 is a pure live screen with no look-ahead at all; its
                delay shows up in the measured errors. lag = 30 shows each second's
                step exactly 30 s late, in exchange for fewer mistakes.

Probabilities are clipped at P_MIN so one confident wrong second cannot dominate.
Recognisers that give hard labels (the baselines) get p = HARD_P for their label.
"""

import numpy as np

from .cycles import runs, spans

P_MIN = 1e-3
HARD_P = 0.9
N = 5


def allowed_transitions(label_lists, frame_id_lists):
    """5x5 bool matrix: [a, b] is True if a run of step a was followed by a run of
    step b somewhere in the given (training) videos. Staying put is always allowed."""
    allowed = np.eye(N, dtype=bool)
    for labels, fids in zip(label_lists, frame_id_lists):
        for s0, s1 in spans(list(fids)):
            rs = runs(np.asarray(labels)[s0:s1])
            for a, b in zip(rs[:-1], rs[1:]):
                allowed[a[0], b[0]] = True
    return allowed


def hard_to_proba(labels):
    labels = np.asarray(labels, int)
    p = np.full((len(labels), N), (1 - HARD_P) / (N - 1))
    p[np.arange(len(labels)), labels] = HARD_P
    return p


class _Decoder:
    """Forward pass over one span. State = (step, sub-state c); c = k-1 means
    'at least k seconds in this step'. Keeps back-pointers for tracing paths."""

    def __init__(self, cost, allowed, switch_cost, min_run):
        T, k = len(cost), max(1, int(min_run))
        self.T, self.k = T, k
        # cost of changing from step a (row) to step b (column); staying is handled below
        move = np.where(allowed & ~np.eye(N, dtype=bool), float(switch_cost), np.inf)
        self.came_from = np.zeros((T, N), dtype=int)     # entry sub-state: previous step
        self.stayed = np.zeros((T, N), dtype=bool)       # last sub-state: came from itself
        self.best = np.zeros((T, 2), dtype=int)          # cheapest (step, c) at each t
        D = np.full((N, k), np.inf)
        D[:, k - 1] = cost[0]       # a span may open in the middle of any step
        self.best[0] = np.unravel_index(np.argmin(D), D.shape)
        for t in range(1, T):
            enter = D[:, k - 1][:, None] + move           # from (row) -> to (column)
            frm = np.argmin(enter, axis=0)
            entry = enter[frm, np.arange(N)]
            new = np.empty_like(D)
            if k == 1:
                stay = D[:, 0] <= entry
                new[:, 0] = np.where(stay, D[:, 0], entry)
            else:
                new[:, 0] = entry
                new[:, 1:k - 1] = D[:, 0:k - 2]
                stay = D[:, k - 1] <= D[:, k - 2]
                new[:, k - 1] = np.where(stay, D[:, k - 1], D[:, k - 2])
            self.came_from[t], self.stayed[t] = frm, stay
            D = new + cost[t][:, None]
            self.best[t] = np.unravel_index(np.argmin(D), D.shape)
        self.final = self.best[T - 1]

    def back(self, t, s, c):
        """State at t-1 on the cheapest path through (t, s, c)."""
        k = self.k
        if c == k - 1 and self.stayed[t, s]:
            return s, c
        if c == 0:
            return int(self.came_from[t, s]), k - 1
        return s, c - 1

    def path(self, end_t, s, c, start_t=0):
        out = np.zeros(end_t - start_t + 1, dtype=int)
        for t in range(end_t, start_t - 1, -1):
            out[t - start_t] = s
            if t > start_t:
                s, c = self.back(t, s, c)
        return out


def _cost(proba):
    return -np.log(np.clip(np.asarray(proba, float), P_MIN, 1.0))


def offline(frame_ids, proba, allowed, switch_cost, min_run=1):
    cost = _cost(proba)
    out = np.zeros(len(cost), dtype=int)
    for s0, s1 in spans(list(frame_ids)):
        dec = _Decoder(cost[s0:s1], allowed, switch_cost, min_run)
        s, c = dec.final
        out[s0:s1] = dec.path(s1 - s0 - 1, s, c)
    return out


def live(frame_ids, proba, allowed, switch_cost, min_run=1, lag=0):
    """Step for second t as known at second t + lag (seconds <= t + lag only).

    Near the end of a span (fewer than `lag` seconds left) the decision is made at
    the span's last second, the latest moment the data exists."""
    cost = _cost(proba)
    out = np.zeros(len(cost), dtype=int)
    for s0, s1 in spans(list(frame_ids)):
        dec = _Decoder(cost[s0:s1], allowed, switch_cost, min_run)
        T = s1 - s0
        for t in range(T):
            now = min(t + lag, T - 1)
            s, c = dec.best[now]
            for u in range(now, t, -1):
                s, c = dec.back(u, s, c)
            out[s0 + t] = s
    return out
