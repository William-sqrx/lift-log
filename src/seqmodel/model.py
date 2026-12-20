"""Feature assembly, the temporal network, training and prediction.

Everything fitted from data (PCA, scaling, network weights) is fitted inside fit() on the
videos it is given, and nowhere else. Test videos only go through predict().
"""

import numpy as np

from . import features as F

N_STEPS = 5
HOOKING, RETURNING = 1, 4
EMB_STREAMS = ["whole_cls", "whole_mean", "short_cls", "short_mean", "short_centre",
               "long_cls", "long_mean", "long_centre"]


# ---------------------------------------------------------------- label-free per-video features

def raw_blocks(cache):
    """Per-video, label-free feature blocks from the extraction cache of one video.
    Uses the video's own seconds only; nothing fitted across videos."""
    fid = cache["frame_ids"]
    maps, valid, cen = cache["maps"], cache["valid"], cache["centres"]
    sc = np.stack([F.motion_scalars(maps[i], valid[i]) for i in range(len(fid))])
    sc[:, :5] = np.log1p(sc[:, :5])
    mov = []
    for name in ("blob1_x", "blob1_y", "wx", "wy"):
        col = sc[:, F.SCALAR_NAMES.index(name)]
        for lag in (1, 5):
            mov.append(F.lagged_diff(col, fid, lag))
    cn = cen / np.array([F.HALF_W, F.HALF_H], np.float32)
    for c, lags in ((0, (5, 30)), (1, (30,))):
        for lag in lags:
            d = np.stack([F.lagged_diff(cn[:, c, k], fid, lag) for k in (0, 1)], 1)
            mov.append(np.linalg.norm(d, axis=1))
            mov.append(d[:, 1])                     # vertical part: rising (-) or sinking (+)
    mov.append(np.linalg.norm(cn[:, 0] - cn[:, 1], axis=1))
    motion = np.concatenate([sc, np.stack(mov, 1)], 1).astype(np.float32)
    emb = cache["emb"].astype(np.float32)
    change = np.stack([F.cos_change(emb[:, k], fid, lag) for k in range(emb.shape[1]) for lag in (1, 10, 60)], 1)
    return {"motion": motion, "embchange": change.astype(np.float32),
            "emb": emb - emb.mean(0, keepdims=True)}   # per-video centring (offline, label-free)


def vjepa_blocks(x, frame_ids):
    """V-JEPA 2 clip features (seconds, streams, dims): per-video centred, and their change.
    Lags are even because the features change every 2 seconds."""
    change = np.stack([F.cos_change(x[:, k], frame_ids, lag) for k in range(x.shape[1]) for lag in (2, 10, 60)], 1)
    return {"vj": x - x.mean(0, keepdims=True), "vjchange": change.astype(np.float32)}


def place_block(cache):
    """Where the activity is, relative to this video's own usual places (label-free):
    per-video robust z-scores of the crop centres' height (image y grows downwards, so low
    values = load high in the picture) and unsigned sideways distance from the median
    place, for the short and long memory crops, plus 30 s and 120 s means."""
    fid = cache["frame_ids"]
    cen = cache["centres"]
    cols = []
    for c in (0, 1):
        for k, unsigned in ((1, False), (0, True)):
            x = cen[:, c, k].astype(np.float64)
            med = np.median(x)
            iqr = max(np.percentile(x, 75) - np.percentile(x, 25), 30.0)
            z = (x - med) / iqr
            if unsigned:
                z = np.abs(z)
            cols.append(np.clip(z, -5, 5))
    base = np.stack(cols, 1)
    out = [base]
    for W in (30, 120):
        sm = np.zeros_like(base)
        for a, b in F.spans(list(fid)):
            cs = np.concatenate([np.zeros((1, base.shape[1])), np.cumsum(base[a:b], 0)])
            k = np.arange(b - a)
            lo, hi = np.maximum(k - W // 2, 0), np.minimum(k + W // 2 + 1, b - a)
            sm[a:b] = (cs[hi] - cs[lo]) / (hi - lo)[:, None]
        out.append(sm)
    return np.concatenate(out, 1).astype(np.float32)


class Scaler:
    def fit(self, x):
        self.mu = x.mean(0)
        self.sd = x.std(0) + 1e-6
        return self

    def __call__(self, x):
        return np.clip((x - self.mu) / self.sd, -8, 8)


class PCA:
    def fit(self, x, k):
        self.mu = x.mean(0)
        u, s, vt = np.linalg.svd(x[:: max(1, len(x) // 20000)] - self.mu, full_matrices=False)
        self.w = vt[:k].T
        self.sd = (s[:k] / np.sqrt(max(1, min(len(x), 20000) - 1))) + 1e-6
        return self

    def __call__(self, x):
        return (x - self.mu) @ self.w / self.sd


class FeatureMaker:
    """Turns raw blocks into the network input; fitted on training videos only."""

    def __init__(self, cfg):
        self.cfg = cfg

    def _parts(self, b, fit):
        parts = []
        if "motion" in self.cfg["blocks"]:
            parts.append(("motion", b["motion"]))
        if "embchange" in self.cfg["blocks"]:
            parts.append(("embchange", b["embchange"]))
        if "people" in self.cfg["blocks"]:
            parts.append(("people", b["people"]))
        if "vjchange" in self.cfg["blocks"]:
            parts.append(("vjchange", b["vjchange"]))
        if "vj" in self.cfg["blocks"]:
            for k in range(b["vj"].shape[1]):
                parts.append((f"emb_vj{k}", b["vj"][:, k]))          # emb*: goes through PCA
        if "place" in self.cfg["blocks"]:
            parts.append(("place", b["place"]))
        if "emb" in self.cfg["blocks"]:
            for k in self.cfg["emb_streams"]:
                parts.append((f"emb{k}", b["emb"][:, EMB_STREAMS.index(k)]))
        return parts

    def _pv(self, x, name):
        """Per-video robust scaling (median / inter-quartile range of this video's own
        seconds; label-free, offline) when cfg["pv_norm"] is set."""
        if self.cfg.get("rank_norm") and not name.startswith("emb"):
            # percentile rank of each feature within this video's own seconds (label-free,
            # offline): removes camera distance and lighting scale, keeps the order
            o = np.argsort(np.argsort(x, axis=0, kind="stable"), axis=0)
            return (o / max(len(x) - 1, 1) - 0.5).astype(np.float32) * 4.0
        if not self.cfg.get("pv_norm"):
            return x
        q25, med, q75 = np.percentile(x, [25, 50, 75], axis=0)
        return (x - med) / np.maximum(q75 - q25, 1e-3 + 0.1 * x.std(0))

    def fit(self, blocks_list):
        self.pca, self.scale = {}, {}
        per_video = [dict(self._parts(b, True)) for b in blocks_list]
        for name in per_video[0]:
            if name.startswith("emb") and name != "embchange":
                self.pca[name] = PCA().fit(np.concatenate([pv[name] for pv in per_video]), self.cfg["pca_k"])
            xs = [self._pv(self.pca[name](pv[name]) if name in self.pca else pv[name], name) for pv in per_video]
            self.scale[name] = Scaler().fit(np.concatenate(xs))
        return self

    def __call__(self, b):
        out = []
        for name, x in self._parts(b, False):
            if name in self.pca:
                x = self.pca[name](x)
            out.append(self.scale[name](self._pv(x, name)))
        return np.concatenate(out, 1).astype(np.float32)


# ---------------------------------------------------------------- targets and weights

def boundary_weights(frame_ids, labels, radius, extra):
    """1 everywhere, 1 + extra within `radius` s of a lift start (first Hooking second of a
    Hooking run) or a lift end (last Returning second before a non-Returning step)."""
    from liftlog.cycles import find_cycles
    w = np.ones(len(labels), np.float32)
    pos = {int(f): i for i, f in enumerate(frame_ids)}
    for c in find_cycles(frame_ids, labels):
        for f in ([c["start_frame"]] + ([c["end_frame"]] if c["complete"] else [])):
            i = pos[f]
            w[max(0, i - radius):i + radius + 1] += extra
    return w


# ---------------------------------------------------------------- network

def make_net(d_in, cfg):
    import torch.nn as nn

    class Block(nn.Module):
        def __init__(self, ch, dil, drop):
            super().__init__()
            self.conv = nn.Conv1d(ch, ch, 3, padding=dil, dilation=dil)
            self.norm = nn.GroupNorm(1, ch)
            self.act = nn.GELU()
            self.drop = nn.Dropout(drop)

        def forward(self, x):
            return x + self.drop(self.act(self.norm(self.conv(x))))

    class TCN(nn.Module):
        def __init__(self):
            super().__init__()
            ch = cfg["channels"]
            self.indrop = nn.Dropout(cfg["in_drop"])
            self.inp = nn.Conv1d(d_in, ch, 1)
            self.blocks = nn.Sequential(*[Block(ch, 2 ** k, cfg["drop"]) for k in range(cfg["levels"])])
            self.out = nn.Conv1d(ch, N_STEPS, 1)

        def forward(self, x):                         # x: (B, T, D)
            x = self.indrop(x).transpose(1, 2)
            return self.out(self.blocks(self.inp(x))).transpose(1, 2)

    return TCN()


def _windows(n_frames_spans, win, rng):
    """Pick (video, start) pairs inside spans, proportional to span length."""
    vids, s0s, lens = zip(*n_frames_spans)
    p = np.array(lens, float) / sum(lens)
    k = rng.choice(len(lens), p=p)
    L = lens[k]
    start = s0s[k] + (rng.integers(0, L - win + 1) if L > win else 0)
    return vids[k], start, min(win, L)


def train_net(seqs, cfg, seed=0, net=None, steps=None, extra_seqs=None, extra_share=0.0, device="cpu"):
    """seqs: list of (X (T, D), y (T,), w (T,), frame_ids). Trains on random windows that
    never cross a recording-span boundary. extra_seqs (site-adapted mode) are sampled with
    probability extra_share."""
    import torch
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    d_in = seqs[0][0].shape[1]
    net = net or make_net(d_in, cfg)
    net.to(device).train()
    counts = np.bincount(np.concatenate([s[1] for s in seqs]), minlength=N_STEPS).astype(float)
    cw = torch.tensor((counts.sum() / np.maximum(counts, 1) / N_STEPS) ** cfg["class_pow"], dtype=torch.float32, device=device)
    opt = torch.optim.AdamW(net.parameters(), lr=cfg["lr"], weight_decay=cfg["wd"])

    def span_list(ss):
        out = []
        for vi, (X, y, w, fid) in enumerate(ss):
            for a, b in F.spans(list(fid)):
                out.append((vi, a, b - a))
        return out

    main_spans, extra_spans = span_list(seqs), (span_list(extra_seqs) if extra_seqs else None)
    win, bs = cfg["win"], cfg["batch"]
    steps = steps or cfg["steps"]
    for step in range(steps):
        xb = np.zeros((bs, win, d_in), np.float32)
        yb = np.zeros((bs, win), np.int64)
        wb = np.zeros((bs, win), np.float32)
        for j in range(bs):
            use_extra = extra_spans is not None and rng.random() < extra_share
            ss, sp = (extra_seqs, extra_spans) if use_extra else (seqs, main_spans)
            vi, s, L = _windows(sp, win, rng)
            X, y, w, _ = ss[vi]
            xb[j, :L], yb[j, :L], wb[j, :L] = X[s:s + L], y[s:s + L], w[s:s + L]
        if cfg["noise"]:
            xb += rng.normal(0, cfg["noise"], xb.shape).astype(np.float32)
        xt = torch.from_numpy(xb).to(device)
        logits = net(xt)
        loss = torch.nn.functional.cross_entropy(logits.reshape(-1, N_STEPS), torch.from_numpy(yb).reshape(-1).to(device),
                                                 weight=cw, reduction="none")
        wt = torch.from_numpy(wb).reshape(-1).to(device)
        loss = (loss * wt).sum() / wt.sum().clamp(min=1)
        opt.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
        opt.step()
    return net


def predict_net(net, X, frame_ids, device="cpu"):
    """Per-second step probabilities; each recording span is run separately (no context
    crosses a span boundary)."""
    import torch
    net.eval().to(device)
    out = np.zeros((len(X), N_STEPS), np.float32)
    with torch.no_grad():
        for a, b in F.spans(list(frame_ids)):
            lg = net(torch.from_numpy(X[a:b][None]).to(device))[0]
            out[a:b] = torch.softmax(lg, -1).cpu().numpy()
    return out


# ---------------------------------------------------------------- context network (small MLP)

def context(X, frame_ids, wins=(10, 60, 300)):
    """X plus, per window W: mean of the last W s, mean of the next W s, and their
    difference. Windows stay inside the recording span (shorter at its edges). Offline."""
    X = np.asarray(X, np.float64)
    out = [X]
    D = X.shape[1]
    for W in wins:
        past, fut = np.zeros_like(X), np.zeros_like(X)
        for a, b in F.spans(list(frame_ids)):
            c = np.concatenate([np.zeros((1, D)), np.cumsum(X[a:b], 0)])
            k = np.arange(b - a)
            lo, hi = np.maximum(k - W + 1, 0), np.minimum(k + W, b - a)
            past[a:b] = (c[k + 1] - c[lo]) / (k + 1 - lo)[:, None]
            fut[a:b] = (c[hi] - c[k]) / (hi - k)[:, None]
        out += [past, fut, fut - past]
    return np.concatenate(out, 1).astype(np.float32)


class ContextMLP:
    """One hidden layer on context features; cross-entropy, no class weights. Scaling of
    the context features is fitted on the training seconds."""

    def __init__(self, cfg, seed=0):
        self.cfg, self.seed = cfg, seed

    def fit(self, seqs):
        return self.fit_context(np.concatenate([context(x, fid) for x, _, _, fid in seqs]),
                                np.concatenate([lab for _, lab, _, _ in seqs]))

    def fit_context(self, X, y):
        """X: context features (rows may be a subset of seconds)."""
        import torch
        self.mu, self.sd = X.mean(0), X.std(0) + 1e-6
        X = torch.from_numpy((X - self.mu) / self.sd)
        y = torch.from_numpy(y.astype(np.int64))
        torch.manual_seed(self.seed)
        h = self.cfg.get("hidden", 64)
        self.net = torch.nn.Sequential(torch.nn.Dropout(0.2), torch.nn.Linear(X.shape[1], h), torch.nn.GELU(),
                                       torch.nn.Dropout(0.3), torch.nn.Linear(h, N_STEPS))
        opt = torch.optim.AdamW(self.net.parameters(), lr=2e-3, weight_decay=self.cfg.get("mlp_wd", 1e-2))
        for _ in range(self.cfg.get("mlp_epochs", 3)):
            perm = torch.randperm(len(X))
            for i in range(0, len(X), 2048):
                idx = perm[i:i + 2048]
                loss = torch.nn.functional.cross_entropy(self.net(X[idx]), y[idx])
                opt.zero_grad()
                loss.backward()
                opt.step()
        self.net.eval()
        return self

    def proba(self, X, frame_ids):
        return self.proba_context(context(X, frame_ids))

    def proba_context(self, Z):
        import torch
        z = (Z - self.mu) / self.sd
        with torch.no_grad():
            return torch.softmax(self.net(torch.from_numpy(z.astype(np.float32))), -1).numpy()
