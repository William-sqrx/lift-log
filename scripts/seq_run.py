"""Method 3, step 2: train, choose on inner hold-outs, test on the held-out site.

  python -I scripts/seq_run.py train  --member tcn_m       # 10 pair models of one member
  python -I scripts/seq_run.py inner  --variant v1         # choose decoder per fold, inner scores
  python -I scripts/seq_run.py test   --variant v1         # 5 outer models: a POOLED TEST LOOK
  python -I scripts/seq_run.py adapted --variant v1        # site-adapted mode (separate table)

A variant averages the per-second probabilities of a few members (a member = features +
network). Inner: the model for the site pair {s, x} is trained on the other three sites and
predicts x (inner hold-out of outer fold s) and s (inner hold-out of outer fold x). The
decoder and its settings for outer fold s are chosen from its four inner hold-outs only
(durations and allowed transitions for each inner hold-out come from the three sites its
model was trained on). `test` never reads inner predictions of the test site: it trains on
the four training sites and scores the fifth.
"""

import argparse
import json
import pickle
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

import numpy as np  # noqa: E402

from liftlog import data  # noqa: E402
from liftlog.cycles import find_cycles  # noqa: E402
from seqmodel import evaluate as E  # noqa: E402
from seqmodel import folds, hsmm  # noqa: E402
from seqmodel import model as M  # noqa: E402

RUNS = ROOT / "runs" / "seq"
RES = ROOT / "results" / "seq"

TCN = dict(kind="tcn", channels=64, levels=8, drop=0.2, in_drop=0.1, noise=0.1, lr=1e-3, wd=1e-2,
           win=1024, batch=8, steps=800, class_pow=0.5, radius=30, extra=2.0)
MLP = dict(kind="mlp", hidden=64, mlp_wd=1e-2, mlp_epochs=3)
MOT = dict(blocks=["motion", "place"], emb_streams=[], pca_k=8)
DINO = dict(blocks=["motion", "place", "embchange", "emb"], pca_k=8,
            emb_streams=["whole_cls", "short_cls", "short_centre", "long_cls"])
VJ = dict(blocks=["motion", "place", "vjchange", "vj"], emb_streams=[], pca_k=8)
MEMBERS = {
    "tcn_m": dict(TCN, **MOT),            # change maps + place of activity (no picture backbone)
    "mlp_m": dict(MLP, **MOT),
    "mlp_mr": dict(MLP, **MOT, rank_norm=True),   # per-video percentile ranks (13:20 inner dev)
    "tcn_d": dict(TCN, **DINO),           # + DINOv2 features and their change over time
    "mlp_d": dict(MLP, **DINO),
    "tcn_j": dict(TCN, **VJ),             # V-JEPA 2 clip features in place of DINOv2 (addendum)
    "mlp_j": dict(MLP, **VJ),
    "tcn_d1": dict(TCN, **DINO, seed=1),   # same as tcn_d, other random starts (14:00)
    "tcn_d2": dict(TCN, **DINO, seed=2),
    # + people / vehicles in the activity crops (idea from a site-B observation, 12:10)
    "tcn_p": dict(TCN, **dict(DINO, blocks=DINO["blocks"] + ["people"])),
    "mlp_p": dict(MLP, **dict(DINO, blocks=DINO["blocks"] + ["people"])),
}
VARIANTS = {
    "v1_motion": ["tcn_m", "mlp_m", "mlp_mr"],
    "v2_dino": ["tcn_m", "mlp_m", "mlp_mr", "tcn_d", "mlp_d"],
    "v3_people": ["tcn_m", "mlp_m", "mlp_mr", "tcn_p", "mlp_p"],
    "v2s_dino": ["tcn_m", "mlp_m", "mlp_mr", "tcn_d", "tcn_d1", "tcn_d2", "mlp_d"],
    "v5_all": ["tcn_m", "mlp_m", "mlp_mr", "tcn_d", "mlp_d", "tcn_p", "mlp_p"],
    "v6_vjepa": ["tcn_m", "mlp_m", "mlp_mr", "tcn_j", "mlp_j"],
    "v7_both": ["tcn_m", "mlp_m", "mlp_mr", "tcn_d", "mlp_d", "tcn_j", "mlp_j"],
    "v4_self": ["self_v2_dino"],           # v2 + label-free self-training on the test video
}
DECODERS = ([dict(kind="viterbi", switch_cost=sc, min_run=mr) for sc in (10, 20, 40) for mr in (15, 30, 60)]
            + [dict(kind="hsmm", alpha=a, w=w) for a in (0.1, 0.2, 0.5) for w in (0.0, 0.3, 1.0)])


def blocks(v, need=None):
    """Label-free feature blocks of one video; need: only these (default: the older ones)."""
    need = need or ["motion", "place", "embchange", "emb", "people"]
    f = RUNS / "blocks" / f"{v}.npz"
    if not f.exists():
        import seq_extract
        f.parent.mkdir(parents=True, exist_ok=True)
        b = M.raw_blocks(seq_extract.load(v))
        b["emb"] = b["emb"].astype(np.float16)          # compact cache
        np.savez(f, **b)
    with np.load(f) as z:
        out = {k: z[k].astype(np.float32) for k in z.files if k in need}
    qf = RUNS / "blocks" / f"{v}_place.npy"
    if not qf.exists():
        import seq_extract
        np.save(qf, M.place_block(seq_extract.load(v)))
    if "place" in need:
        out["place"] = np.load(qf)
    pf = RUNS / "people" / f"{v}.npy"
    n = len(labelled(v)[0])
    if "people" in need and pf.exists():
        pe = np.load(pf).astype(np.float32).reshape(n, -1)
        out["people"] = np.log1p(pe)
    if "vj" in need or "vjchange" in need:
        import seq_vjepa
        x = seq_vjepa.load(v).astype(np.float32)
        assert len(x) == n
        out.update(M.vjepa_blocks(x, labelled(v)[0]))
    return out


def labelled(v):
    return data.load_actions(v)


def ready(v):
    """True when the feature cache of v is complete."""
    n = (len(labelled(v)[0]) + 999) // 1000
    return all((RUNS / "feat" / v / f"chunk_{k:03d}.npz").exists() for k in range(n))


def member_ready(member, v):
    if "vj" in MEMBERS[member]["blocks"]:
        import seq_vjepa
        if not seq_vjepa.complete(v):
            return False
    return ready(v) and ("people" not in MEMBERS[member]["blocks"] or (RUNS / "people" / f"{v}.npy").exists())


def fit(cfg, train_vids, device="cpu", adapt=None):
    """Features + network fitted on train_vids only. adapt: optional (video, mask): those
    labelled seconds of the test video are added (site-adapted mode), about 30% of the
    training draws. Returns a picklable fitted member."""
    bl = [blocks(v, cfg["blocks"]) for v in train_vids]
    fm = M.FeatureMaker(cfg).fit(bl)

    def seq(v, b, mask=None):
        fid, lab = labelled(v)
        X = fm(b)
        w = M.boundary_weights(fid, lab, cfg.get("radius", 30), cfg.get("extra", 0.0))
        return (X, lab, w, fid) if mask is None else (X[mask], lab[mask], w[mask], fid[mask])

    seqs = [seq(v, b) for v, b in zip(train_vids, bl)]
    extra = [seq(adapt[0], blocks(adapt[0], cfg["blocks"]), adapt[1])] if adapt else None
    if cfg["kind"] == "mlp":
        if extra:
            n = sum(len(x[1]) for x in seqs)
            reps = int(min(20, max(1, round(0.3 * n / (0.7 * len(extra[0][1]))))))
            seqs = seqs + extra * reps
        return dict(kind="mlp", fm=fm, net=M.ContextMLP(cfg).fit(seqs))
    net = M.train_net(seqs, cfg, seed=cfg.get("seed", 0), device=device, extra_seqs=extra, extra_share=0.3 if extra else 0.0)
    return dict(kind="tcn", fm=fm, state={k: t.cpu() for k, t in net.state_dict().items()},
                d_in=net.inp.in_channels, cfg=cfg)


def predict(m, v, device="cpu"):
    fid = labelled(v)[0]
    X = m["fm"](blocks(v, m["fm"].cfg["blocks"]))
    if m["kind"] == "mlp":
        return m["net"].proba(X, fid)
    net = M.make_net(m["d_in"], m["cfg"])
    net.load_state_dict(m["state"])
    return M.predict_net(net, X, fid, device=device)


def train_member(member, device="cpu", pairs=None):
    """The 10 pair models of one member and their predictions on both sites of each pair."""
    d = RUNS / "members" / member
    d.mkdir(parents=True, exist_ok=True)
    for pair in folds.pair_models():
        key = "".join(sorted(pair))
        if pairs and key not in pairs:
            continue
        pv = folds.videos_of(pair)
        if all((d / f"{key}_{v}.npy").exists() for v in pv):
            continue
        if not all(member_ready(member, v) for v in folds.pair_train(pair)):
            print(f"{member} {key}: training videos not ready, skipped", flush=True)
            continue
        t = time.time()
        mf = d / f"{key}_model.pkl"
        if mf.exists():
            m = pickle.load(open(mf, "rb"))
        else:
            m = fit(MEMBERS[member], folds.pair_train(pair), device)
            pickle.dump(m, open(mf, "wb"))
        for v in pv:
            if member_ready(member, v) and not (d / f"{key}_{v}.npy").exists():
                np.save(d / f"{key}_{v}.npy", predict(m, v, device))
        print(f"{member} {key}: {time.time() - t:.0f} s", flush=True)


def structure(videos):
    """Allowed transitions and step durations, from these videos' labels only."""
    fl, ll = zip(*[labelled(v) for v in videos])
    return dict(allowed=E.allowed_from(videos), hz=hsmm.hazards(hsmm.run_lengths(ll, fl)))


def soften(p, w):
    """Share the evidence of the three still steps (Idling, Hooking, Positioning): w = 1
    keeps the network's split between them, w = 0 lets durations and order decide it."""
    still = [0, 1, 3]
    q = p[:, still].sum(1, keepdims=True)
    out = np.array(p, float)
    out[:, still] = q * (w * p[:, still] / np.maximum(q, 1e-9) + (1 - w) / 3)
    return out


def decode(v, p, dec, st):
    fid = labelled(v)[0]
    if dec["kind"] == "viterbi":
        return E.decode(fid, p, st["allowed"], dec["switch_cost"], dec["min_run"])
    return hsmm.decode(fid, soften(p, dec["w"]), st["allowed"], st["hz"], alpha=dec["alpha"])


def ensemble(members, load):
    return sum(load(m) for m in members) / len(members)


PSEUDO_DEC = dict(kind="hsmm", alpha=0.1, w=0.3)   # fixed by hand from fold A's inner hold-outs (13:15)


def self_train(v, p, st, fm, rounds=1):
    """Label-free adaptation to the test video: decode the averaged probabilities into
    pseudo-labels, train a context network on this video alone (features made by the
    training-site FeatureMaker `fm`) on the seconds where the pseudo-label agrees with the
    raw argmax, and average its probabilities with p. Uses no label of the video."""
    fid = labelled(v)[0]
    X = fm(blocks(v))
    out = p
    for _ in range(rounds):
        lab = decode(v, out, PSEUDO_DEC, st)
        sure = out.argmax(1) == lab
        if sure.sum() < 300 or len(np.unique(lab[sure])) < 3:
            return out
        Z = M.context(X, fid)
        # train only on the sure seconds, but with their full context
        net = M.ContextMLP(dict(hidden=32, mlp_wd=1e-1, mlp_epochs=4)).fit_context(Z[sure], lab[sure])
        out = 0.5 * p + 0.5 * net.proba_context(Z)
    return out


def train_self(base, device="cpu", outer=False):
    """Self-trained predictions for a base variant, saved as member 'self_<base>'."""
    d = RUNS / "members" / f"self_{base}"
    d.mkdir(parents=True, exist_ok=True)
    members = VARIANTS[base]
    if not outer:
        for pair in folds.pair_models():
            key = "".join(sorted(pair))
            st = structure(folds.pair_train(pair))
            fm = pickle.load(open(RUNS / "members" / "mlp_d" / f"{key}_model.pkl", "rb"))["fm"]
            for v in folds.videos_of(pair):
                f = d / f"{key}_{v}.npy"
                if not f.exists():
                    p = ensemble(members, lambda m: np.load(RUNS / "members" / m / f"{key}_{v}.npy"))
                    np.save(f, self_train(v, p, st, fm))
        return
    for s in folds.SITES:
        st = structure(folds.outer(s)[0])
        fm = pickle.load(open(RUNS / "members" / "mlp_d" / f"outer_{s}_model.pkl", "rb"))["fm"]
        for v in folds.videos_of([s]):
            f = d / f"outer_{v}.npy"
            if not f.exists():
                p = outer_probas(members, v, s, device)
                np.save(f, self_train(v, p, st, fm))


def run_inner(name):
    """Per outer fold: choose the decoder on its four inner hold-outs; report inner scores."""
    members = VARIANTS[name]
    inner_p = {}
    for pair in folds.pair_models():
        key = "".join(sorted(pair))
        for v in folds.videos_of(pair):
            inner_p[key, v] = ensemble(members, lambda m: np.load(RUNS / "members" / m / f"{key}_{v}.npy"))
    st = {"".join(sorted(p)): structure(folds.pair_train(p)) for p in folds.pair_models()}
    choice, rows = {}, []
    for s in folds.SITES:
        best = None
        for dec in DECODERS:
            preds = {}
            for x, tr, val in folds.inner(s):
                key = "".join(sorted({s, x}))
                for v in val:
                    preds[v] = (labelled(v)[0], decode(v, inner_p[key, v], dec, st[key]))
            pooled, _ = E.score_videos(preds)
            o = E.objective(pooled)
            if best is None or o > best[0]:
                best = (o, dec, pooled)
        choice[s] = best[1]
        rows.append((s, best[1], best[2]))
        print(f"outer {s}: chosen {best[1]} | inner pooled over {''.join(x for x, _, _ in folds.inner(s))}: "
              f"{fmt(best[2])}", flush=True)
    tot = {k: sum(p[k] for _, _, p in rows) for k in ("timed_right", "fully_observed", "found", "true_lifts", "invented")}
    line = (f"{name} INNER, sum over 5 folds x 4 inner hold-outs: timed {tot['timed_right']}/{tot['fully_observed']}, "
            f"found {tot['found']}/{tot['true_lifts']}, invented {tot['invented']}, "
            f"mean acc {np.mean([p['accuracy'] for *_, p in rows]):.3f}, mean F1 {np.mean([p['macro_f1'] for *_, p in rows]):.3f}")
    print(line, flush=True)
    RES.mkdir(parents=True, exist_ok=True)
    json.dump({"variant": name, "members": members, "member_cfg": {m: MEMBERS[m] for m in members},
               "time": time.strftime("%Y-%m-%d %H:%M:%S"), "choice": choice, "total": tot, "summary": line,
               "folds": [{"outer": s, "decoder": d, **{k: v for k, v in p.items() if k != "confusion"}}
                         for s, d, p in rows]},
              open(RES / f"{name}_inner.json", "w"), indent=1, default=float)
    return choice


def outer_probas(members, v, s, device, adapt=None, tag="outer"):
    ps = []
    for m in members:
        f = RUNS / "members" / m / f"{tag}_{v}.npy"
        if not f.exists():
            mf = RUNS / "members" / m / (f"{tag}_{s}_model.pkl" if adapt is None else f"{tag}_{v}_model.pkl")
            if mf.exists():
                model = pickle.load(open(mf, "rb"))
            else:
                t = time.time()
                model = fit(MEMBERS[m], folds.outer(s)[0], device, adapt)
                pickle.dump(model, open(mf, "wb"))
                print(f"{tag} {s} {v} {m}: {time.time() - t:.0f} s", flush=True)
            np.save(f, predict(model, v, device))
        ps.append(np.load(f))
    return sum(ps) / len(ps)


def run_test(name, device="cpu"):
    """One pooled look at the five test sites. Log it in docs/SEQUENCE_MODEL.md."""
    choice = json.load(open(RES / f"{name}_inner.json"))["choice"]
    preds = {}
    for s in folds.SITES:
        tr, te = folds.outer(s)
        assert not {v[0] for v in tr} & {v[0] for v in te}
        st = structure(tr)
        for v in te:
            p = outer_probas(VARIANTS[name], v, s, device)
            preds[v] = (labelled(v)[0], decode(v, p, choice[s], st))
            np.save(RUNS / "members" / f"{name}_{v}_decoded.npy", preds[v][1])
    return report(name, "leave-one-site-out", preds, choice, f"{name}_test.json")


def adapt_mask(v):
    """Seconds used for adaptation (up to the end of the first complete lift) and the rest."""
    fid, lab = labelled(v)
    cyc = [c for c in find_cycles(fid, lab, v) if c["complete"]]
    if not cyc:
        return None, None
    end = cyc[0]["end_frame"]
    return fid <= end, fid > end


def run_adapted(name, device="cpu"):
    """Site-adapted mode: also train on each test video's first complete lift (and the
    seconds before it), score only the seconds after it. Reported separately."""
    choice = json.load(open(RES / f"{name}_inner.json"))["choice"]
    preds, keep, until = {}, {}, {}
    for s in folds.SITES:
        tr, te = folds.outer(s)
        st = structure(tr)
        for v in te:
            fit_m, rest = adapt_mask(v)
            if fit_m is None or not rest.any():
                print(f"{v}: no complete lift to adapt on, or nothing after it; skipped", flush=True)
                continue
            p = outer_probas(VARIANTS[name], v, s, device, adapt=(v, fit_m), tag="adapted")
            preds[v] = (labelled(v)[0], decode(v, p, choice[s], st))
            keep[v] = rest
            until[v] = int(labelled(v)[0][fit_m].max())
    return report(name, "site-adapted", preds, choice, f"{name}_adapted.json", keep=keep, extra={"adapted_until": until})


def report(name, mode, preds, choice, fname, keep=None, extra=None):
    pooled, per = E.score_videos(preds, keep=keep)
    per_site = {}
    for s in folds.SITES:
        vs = [v for v in folds.videos_of([s]) if v in preds]
        if vs:
            per_site[s] = E.score_videos({v: preds[v] for v in vs}, keep={v: keep[v] for v in vs} if keep else None)[0]
    out = {"variant": name, "mode": mode, "members": VARIANTS[name], "time": time.strftime("%Y-%m-%d %H:%M:%S"),
           "choice": choice, "pooled": pooled, "per_site": per_site, "per_video": per, **(extra or {})}
    json.dump(out, open(RES / fname, "w"), indent=1, default=float)
    print_table(out)
    return out


def fmt(p):
    med = lambda x: "-" if x is None else f"{x:.0f}"
    return (f"{p['timed_right']} of {p['fully_observed']} | {p['found']} of {p['true_lifts']} | {p['invented']} | "
            f"{med(p['start_med'])} / {med(p['end_med'])} / {med(p['len_med'])} s | {100 * p['accuracy']:.1f}% | "
            f"{p['macro_f1']:.2f}")


def print_table(out):
    print(f"{out['variant']} {out['mode']}  (timed right | found | invented | median start/end/length error | "
          f"accuracy | macro F1)")
    print("pooled:", fmt(out["pooled"]))
    for s, p in out["per_site"].items():
        print(f"site {s}:", fmt(p))
    for v, p in out["per_video"].items():
        print(f"  {v}:", fmt(p))
    print("start errors (s):", [e["start_err"] for e in out["pooled"]["lift_errors"]])
    print("end errors (s):  ", [e["end_err"] for e in out["pooled"]["lift_errors"]])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=["train", "outer", "adapt_train", "self", "self_outer", "inner", "test", "adapted"])
    ap.add_argument("--variant", default="v1_motion")
    ap.add_argument("--member", nargs="*", default=[])
    ap.add_argument("--pairs", nargs="*")
    ap.add_argument("--videos", nargs="*", default=folds.VIDEOS)
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--threads", type=int, default=3)
    args = ap.parse_args()
    import torch
    torch.set_num_threads(args.threads)
    if args.mode == "train":
        for m in args.member:
            train_member(m, args.device, args.pairs)
    elif args.mode == "adapt_train":
        # site-adapted models of these members for these videos, stored, not scored
        for v in args.videos:
            fit_m, rest = adapt_mask(v)
            if fit_m is not None and rest.any():
                for m in args.member:
                    outer_probas([m], v, v[0], args.device, adapt=(v, fit_m), tag="adapted")
    elif args.mode == "outer":
        # train the 5 outer models of these members and store their test-site predictions
        # without scoring anything (scoring happens only in `test`)
        for s in folds.SITES:
            for v in folds.outer(s)[1]:
                for m in args.member:
                    outer_probas([m], v, s, args.device)
    elif args.mode in ("self", "self_outer"):
        train_self(args.variant, args.device, outer=args.mode == "self_outer")
    elif args.mode == "inner":
        run_inner(args.variant)
    elif args.mode == "test":
        run_test(args.variant, args.device)
    else:
        run_adapted(args.variant, args.device)


if __name__ == "__main__":
    main()
