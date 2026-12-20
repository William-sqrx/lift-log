"""What the trained detector (RF-DETR) measured in a window.

  python -I clues.py READER chart VIDEO from to            movement chart + a short table
  python -I clues.py READER boxes VIDEO t1,t2,... x0,y0,x1,y1    sharp crops with the detector's thin outlines on top
"""
import sys, warnings
import numpy as np
warnings.simplefilter("ignore")
sys.path.insert(0, __file__.rsplit("/", 1)[0])
a = sys.argv[2:]
import look_lib as L  # noqa: E402
Z = np.load(L.HERE / "detector.npz")
v = a[1]
C, M, P = Z[v + "_crane"], Z[v + "_module"], Z[v + "_people"]


def med(x, k=9):
    q = np.pad(x, ((k // 2, k // 2), (0, 0)), mode="edge")
    return np.nanmedian(np.stack([q[i:len(q) - k + 1 + i] for i in range(k)]), axis=0)


if a[0] == "boxes":
    ts, b = sorted({int(x) for x in a[2].split(",")}), [int(x) for x in a[3].split(",")]
    b = [max(0, b[0]), max(0, b[1]), min(3840, b[2]), min(2160, b[3])]
    if (b[2] - b[0]) > L.SIDE or (b[2] - b[0]) * (b[3] - b[1] + 28) > L.PIX:
        raise SystemExit("too large for full sharpness: use a tighter box")
    tiles = []
    for t in ts[:24]:
        im = L.frame(v, t).crop(b)
        d = L.ImageDraw.Draw(im)
        for box, col in ((C[t], "yellow"), (M[t], "orange")):
            if box[0] == box[0]:
                d.rectangle([box[0] - b[0], box[1] - b[1], box[2] - b[0], box[3] - b[1]], outline=col, width=2)
        tiles.append(L.tile(im, f"t={t}  module " + ("orange" if M[t][0] == M[t][0] else "NOT SEEN by the detector")))
    L.save(tiles, f"{v}_{ts[0]}_{ts[-1]}_boxes_" + L.hashlib.sha1(repr((ts, b)).encode()).hexdigest()[:6])
    raise SystemExit
lo, hi = int(a[2]), int(a[3])
c, m = med(C)[lo:hi], med(M, 15)[lo:hi]
e = max(1, hi - lo - 15)
w = slice(max(0, e - 90), e)
dc = np.abs(c[:, :3] - np.nanmedian(c[w][:, :3], axis=0)).max(1)
mm = np.c_[(m[:, 0] + m[:, 2]) / 2, m[:, 3]]
dm = np.abs(mm - np.nanmedian(mm[w], axis=0)).max(1)
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
fig, ax = plt.subplots(3, 1, figsize=(15, 7.5), sharex=True, dpi=100)
x = np.arange(lo, hi)
ax[0].plot(x, m[:, 3], color="tab:orange", label="module: height of its floor edge (up = higher)")
ax[0].plot(x, mm[:, 0], color="tab:blue", label="module: sideways position")
ax[0].invert_yaxis(), ax[0].set_ylabel("pixels")
ax[1].plot(x, np.minimum(dm, 600), color="tab:orange", label="module: distance from where it is at the end of the window")
ax[1].plot(x, np.minimum(dc, 600), color="goldenrod", label="crane boom: distance from where it is at the end of the window")
ax[1].axhline(100, color="grey", lw=.8, ls="--"), ax[1].set_ylabel("pixels (cut at 600)")
ax[2].plot(x, P[lo:hi], color="tab:green", label="people seen near the latest movement (generic detector, misses many)")
for q in ax:
    q.legend(loc="upper right", fontsize=9), q.grid(alpha=.3)
ax[2].set_xlabel("t (s)")
fig.tight_layout()
f = L.DIR / f"{v}_{lo}_{hi}_chart.png"
fig.savefig(f)
print(f)
print(f"module seen by the detector in {np.mean(~np.isnan(M[lo:hi, 0])):.0%} of the seconds (gaps in the line = not seen)")
print("t | module x, floor y | module distance | crane distance | people   (distance = from the end-of-window position, pixels)")
for t in np.unique(np.linspace(lo, hi - 1, 25).astype(int)):
    i = t - lo
    g = lambda z: "-" if z != z else f"{z:.0f}"
    print(f"{t} | {g(mm[i, 0])}, {g(m[i, 3])} | {g(dm[i])} | {g(dc[i])} | {np.mean(P[max(0, t - 5):t + 6]):.1f}")
