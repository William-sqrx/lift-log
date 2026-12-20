"""Look at a recording at full camera sharpness. Nothing is ever shrunk except `overview`.

  python -I look.py READER overview VIDEO t                       whole picture, reduced: only to find where to look
  python -I look.py READER crop VIDEO t1,t2,... x0,y0,x1,y1 [2]   the same spot at several times, original pixels, lossless (2 = each pixel doubled)
Boxes are pixels of the 3840 x 2160 original. Prints the picture files to open with Read.
"""
import bisect, hashlib, json, sys
from pathlib import Path
from PIL import Image, ImageDraw, ImageFont
HERE = Path(__file__).parent
IDS = json.loads((HERE / "ids.json").read_text())
F = ImageFont.truetype("/System/Library/Fonts/Supplemental/Arial Bold.ttf", 20)
SIDE, PIX = 1560, 1_150_000
import os, time
DIR = HERE / "out" / sys.argv.pop(1)
DIR.mkdir(parents=True, exist_ok=True)
for q in DIR.glob("*.png"):
    if time.time() - q.stat().st_mtime > 900:
        q.unlink()


def frame(v, t):
    if not 0 <= t < len(IDS[v]):
        raise SystemExit(f"{v} has seconds 0 to {len(IDS[v]) - 1}")
    return Image.open(Path(IDS["root"]) / v / f"{v}_{IDS[v][t]:06d}.jpg").convert("RGB")


def tile(im, cap):
    t = Image.new("RGB", (im.width, im.height + 28), "white")
    t.paste(im, (0, 28))
    ImageDraw.Draw(t).text((6, 3), cap, fill="black", font=F)
    return t


def save(tiles, name):
    w, h = tiles[0].size
    cols = max(1, (SIDE + 6) // (w + 6))
    rows = max(1, min((SIDE + 6) // (h + 6), int(PIX / (min(cols, len(tiles)) * (w + 6) * (h + 6)))))
    n = cols * rows
    for k in range(0, len(tiles), n):
        part = tiles[k:k + n]
        c = min(cols, len(part))
        s = Image.new("RGB", (c * (w + 6), -(-len(part) // c) * (h + 6)), "white")
        for i, x in enumerate(part):
            s.paste(x, (i % c * (w + 6), i // c * (h + 6)))
        p = DIR / f"{name}_{k // n + 1}.png"
        s.save(p)  # lossless: the same pixels as the original
        print(p)


a = sys.argv[1:]
v = a[1]
if a[0] == "overview":
    t = int(a[2])
    im = frame(v, t)
    save([tile(im.resize((1440, 810), Image.LANCZOS), f"{v} t={t} s  whole picture, reduced (x2.667 for original pixels)")], f"{v}_{t}_all")
else:
    ts, box = sorted({int(x) for x in a[2].split(",")}), [int(x) for x in a[3].split(",")]
    z = int(a[4]) if len(a) > 4 else 1
    box = [max(0, box[0]), max(0, box[1]), min(3840, box[2]), min(2160, box[3])]
    w, h = (box[2] - box[0]) * z, (box[3] - box[1]) * z
    if w > SIDE or h + 28 > SIDE or w * (h + 28) > PIX or w < 40 or h < 40:
        raise SystemExit(f"{w} x {h} does not fit at full sharpness. Use a tighter box (for example 1500 x 700), or two boxes.")
    if len(ts) > 24:
        raise SystemExit("at most 24 times a call")
    tiles = []
    for t in ts:
        im = frame(v, t).crop(box)
        tiles.append(tile(im.resize((w, h), Image.NEAREST) if z > 1 else im, f"t={t}"))  # doubled = each pixel four times
    save(tiles, f"{v}_{ts[0]}_{ts[-1]}_" + hashlib.sha1(repr((ts, box, z)).encode()).hexdigest()[:6])
