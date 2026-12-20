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


