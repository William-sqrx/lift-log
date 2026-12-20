"""Frames from disk (original 3840x2160 JPEGs, 1 per second) as JPEG data URLs.

The source is never shrunk where detail matters: a crop is cut at full resolution and
sent at its native size unless a smaller output is asked for explicitly (orientation
views of the whole frame). Shrinking uses PIL draft (DCT scaling) so a 4K decode stays
cheap. Video second k shows the (k+1)-th frame file of the video, in frame-id order
(D1's 87 s recording gap is therefore a cut, as in scripts/vlm_astra.py).
"""

import base64
import io
import re
from pathlib import Path

from PIL import Image

ROOT = Path(__file__).resolve().parents[2]
FULL = ROOT / "data" / "frames_full"
JPEG_QUALITY = 85


class Frames:
    def __init__(self, video_id, root=FULL):
        self.video_id = video_id
        self.dir = Path(root) / video_id
        pat = re.compile(rf"^{re.escape(video_id)}_(\d{{6}})\.jpg$")
        ids = sorted(int(m.group(1)) for p in self.dir.iterdir() if (m := pat.match(p.name)))
        if not ids:
            raise SystemExit(f"no frames for {video_id} in {self.dir}")
        self.frame_ids = ids
        self.n = len(ids)
        with Image.open(self.path(0)) as im:
            self.w, self.h = im.size

    def path(self, sec):
        return self.dir / f"{self.video_id}_{self.frame_ids[sec]:06d}.jpg"

    def image(self, sec, crop=None, out_w=None):
        """PIL image of video second `sec`. crop = (l, t, r, b) in full-size pixels.
        out_w = output width (None: native size of the crop / frame)."""
        l, t, r, b = crop or (0, 0, self.w, self.h)
        l, t = max(0, int(l)), max(0, int(t))
        r, b = min(self.w, int(r)), min(self.h, int(b))
        rw, rh = r - l, b - t
        ow = out_w or rw
        oh = max(1, round(rh * ow / rw))
        with Image.open(self.path(sec)) as im:
            scale = rw / ow
            if scale >= 2:
                im.draft("RGB", (int(self.w / scale) + 1, int(self.h / scale) + 1))
            im = im.convert("RGB")
            fx, fy = im.size[0] / self.w, im.size[1] / self.h
            im = im.crop((round(l * fx), round(t * fy), round(r * fx), round(b * fy)))
            if im.size != (ow, oh):
                im = im.resize((ow, oh), Image.BILINEAR)
            return im

    def data_url(self, sec, crop=None, out_w=None):
        return to_data_url(self.image(sec, crop, out_w))


def to_data_url(im, quality=JPEG_QUALITY):
    buf = io.BytesIO()
    im.save(buf, "JPEG", quality=quality)
    return "data:image/jpeg;base64," + base64.b64encode(buf.getvalue()).decode("ascii")


def clamp_box(box, w, h, min_w=64, min_h=64, aspect=None):
    """Clamp (l, t, r, b) into the frame, at least min_w x min_h; optionally grow to an
    aspect ratio (w/h) around its centre."""
    l, t, r, b = (float(v) for v in box)
    if aspect:
        cw, ch = r - l, b - t
        if cw / max(ch, 1) < aspect:
            cw = ch * aspect
        else:
            ch = cw / aspect
        cx, cy = (l + r) / 2, (t + b) / 2
        l, r, t, b = cx - cw / 2, cx + cw / 2, cy - ch / 2, cy + ch / 2
    if r - l < min_w:
        c = (l + r) / 2
        l, r = c - min_w / 2, c + min_w / 2
    if b - t < min_h:
        c = (t + b) / 2
        t, b = c - min_h / 2, c + min_h / 2
    if l < 0:
        r, l = r - l, 0
    if t < 0:
        b, t = b - t, 0
    if r > w:
        l, r = max(0, l - (r - w)), w
    if b > h:
        t, b = max(0, t - (b - h)), h
    return (int(round(l)), int(round(t)), int(round(r)), int(round(b)))
