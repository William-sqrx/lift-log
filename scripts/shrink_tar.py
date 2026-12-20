"""Stream a MoCIV site tar and save each frame at 960x540 (JPEG quality 80).

Usage: python -I shrink_tar.py <images_site_X.tar> <frames_dir>
Only members named images/<video>/<video>_<6 digits>.jpg are read; nothing is
extracted by path, so a crafted archive cannot write outside <frames_dir>.
"""
import io, os, re, sys, tarfile
from PIL import Image

NAME = re.compile(r"images/([A-E][12])/([A-E][12])_(\d{6})\.jpg")
W, H, Q = 960, 540, 80

def main(tar_path, out_root):
    n = skipped = 0
    with tarfile.open(tar_path, "r|") as t:
        for m in t:
            if not m.isfile():
                continue
            mm = NAME.fullmatch(m.name)
            if not mm or mm.group(1) != mm.group(2):
                skipped += 1
                continue
            vid = mm.group(1)
            out_dir = os.path.join(out_root, vid)
            os.makedirs(out_dir, exist_ok=True)
            out = os.path.join(out_dir, "%s_%s.jpg" % (vid, mm.group(3)))
            if os.path.exists(out):
                t.extractfile(m)  # skip body
                n += 1
                continue
            im = Image.open(io.BytesIO(t.extractfile(m).read()))
            im.draft("RGB", (W * 2, H * 2))
            im = im.convert("RGB").resize((W, H), Image.LANCZOS)
            im.save(out + ".tmp", "JPEG", quality=Q, optimize=True)
            os.replace(out + ".tmp", out)
            n += 1
    print("frames", n, "skipped", skipped)

if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
