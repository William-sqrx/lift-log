"""Read a MoCIV site archive from standard input and save every frame unchanged
(original 3840x2160 JPEG bytes). The archive never touches the disk.

Usage: curl -L <url> | python -I extract_tar_stream.py <expected sha256> <frames_full dir>
Only members named images/<video>/<video>_<6 digits>.jpg are written, by base name,
so a crafted archive cannot write outside the output folder. The SHA-256 of the whole
stream is checked against the author's checksum at the end.
"""
import hashlib, os, re, sys, tarfile

NAME = re.compile(r"images/([A-E][12])/([A-E][12])_(\d{6})\.jpg")


class Hashing:
    def __init__(self, raw):
        self.raw, self.sha, self.n = raw, hashlib.sha256(), 0

    def read(self, size=-1):
        b = self.raw.read(size)
        self.sha.update(b)
        self.n += len(b)
        return b


def main(expected, out_root):
    src = Hashing(sys.stdin.buffer)
    frames = skipped = 0
    with tarfile.open(fileobj=src, mode="r|") as t:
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
            data = t.extractfile(m).read()
            if len(data) != m.size:
                print("TRUNCATED at", m.name)
                return 3
            if not (os.path.exists(out) and os.path.getsize(out) == m.size):
                with open(out + ".tmp", "wb") as f:
                    f.write(data)
                os.replace(out + ".tmp", out)
            frames += 1
    while src.read(1 << 20):  # drain the tar padding so the hash covers every byte
        pass
    ok = src.sha.hexdigest() == expected
    print("frames", frames, "skipped", skipped, "bytes", src.n, "checksum", "ok" if ok else "MISMATCH")
    return 0 if ok else 2


if __name__ == "__main__":
    sys.exit(main(sys.argv[1], sys.argv[2]))
