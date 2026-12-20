"""Fetch one byte range of a MoCIV site archive and save the frames found in it,
unchanged. Used to download a large site over several connections at once.

Usage: curl -L -r START-END <url> | python -I fetch_range.py <frames_full dir>
START must be a multiple of 512. The reader skips to the first valid tar header
(name pattern and header checksum both checked), then walks members in order. A member
cut off by the end of the range is dropped (the next range, which overlaps, has it).
Frames are verified afterwards against the author's per-image SHA-256 manifest
(scripts/verify_frames.py), since a partial download has no whole-file checksum.
"""
import os, re, sys

NAME = re.compile(rb"images/([A-E][12])/([A-E][12])_(\d{6})\.jpg")


def header_ok(blk):
    if blk[257:262] != b"ustar":
        return None
    m = NAME.fullmatch(blk[:100].rstrip(b"\0"))
    if not m or m.group(1) != m.group(2):
        return None
    try:
        want = int(blk[148:156].strip(b"\0 "), 8)
        size = int(blk[124:136].strip(b"\0 "), 8)
    except ValueError:
        return None
    if sum(blk[:148]) + 8 * 32 + sum(blk[156:]) != want:
        return None
    return m.group(1).decode(), m.group(3).decode(), size


def read_exact(src, n):
    out = bytearray()
    while len(out) < n:
        b = src.read(n - len(out))
        if not b:
            break
        out += b
    return bytes(out)


def main(out_root):
    src = sys.stdin.buffer
    frames = 0
    hdr = None
    while hdr is None:  # skip to the first valid header
        blk = read_exact(src, 512)
        if len(blk) < 512:
            print("no header found"); return 1
        hdr = header_ok(blk)
    while True:
        vid, num, size = hdr
        body = read_exact(src, size)
        if len(body) < size:
            break  # cut off by the end of the range
        out_dir = os.path.join(out_root, vid); os.makedirs(out_dir, exist_ok=True)
        out = os.path.join(out_dir, "%s_%s.jpg" % (vid, num))
        if not (os.path.exists(out) and os.path.getsize(out) == size):
            with open(out + ".part%d" % os.getpid(), "wb") as f:
                f.write(body)
            os.replace(out + ".part%d" % os.getpid(), out)
        frames += 1
        pad = (512 - size % 512) % 512
        if len(read_exact(src, pad)) < pad:
            break
        hdr = None
        while hdr is None:
            blk = read_exact(src, 512)
            if len(blk) < 512:
                print("frames", frames, "last", vid, num); return 0
            if blk == b"\0" * 512:
                continue
            hdr = header_ok(blk)
            if hdr is None:
                # Another kind of tar entry (for example the folder entry between two
                # videos): skip its body and carry on.
                if blk[257:262] != b"ustar":
                    print("unexpected block after", vid, num); return 2
                try:
                    other = int(blk[124:136].strip(b"\0 ") or b"0", 8)
                except ValueError:
                    print("unreadable entry after", vid, num); return 2
                skip = other + (512 - other % 512) % 512
                if len(read_exact(src, skip)) < skip:
                    print("frames", frames, "last", vid, num); return 0
    print("frames", frames, "last", vid, num)
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1]))
