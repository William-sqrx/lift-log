"""Check downloaded full-size frames against the author's per-image SHA-256 manifest.

Usage: python -I verify_frames.py <bundle/images_manifest.csv> <frames_full dir> <video> [<video> ...]
Prints how many frames are present, missing or wrong for each video; exit code 0 only
if every frame of every listed video is present and matches.
"""
import csv, hashlib, os, sys


def main(manifest, root, videos):
    rows = list(csv.DictReader(open(manifest)))
    cols = rows[0].keys()
    path_col = next(c for c in cols if "path" in c.lower() or "file" in c.lower())
    sha_col = next(c for c in cols if "sha" in c.lower())
    bad_total = 0
    for v in videos:
        ok = missing = wrong = 0
        for r in rows:
            base = os.path.basename(r[path_col])
            if not base.startswith(v + "_"):
                continue
            p = os.path.join(root, v, base)
            if not os.path.exists(p):
                missing += 1; continue
            h = hashlib.sha256(open(p, "rb").read()).hexdigest()
            if h == r[sha_col].lower():
                ok += 1
            else:
                wrong += 1
        print(v, "ok", ok, "missing", missing, "wrong", wrong)
        bad_total += missing + wrong
    return 0 if bad_total == 0 else 1


if __name__ == "__main__":
    sys.exit(main(sys.argv[1], sys.argv[2], sys.argv[3:]))
