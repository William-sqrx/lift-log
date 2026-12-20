#!/bin/bash
# Download one MoCIV site archive from Zenodo, check it against the author's
# checksum, shrink every frame to 960x540, then delete the archive.
# Usage: scripts/fetch_site.sh A   (run from the project root)
set -euo pipefail
SITE="$1"; ROOT="$(cd "$(dirname "$0")/.." && pwd)"
TAR="$ROOT/data/download/images_site_${SITE}.tar"
URL="https://zenodo.org/records/24707712/files/images_site_${SITE}.tar?download=1"
PY="${PYTHON:-python3}"
[ -f "$ROOT/data/frames/.done_${SITE}" ] && { echo "site $SITE already done"; exit 0; }
if [ ! -f "$TAR.ok" ]; then
  for try in 1 2 3 4 5 6; do
    curl -L --fail -C - --retry 5 --retry-delay 15 -sS -o "$TAR" "$URL" && break || { echo "try $try failed"; sleep 20; }
  done
  WANT="$(grep "images_site_${SITE}.tar" "$ROOT/scripts/MoCIV_SHA256SUMS.txt" | cut -c1-64)"
  GOT="$(shasum -a 256 "$TAR" | cut -c1-64)"
  [ "$WANT" = "$GOT" ] || { echo "CHECKSUM MISMATCH site $SITE"; exit 2; }
  touch "$TAR.ok"; echo "site $SITE downloaded, checksum ok"
fi
"$PY" -I "$ROOT/scripts/shrink_tar.py" "$TAR" "$ROOT/data/frames"
rm -f "$TAR" "$TAR.ok"; touch "$ROOT/data/frames/.done_${SITE}"
echo "site $SITE done $(date +%H:%M)"
