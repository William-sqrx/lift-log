#!/bin/bash
# Download one MoCIV site archive from Zenodo and keep every frame at its original
# size (3840x2160). The archive is streamed, checked against the author's checksum,
# and never stored. Usage: scripts/fetch_site_full.sh A   (from the project root)
set -uo pipefail
SITE="$1"; ROOT="$(cd "$(dirname "$0")/.." && pwd)"
OUT="$ROOT/data/frames_full"; mkdir -p "$OUT"
URL="https://zenodo.org/records/24707712/files/images_site_${SITE}.tar?download=1"
PY="${PYTHON:-python3}"
[ -f "$OUT/.done_${SITE}" ] && { echo "site $SITE already done"; exit 0; }
WANT="$(grep "images_site_${SITE}.tar" "$ROOT/scripts/MoCIV_SHA256SUMS.txt" | cut -c1-64)"
for try in 1 2 3 4; do
  if curl -L --fail -sS --retry 3 --retry-delay 15 "$URL" | "$PY" -I "$ROOT/scripts/extract_tar_stream.py" "$WANT" "$OUT"; then
    touch "$OUT/.done_${SITE}"; echo "site $SITE full-size done $(date +%H:%M)"; exit 0
  fi
  echo "site $SITE try $try failed $(date +%H:%M)"; sleep 30
done
exit 1
