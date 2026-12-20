#!/bin/bash
# Download the MoCIV annotation bundle (labels, boxes, metadata, validation; about 23 MB
# unpacked) from Zenodo record 24707712, check it against the author's SHA-256, and unpack
# it to data/bundle/. Usage: scripts/fetch_bundle.sh   (from the project root)
# Written 20 Dec after review 2; not run in this session (no new downloads were allowed),
# so check the folder layout after unpacking: data/bundle/annotations/ must exist.
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
URL="https://zenodo.org/records/24707712/files/MoCIV_bundle.zip?download=1"
WANT="$(grep " MoCIV_bundle.zip" "$ROOT/scripts/MoCIV_SHA256SUMS.txt" | cut -c1-64)"
TMP="$(mktemp -d)"
curl -L --fail -sS "$URL" -o "$TMP/bundle.zip"
GOT="$(shasum -a 256 "$TMP/bundle.zip" | cut -c1-64)"
[ "$GOT" = "$WANT" ] || { echo "checksum mismatch: $GOT"; exit 1; }
mkdir -p "$ROOT/data/bundle"
unzip -q "$TMP/bundle.zip" -d "$TMP/x"
TOP="$(find "$TMP/x" -maxdepth 2 -type d -name annotations | head -1)"
[ -n "$TOP" ] || { echo "no annotations/ folder in the zip"; exit 1; }
cp -R "$(dirname "$TOP")"/. "$ROOT/data/bundle/"
rm -rf "$TMP"
echo "bundle in data/bundle/"
