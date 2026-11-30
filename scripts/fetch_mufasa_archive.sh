#!/usr/bin/env bash
# Fetch author-released UEA multivariate clustering H5 archive (not redistributed).
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
OUT="$ROOT/data/mufasa"
mkdir -p "$OUT"
ZIP="$OUT/uea_downsampled_clustering.zip"
FILE_ID="1SFdxUlX1RB6DGe9anC9S5sI-eU2z2ows"
EXPECTED_SHA="ecd9426b37edf15bfed24a573a6697d14e53c05a756aadce57e198d5f1386848"

if [[ -f "$ZIP" ]]; then
  echo "Zip present: $ZIP"
else
  python3 -m pip install -q gdown
  python3 -m gdown "https://drive.google.com/uc?id=${FILE_ID}" -O "$ZIP"
fi

SHA=$(sha256sum "$ZIP" | awk '{print $1}')
echo "sha256=$SHA"
if [[ "$SHA" != "$EXPECTED_SHA" ]]; then
  echo "ERROR: checksum mismatch (expected $EXPECTED_SHA)" >&2
  exit 1
fi

if [[ ! -d "$OUT/downsampled_clustering/z_norm_mul_data_concat_downsampled_V2" ]]; then
  unzip -q -o "$ZIP" -d "$OUT/downsampled_clustering"
fi
echo "Archive ready under $OUT/downsampled_clustering"
