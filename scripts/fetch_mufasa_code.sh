#!/usr/bin/env bash
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
DEST="$ROOT/third_party/MUFASA"
COMMIT="9c05d415efee81fca1a87c1e91623db613ea2ecc"
if [[ -d "$DEST/.git" ]]; then
  git -C "$DEST" fetch --depth 1 origin "$COMMIT"
  git -C "$DEST" checkout "$COMMIT"
else
  rm -rf "$DEST"
  git clone --filter=blob:none https://github.com/thedatumorg/MUFASA "$DEST"
  git -C "$DEST" checkout "$COMMIT"
fi
echo "MUFASA at $(git -C "$DEST" rev-parse HEAD)"
