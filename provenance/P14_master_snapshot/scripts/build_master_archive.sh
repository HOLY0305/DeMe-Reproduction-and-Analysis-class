#!/usr/bin/env bash
set -Eeuo pipefail

# Package the existing archive tree only. This script does not touch experiment
# checkpoints, data, environments, GPU state, training, sampling, or FID.
DELIVERABLES=/raid/huanghonglin/workspace/Generative/deliverables
DIR=DEME_PROJECT_MASTER_ARCHIVE_20261115
ZIP="$DELIVERABLES/${DIR}.zip"
TMP="$DELIVERABLES/${DIR}.zip.tmp"

cd "$DELIVERABLES"
rm -f -- "$TMP"
zip -qr "$TMP" "$DIR"
mv -f -- "$TMP" "$ZIP"
sha256sum "$ZIP" > "$ZIP.sha256"
printf 'archive=%s\n' "$ZIP"
cat "$ZIP.sha256"
