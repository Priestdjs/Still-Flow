#!/bin/bash
# Pfam domain annotation using hmmscan
# Usage: run_pfam.sh <input.faa> <output_prefix> <pfam_db> <threads>
set -euo pipefail

INPUT="$1"
OUT_PREFIX="$2"
PFAM_DB="$3"
THREADS="${4:-4}"
OUT_DIR=$(dirname "$OUT_PREFIX")
mkdir -p "$OUT_DIR"

DOMTBL="${OUT_PREFIX}.pfam.domtbl"

echo "[Pfam] Running hmmscan on $(grep -c '^>' "$INPUT") sequences..."
hmmscan \
  --cpu "$THREADS" \
  --domtblout "$DOMTBL" \
  --noali \
  -E 0.01 \
  "$PFAM_DB" \
  "$INPUT" \
  > /dev/null

echo "  Done. $(grep -vc '^#' "$DOMTBL") domain hits."
ls -lh "$DOMTBL"
