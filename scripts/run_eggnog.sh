#!/bin/bash
# Wrapper: run Diamond (fast, no iterate) then eggNOG annotation
# Usage: run_eggnog.sh <input.faa> <output_prefix> <data_dir> <threads> [block_size]
set -euo pipefail

INPUT="$1"
OUT_PREFIX="$2"
DATA_DIR="$3"
THREADS="${4:-4}"
BLOCK_SIZE="${5:-1.0}"
OUT_DIR=$(dirname "$OUT_PREFIX")
mkdir -p "$OUT_DIR"

HITS_FILE="${OUT_PREFIX}.emapper.hits"
SEED_FILE="${OUT_PREFIX}.emapper.seed_orthologs"
ANN_FILE="${OUT_PREFIX}.tsv"

# Step 1: Diamond blastp (very-sensitive, 对短ORF和远缘序列更灵敏)
echo "[1/2] Running Diamond blastp (very-sensitive, block-size=$BLOCK_SIZE)..."
diamond blastp \
  -d "${DATA_DIR}/eggnog_proteins.dmnd" \
  -q "$INPUT" \
  --threads "$THREADS" \
  --very-sensitive \
  -e 0.001 \
  -k 3 \
  --block-size "$BLOCK_SIZE" \
  --tmpdir /tmp \
  --outfmt 6 qseqid sseqid evalue bitscore qstart qend sstart send pident qcovhsp scovhsp \
  -o "$HITS_FILE"

echo "  Diamond done. $(wc -l < "$HITS_FILE") hits."

# Step 2: emapper annotation (use base conda emapper with Python 3.13)
echo "[2/2] Running eggNOG annotation..."
emapper.py \
  --annotate_hits_table "$HITS_FILE" \
  -i "$INPUT" \
  -o "$OUT_PREFIX" \
  --data_dir "$DATA_DIR" \
  -m no_search \
  --cpu "$THREADS" \
  --no_file_comments \
  --override

echo "  Annotation done."
# emapper with -m no_search produces .emapper.annotations, not .tsv or .emapper.seed_orthologs
# Create the expected output files for snakemake
cp "${OUT_PREFIX}.emapper.annotations" "${OUT_PREFIX}.tsv"
touch "${OUT_PREFIX}.emapper.seed_orthologs"
ls -lh "${OUT_PREFIX}"*
