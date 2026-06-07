#!/bin/bash
# Wrapper: eggNOG annotation with two modes
# Usage:
#   Diamond mode:  run_eggnog.sh diamond <input.faa> <output_prefix> <data_dir> <threads> [block_size]
#   HMM mode:      run_eggnog.sh hmm     <input.faa> <output_prefix> <data_dir> <threads>
set -euo pipefail

MODE="${1:-diamond}"
INPUT="$2"
OUT_PREFIX="$3"
DATA_DIR="$4"
THREADS="${5:-4}"
BLOCK_SIZE="${6:-1.0}"
OUT_DIR=$(dirname "$OUT_PREFIX")
mkdir -p "$OUT_DIR"

case "$MODE" in
  diamond)
    echo "========================================="
    echo "  eggNOG Diamond mode"
    echo "========================================="

    HITS_FILE="${OUT_PREFIX}.emapper.hits"

    # Step 1: Diamond blastp
    echo "[1/2] Running Diamond blastp (more-sensitive, block-size=$BLOCK_SIZE)..."
    diamond blastp \
      -d "${DATA_DIR}/eggnog_proteins.dmnd" \
      -q "$INPUT" \
      --threads "$THREADS" \
      --more-sensitive \
      -e 0.001 \
      -k 3 \
      --block-size "$BLOCK_SIZE" \
      --tmpdir /tmp \
      --outfmt 6 qseqid sseqid evalue bitscore qstart qend sstart send pident qcovhsp scovhsp \
      -o "$HITS_FILE"

    echo "  Diamond done. $(wc -l < "$HITS_FILE") hits."

    # Step 2: emapper annotation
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

    # emapper with -m no_search produces .emapper.annotations
    cp "${OUT_PREFIX}.emapper.annotations" "${OUT_PREFIX}.tsv"
    touch "${OUT_PREFIX}.emapper.seed_orthologs"
    ;;

  hmm)
    echo "========================================="
    echo "  eggNOG HMM mode (HMMER)"
    echo "========================================="

    # HMMER 模式: -d 只需传数据库名 (如 Bacteria), emapper内部自动拼路径
    # 数据库名来自 hmmer/ 子目录名, 可通过环境变量 EGGNOG_HMM_DB 覆盖
    HMM_DB="${EGGNOG_HMM_DB:-Bacteria}"
    echo "[1/1] Running eggNOG-mapper with HMMER (db=$HMM_DB)..."
    emapper.py \
      -i "$INPUT" \
      -o "$OUT_PREFIX" \
      --data_dir "$DATA_DIR" \
      -m hmmer \
      -d "$HMM_DB" \
      --cpu "$THREADS" \
      --no_file_comments \
      --override

    # emapper with -m hmmer produces .emapper.annotations
    cp "${OUT_PREFIX}.emapper.annotations" "${OUT_PREFIX}.tsv"
    touch "${OUT_PREFIX}.emapper.seed_orthologs"
    ;;

  *)
    echo "Error: unknown mode '$MODE'. Use 'diamond' or 'hmm'."
    exit 1
    ;;
esac

echo "  Annotation done."
ls -lh "${OUT_PREFIX}"*
