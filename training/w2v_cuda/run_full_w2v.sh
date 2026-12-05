#!/usr/bin/env bash
set -euo pipefail

exec 9>/tmp/w2v_cuda.lock
if ! flock -n 9; then
  echo "Another w2v_cuda run is already in progress."
  exit 0
fi

WORK_DIR="${WORK_DIR:-./work_w2v}"
W2V_BIN="${W2V_BIN:-$WORK_DIR/w2v_cuda}"
VOCAB="${VOCAB:?Set VOCAB to path of fixed_vocab.txt}"
INPUT_DIR="${INPUT_DIR:?Set INPUT_DIR to directory containing sample_block_*.txt.gz}"
OUT_DIR="${OUT_DIR:?Set OUT_DIR to output directory for vectors.tsv}"
PYTHON_BIN="${PYTHON_BIN:-python3}"
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

LOCAL_OUT="$WORK_DIR/vectors_256d_fw2.tsv"
LOCAL_CTX="$WORK_DIR/vectors_out_256d_fw2.tsv"
FINAL_OUT="$OUT_DIR/vectors.tsv"
FINAL_CTX="$OUT_DIR/vectors_out.tsv"
STATE_FILE="$WORK_DIR/last_trained_count.txt"

mkdir -p "$WORK_DIR" "$OUT_DIR"

mapfile -t BLOCKS < <(ls -1 "$INPUT_DIR"/sample_block_*.txt.gz 2>/dev/null | sort)
N_BLOCKS=${#BLOCKS[@]}
if [ "$N_BLOCKS" -eq 0 ]; then
  echo "No sample_block_*.txt.gz files found yet."
  exit 0
fi
LATEST_BLOCK=$(basename "${BLOCKS[$((N_BLOCKS-1))]}")

FORCE=${1:-}
LAST_COUNT=0
if [ -f "$STATE_FILE" ]; then
  LAST_COUNT=$(cat "$STATE_FILE" || echo 0)
fi

if [ "$FORCE" != "--force" ] && [ "$N_BLOCKS" -le "$LAST_COUNT" ] && [ -f "$FINAL_OUT" ] && [ -f "$FINAL_CTX" ]; then
  echo "No new blocks (current=$N_BLOCKS, last_trained=$LAST_COUNT, latest=$LATEST_BLOCK). Skipping."
  exit 0
fi

echo "=== $(date -Iseconds) Training on $N_BLOCKS blocks (latest=$LATEST_BLOCK) ==="
"$W2V_BIN" \
  --vocab "$VOCAB" \
  --input "$INPUT_DIR" \
  --max-files "$N_BLOCKS" \
  --out "$LOCAL_OUT.part" \
  --out-ctx "$LOCAL_CTX.part" \
  --window 5 \
  --min-count 3 \
  --negative 5 \
  --ns-exponent 0.75 \
  --sample 0.001 \
  --alpha 0.025 \
  --min-alpha 0.0001 \
  --epochs 1 \
  --threads 12 \
  --gpu 0 \
  --seed 1

mv -f "$LOCAL_OUT.part" "$LOCAL_OUT"
mv -f "$LOCAL_CTX.part" "$LOCAL_CTX"

echo "[2/3] Verifying $LOCAL_OUT and $LOCAL_CTX..."
V_IN=$("$PYTHON_BIN" "$SCRIPT_DIR/verify_vectors.py" \
  --vectors "$LOCAL_OUT" \
  --vocab "$VOCAB" \
  --dim 256)
echo "$V_IN"

V_OUT=$("$PYTHON_BIN" "$SCRIPT_DIR/verify_vectors.py" \
  --vectors "$LOCAL_CTX" \
  --vocab "$VOCAB" \
  --dim 256 \
  --allow-zero)
echo "$V_OUT"

echo "[3/3] Copying to $FINAL_OUT and $FINAL_CTX..."
cp "$LOCAL_OUT" "$FINAL_OUT.part"
mv -f "$FINAL_OUT.part" "$FINAL_OUT"
cp "$LOCAL_CTX" "$FINAL_CTX.part"
mv -f "$FINAL_CTX.part" "$FINAL_CTX"

{
  echo "blocks=$N_BLOCKS"
  echo "latest=$LATEST_BLOCK"
  echo "updated_at=$(date -Iseconds)"
  echo "--- verify_in ---"
  echo "$V_IN"
  echo "--- verify_out ---"
  echo "$V_OUT"
} > "$OUT_DIR/meta.txt.part"
mv -f "$OUT_DIR/meta.txt.part" "$OUT_DIR/meta.txt"

echo "$N_BLOCKS" > "$STATE_FILE"
ls -lh "$FINAL_OUT" "$FINAL_CTX" "$OUT_DIR/meta.txt"
nvidia-smi --query-gpu=index,temperature.gpu,temperature.memory,power.draw --format=csv
echo "=== DONE $(date -Iseconds) ==="
