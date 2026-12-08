#!/bin/bash
set -e
# ================= Configuration =================
MODEL="${MODEL:-AR}"
MEM_VERSION="${MEM_VERSION:-1}"
MODEL_VERSION="${MODEL_VERSION:-v2}"
RATIO="${RATIO:-0.1}"
DATASET="${DATASET:-Ped2}"
PYTHON_BIN="${PYTHON_BIN:-python}"



echo "--------------------------------------------------"
echo "Starting the processing pipeline..."
echo "Model: $MODEL"
echo "Memory version: $MEM_VERSION"
echo "Model version: $MODEL_VERSION"
echo "📍 Dataset: $DATASET"


echo "--------------------------------------------------"

# --- Step 1: Generate memory ---
PEER_VAD_SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
cd "$PEER_VAD_SCRIPT_DIR"


echo "[Step 1] Running generate_ar_based_mem.py..."
"$PYTHON_BIN" generate_ar_based_mem.py \
    --model "$MODEL" \
    --mem_version "$MEM_VERSION" \
    --ratio "$RATIO" \
    --dataset "$DATASET"

echo "Step 1 complete."



# --- Step 2: Run the benchmark ---
# Reuse the memory version configured above.
echo "[Step 2] Running run.py ..."
"$PYTHON_BIN" run.py \
    --benchmark "$MODEL" \
    --version "$MODEL_VERSION" \
    --clean_mode emr_new_2 \
    --mem_version "$MEM_VERSION" \
    --dataset "$DATASET"

echo "--------------------------------------------------"
echo "All pipeline stages completed."
