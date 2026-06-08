#!/usr/bin/env bash
# Run train_HIDISC.py on AID, NWPU, and RSSDIVCS sequentially (one after another).
#
# Background (default) — survives terminal close:
#   bash scripts/run_train_HIDISC.sh
#   GPU=0 bash scripts/run_train_HIDISC.sh
#
# Foreground (see output in terminal):
#   bash scripts/run_train_HIDISC.sh --foreground
#
# Optional env overrides:
#   GPU=0 EPOCHS=200 C=0.05 PROP_TRAIN_LABELS=0.8 bash scripts/run_train_HIDISC.sh
#
# Logs:
#   logs/nohup_hidisc_all_<timestamp>.log   (master)
#   logs/hidisc_<dataset>_*.txt             (per dataset)

set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$REPO_ROOT"

# Re-launch under nohup unless already in background worker or --foreground passed
FOREGROUND=0
for arg in "$@"; do
  if [[ "$arg" == "--foreground" || "$arg" == "-f" ]]; then
    FOREGROUND=1
  fi
done

if [[ "${HIDISC_BG:-}" != "1" && "$FOREGROUND" -eq 0 ]]; then
  mkdir -p logs
  STAMP="$(date +%Y%m%d_%H%M%S)"
  MASTER_LOG="logs/nohup_hidisc_all_${STAMP}.log"
  echo "Launching HIDISC training in background (nohup)..."
  echo "  Master log: ${MASTER_LOG}"
  nohup env HIDISC_BG=1 bash "$0" --foreground "$@" > "$MASTER_LOG" 2>&1 &
  echo "  PID: $!"
  echo "  Tail: tail -f ${MASTER_LOG}"
  exit 0
fi

# Defaults (match scripts/train_HIDISC.cmd where applicable)
GPU="${GPU:-${CUDA_VISIBLE_DEVICES:-1}}"
export CUDA_VISIBLE_DEVICES="$GPU"
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-4}"
export MKL_NUM_THREADS="${MKL_NUM_THREADS:-4}"

DINO="${DINO:-v1}"
EPOCHS="${EPOCHS:-200}"
BATCH_SIZE="${BATCH_SIZE:-128}"
NUM_WORKERS="${NUM_WORKERS:-16}"
LR="${LR:-0.1}"
C="${C:-0.05}"
CR="${CR:-2.3}"
HMW="${HMW:-1.0}"
PROP_TRAIN_LABELS="${PROP_TRAIN_LABELS:-0.8}"
SEED="${SEED:-0}"
TEST_SPLIT="${TEST_SPLIT:-0.2}"

DATASETS=(aid) # nwpu rssdivcs)

mkdir -p logs

run_one() {
  local dataset="$1"
  local log_file="logs/hidisc_dino${DINO}_${dataset}_c${C}_cr${CR}_hmw${HMW}.txt"

  echo "============================================================"
  echo "Starting HIDISC | dataset=${dataset} | GPU=${GPU} | log=${log_file}"
  echo "============================================================"
  date

  python -m train.train_HIDISC \
    --dataset_name "$dataset" \
    --batch_size "$BATCH_SIZE" \
    --grad_from_block 11 \
    --epochs "$EPOCHS" \
    --base_model vit_dino \
    --num_workers "$NUM_WORKERS" \
    --use_ssb_splits False \
    --sup_con_weight 0.35 \
    --weight_decay 5e-5 \
    --contrast_unlabel_only False \
    --transform imagenet \
    --lr "$LR" \
    --c "$C" \
    --cr "$CR" \
    --hyper_max_weight "$HMW" \
    --hyper_start_epoch 0 \
    --hyper_end_epoch "$EPOCHS" \
    --eval_funcs v2 \
    --prop_train_labels "$PROP_TRAIN_LABELS" \
    --test_split "$TEST_SPLIT" \
    --seed "$SEED" \
    --dino "$DINO" \
    >> "$log_file" 2>&1

  echo "Finished ${dataset} -> ${log_file}"
  date
  echo ""
}

echo "HypCD root: ${REPO_ROOT}"
echo "Datasets: ${DATASETS[*]}"
echo "DINO=${DINO} epochs=${EPOCHS} c=${C} prop_train_labels=${PROP_TRAIN_LABELS}"
echo "PID=$$ GPU=${GPU}"
echo ""

for ds in "${DATASETS[@]}"; do
  run_one "$ds"
done

echo "All runs completed: ${DATASETS[*]}"
