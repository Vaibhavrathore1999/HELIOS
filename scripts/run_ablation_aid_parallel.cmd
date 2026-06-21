#!/bin/bash

# Launch all 8 AID method ablations across free GPUs in 3 batches.
# Skips cuda:2 by default (often used for other training).
#
# Usage:
#   bash scripts/run_ablation_aid_parallel.cmd
#   bash scripts/run_ablation_aid_parallel.cmd cuda:0 cuda:1 cuda:3
#
# Batch 1 starts immediately in background; batches 2-3 wait for the prior batch to finish.

set -euo pipefail

GPUS=("${@:-cuda:0 cuda:1 cuda:3}")
if [[ $# -eq 0 ]]; then
    GPUS=(cuda:0 cuda:1 cuda:3)
fi

VARIANTS=(baseline busemann evidential adaptive busemann_evidential busemann_adaptive evidential_adaptive full)
EXTRA_FLAGS=(--gpu_clustering False)
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
mkdir -p logs

run_batch() {
    local -a batch_variants=("$@")
    local -a pids=()
    local i=0

    for v in "${batch_variants[@]}"; do
        local gpu="${GPUS[$((i % ${#GPUS[@]}))]}"
        echo ">>> Launching $v on aid ($gpu)"
        nohup bash "${SCRIPT_DIR}/ablation.cmd" "$v" aid "$gpu" "${EXTRA_FLAGS[@]}" \
            > "logs/nohup_ablation_${v}_aid.log" 2>&1 &
        pids+=($!)
        i=$((i + 1))
        sleep 3
    done

    echo ">>> Waiting for batch: ${batch_variants[*]}"
    for pid in "${pids[@]}"; do
        wait "$pid"
    done
    echo ">>> Batch done."
}

echo "=== AID ablation plan: ${#VARIANTS[@]} variants on GPUs: ${GPUS[*]} ==="
echo "=== Extra flags: ${EXTRA_FLAGS[*]} ==="

# 3 variants per batch -> 3 batches total (3 + 3 + 2)
run_batch "${VARIANTS[@]:0:3}"
run_batch "${VARIANTS[@]:3:3}"
run_batch "${VARIANTS[@]:6:2}"

echo "=== All AID method ablations complete ==="
