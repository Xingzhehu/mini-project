#!/usr/bin/env bash
# Evaluate F2B-250 and OPD-217 checkpoints on all ALFWorld valid_unseen tasks.
set -Eeuo pipefail

ROOT="/data3/zlh/huchenhao/codes/taska"
TCOD_ROOT="/data3/zlh/huchenhao/TCOD"
ENV_PREFIX="/data3/edagroup/tcod/env"

F2B_MODEL="${F2B_MODEL:-$ROOT/outputs/runs/tcod_alfworld_b2f_f2b_20260717_230558/checkpoints/ALFWORLD_TCOD_QWEN3/tcod_f2b/global_step_250/actor/huggingface}"
OPD_MODEL="${OPD_MODEL:-$ROOT/outputs/runs/tcod_alfworld_4gpu_fsdp2offload_20260716_121416/checkpoints/ALFWORLD_TCOD_QWEN3/opd/global_step_217/actor/huggingface}"

EVAL_ROOT="${EVAL_ROOT:-$ROOT/outputs/evals/alfworld_unseen_$(date +%Y%m%d_%H%M%S)}"
CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-1,2}"
RAY_PORT="${RAY_PORT:-6411}"
RAY_ADDRESS="${RAY_ADDRESS:-127.0.0.1:$RAY_PORT}"
RAY_DASHBOARD_PORT="${RAY_DASHBOARD_PORT:-8278}"
RAY_TMPDIR="${RAY_TMPDIR:-/dev/shm/tcod_eval_unseen}"
TMPDIR="${TMPDIR:-/dev/shm/tcod_eval_unseen}"

IFS=',' read -r -a GPU_IDS <<<"$CUDA_VISIBLE_DEVICES"
if [[ ${#GPU_IDS[@]} -ne 2 ]]; then
  echo "Exactly two visible GPUs are required; got CUDA_VISIBLE_DEVICES=$CUDA_VISIBLE_DEVICES" >&2
  exit 1
fi

for model in "$F2B_MODEL" "$OPD_MODEL"; do
  [[ -f "$model/config.json" && -f "$model/model.safetensors.index.json" ]] || {
    echo "Incomplete HuggingFace checkpoint: $model" >&2
    exit 1
  }
done

source /home/edagroup/miniconda3/etc/profile.d/conda.sh
conda activate "$ENV_PREFIX"
export PATH="$ENV_PREFIX/bin:$PATH"
export PYTHONNOUSERSITE=1
export PYTHONPATH="$ROOT:$TCOD_ROOT${PYTHONPATH:+:$PYTHONPATH}"
export TOKENIZERS_PARALLELISM=false
export CUDA_VISIBLE_DEVICES RAY_ADDRESS RAY_TMPDIR TMPDIR
export TMP="$TMPDIR"
export TEMP="$TMPDIR"
export ALFWORLD_DATA_DIR="$ROOT/data/alfworld"
export OUTPUT_ROOT="$EVAL_ROOT"

mkdir -p "$EVAL_ROOT/logs" "$TMPDIR" "$RAY_TMPDIR"

if ! ray status --address="$RAY_ADDRESS" >/dev/null 2>&1; then
  ray start --head --port "$RAY_PORT" --temp-dir "$RAY_TMPDIR" \
    --disable-usage-stats --dashboard-host 127.0.0.1 --dashboard-port "$RAY_DASHBOARD_PORT"
fi

run_eval() {
  local name=$1
  local model=$2
  EVAL_NAME="$name" STUDENT_MODEL="$model" \
    trinity run --config "$ROOT/configs/student_eval_unseen.yaml" 2>&1 | tee "$EVAL_ROOT/logs/$name.log"
}

run_eval f2b_250_unseen "$F2B_MODEL" &
pid_f2b=$!
run_eval opd_217_unseen "$OPD_MODEL" &
pid_opd=$!
wait "$pid_f2b"
wait "$pid_opd"
