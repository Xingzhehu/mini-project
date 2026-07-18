#!/usr/bin/env bash
# TCOD reproduction: model/data setup and the two curriculum-distillation runs.
set -Eeuo pipefail

ROOT="/data3/zlh/huchenhao/codes/taska"
TCOD_ROOT="/data3/zlh/huchenhao/TCOD"
ENV_PREFIX="/data3/edagroup/tcod/env"
STUDENT_BASE_MODEL="${STUDENT_BASE_MODEL:-/data3/dlx/models/my_downloads/Qwen3-4B-Instruct}"
TEACHER_MODEL="${TEACHER_MODEL:-/data3/zlh/huchenhao/models/Qwen3-30B-A3B-Instruct-2507}"
ALFWORLD_ROOT="${ALFWORLD_ROOT:-$ROOT/alfworld}"
RUN_ID="${RUN_ID:-qwen3_30b_to_4b_$(date +%Y%m%d_%H%M%S)}"
RUN_DIR="$ROOT/outputs/runs/$RUN_ID"
OUTPUT_ROOT="$RUN_DIR/checkpoints"
ALFWORLD_DATA_DIR="$ROOT/data/alfworld"
CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0,1,2,3}"
REQUIRED_GPUS="${REQUIRED_GPUS:-4}"
RAY_PORT="${RAY_PORT:-6397}"
RAY_ADDRESS="${RAY_ADDRESS:-127.0.0.1:${RAY_PORT}}"
RAY_DASHBOARD_PORT="${RAY_DASHBOARD_PORT:-8266}"
# Ray embeds this directory in Unix-domain socket paths (107-char limit), so
# it must remain short even when RUN_ID is descriptive.
RAY_TMPDIR="${RAY_TMPDIR:-/dev/shm/r3}"
# With WAIT_FOR_IDLE_GPUS=1 the launcher selects the requested number of physical GPUs
# whose occupied memory is below GPU_IDLE_THRESHOLD_MIB, then starts only when
# all four are available.  This is orchestration only; it does not alter any
# TCOD model, workflow, prompt, parser, or training hyperparameter.
WAIT_FOR_IDLE_GPUS="${WAIT_FOR_IDLE_GPUS:-0}"
GPU_IDLE_THRESHOLD_MIB="${GPU_IDLE_THRESHOLD_MIB:-1024}"
GPU_POLL_SECONDS="${GPU_POLL_SECONDS:-30}"
STARTED_RAY=0

export ROOT TCOD_ROOT ENV_PREFIX STUDENT_BASE_MODEL TEACHER_MODEL ALFWORLD_ROOT RUN_ID RUN_DIR OUTPUT_ROOT ALFWORLD_DATA_DIR CUDA_VISIBLE_DEVICES RAY_ADDRESS RAY_DASHBOARD_PORT RAY_TMPDIR
export HF_HOME="${HF_HOME:-$ROOT/.hf_cache}"
# The server's TLS proxy intermittently rejects Hugging Face Xet transfers;
# use the normal resumable HTTP backend instead.
export HF_HUB_DISABLE_XET=1
export TOKENIZERS_PARALLELISM=false
# Avoid allocator fragmentation during the 4B actor/ref backward pass.
export PYTORCH_CUDA_ALLOC_CONF="${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}"
# TextWorld/Fast Downward creates a temporary copy of libdownward.so for every
# environment. Keep that high-churn data off the nearly-full root filesystem.
export TMPDIR="${TMPDIR:-/dev/shm/tcod_tmp}"
export TMP="$TMPDIR"
export TEMP="$TMPDIR"
export PYTHONPATH="$ROOT:$TCOD_ROOT${PYTHONPATH:+:$PYTHONPATH}"

source /home/edagroup/miniconda3/etc/profile.d/conda.sh
conda activate "$ENV_PREFIX"
# This host prepends ~/.local/bin/site-packages.  TCOD's tested environment
# must win for Ray, TensorBoard and their compiled dependencies.
export PATH="$ENV_PREFIX/bin:$PATH"
export PYTHONNOUSERSITE=1
mkdir -p "$RUN_DIR"/{logs,buffers} "$OUTPUT_ROOT" "$TMPDIR" "$RAY_TMPDIR" "$HF_HOME"

require_file() {
  [[ -f "$1" ]] || { echo "Required file is missing: $1" >&2; exit 1; }
}

model_is_complete() {
  "$ENV_PREFIX/bin/python" - "$1" <<'PY'
import json
import sys
from pathlib import Path

root = Path(sys.argv[1])
index = root / "model.safetensors.index.json"
if not (root / "config.json").is_file() or not index.is_file():
    raise SystemExit(1)
try:
    shards = set(json.loads(index.read_text(encoding="utf-8"))["weight_map"].values())
except (KeyError, json.JSONDecodeError):
    raise SystemExit(1)
raise SystemExit(0 if shards and all((root / shard).is_file() and (root / shard).stat().st_size > 0 for shard in shards) else 1)
PY
}

ensure_models() {
  model_is_complete "$STUDENT_BASE_MODEL" || { echo "Student model is incomplete: $STUDENT_BASE_MODEL" >&2; exit 1; }
  if ! model_is_complete "$TEACHER_MODEL"; then
    echo "Downloading official Qwen/Qwen3-30B-A3B-Instruct-2507 to $TEACHER_MODEL"
    hf download Qwen/Qwen3-30B-A3B-Instruct-2507 --local-dir "$TEACHER_MODEL" --max-workers 4
  fi
  model_is_complete "$TEACHER_MODEL" || { echo "Teacher model download is incomplete: $TEACHER_MODEL" >&2; exit 1; }
}

ensure_alfworld_data() {
  # The upstream utility downloads several archives; retry transient GitHub TLS
  # failures and verify the actual TextWorld game files rather than just a directory.
  local attempt
  for attempt in 1 2 3; do
    if find "$ALFWORLD_ROOT/json_2.1.1" -name game.tw-pddl -print -quit 2>/dev/null | grep -q .; then
      break
    fi
    echo "Downloading ALFWorld games to $ALFWORLD_ROOT (attempt $attempt/3)"
    alfworld-download --data-dir "$ALFWORLD_ROOT" && break
  done
  find "$ALFWORLD_ROOT/json_2.1.1" -name game.tw-pddl -print -quit 2>/dev/null | grep -q . || {
    echo "ALFWorld TextWorld game files are still missing after retries." >&2
    exit 1
  }
  "$ENV_PREFIX/bin/python" "$ROOT/scripts/prepare_alfworld_data.py" \
    --source "$TCOD_ROOT/TCOD_examples/alfworld/alfworld_data" \
    --alfworld-root "$ALFWORLD_ROOT" --output "$ALFWORLD_DATA_DIR"
}

select_idle_gpus() {
  local candidates
  candidates=$(nvidia-smi --query-gpu=index,memory.used --format=csv,noheader,nounits |
    awk -F, -v threshold="$GPU_IDLE_THRESHOLD_MIB" '$2 + 0 < threshold {gsub(/ /, "", $1); print $1}' |
    head -n "$REQUIRED_GPUS" | paste -sd, -)
  [[ $(tr ',' '\n' <<<"$candidates" | sed '/^$/d' | wc -l) -eq "$REQUIRED_GPUS" ]] || return 1
  CUDA_VISIBLE_DEVICES="$candidates"
  export CUDA_VISIBLE_DEVICES
  return 0
}

require_idle_visible_gpus() {
  local gpu used
  IFS=, read -r -a selected_gpus <<<"$CUDA_VISIBLE_DEVICES"
  [[ ${#selected_gpus[@]} -eq "$REQUIRED_GPUS" ]] || {
    echo "Exactly $REQUIRED_GPUS GPUs are required; got CUDA_VISIBLE_DEVICES=$CUDA_VISIBLE_DEVICES" >&2
    exit 1
  }
  for gpu in "${selected_gpus[@]}"; do
    used=$(nvidia-smi --id="$gpu" --query-gpu=memory.used --format=csv,noheader,nounits | tr -dc '0-9')
    if [[ -z "$used" || "$used" -ge "$GPU_IDLE_THRESHOLD_MIB" ]]; then
      echo "GPU $gpu is not idle (${used:-unknown} MiB used; threshold ${GPU_IDLE_THRESHOLD_MIB} MiB)." >&2
      exit 1
    fi
  done
}

wait_for_idle_gpus_if_requested() {
  [[ "$WAIT_FOR_IDLE_GPUS" == 1 ]] || return 0
  until select_idle_gpus; do
    echo "[$(date --iso-8601=seconds)] Waiting for $REQUIRED_GPUS idle GPUs (threshold ${GPU_IDLE_THRESHOLD_MIB} MiB)."
    sleep "$GPU_POLL_SECONDS"
  done
  echo "[$(date --iso-8601=seconds)] Selected idle GPUs: $CUDA_VISIBLE_DEVICES"
}

start_ray() {
  if timeout 5 ray status --address="$RAY_ADDRESS" >/dev/null 2>&1; then
    echo "Reusing the dedicated Ray cluster at $RAY_ADDRESS."
  else
    echo "Starting a $REQUIRED_GPUS-GPU Ray cluster at $RAY_ADDRESS with CUDA_VISIBLE_DEVICES=$CUDA_VISIBLE_DEVICES"
    ray start --head --port "$RAY_PORT" --temp-dir "$RAY_TMPDIR" --disable-usage-stats --dashboard-host 127.0.0.1 --dashboard-port "$RAY_DASHBOARD_PORT"
    STARTED_RAY=1
  fi
}

run_logged() {
  local label=$1
  local config=$2
  local status
  echo "[$(date --iso-8601=seconds)] $label"
  set +e
  trinity run --config "$config" 2>&1 | tee "$RUN_DIR/logs/${label}.log"
  status=${PIPESTATUS[0]}
  set -e
  if [[ "$status" -ne 0 ]] || rg -q 'torch\.OutOfMemoryError|CUDA out of memory|No space left on device|ERROR .*\[launcher\.py:(37|135)\] (Benchmark failed|Explorer or Trainer failed)' "$RUN_DIR/logs/${label}.log"; then
    echo "$label failed; aborting the pipeline rather than treating an invalid run as a result." >&2
    return 1
  fi
}

ensure_models
ensure_alfworld_data
wait_for_idle_gpus_if_requested
require_idle_visible_gpus
start_ray

# OPD is deliberately omitted: use the already-saved global_step_217 checkpoint
# only as an artifact, and run the two curriculum methods from the base student.
for method in tcod_b2f tcod_f2b; do
  run_logged "$method" "$ROOT/configs/${method}.yaml"
done

echo "Completed run: $RUN_DIR"
