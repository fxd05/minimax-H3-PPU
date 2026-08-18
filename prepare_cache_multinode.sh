#!/usr/bin/env bash
# Prepare MiniMax-H3 LoRA cache with one isolated two-PPU worker per pair.
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd -P)"
cd "${REPO_ROOT}"
export PYTHONPATH="${REPO_ROOT}${PYTHONPATH:+:${PYTHONPATH}}"

: "${NODE_NUM:?NODE_NUM is required from the server}"
: "${RANK:?RANK is required from the server}"
: "${GPU_NUM:?GPU_NUM is required from the server}"
: "${MANIFEST:?Set MANIFEST to the JSONL training manifest}"
: "${CACHE_DIR:?Set CACHE_DIR to the shared cache output directory}"

MODEL_PATH="${MODEL_PATH:-/lpai/models/MiniMaxAI__MiniMax-H3/26-08-03-0635}"
HEIGHT="${HEIGHT:-480}"
WIDTH="${WIDTH:-640}"
FRAMES="${FRAMES:-124}"
CACHE_WORKERS_PER_NODE="${CACHE_WORKERS_PER_NODE:-$(( GPU_NUM / 2 ))}"
CACHE_DTYPE="${CACHE_DTYPE:-bf16}"
TEXT_DEVICE_MAP="${TEXT_DEVICE_MAP:-auto}"
PROMPT_BUILD_MODE="${PROMPT_BUILD_MODE:-raw}"

[[ "${NODE_NUM}" =~ ^[1-9][0-9]*$ ]] || { echo "NODE_NUM must be a positive integer" >&2; exit 2; }
[[ "${RANK}" =~ ^[0-9]+$ && "${RANK}" -lt "${NODE_NUM}" ]] || { echo "RANK must be in [0, NODE_NUM)" >&2; exit 2; }
[[ "${GPU_NUM}" =~ ^[1-9][0-9]*$ ]] || { echo "GPU_NUM must be a positive integer" >&2; exit 2; }
(( GPU_NUM % 2 == 0 )) || { echo "GPU_NUM must be even for two-PPU cache workers" >&2; exit 2; }
[[ "${CACHE_WORKERS_PER_NODE}" =~ ^[1-9][0-9]*$ ]] || { echo "CACHE_WORKERS_PER_NODE must be a positive integer" >&2; exit 2; }
(( CACHE_WORKERS_PER_NODE * 2 <= GPU_NUM )) || { echo "CACHE_WORKERS_PER_NODE=${CACHE_WORKERS_PER_NODE} exceeds ${GPU_NUM}/2 available PPU pairs" >&2; exit 2; }
[[ "${TEXT_DEVICE_MAP}" == "auto" ]] || { echo "TEXT_DEVICE_MAP must be auto for isolated two-PPU cache workers" >&2; exit 2; }
[[ "${PROMPT_BUILD_MODE}" == "raw" || "${PROMPT_BUILD_MODE}" == "h3_ir" ]] || { echo "PROMPT_BUILD_MODE must be raw or h3_ir" >&2; exit 2; }
[[ -f "${MANIFEST}" ]] || { echo "Missing manifest: ${MANIFEST}" >&2; exit 2; }
[[ -d "${MODEL_PATH}/transformer_ref" ]] || { echo "Missing Ref2VA transformer: ${MODEL_PATH}/transformer_ref" >&2; exit 2; }

mkdir -p "${CACHE_DIR}"
CACHE_WORLD_SIZE=$(( NODE_NUM * CACHE_WORKERS_PER_NODE ))
pids=()

for (( local_worker = 0; local_worker < CACHE_WORKERS_PER_NODE; local_worker++ )); do
  first_ppu=$(( local_worker * 2 ))
  second_ppu=$(( first_ppu + 1 ))
  cache_rank=$(( RANK * CACHE_WORKERS_PER_NODE + local_worker ))
  worker_log="${CACHE_DIR}/cache-worker-${cache_rank}.log"

  echo "Starting cache worker ${cache_rank}/${CACHE_WORLD_SIZE} on PPUs ${first_ppu},${second_ppu}"
  (
    export CUDA_VISIBLE_DEVICES="${first_ppu},${second_ppu}"
    unset LOCAL_RANK RANK WORLD_SIZE MASTER_ADDR MASTER_PORT
    exec python "${REPO_ROOT}/train_dit_lora.py" \
      --prepare-cache \
      --manifest "${MANIFEST}" \
      --cache-dir "${CACHE_DIR}" \
      --model-path "${MODEL_PATH}" \
      --height "${HEIGHT}" \
      --width "${WIDTH}" \
      --frames "${FRAMES}" \
      --device cuda:0 \
      --text-device-map auto \
      --cache-shard-rank "${cache_rank}" \
      --cache-shard-world-size "${CACHE_WORLD_SIZE}" \
      --cache-dtype "${CACHE_DTYPE}" \
      --prompt-build-mode "${PROMPT_BUILD_MODE}"
  ) >"${worker_log}" 2>&1 &
  pids+=("$!")
done

status=0
for pid in "${pids[@]}"; do
  wait "${pid}" || status=1
done
exit "${status}"
