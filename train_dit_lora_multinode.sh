#!/usr/bin/env bash
# Launch MiniMax-H3 Ref2VA DiT LoRA training on the LPAI multi-node runtime.
#
# The platform provides NODE_NUM, RANK, GPU_NUM, MASTER_ADDR, and MASTER_PORT.
# Run this script once on every node with the same CACHE_DIR and OUTPUT_DIR.
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd -P)"
cd "${REPO_ROOT}"
export PYTHONPATH="${REPO_ROOT}${PYTHONPATH:+:${PYTHONPATH}}"

: "${NODE_NUM:?NODE_NUM is required from the server}"
: "${RANK:?RANK is required from the server}"
: "${GPU_NUM:?GPU_NUM is required from the server}"
: "${MASTER_ADDR:?MASTER_ADDR is required from the server}"
: "${MASTER_PORT:?MASTER_PORT is required from the server}"
: "${CACHE_DIR:?Set CACHE_DIR to the frozen cache directory created by train_dit_lora.py --prepare-cache}"

OUTPUT_DIR="${OUTPUT_DIR:-${REPO_ROOT}/runs/worldarena_lora_multinode}"
MODEL_PATH="${MODEL_PATH:-/lpai/models/MiniMaxAI__MiniMax-H3/26-08-03-0635}"
PROMPT_BUILD_MODE="${PROMPT_BUILD_MODE:-raw}"

[[ "${NODE_NUM}" =~ ^[1-9][0-9]*$ ]] || { echo "NODE_NUM must be a positive integer: ${NODE_NUM}" >&2; exit 2; }
[[ "${RANK}" =~ ^[0-9]+$ ]] || { echo "RANK must be a non-negative integer: ${RANK}" >&2; exit 2; }
[[ "${GPU_NUM}" =~ ^[1-9][0-9]*$ ]] || { echo "GPU_NUM must be a positive integer: ${GPU_NUM}" >&2; exit 2; }
[[ "${MASTER_PORT}" =~ ^[1-9][0-9]*$ && "${MASTER_PORT}" -le 65535 ]] || {
  echo "MASTER_PORT must be an integer from 1 to 65535: ${MASTER_PORT}" >&2
  exit 2
}
(( RANK < NODE_NUM )) || { echo "RANK=${RANK} must be smaller than NODE_NUM=${NODE_NUM}" >&2; exit 2; }
[[ -d "${CACHE_DIR}" ]] || { echo "Frozen cache directory does not exist: ${CACHE_DIR}" >&2; exit 2; }
[[ -d "${MODEL_PATH}/transformer_ref" ]] || { echo "Missing Ref2VA transformer: ${MODEL_PATH}/transformer_ref" >&2; exit 2; }
[[ "${PROMPT_BUILD_MODE}" == "raw" || "${PROMPT_BUILD_MODE}" == "h3_ir" ]] || { echo "PROMPT_BUILD_MODE must be raw or h3_ir" >&2; exit 2; }
command -v torchrun >/dev/null || { echo "Missing required command: torchrun" >&2; exit 2; }

distributed_args=(
  "--nnodes=${NODE_NUM}"
  "--node_rank=${RANK}"
  "--nproc_per_node=${GPU_NUM}"
  "--master_addr=${MASTER_ADDR}"
  "--master_port=${MASTER_PORT}"
)

echo "Starting MiniMax-H3 LoRA DDP training"
echo "  node rank: ${RANK}/${NODE_NUM}"
echo "  PPUs per node: ${GPU_NUM}"
echo "  rendezvous: ${MASTER_ADDR}:${MASTER_PORT}"
echo "  cache: ${CACHE_DIR}"
echo "  output: ${OUTPUT_DIR}"
echo "  model: ${MODEL_PATH}"
echo "  torchrun: ${distributed_args[*]}"

exec torchrun "${distributed_args[@]}" "${REPO_ROOT}/train_dit_lora_ddp.py" \
  --train \
  --cache-dir "${CACHE_DIR}" \
  --output-dir "${OUTPUT_DIR}" \
  --model-path "${MODEL_PATH}" \
  --prompt-build-mode "${PROMPT_BUILD_MODE}" \
  "$@"
