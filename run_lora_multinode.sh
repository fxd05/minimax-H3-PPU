#!/usr/bin/env bash
# Run distributed cache preparation followed by distributed LoRA training.
# Arguments are forwarded only to train_dit_lora_multinode.sh.
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd -P)"
cd "${REPO_ROOT}"

: "${MANIFEST:?Set MANIFEST to the JSONL training manifest}"
: "${CACHE_DIR:?Set CACHE_DIR to the shared frozen-cache directory}"
: "${OUTPUT_DIR:?Set OUTPUT_DIR to the shared training-output directory}"

SKIP_CACHE="${SKIP_CACHE:-0}"
PROMPT_BUILD_MODE="${PROMPT_BUILD_MODE:-raw}"
GPU_KEEPALIVE="${GPU_KEEPALIVE:-1}"
GPU_KEEPALIVE_MATRIX_SIZE="${GPU_KEEPALIVE_MATRIX_SIZE:-1024}"
GPU_KEEPALIVE_SLEEP_MS="${GPU_KEEPALIVE_SLEEP_MS:-1}"
train_args=()
while (( $# )); do
  case "$1" in
    --prompt-build-mode)
      (( $# >= 2 )) || { echo "--prompt-build-mode requires raw or h3_ir" >&2; exit 2; }
      PROMPT_BUILD_MODE="$2"
      shift 2
      ;;
    --prompt-build-mode=*)
      PROMPT_BUILD_MODE="${1#*=}"
      shift
      ;;
    *)
      train_args+=("$1")
      shift
      ;;
  esac
done
case "${PROMPT_BUILD_MODE}" in
  raw|h3_ir) ;;
  *) echo "--prompt-build-mode must be raw or h3_ir; got: ${PROMPT_BUILD_MODE}" >&2; exit 2 ;;
esac
export PROMPT_BUILD_MODE
case "${SKIP_CACHE}" in
  0|1) ;;
  *) echo "SKIP_CACHE must be 0 or 1; got: ${SKIP_CACHE}" >&2; exit 2 ;;
esac
case "${GPU_KEEPALIVE}" in
  0|1) ;;
  *) echo "GPU_KEEPALIVE must be 0 or 1; got: ${GPU_KEEPALIVE}" >&2; exit 2 ;;
esac
[[ "${GPU_KEEPALIVE_MATRIX_SIZE}" =~ ^[0-9]+$ ]] && (( GPU_KEEPALIVE_MATRIX_SIZE >= 64 )) || {
  echo "GPU_KEEPALIVE_MATRIX_SIZE must be an integer of at least 64" >&2
  exit 2
}
[[ "${GPU_KEEPALIVE_SLEEP_MS}" =~ ^[0-9]+([.][0-9]+)?$ ]] || {
  echo "GPU_KEEPALIVE_SLEEP_MS must be a non-negative number of milliseconds" >&2
  exit 2
}

keepalive_pids=()
stop_gpu_keepalive() {
  local pid
  for pid in "${keepalive_pids[@]}"; do
    kill "${pid}" 2>/dev/null || true
  done
  for pid in "${keepalive_pids[@]}"; do
    wait "${pid}" 2>/dev/null || true
  done
  keepalive_pids=()
}

if [[ "${SKIP_CACHE}" == "0" ]]; then
  : "${GPU_NUM:?GPU_NUM is required for stage-1 GPU keepalive}"
  [[ "${GPU_NUM}" =~ ^[1-9][0-9]*$ && $(( GPU_NUM % 2 )) -eq 0 ]] || {
    echo "GPU_NUM must be a positive even integer for stage-1 cache preparation" >&2
    exit 2
  }
  echo "=== Stage 1/2: distributed cache preparation ==="
  if [[ "${GPU_KEEPALIVE}" == "1" ]]; then
    mkdir -p "${CACHE_DIR}"
    for (( ppu = 1; ppu < GPU_NUM; ppu += 2 )); do
      keepalive_log="${CACHE_DIR}/gpu-keepalive-rank-${RANK:-unknown}-ppu-${ppu}.log"
      echo "Starting GPU keepalive on PPU ${ppu} (matrix=${GPU_KEEPALIVE_MATRIX_SIZE}, sleep=${GPU_KEEPALIVE_SLEEP_MS}ms)"
      (
        export CUDA_VISIBLE_DEVICES="${ppu}"
        exec python3 "${REPO_ROOT}/gpu_keepalive.py" \
          --device cuda:0 \
          --matrix-size "${GPU_KEEPALIVE_MATRIX_SIZE}" \
          --sleep-ms "${GPU_KEEPALIVE_SLEEP_MS}"
      ) >"${keepalive_log}" 2>&1 &
      keepalive_pids+=("$!")
    done
    trap stop_gpu_keepalive EXIT
    trap 'exit 130' INT
    trap 'exit 143' TERM
  fi
  bash "${REPO_ROOT}/prepare_cache_multinode.sh"
  stop_gpu_keepalive
  trap - EXIT INT TERM
else
  echo "=== Stage 1/2: skipped (SKIP_CACHE=1) ==="
fi

echo "=== Stage 2/2: distributed LoRA training ==="
exec bash "${REPO_ROOT}/train_dit_lora_multinode.sh" "${train_args[@]}"
