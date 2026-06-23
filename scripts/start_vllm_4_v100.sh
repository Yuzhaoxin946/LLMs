#!/usr/bin/env bash
set -euo pipefail

export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0,1,2,3}"
export VLLM_USE_V1="${VLLM_USE_V1:-0}"
export TORCHDYNAMO_DISABLE="${TORCHDYNAMO_DISABLE:-1}"
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-1}"
export NCCL_P2P_DISABLE="${NCCL_P2P_DISABLE:-0}"
export NCCL_IB_DISABLE="${NCCL_IB_DISABLE:-1}"

TENSOR_PARALLEL_SIZE="${TENSOR_PARALLEL_SIZE:-4}"
MODEL_PATH="${MODEL_PATH:-/mnt/data1/yuzhaoxin/plms/Qwen3-8B}"
SERVED_MODEL_NAME="${SERVED_MODEL_NAME:-Qwen3-8B}"
PORT="${PORT:-8381}"
ENABLE_REASONING="${ENABLE_REASONING:-1}"
REASONING_PARSER="${REASONING_PARSER:-deepseek_r1}"
GPU_MEMORY_UTILIZATION="${GPU_MEMORY_UTILIZATION:-0.90}"
MAX_MODEL_LEN="${MAX_MODEL_LEN:-8192}"
MAX_NUM_SEQS="${MAX_NUM_SEQS:-8}"
ENFORCE_EAGER="${ENFORCE_EAGER:-0}"
CONDA_ENV="${CONDA_ENV:-base}"

CONDA_ROOT="${CONDA_ROOT:-}"
if [[ -z "${CONDA_ROOT}" ]]; then
    CONDA_ROOT="$(conda info --base 2>/dev/null || true)"
fi
if [[ -z "${CONDA_ROOT}" || ! -f "${CONDA_ROOT}/etc/profile.d/conda.sh" ]]; then
    echo "ERROR: cannot find conda.sh. Set CONDA_ROOT to your conda install root." >&2
    exit 1
fi

source "${CONDA_ROOT}/etc/profile.d/conda.sh"
conda activate "${CONDA_ENV}"

IFS=',' read -r -a VISIBLE_GPU_IDS <<< "${CUDA_VISIBLE_DEVICES}"
if [[ "${#VISIBLE_GPU_IDS[@]}" -ne "${TENSOR_PARALLEL_SIZE}" ]]; then
    echo "ERROR: CUDA_VISIBLE_DEVICES has ${#VISIBLE_GPU_IDS[@]} GPUs, but TENSOR_PARALLEL_SIZE=${TENSOR_PARALLEL_SIZE}" >&2
    exit 1
fi

REASONING_ARGS=()
if [[ "${ENABLE_REASONING}" == "1" ]]; then
    REASONING_ARGS=(--enable-reasoning --reasoning-parser "${REASONING_PARSER}")
fi

EAGER_ARGS=()
if [[ "${ENFORCE_EAGER}" == "1" ]]; then
    EAGER_ARGS=(--enforce-eager)
fi

echo "Starting vLLM:"
echo "  MODEL_PATH=${MODEL_PATH}"
echo "  CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES}"
echo "  TENSOR_PARALLEL_SIZE=${TENSOR_PARALLEL_SIZE}"
echo "  GPU_MEMORY_UTILIZATION=${GPU_MEMORY_UTILIZATION}"
echo "  MAX_MODEL_LEN=${MAX_MODEL_LEN}"
echo "  MAX_NUM_SEQS=${MAX_NUM_SEQS}"
echo "  ENFORCE_EAGER=${ENFORCE_EAGER}"
echo "  ENABLE_REASONING=${ENABLE_REASONING}"
echo "  NCCL_P2P_DISABLE=${NCCL_P2P_DISABLE}"
echo "  NCCL_IB_DISABLE=${NCCL_IB_DISABLE}"

vllm serve "${MODEL_PATH}" \
    --host 0.0.0.0 \
    --port "${PORT}" \
    --served-model-name "${SERVED_MODEL_NAME}" \
    --dtype float16 \
    --tensor-parallel-size "${TENSOR_PARALLEL_SIZE}" \
    --disable-custom-all-reduce \
    --gpu-memory-utilization "${GPU_MEMORY_UTILIZATION}" \
    --max-model-len "${MAX_MODEL_LEN}" \
    --max-num-seqs "${MAX_NUM_SEQS}" \
    "${REASONING_ARGS[@]}" \
    "${EAGER_ARGS[@]}" \
    "$@"
