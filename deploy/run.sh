#!/usr/bin/env bash
set -euo pipefail

# Preserve Runpod base SSH & web terminal services when present
if [ -x /start.sh ]; then
  /start.sh &
fi

export HF_HOME="${HF_HOME:-/workspace/hf_cache}"
export HF_HUB_ENABLE_HF_TRANSFER="${HF_HUB_ENABLE_HF_TRANSFER:-1}"
mkdir -p "${HF_HOME}"

MODEL="${GREENAI_BASE_MODEL:-meta-llama/Llama-3.3-70B-Instruct}"
BITS="${GREENAI_BITS:-4}"
MAX_CACHE_LEN="${GREENAI_MAX_CACHE_LEN:-4096}"
PORT="${PORT:-8000}"

ARGS=(
  --model "${MODEL}"
  --bits "${BITS}"
  --fuse
  --max-cache-len "${MAX_CACHE_LEN}"
  --cache-dir "${HF_HOME}"
  --host 0.0.0.0
  --port "${PORT}"
)

if [ "${GREENAI_CUDAGRAPH:-1}" != "0" ]; then
  ARGS+=(--cudagraph)
fi

if [ -n "${DIHEDRAL_PACKED_DIR:-}" ]; then
  ARGS+=(--packed-dir "${DIHEDRAL_PACKED_DIR}")
elif [ -n "${DIHEDRAL_PACKED_REPO:-}" ]; then
  ARGS+=(--packed-repo "${DIHEDRAL_PACKED_REPO}")
fi

if [ -n "${GREENAI_KV_BITS:-}" ]; then
  ARGS+=(--kv-bits "${GREENAI_KV_BITS}")
fi

echo "[greenai-pod] Starting Dihedral-E8 server (model=${MODEL}, bits=${BITS}, port=${PORT})..."
exec python3 -u /opt/dihedral-llm/scripts/dihedral_serve.py "${ARGS[@]}"
