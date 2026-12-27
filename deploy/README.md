# GreenAIHosting.com — Private Runpod Serving Image (`dihedral_serve.py`)

This container packages the proprietary **Dihedral-E₈ DP4A CUDA C++ engine** (`e8p_cuda.cu`, AOT-compiled for SM 8.0 / 8.6 / 8.9 / 9.0+PTX) and the OpenAI-compatible SSE streaming server (`scripts/dihedral_serve.py`) for Runpod Secure Cloud Pods.

## What's Inside
- **Base image:** `runpod/pytorch:1.0.2-cu1281-torch280-ubuntu2404` (CUDA 12.8.1 + PyTorch 2.8)
- **Runtime location:** `/opt/dihedral-llm` & `/opt/torch_extensions` (outside `/workspace` so persistent/network volumes never hide code or compiled `.so` files)
- **Fast 70B boot (`load_packed_causal_lm`):** Builds a 0-byte `meta` skeleton, loads `e8p_{bits}b_gptq/e8p_layers.safetensors` from `DIHEDRAL_PACKED_REPO`, and fetches ONLY the ~4 GB non-linear weights (`embed_tokens`, `lm_head`, `norm`) instead of downloading 140 GB FP16 weights — caching them in `/workspace/hf_cache` for fast restarts.
- **OpenAI Endpoints on Port `8000`:**
  - `GET /health` (unauthenticated readiness + live NVML Watts + VRAM)
  - `GET /v1/models` (Bearer auth)
  - `GET /v1/metrics` (Bearer auth — cumulative tokens, NVML Watts, J/tok, kWh & CO₂ saved)
  - `POST /v1/chat/completions` & `POST /v1/completions` (Bearer auth, JSON & SSE `stream: true`)

## Build & Push (Zero Local Docker Required — GitHub Actions)
1. In GitHub (`Coolgrey6/dihedral-llm`), open **Actions → Build & Push Private Runpod Image → Run workflow**.
2. Wait ~3–4 minutes for GitHub's native `linux/amd64` runner to build, AOT-compile `e8p_cuda.cu`, and push to:
   `ghcr.io/coolgrey6/greenai-dihedral-serve:latest`
3. Verify the package visibility in GitHub Packages is **Private**.

## Connect to Runpod & GreenAIHosting.com
1. Create a classic GitHub PAT with **`read:packages`** scope only.
2. In **Runpod Console → Settings → Container Registry Auth**, add `ghcr.io` with username `Coolgrey6` and that `read:packages` token.
3. Optional: Create a Runpod Pod Template pointing to `ghcr.io/coolgrey6/greenai-dihedral-serve:latest`, Container Disk `45 GB`, Volume Disk `90 GB` mounted at `/workspace`, Exposed HTTP Port `8000`.
4. Set in **Vercel (`greenaihosting`) → Environment Variables**:
   - `RUNPOD_SERVING_IMAGE=ghcr.io/coolgrey6/greenai-dihedral-serve:latest` (or `RUNPOD_TEMPLATE_ID=<your-template-id>`)
   - `RUNPOD_HF_SECRET_NAME=hf_token`
   - `DIHEDRAL_PACKED_REPO=you-are-ok-enough/Llama-3.3-70B-Dihedral-E8P`
   - `RUNPOD_MIN_CUDA_VERSION=12.8`

## Runtime Environment Variables (Passed Automatically by GreenAIHosting)
| Variable | Purpose | Example |
|---|---|---|
| `VLLM_API_KEY` | Per-tenant Bearer token enforced on `/v1/*` | `vllm_...` |
| `HF_TOKEN` | Runpod secret (`{{ RUNPOD_SECRET_hf_token }}`) for private HF repos | secret |
| `DIHEDRAL_PACKED_REPO` | Private pre-packed E₈ HF repository | `you-are-ok-enough/Llama-3.3-70B-Dihedral-E8P` |
| `GREENAI_BITS` | `3` (A40 48 GB) or `4` (L40S 48 GB / A100 80 GB) | `4` |
| `GREENAI_MAX_CACHE_LEN` | StaticCache max context length for CUDA-Graph | `4096` |
| `PORT` | HTTP server port | `8000` |
