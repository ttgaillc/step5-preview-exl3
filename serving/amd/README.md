# Serve TTG AI Step-5 Preview EXL3 on one AMD Instinct MI300X or MI350X

Both AMD profiles serve our existing **183.67 GB, 600B-parameter checkpoint** through an OpenAI-compatible vLLM API. On the MI300X, 72 expert banks stay on the GPU and 16 stay in pinned system RAM. The router selects which experts to copy for each batch. The GPU runs their matrix operations. On the MI350X, all 88 banks stay on the GPU. Both profiles use vLLM’s native ROCm Step-5 attention and the same EXL3 weights.

## Hardware and first-run settings

| Setting | Single-worker recipe |
| --- | --- |
| MI300X | 1 × 192 GB HBM3, CDNA 3, `gfx942`. Default `STEP5_EXL3_HOST_LAYERS=16`. |
| MI350X | 1 × 288 GB HBM3E, CDNA 4, `gfx950`. Default `STEP5_EXL3_HOST_LAYERS=0`. |
| Host | x86-64 Linux, Docker, and an AMD host driver compatible with the pinned ROCm 10.0 image |
| CPU and system RAM | Start with 16 vCPUs and 128 GB RAM. These are provisioning targets. The GPU performs inference. |
| Storage | Allow 250 GB free on persistent storage for the model, plus room for the container image and compiler cache. |
| Initial workload | 8,192 total tokens, one request, 1,024-token prefill chunks, BF16 KV cache, MTP off |
| API | Port `8000`, health path `/health`, served model name `step5-preview-exl3` |

The 206 checkpoint files occupy 183,669,102,168 bytes. The 92 body shards expand from 7.92 GB to 24.36 GB of BF16 projections. Combining the expanded body, the packed expert banks and the other files gives **about 200.11 GB** of weights including the 5.03 GB of MTP tensors. With MTP off, our all-GPU weight estimate is **195.08 GB**. On the MI300X, expert shards for layers 75–90 total **29.44 GB**, leaving **about 165.64 GB** of weights on the GPU. The KV cache, expert transfers and runtime allocations add to peak memory. These figures use decimal GB. [Checkpoint and checksums](https://huggingface.co/TTGAI/Step-5-Preview-EXL3/tree/1a9c3d8da47d8b681a31be5072a60fa5c3f0284d) · [AMD MI300X](https://www.amd.com/en/products/accelerators/instinct/mi300/mi300x.html) · [AMD MI350X](https://www.amd.com/en/products/accelerators/instinct/mi350/mi350x.html)

## Runpod MI300X Pod

1. Choose a **Secure Cloud Pod**, **AMD GPU**, and **one MI300X**. Use the official vLLM image `vllm/vllm-openai-rocm:v0.34.0-rocm100@sha256:3cb773d23f063afa86291ef75773cdd486154ddea94c213300f4ed7cc42b7af1`.
2. Set the container disk to **50 GB**, allocate **250 GB** of persistent storage at `/workspace`, and expose HTTP port **8000**. Set `VLLM_API_KEY` to your own secret for requests through the Pod’s HTTP proxy.
3. Paste this JSON into **Container start command**. It uses the published TTG AI loader inside the official image. Runpod supports specifying both the entrypoint and command in this field. [Runpod Pod template settings](https://docs.runpod.io/pods/templates/manage-templates)

```json
{"entrypoint":["bash","-lc"],"cmd":["set -e; src=$(mktemp -d); git clone --quiet --depth 1 --branch mi300x https://github.com/ttgaillc/step5-preview-exl3.git \"$src\"; cd \"$src\"; bash serving/amd/install-loader.sh; exec python3 -m serving.amd.serve_amd bootstrap"]}
```

4. Start the Pod. The worker checks the physical GPU, streams test experts from RAM, and runs a sparse-attention check before downloading the pinned checkpoint to `/workspace/step5-exl3`. A restart reuses a verified download. Look for **ROCm preflight passed** and **Host expert layers: 16** in the logs, then wait for vLLM to become ready.
5. Open port **8000** under **Connect** and use the first-request example below with that URL and your bearer key. Runpod lists MI300X on Secure Cloud. To use a **Serverless** worker, first confirm that the endpoint GPU selector in your account offers MI300X. [Runpod MI300X availability](https://www.runpod.io/gpu-models/mi300x) · [Published Serverless GPU options](https://www.runpod.io/product/serverless)

## 1. Build the worker

```bash
git clone --branch mi300x --single-branch https://github.com/ttgaillc/step5-preview-exl3.git
cd step5-preview-exl3
docker build -f serving/amd/Dockerfile -t ttg-step5:rocm .
```

The Dockerfile pins vLLM 0.34.0 for ROCm and verifies our AMD loader wheel by SHA-256. The wheel uses the PyTorch, AITER and Triton versions already in that image. To reproduce the wheel from our original release, use `build-loader.sh` with Python’s `wheel==0.45.1`. [Dockerfile](./Dockerfile) · [AMD wheel](./ttg_step5_vllm-0.1.0-2rocm-py3-none-any.whl) · [Loader changes](./rocm-loader.patch) · [Native Step-5 ROCm implementation](https://github.com/vllm-project/vllm/tree/62d4bc3c7e33b1b6c906e233e6af2d3506c482ca/vllm/models/step5/amd)

## 2. Check the GPU before downloading the weights

```bash
docker run --rm --device /dev/kfd --device /dev/dri \
  --group-add "$(stat -c '%g' /dev/kfd)" --ulimit memlock=-1:-1 \
  -e ROCR_VISIBLE_DEVICES=0 ttg-step5:rocm preflight
```

Use the visible-device index of your accelerator if it differs from `0`. The check compares GPU outputs with CPU references for the 5/6-bit body, 2–5-bit routed experts and paged sparse attention. In the MI300X profile it also checks transfers from pinned RAM with changing expert selections. Look for **ROCm preflight passed**. This step needs no checkpoint download. [Preflight source](./preflight.py)

## 3. Download the checkpoint once

Run the next commands from the same shell. Set `STEP5_WEIGHTS` to persistent storage outside the Git checkout. If the pinned checkpoint is already there, use that directory directly.

```bash
export STEP5_WEIGHTS="$PWD/../step5-exl3-weights"
mkdir -p "$STEP5_WEIGHTS"
docker run --rm --user "$(id -u):$(id -g)" -e HF_HOME=/tmp/hf \
  -v "$STEP5_WEIGHTS:/weights" --entrypoint hf ttg-step5:rocm \
  download TTGAI/Step-5-Preview-EXL3 \
  --revision 1a9c3d8da47d8b681a31be5072a60fa5c3f0284d --local-dir /weights
```

## 4. Start the API and confirm generation

```bash
docker run -d --name ttg-step5-rocm --device /dev/kfd --device /dev/dri \
  --group-add "$(stat -c '%g' /dev/kfd)" --ulimit memlock=-1:-1 -e ROCR_VISIBLE_DEVICES=0 \
  --shm-size 8g -v "$STEP5_WEIGHTS:/weights:ro" \
  -p 127.0.0.1:8000:8000 ttg-step5:rocm
docker logs -f ttg-step5-rocm
```

Startup checks the device, the pinned checksum manifest, the completion record and all 206 file sizes. Once vLLM is ready, set `STEP5_URL` to your Pod’s HTTPS proxy URL and make `VLLM_API_KEY` available in your client shell for a remote call. The example defaults to the local Docker worker.

```bash
STEP5_URL=${STEP5_URL:-http://127.0.0.1:8000}
auth=()
if [ -n "${VLLM_API_KEY:-}" ]; then auth=(-H "Authorization: Bearer $VLLM_API_KEY"); fi
curl --fail-with-body "$STEP5_URL/health" "${auth[@]}"
curl --fail-with-body "$STEP5_URL/v1/chat/completions" "${auth[@]}" \
  -H 'Content-Type: application/json' \
  -d '{"model":"step5-preview-exl3","messages":[{"role":"user","content":"Reply with only the word READY."}],"temperature":0,"max_tokens":256}'
```

A successful end-to-end check returns generated text in `choices[0].message.content`. For a compatible Runpod Serverless **Load Balancer**, select branch `mi300x`, Dockerfile `serving/amd/Dockerfile`, and cached model `TTGAI/Step-5-Preview-EXL3`. Leave the container start command and `STEP5_CHECKPOINT` unset so the worker can find the Runpod cache. Use one GPU, port `8000` and health path `/health`.

## Longer context and MTP

After the first response, you can start the worker with `-e STEP5_MAX_MODEL_LEN=262144` to try the 262,144-token engine profile. To check native speculative decoding separately, start with `-e STEP5_MTP_TOKENS=1` at the original 8,192-token context. The loader accepts one to three draft tokens. The usable context, acceptance rate, concurrent requests and throughput require measurements on the physical GPU.

We compiled 18 kernel specializations for each of `gfx942` and `gfx950` with the compiler from the pinned ROCm image. The MI300X build uses the CDNA 3 launch settings for native BF16 sparse attention. CPU numerical checks covered both body widths, all four expert bit widths and changing routing selections through the host-staging path. Full-checkpoint generation and throughput on physical hardware still need verification.
