# Serve TTG AI Step-5 Preview EXL3 on one AMD Instinct MI350X

This worker serves our existing **183.67 GB, 600B-parameter checkpoint** through an OpenAI-compatible vLLM API. All 88 routed expert banks stay packed in GPU memory. We use vLLM’s native ROCm Step-5 implementation for the router, shared experts, sparse attention and vision frontend. Our Triton kernels decode the EXL3 body projections and run the routed experts directly from their packed weights.

This branch contains the dedicated MI350X worker. Our shared ROCm worker on branch `mi300x` also covers the 192 GB MI300X and stages its final 16 expert banks in system RAM. [Shared MI300X and MI350X setup guide](https://github.com/ttgaillc/step5-preview-exl3/blob/0a3c868a1426ceb1761e38686feb5b3551e79298/serving/amd/README.md)

## Hardware and first-run settings

| Setting | Single-worker recipe |
| --- | --- |
| GPU | One AMD Instinct MI350X, 288 GB HBM3E, `gfx950` |
| Host | x86-64 Linux, Docker, and an AMD host driver compatible with the pinned ROCm 10.0 image |
| CPU and system RAM | Start with 16 vCPUs and 128 GB RAM. These are provisioning targets. The GPU performs inference. |
| Storage | Allow 250 GB free on persistent storage for the model, plus room for the container image and compiler cache. |
| Expert placement | `STEP5_EXL3_HOST_LAYERS=0` |
| Initial workload | 8,192 total tokens, one request, 1,024-token prefill chunks, BF16 KV cache, MTP off |
| API | Port `8000`, health path `/health`, served model name `step5-preview-exl3` |

The 206 checkpoint files occupy 183,669,102,168 bytes. We read the headers of all 92 body shards. Their 7.92 GB of packed projections expand to 24.36 GB of BF16 weights. Combining the expanded body with the packed expert shards and the other checkpoint files gives **about 200.11 GB** for weight planning, including the stored draft weights. The KV cache, temporary allocations, and vLLM workspaces determine peak GPU use. [Checkpoint and checksums](https://huggingface.co/TTGAI/Step-5-Preview-EXL3/tree/1a9c3d8da47d8b681a31be5072a60fa5c3f0284d) · [AMD MI350X specifications](https://www.amd.com/en/products/accelerators/instinct/mi350/mi350x.html)

## 1. Build the worker

```bash
git clone --branch mi350x --single-branch https://github.com/ttgaillc/step5-preview-exl3.git
cd step5-preview-exl3
docker build -f serving/amd/Dockerfile -t ttg-step5:mi350x .
```

The Dockerfile pins the official vLLM 0.34.0 ROCm image by digest and verifies our published loader wheel before building the MI350X variant. It uses the PyTorch, AITER and Triton versions in that image. [Dockerfile](./Dockerfile) · [Loader changes](./mi350x-loader.patch) · [Native Step-5 ROCm implementation](https://github.com/vllm-project/vllm/tree/62d4bc3c7e33b1b6c906e233e6af2d3506c482ca/vllm/models/step5/amd)

## 2. Check the GPU before downloading the weights

```bash
docker run --rm --device /dev/kfd --device /dev/dri \
  --group-add "$(stat -c '%g' /dev/kfd)" -e ROCR_VISIBLE_DEVICES=0 \
  ttg-step5:mi350x preflight
```

Use the visible-device index of your MI350X if it is different from `0`. The check compares real GPU outputs with CPU references for the 5/6-bit body, 2–5-bit routed experts and paged sparse attention. Look for **MI350X preflight passed**. You can run this step with an empty model disk. [Preflight source](./preflight.py)

## 3. Download the checkpoint once

Run the next commands from the same shell. Set `STEP5_WEIGHTS` to persistent storage outside the Git checkout. If the pinned checkpoint is already there, use that directory directly.

```bash
export STEP5_WEIGHTS="$PWD/../step5-exl3-weights"
mkdir -p "$STEP5_WEIGHTS"
docker run --rm --user "$(id -u):$(id -g)" -e HF_HOME=/tmp/hf \
  -v "$STEP5_WEIGHTS:/weights" --entrypoint hf ttg-step5:mi350x \
  download TTGAI/Step-5-Preview-EXL3 \
  --revision 1a9c3d8da47d8b681a31be5072a60fa5c3f0284d --local-dir /weights
```

## 4. Start the API and confirm generation

```bash
docker run -d --name ttg-step5-mi350x --device /dev/kfd --device /dev/dri \
  --group-add "$(stat -c '%g' /dev/kfd)" -e ROCR_VISIBLE_DEVICES=0 \
  --shm-size 8g -v "$STEP5_WEIGHTS:/weights:ro" \
  -p 127.0.0.1:8000:8000 ttg-step5:mi350x
docker logs -f ttg-step5-mi350x
```

Startup repeats the device checks, verifies the pinned checksum manifest, checks the completion record and all 206 file sizes, then loads the checkpoint. Once vLLM is ready, run the following in a second shell on the host.

```bash
curl --fail-with-body http://127.0.0.1:8000/health
curl --fail-with-body http://127.0.0.1:8000/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{"model":"step5-preview-exl3","messages":[{"role":"user","content":"Reply with only the word READY."}],"temperature":0,"max_tokens":256}'
```

A successful end-to-end check returns generated text in `choices[0].message.content`. A health response alone confirms API readiness. For a managed HTTP endpoint, use `serving/amd/Dockerfile` with the repository root as its build context, mount the model at `/weights`, and route port `8000` on a worker that exposes the MI350X and both ROCm device paths. Runpod’s published GPU list currently includes MI300X and omits MI350X. [Runpod GPU list](https://docs.runpod.io/references/gpu-types)

## Longer context and MTP

After the first response, you can start the worker with `-e STEP5_MAX_MODEL_LEN=262144` to try the 262,144-token engine profile. To check native speculative decoding separately, start with `-e STEP5_MTP_TOKENS=1` at the original 8,192-token context. The loader accepts one to three draft tokens. The usable context, acceptance rate, concurrent requests and throughput require measurements on the physical GPU.

We compiled 18 kernel specializations for `gfx950` using the compiler from the pinned image, including both production expert matrix shapes and the native BF16 sparse-attention kernel. Our CPU numerical checks covered all four expert bit widths and both body widths. Full-checkpoint generation on a physical MI350X is pending.
