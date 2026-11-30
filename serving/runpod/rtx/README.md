# Run Step-5 Preview EXL3 on one RTX PRO 6000 Blackwell

We built this vLLM worker for our public 183.67 GB checkpoint and one 96 GB GPU. It uses a Step-5 sparse-attention adapter for SM120 and stages routed experts from host memory or the cached checkpoint. The startup profile allows one request and 8,192 total input and output tokens. Full-checkpoint generation on a physical RTX PRO 6000 still needs confirmation.

## Runpod Serverless settings

| Field | Value |
| --- | --- |
| GitHub repository | `ttgaillc/step5-preview-exl3` |
| Branch | `rtx-pro-6000` |
| Dockerfile path | `serving/runpod/Dockerfile` |
| Build context | Repository root |
| Endpoint type | Load Balancer |
| GPU | 1 × RTX PRO 6000 Blackwell, 96 GB |
| Active / maximum workers | 0 / 1 for first deployment |
| Cached model | `TTGAI/Step-5-Preview-EXL3` |
| HTTP port / health check | `8000` / `/health` |
| Initialization / idle timeout | 1,800 seconds / 60 seconds |
| CUDA driver | Compatible with the image's CUDA 13.2 runtime |

Choose **Edit connection** if TTG AI’s organization repository is missing from the Runpod GitHub picker. Set the following under **Environment variables** and click **Update variables**. Replace an earlier `STEP5_EXL3_HOST_LAYERS=32` entry.

```dotenv
STEP5_EXL3_HOST_LAYERS=72
STEP5_EXL3_HOST_STORAGE=auto
STEP5_MAX_MODEL_LEN=8192
STEP5_MAX_NUM_SEQS=1
STEP5_PREFILL_CHUNK=512
STEP5_MTP_TOKENS=0
PORT=8000
PORT_HEALTH=8000
HEALTH_CHECK_PATH=/health
```

## VRAM, system RAM and CPU

The GPU handles all matrix operations and retains 16 expert banks. The other 72 banks occupy **130.59 GB** of checkpoint files. The remaining files occupy **53.08 GB** on disk. Reconstructed BF16 weights, cache and temporary buffers also use VRAM.

For pinned-memory offload, aim for **188–256 GB system RAM** and **16 vCPUs** per worker. The automatic setting checks both the container’s memory allowance and Linux available memory before loading. It selects pinned RAM when it has room for the expert banks and 24 GiB of headroom. On a smaller host, it memory-maps the cached shards and copies the selected expert weights to the GPU as needed. File-backed speed depends on cache locality and storage bandwidth. For a manually mounted checkpoint, allow at least 250 GB of storage plus room for the container image and set `STEP5_CHECKPOINT` to its directory.

## Verify the endpoint

Open **Workers → Logs**. The worker prints the selected offload mode and checks the RTX kernels on the assigned GPU before loading the full model. Look for `RTX SM120 attention checks passed`, followed by vLLM readiness. A successful model request confirms end-to-end text generation.

Set `ENDPOINT_ID` and `RUNPOD_API_KEY` in your shell, then send a short request.

```bash
curl --fail-with-body "https://${ENDPOINT_ID}.api.runpod.ai/v1/chat/completions" \
  -H "Authorization: Bearer ${RUNPOD_API_KEY}" \
  -H "Content-Type: application/json" \
  -d '{"model":"step5-preview-exl3","messages":[{"role":"user","content":"Reply with just the number four."}],"temperature":0,"max_tokens":128}'
```

The initial profile uses MTP off. RTX throughput, vision, MTP acceptance and the 262,144-token deployment target await full-checkpoint hardware measurements.

[Public model and weight manifest](https://huggingface.co/TTGAI/Step-5-Preview-EXL3) · [Runpod health checks](https://docs.runpod.io/serverless/load-balancing/overview#health-checks) · [Runpod model caching](https://docs.runpod.io/serverless/endpoints/model-caching)
