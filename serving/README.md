# Run TTG AI Step-5 Preview EXL3

All four single-GPU recipes use our [183.67 GB public checkpoint](https://huggingface.co/TTGAI/Step-5-Preview-EXL3). Choose the worker for your GPU. Each starts with one request, an 8,192-token context and multi-token prediction (MTP) off.

| GPU | Worker branch | Expert banks on GPU / host | Setup |
| --- | --- | --- | --- |
| NVIDIA B300 · 288 GB | `main` | 88 / 0 | [Runpod Serverless](#create-a-b300-runpod-serverless-endpoint) · [Local Docker](#run-on-a-local-b300) |
| NVIDIA RTX PRO 6000 Blackwell · 96 GB | `rtx-pro-6000` | 16 / 72 | [Runpod Serverless and host memory settings](https://github.com/ttgaillc/step5-preview-exl3/blob/f5b270495fe06802c6e5ad7a8e20e2e7a28e246e/serving/runpod/rtx/README.md) |
| AMD Instinct MI300X · 192 GB | `mi300x` | 72 / 16 | [Runpod Pod](https://github.com/ttgaillc/step5-preview-exl3/blob/0a3c868a1426ceb1761e38686feb5b3551e79298/serving/amd/README.md#runpod-mi300x-pod) · [Local Docker](https://github.com/ttgaillc/step5-preview-exl3/blob/0a3c868a1426ceb1761e38686feb5b3551e79298/serving/amd/README.md#1-build-the-worker) |
| AMD Instinct MI350X · 288 GB | `mi300x` (shared ROCm worker) | 88 / 0 | [Local Docker and Runpod settings](https://github.com/ttgaillc/step5-preview-exl3/blob/0a3c868a1426ceb1761e38686feb5b3551e79298/serving/amd/README.md) |

An expert bank holds the routed experts for one model layer. When a bank lives on the host, the worker transfers the selected experts to the GPU for calculation. The MI300X stages 29.44 GB of expert weights in pinned system RAM. The RTX profile can use pinned RAM or memory-map the cached checkpoint. Each setup guide includes a short request to confirm the full model generates text on your worker.

## Create a B300 Runpod Serverless endpoint

[B300 loader wheel](./ttg_step5_vllm-0.1.0-py3-none-any.whl) · [B300 worker Dockerfile](./runpod/Dockerfile)

1. Open **Settings → Connections → GitHub** in Runpod. Give Runpod access to the release repository. The owner can select `ttgaillc/step5-preview-exl3` directly. Other users can fork the repository into their own account.
2. Open **Serverless → New Endpoint → Import Git Repository**. Select the release repository, branch **main** and Dockerfile path **serving/runpod/Dockerfile**. Use the repository root as the build context if prompted. The image installs our loader alongside the pinned CUDA 13.2 build of vLLM.
3. Name the endpoint **step5-preview-exl3** and select **Load Balancer**. Select **one NVIDIA B300 (288 GB) per worker** if available in your account. Set **active workers to 0** and **maximum workers to 1** for the first deployment.
4. In **Model**, enter `TTGAI/Step-5-Preview-EXL3`. Runpod caches the public weights. The worker locates the cache and checks the release manifest and all 206 file lengths before opening the model.
5. Expose HTTP port **8000**. Set `PORT=8000`, `PORT_HEALTH=8000` and `HEALTH_CHECK_PATH=/health`. Select a **CUDA 13.2-compatible driver**. We suggest **1,800 seconds** for the first initialization and **60 seconds** idle timeout. Initialization and idle time are billable once a worker starts.
6. Click **Deploy Endpoint**. Open **Builds** for the image build and **Workers → Logs** for model loading. The first configuration allows **one request**, **8,192 total tokens**, and **zero draft tokens**. A request can wake the first worker. If it is still initializing, retry after its logs show vLLM is ready.
7. Set `RUNPOD_API_KEY` and `ENDPOINT_ID` in your shell. List the served model, then send a short request. The second response should contain a generated assistant message.

```bash
curl --fail-with-body "https://${ENDPOINT_ID}.api.runpod.ai/v1/models" \
  -H "Authorization: Bearer ${RUNPOD_API_KEY}"

curl --fail-with-body "https://${ENDPOINT_ID}.api.runpod.ai/v1/chat/completions" \
  -H "Authorization: Bearer ${RUNPOD_API_KEY}" \
  -H "Content-Type: application/json" \
  -d '{"model":"step5-preview-exl3","messages":[{"role":"user","content":"What is 2 + 2?"}],"max_tokens":128,"temperature":0}'
```

To target **262,144 total tokens**, set `STEP5_MAX_MODEL_LEN=262144`. To enable Step-5’s three native draft layers, set `STEP5_MTP_TOKENS=3`. Change one setting at a time after the first response. Available cache determines the usable context and concurrency. Runpod documents a 5.5-minute processing limit per load-balanced request.

[Runpod GitHub setup](https://docs.runpod.io/serverless/workers/github-integration) · [Cached models](https://docs.runpod.io/serverless/endpoints/model-caching) · [Load balancing and timeouts](https://docs.runpod.io/serverless/load-balancing/overview)

## Run on a local B300

On a Linux x86-64 host with a compatible NVIDIA driver, Docker and NVIDIA Container Toolkit, use the same worker with a mounted checkpoint. The Hugging Face CLI downloads a specific verified revision.

```bash
git clone https://github.com/ttgaillc/step5-preview-exl3.git
cd step5-preview-exl3
hf download TTGAI/Step-5-Preview-EXL3 \
  --revision 1a9c3d8da47d8b681a31be5072a60fa5c3f0284d \
  --local-dir ./checkpoint
docker build --platform linux/amd64 -f serving/runpod/Dockerfile -t ttg-step5-exl3 \
  https://github.com/ttgaillc/step5-preview-exl3.git
docker run --rm --gpus '"device=0"' --ipc=host -p 127.0.0.1:8000:8000 \
  -v "$PWD/checkpoint:/models/step5:ro" -e STEP5_CHECKPOINT=/models/step5 ttg-step5-exl3
```

The local API is available at `http://127.0.0.1:8000/v1` once the engine is ready. The API model name in our worker is `step5-preview-exl3`.

For an existing Python 3.12 Linux x86-64 serving environment, these commands install the plugin and launch the same worker. Run them from the cloned repository with the checkpoint downloaded as above.

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install --extra-index-url https://download.pytorch.org/whl/cu132 \
  'https://wheels.vllm.ai/94e09ea83c2bc6fcdf169fe80694dfb9b97f14c1/vllm-0.34.1rc1.dev353%2Bg94e09ea83-cp38-abi3-manylinux_2_28_x86_64.whl'
echo '07d0f3dcf6ea2fd26769b3ac40a21db6a2217b9d3ba256ea91ffc15909219775  serving/ttg_step5_vllm-0.1.0-py3-none-any.whl' | sha256sum -c -
python -m pip install --no-deps ./serving/ttg_step5_vllm-0.1.0-py3-none-any.whl
VLLM_PLUGINS=step5_exl3 STEP5_CHECKPOINT="$PWD/checkpoint" python serving/runpod/worker.py
```

## RTX PRO 6000 Blackwell on 96 GB

Use branch `rtx-pro-6000` for the RTX-specific Step-5 sparse and sliding-window attention kernels. The GPU retains 16 expert banks and the worker stages the other 72 from 130.59 GB of checkpoint files.

| Setting | Single-GPU configuration |
| --- | --- |
| GPU | 1 × RTX PRO 6000 Blackwell, 96 GB |
| System RAM and CPU | Aim for 188–256 GB and 16 vCPUs. With `STEP5_EXL3_HOST_STORAGE=auto`, the worker selects pinned RAM when it has room and memory-maps cached shards on smaller hosts. |
| Storage | Allow at least 250 GB for a manually mounted checkpoint, plus room for the image. |
| Initial settings | `STEP5_EXL3_HOST_LAYERS=72`, `STEP5_MAX_MODEL_LEN=8192`, `STEP5_MAX_NUM_SEQS=1`, `STEP5_PREFILL_CHUNK=512`, `STEP5_MTP_TOKENS=0` |

The remaining checkpoint files occupy 53.08 GB on disk. Reconstructed projections, active expert transfers, the KV cache and runtime buffers add to GPU memory use. [RTX PRO 6000 setup and first request](https://github.com/ttgaillc/step5-preview-exl3/blob/f5b270495fe06802c6e5ad7a8e20e2e7a28e246e/serving/runpod/rtx/README.md) · [Checkpoint size manifest](https://huggingface.co/TTGAI/Step-5-Preview-EXL3/blob/1a9c3d8da47d8b681a31be5072a60fa5c3f0284d/weight-checksums.json)
