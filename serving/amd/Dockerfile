FROM vllm/vllm-openai-rocm:v0.34.0-rocm100@sha256:3cb773d23f063afa86291ef75773cdd486154ddea94c213300f4ed7cc42b7af1
WORKDIR /opt/ttg-step5
COPY serving/amd/install-loader.sh serving/amd/ttg_step5_vllm-0.1.0-2rocm-py3-none-any.whl ./serving/amd/
RUN bash serving/amd/install-loader.sh
COPY serving/runpod/worker.py ./serving/runpod/
COPY serving/amd/serve_amd.py serving/amd/preflight.py ./serving/amd/
ENV VLLM_ROCM_USE_AITER=1 \
    VLLM_ROCM_USE_AITER_UNIFIED_ATTENTION=1 \
    STEP5_MAX_MODEL_LEN=8192 \
    STEP5_MAX_NUM_SEQS=1 \
    STEP5_PREFILL_CHUNK=1024 \
    STEP5_MTP_TOKENS=0 \
    PORT=8000 PORT_HEALTH=8000 HEALTH_CHECK_PATH=/health
EXPOSE 8000
ENTRYPOINT ["python3", "-m", "serving.amd.serve_amd"]
CMD ["serve"]
