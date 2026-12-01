FROM vllm/vllm-openai-rocm:v0.34.0-rocm100@sha256:3cb773d23f063afa86291ef75773cdd486154ddea94c213300f4ed7cc42b7af1 AS rocm

FROM rocm AS loader
WORKDIR /tmp/loader
COPY serving/ttg_step5_vllm-0.1.0-py3-none-any.whl serving/amd/mi350x-loader.patch ./
RUN echo '07d0f3dcf6ea2fd26769b3ac40a21db6a2217b9d3ba256ea91ffc15909219775  ttg_step5_vllm-0.1.0-py3-none-any.whl' | sha256sum -c - \
    && python3 -m pip install --no-deps wheel==0.45.1 \
    && python3 -m wheel unpack ttg_step5_vllm-0.1.0-py3-none-any.whl \
    && cd ttg_step5_vllm-0.1.0 \
    && git apply --no-index ../mi350x-loader.patch \
    && python3 -m wheel pack --build-number 1mi350x --dest-dir .. .

FROM rocm
COPY --from=loader /tmp/loader/ttg_step5_vllm-0.1.0-1mi350x-py3-none-any.whl /tmp/
RUN python3 -m pip install --no-deps /tmp/ttg_step5_vllm-0.1.0-1mi350x-py3-none-any.whl \
    && rm /tmp/ttg_step5_vllm-0.1.0-1mi350x-py3-none-any.whl
WORKDIR /opt/ttg-step5
COPY serving/runpod/worker.py serving/amd/serve_amd.py serving/amd/preflight.py ./
ENV VLLM_ROCM_USE_AITER=1 \
    VLLM_ROCM_USE_AITER_UNIFIED_ATTENTION=1 \
    STEP5_CHECKPOINT=/weights \
    STEP5_MAX_MODEL_LEN=8192 \
    STEP5_MAX_NUM_SEQS=1 \
    STEP5_PREFILL_CHUNK=1024 \
    STEP5_EXL3_HOST_LAYERS=0 \
    STEP5_MTP_TOKENS=0 \
    PORT=8000
EXPOSE 8000
ENTRYPOINT ["python3", "/opt/ttg-step5/serve_amd.py"]
CMD ["serve"]
