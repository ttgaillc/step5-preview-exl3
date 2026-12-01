# Step-5 Preview EXL3

We compressed StepFun’s 600B-parameter Step-5 Preview to **183.67 GB** of weights, retaining all 30,976 routed experts. This repository contains our vLLM loader, Runpod worker and release verification tools.

We publish single-GPU serving recipes for the NVIDIA B300, RTX PRO 6000 Blackwell, AMD Instinct MI300X and MI350X.

[Download the weights on Hugging Face](https://huggingface.co/TTGAI/Step-5-Preview-EXL3) · [Choose a GPU recipe](./serving/README.md) · [AMD ROCm setup](https://github.com/ttgaillc/step5-preview-exl3/blob/0a3c868a1426ceb1761e38686feb5b3551e79298/serving/amd/README.md)

## Release verification

The publisher checks the conversion record for 2,449 source tensors and 602,972,927,296 source parameters. It sums the stored weight files and enforces a limit of 183,727,012,568 bytes. It reads and hashes each shard, stages verified files on the model repository's `release-staging` branch, publishes the complete checkpoint to `main` in a single commit, and verifies the public sizes and checksums.

The original transfer used short-lived Hugging Face trusted-publisher tokens. Its source token was read-only and its destination token was scoped to the release destination. Both grants were pinned to the original GitHub repository’s `main` and `.github/workflows/publish.yml`. The source bucket identifier is supplied through the `HF_SOURCE_BUCKET` repository secret. The workflow runs on manual dispatch and can reuse verified shards after an interrupted transfer.

The `recover` operation runs on CPU. It uses StepFun’s pinned weight index and the saved quantization plan to keep the authoritative copy of each tensor. It repairs two preserved shards, checks the 180 saved layer files against their recorded hashes, and verifies the coverage and byte count for all 206 weight files. The public release appears in a single commit after those checks pass.
