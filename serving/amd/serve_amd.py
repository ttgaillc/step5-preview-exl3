"""Start the TTG AI Step-5 EXL3 API on one ROCm GPU."""

import argparse
import os
from pathlib import Path

from serving.amd.preflight import preflight
from serving.runpod.worker import REPO, WEIGHT_REVISION, arguments, checkpoint, verified_snapshot


def model_folder(download):
    override = os.getenv("STEP5_CHECKPOINT")
    folder = Path(override or ("/workspace/step5-exl3" if download else "/weights"))
    if verified_snapshot(folder):
        return folder
    if not download:
        return checkpoint()  # Explicit path or Runpod's cached-model directory.

    from huggingface_hub import snapshot_download

    print(f"Downloading {REPO} at {WEIGHT_REVISION} to {folder}", flush=True)
    snapshot_download(repo_id=REPO, revision=WEIGHT_REVISION, local_dir=folder)
    if not verified_snapshot(folder):
        raise RuntimeError(f"The downloaded Step-5 checkpoint failed verification at {folder}.")
    return folder


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("serve", "preflight", "bootstrap"), default="serve", nargs="?")
    action = parser.parse_args().action
    os.environ.setdefault("VLLM_ROCM_USE_AITER", "1")
    os.environ.setdefault("VLLM_ROCM_USE_AITER_UNIFIED_ATTENTION", "1")
    host_layers = preflight()
    if action == "preflight":
        return
    os.environ["STEP5_EXL3_HOST_LAYERS"] = str(host_layers)
    os.environ.setdefault("STEP5_PREFILL_CHUNK", "1024")
    folder = model_folder(download=action == "bootstrap")
    command = arguments(folder)
    command.extend(["--attention-backend", "ROCM_AITER_UNIFIED_ATTN"])
    print(f"Serving {REPO} from {folder} with {host_layers} routed expert banks in host RAM.", flush=True)
    os.execvp(command[0], command)


if __name__ == "__main__":
    main()
