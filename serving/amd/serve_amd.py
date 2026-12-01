"""Start the TTG AI Step-5 EXL3 API on one ROCm GPU."""

import argparse
import os

from preflight import preflight
from worker import REPO, arguments, checkpoint


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("serve", "preflight"), default="serve", nargs="?")
    action = parser.parse_args().action
    preflight()
    if action == "preflight":
        return
    folder = checkpoint()
    command = arguments(folder)
    command.extend(["--attention-backend", "ROCM_AITER_UNIFIED_ATTN"])
    print(f"Serving {REPO} from {folder} on ROCm", flush=True)
    os.execvp(command[0], command)


if __name__ == "__main__":
    main()
