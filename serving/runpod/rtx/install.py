"""Install the RTX adapter into the pinned vLLM wheel during the image build."""

import hashlib
from importlib.metadata import distribution
from pathlib import Path
from shutil import copyfile


SOURCE_SHA256 = "c51f4f56c56aae2d1172edb1c9b0f4cc5008da66b1b919a27ceb43acb67a4ece"
BANKS_SHA256 = "e233ca37686b46f3f0e01d9c39603211e723840fc425b474d8521aeb856688d6"


def install(directory):
    module = directory / "sparse_attention.py"
    original = module.read_bytes()
    if hashlib.sha256(original).hexdigest() != SOURCE_SHA256:
        raise RuntimeError("Step-5 RTX adapter requires the pinned vLLM Step-5 source")
    text = original.decode("utf-8")
    replacements = [
        (
            "    from .flashinfer_sparse import Step5FlashInferSparse",
            "    if torch.cuda.get_device_capability(device) == (12, 0):\n"
            "        from .rtx_attention import RTXSparseAttention\n\n"
            "        return RTXSparseAttention(device)\n"
            "    from .flashinfer_sparse import Step5FlashInferSparse",
        ),
        (
            "        return Step5SplitKVFlashAttentionImpl",
            "        if current_platform.get_device_capability() == DeviceCapability(12, 0):\n"
            "            from .rtx_attention import RTXSlidingWindowAttention\n\n"
            "            return RTXSlidingWindowAttention\n"
            "        return Step5SplitKVFlashAttentionImpl",
        ),
        (
            "        return capability in (\n            DeviceCapability(9, 0),",
            "        return capability in (\n            DeviceCapability(12, 0),\n"
            "            DeviceCapability(9, 0),",
        ),
    ]
    for before, after in replacements:
        if text.count(before) != 1:
            raise RuntimeError("The pinned vLLM attention hooks do not match")
        text = text.replace(before, after)
    compile(text, str(module), "exec")
    copyfile(Path(__file__).with_name("attention.py"), directory / "rtx_attention.py")
    module.write_text(text, encoding="utf-8")


def install_mapped_banks(directory):
    module = directory / "banks.py"
    original = module.read_bytes()
    if hashlib.sha256(original).hexdigest() != BANKS_SHA256:
        raise RuntimeError("RTX expert offload requires the published TTG AI loader")
    before = '        target = torch.device("cpu") if offload else device'
    after = (
        '        if offload and os.environ.get("STEP5_EXL3_HOST_STORAGE") == "mmap":\n'
        '            from .mapped_banks import load_mapped_layer\n\n'
        '            return load_mapped_layer(path, layer_id, count, hidden, intermediate, clamp)\n'
        + before
    )
    text = original.decode("utf-8")
    if text.count(before) != 1 or text.count("from itertools import accumulate") != 1:
        raise RuntimeError("The pinned TTG AI loader hooks do not match")
    text = text.replace("from itertools import accumulate", "import os\nfrom itertools import accumulate")
    text = text.replace(before, after)
    compile(text, str(module), "exec")
    copyfile(Path(__file__).with_name("mapped_banks.py"), directory / "mapped_banks.py")
    module.write_text(text, encoding="utf-8")


if __name__ == "__main__":
    install(Path(distribution("vllm").locate_file("vllm/models/step5/nvidia")))
    install_mapped_banks(Path(distribution("ttg-step5-vllm").locate_file("step5_vllm")))
