"""Check the published EXL3 codec and the native AMD sparse-attention path on small inputs."""

import numpy as np
import torch

from step5_vllm.banks import ExpertLayer, ProjectionBank
from step5_vllm.kernels import materialize


def reference_inner(words, bits):
    """Read 16-bit states from each 16x16 tile's circular MSB-first bitstream."""
    width = 128
    stream = np.unpackbits(words.numpy().astype(">u4").view(np.uint8)).reshape(-1, 256 * bits)
    row, col = np.indices((16, 16))
    lane = 4 * (col % 8) + (row % 8) // 2
    position = 8 * lane + 4 * (col // 8) + 2 * (row // 8) + row % 2
    ends = (position.reshape(-1) + 1) * bits
    windows = stream[:, (ends[:, None] + np.arange(-16, 0)) % (256 * bits)]
    states = windows.astype(np.uint64) @ (1 << np.arange(15, -1, -1, dtype=np.uint64))
    product = (states * 0x83DCD12D) & 0xFFFFFFFF
    byte_sum = sum((product >> shift) & 255 for shift in (0, 8, 16, 24))
    values = ((1024 + byte_sum) * 0.00676727294921875 - 10.3828125).astype(np.float16)
    tiles = values.reshape(width // 16, width // 16, 16, 16)
    return torch.from_numpy(tiles.transpose(0, 2, 1, 3).reshape(width, width))


def check_exl3(device, *, check_offload=False):
    width = 128
    generator = torch.Generator().manual_seed(350)
    hadamard = torch.ones(1, 1)
    for _ in range(7):
        hadamard = torch.kron(hadamard, torch.tensor([[1.0, 1.0], [1.0, -1.0]]))
    hadamard /= width**0.5

    def sample(bits):
        words = torch.randint(-(2**31), 2**31, (width * width * bits // 32,),
                              generator=generator, dtype=torch.int32)
        suh, svh = (torch.randn(width, generator=generator).half() * 0.35 for _ in range(2))
        return words, suh, svh, reference_inner(words, bits)

    def post(x, scale):
        return ((x.float() @ hadamard).half().float() * scale.float()).half()

    for bits in (5, 6):
        words, suh, svh, inner = sample(bits)
        trellis = words.view(torch.int16).reshape(width // 16, width // 16, 16 * bits)
        actual = materialize(trellis, suh, svh, torch.bfloat16, device)
        expected = post(post(inner.T, suh).T, svh).T.bfloat16()
        torch.testing.assert_close(actual.cpu().float(), expected.float(), atol=0.002, rtol=0.012)

    rates = (2, 3, 4, 5)
    banks, references = [], []
    for _ in range(3):
        bank = ProjectionBank(width, width, rates, device)
        refs = []
        for expert, bits in enumerate(rates):
            words, suh, svh, inner = sample(bits)
            bank.words[bank.offsets[expert]:bank.offsets[expert + 1]].copy_(words)
            bank.suh[expert].copy_(suh)
            bank.svh[expert].copy_(svh)
            refs.append((inner, suh, svh))
        banks.append(bank)
        references.append(refs)

    def projection(x, ref):
        inner, suh, svh = ref
        rotated = ((x.float() * suh.float()) @ hadamard).half()
        return post((rotated.float() @ inner.float()).half(), svh)

    inputs = torch.randn(4, width, generator=generator).bfloat16()
    ids = torch.tensor([[3, 0], [1, 3], [2, 1], [0, 2]], dtype=torch.int32)
    weights = torch.tensor([[0.75, 0.25], [0.2, 0.8], [0.4, 0.6], [0.5, 0.5]])
    actual = ExpertLayer(banks, offload=False, clamp=7.0).forward(
        inputs.to(device), weights.to(device), ids.to(device))
    expected = torch.zeros_like(inputs, dtype=torch.float32)
    for token, row in enumerate(ids.tolist()):
        for slot, expert in enumerate(row):
            gate, up, down = (ref[expert] for ref in references)
            g = torch.nn.functional.silu(projection(inputs[token], gate).float()).clamp(max=7)
            u = projection(inputs[token], up).float().clamp(-7, 7)
            expected[token] += weights[token, slot] * projection((g * u).half(), down).float()
    expected = expected.bfloat16().float()
    torch.testing.assert_close(actual.cpu().float(), expected, atol=0.012, rtol=0.02)

    if check_offload:
        host_banks = []
        for bank in banks:
            host = ProjectionBank(width, width, rates, torch.device("cpu"), pinned=device.type == "cuda")
            for name in ("words", "suh", "svh"):
                getattr(host, name).copy_(getattr(bank, name))
            host_banks.append(host)
        hosted = ExpertLayer(host_banks, offload=True, clamp=7.0)
        # Each call selects a different subset and remaps noncontiguous expert IDs.
        for token in range(len(inputs)):
            row = slice(token, token + 1)
            staged = hosted.forward(inputs[row].to(device), weights[row].to(device), ids[row].to(device))
            torch.testing.assert_close(staged.cpu().float(), expected[row], atol=0.012, rtol=0.02)


def check_sparse(device, sparse_attention_paged):
    generator = torch.Generator().manual_seed(351)
    query = torch.randn(2, 64, 192, generator=generator).bfloat16()
    cache = torch.randn(3, 16, 4, 384, generator=generator).bfloat16()
    table = torch.tensor([[2, 0, 1]], dtype=torch.int32)
    positions = torch.tensor([9, 32], dtype=torch.int32)
    regions = torch.tensor([[[-1, 0, 1]] * 4,
                            [[-1, group, 4] for group in range(4)]], dtype=torch.int32)
    key, value = cache.to(device).split(192, dim=-1)
    actual = torch.empty_like(query, device=device)
    scale = 192**-0.5
    sparse_attention_paged(query.to(device), key, value, regions.to(device), table.to(device),
                           torch.zeros(2, dtype=torch.int32, device=device), positions.to(device),
                           actual, region_size=8, scale=scale)
    logical = cache[table[0].long()].reshape(-1, 4, 384)
    expected = torch.empty_like(query, dtype=torch.float32)
    for token in range(2):
        for group in range(4):
            selected = regions[token, group]
            indices = (8 * selected[selected >= 0, None] + torch.arange(8)).flatten()
            indices = indices[indices <= positions[token]]
            k, v = logical[indices, group].float().split(192, dim=-1)
            heads = slice(16 * group, 16 * (group + 1))
            prob = torch.softmax((query[token, heads].float() @ k.T) * scale, dim=-1)
            expected[token, heads] = prob @ v
    torch.testing.assert_close(actual.cpu().float(), expected, atol=0.016, rtol=0.02)


def preflight():
    if not torch.version.hip or not torch.cuda.is_available() or torch.cuda.device_count() != 1:
        raise RuntimeError("Expose one AMD ROCm GPU using /dev/kfd, /dev/dri and ROCR_VISIBLE_DEVICES.")
    props = torch.cuda.get_device_properties(0)
    from step5_vllm.plugin import host_layer_count
    from vllm.models.step5 import Step5ForConditionalGeneration
    from vllm.models.step5.amd.ops.csa_paged import sparse_attention_paged
    from vllm.model_executor.layers.quantization import get_quantization_config
    from vllm.plugins import load_general_plugins

    host_layers = host_layer_count(props.gcnArchName)
    load_general_plugins()
    if Step5ForConditionalGeneration.__module__ != "vllm.models.step5.amd.vl":
        raise RuntimeError("vLLM selected a different Step-5 implementation.")
    if get_quantization_config("step5_exl3").get_min_capability() != 94:
        raise RuntimeError("The gfx942/gfx950 EXL3 loader was not registered.")
    torch.set_num_threads(min(4, torch.get_num_threads()))
    device = torch.device("cuda", 0)  # PyTorch uses the cuda device API on ROCm.
    print(f"Checking {props.name} ({props.gcnArchName}) with HIP {torch.version.hip}", flush=True)
    check_exl3(device, check_offload=host_layers > 0)
    check_sparse(device, sparse_attention_paged)
    print(f"ROCm preflight passed on {props.name}. Host expert layers: {host_layers}.", flush=True)
    return host_layers
