"""Check SM120 attention on the assigned worker before loading the model."""

from types import SimpleNamespace

import torch
from vllm.models.step5.nvidia import sparse_attention as native
from vllm.models.step5.nvidia.rtx_attention import (
    RTXSparseAttention,
    RTXSlidingWindowAttention,
    run_window_attention,
)
from vllm.platforms.interface import DeviceCapability


def attention_reference(query, cache, page_table, token_ids):
    tokens = torch.as_tensor(token_ids, dtype=torch.long, device=query.device)
    pages = page_table[tokens // cache.shape[1]].long()
    keys, values = cache[pages, tokens % cache.shape[1]].float().chunk(2, -1)
    scores = (query.float()[:, None] * keys).sum(-1) * query.shape[-1] ** -0.5
    return (scores.softmax(-1)[..., None] * values).sum(1)


def check_scores(adapter, device):
    regions, width = 64, 256
    packed = torch.zeros((2, regions, 1, width + 4), dtype=torch.uint8, device=device)
    raw = packed.view(2, -1)
    keys = torch.zeros((2, regions, width), device=device)
    levels = torch.arange(regions, device=device) % 7 - 3
    keys[:, :, :4] = levels[None, :, None] + torch.arange(4, device=device)
    raw[:, :regions * width] = keys.to(torch.float8_e4m3fn).view(torch.uint8).reshape(2, -1)
    scales = torch.tensor([0.5, 2.0], device=device).view(2, 1).expand(2, regions).contiguous()
    raw[:, regions * width:] = scales.view(torch.uint8).reshape(2, -1)
    q = torch.zeros((1, 1, 4, width), device=device)
    q[0, 0, :, :4] = torch.eye(4, device=device)
    weights = torch.tensor([[1.0, 2.0, 0.5, -1.0]], device=device)
    tables = torch.tensor([[1, 0]], dtype=torch.int32, device=device)
    lengths = torch.tensor([66], dtype=torch.int32, device=device)
    scores = adapter._logits(q.to(torch.float8_e4m3fn), packed, weights, tables, lengths, 67)
    golden = (keys[:, :, :4].relu() * weights).sum(-1) * scales
    torch.testing.assert_close(scores[0, :66], torch.cat([golden[1], golden[0, :2]]))
    assert torch.isneginf(scores[0, 66]).item()


def check_attention(adapter, device):
    check_scores(adapter, device)
    # Exceed the real checkpoint's top-512 threshold, with ties and a future
    # region that scores highly but must never be selected.
    region_scores = torch.zeros((2, 516), device=device)
    region_scores[:, 513:] = 10
    curr = torch.tensor([511, 514], device=device)
    selected_test = adapter.select_regions(region_scores, curr, 512)
    expected_short = [-1, *range(511), 511]
    expected_long = [*range(511), 513, 514]
    assert selected_test.tolist() == [expected_short, expected_long]
    gen = torch.Generator(device=device).manual_seed(6030)
    cache = torch.randn((5, 2, 16, 384), device=device, dtype=torch.bfloat16, generator=gen)
    query = torch.randn((3, 32, 192), device=device, dtype=torch.bfloat16, generator=gen)
    table = torch.tensor([[2, 0, 1], [4, 3, 0]], device=device, dtype=torch.int32)
    owners = torch.tensor([0, 1, 0], device=device)
    positions = torch.tensor([2, 19, 35], device=device)
    selected_rows = [[-1, -1, 0], [-1, 0, 2], [1, 3, 4]]
    selected = torch.tensor(selected_rows, device=device, dtype=torch.int32)
    scale = 192 ** -0.5
    out = torch.empty_like(query)
    for group in range(2):
        heads = slice(group * 16, (group + 1) * 16)
        adapter.run_attention(query[:, heads], cache[:, group:group + 1], selected, table,
                              owners, positions, out[:, heads], scale)
        for row, position in enumerate([2, 19, 35]):
            tokens = [t for region in selected_rows[row] if region >= 0
                      for t in range(region * 8, min(region * 8 + 8, position + 1))]
            expected = attention_reference(query[row, heads], cache[:, group], table[owners[row]], tokens)
            torch.testing.assert_close(out[row, heads].float(), expected, rtol=0.025, atol=0.015)
    gate = torch.linspace(-1, 1, 32, device=device, dtype=torch.bfloat16).reshape(1, 32)
    adapter.select_and_run_decode_attention(
        query[1].view(2, 16, 192), cache, torch.zeros((2, 3), device=device),
        torch.tensor([2, 2], device=device), 512, table[1:2],
        torch.tensor([19, 19], device=device), torch.ones(2, device=device, dtype=torch.bool),
        out[1].view(2, 16, 192), scale, gate=gate,
    )
    for group in range(2):
        heads = slice(group * 16, (group + 1) * 16)
        expected = attention_reference(query[1, heads], cache[:, group], table[1], range(20))
        expected = expected * torch.sigmoid(gate[0, heads].float())[:, None]
        torch.testing.assert_close(out[1, heads].float(), expected, rtol=0.025, atol=0.015)
    # A chunk appended at positions 17, 18, 19 crosses a physical page boundary.
    # Seven earlier keys plus the current key are visible to each query.
    metadata = SimpleNamespace(
        query_start_loc=torch.tensor([0, 3], dtype=torch.int32, device=device),
        seq_lens=torch.tensor([20], dtype=torch.int32, device=device), max_query_len=3,
        max_seq_len=20, causal=True, block_table=table[:1],
    )
    keys, values = cache.transpose(1, 2).chunk(2, dim=-1)
    run_window_attention(query, keys, values, out, metadata, scale, (7, 0))
    for row, position in enumerate([17, 18, 19]):
        for group in range(2):
            heads = slice(group * 16, (group + 1) * 16)
            expected = attention_reference(query[row, heads], cache[:, group],
                                           table[0], range(position - 7, position + 1))
            torch.testing.assert_close(out[row, heads].float(), expected, rtol=0.025, atol=0.015)


@torch.inference_mode()
def check_device():
    device = torch.device("cuda", 0)
    cc = torch.cuda.get_device_capability(device)
    if cc != (12, 0):
        raise RuntimeError(f"This Runpod worker requires SM120. Assigned GPU is {cc}.")
    if not native.Step5DSAAttentionBackend.supports_compute_capability(DeviceCapability(*cc)):
        raise RuntimeError("RTX sparse attention was not registered in the installed vLLM")
    if native.Step5SplitKVFlashAttentionBackend.get_impl_cls() is not RTXSlidingWindowAttention:
        raise RuntimeError("RTX sliding-window attention was not registered")
    adapter = native._shared_adapter(device)
    if not isinstance(adapter, RTXSparseAttention):
        raise RuntimeError("vLLM selected a different sparse attention implementation")
    check_attention(adapter, device)
    torch.cuda.synchronize(device)
    print("RTX SM120 attention checks passed (scores, sparse prefill, gated decode, sliding window).", flush=True)


if __name__ == "__main__":
    check_device()
