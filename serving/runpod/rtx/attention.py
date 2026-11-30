"""Step-5 attention on SM120 with the original region selection and KV layout."""

import torch

from vllm.models.step5.common.ops.sparse_decode_attention import (
    sparse_decode_attention,
    sparse_decode_splits,
)
from vllm.models.step5.common.ops.sparse_indexer_scores import paged_mqa_logits_sm90
from vllm.models.step5.nvidia.flashinfer_sparse import Step5FlashInferSparse
from vllm.models.step5.nvidia.sparse_attention import Step5SplitKVFlashAttentionImpl
from vllm.v1.attention.ops.triton_unified_attention import unified_attention


class RTXSparseAttention(Step5FlashInferSparse):
    def __init__(self, device):
        # The upstream Triton scorer specializes its FP8 dot for the actual
        # device. The alternative FlashInfer scorer is a datacenter kernel.
        self._logits = paged_mqa_logits_sm90
        self._num_sms = torch.cuda.get_device_properties(device).multi_processor_count

    def prepare_prefill_attention(self, *args, **kwargs):
        # The upstream planner will pass logical region IDs to run_attention.
        return None

    def prefill_pair_inputs(self, indexer):
        # Single query rows use the Triton scorer without FlashInfer schedules.
        return None

    def select_regions(
        self, scores, current, topk, *, topk_lengths=None, paged_prefill=None,
        sort=True, out=None, history_only=False,
    ):
        if paged_prefill is not None or history_only or out is not None:
            raise ValueError("SM120 expects native logical region IDs")
        return select_rtx_regions(scores, current, topk)

    def warmup_prefill_scoring(self, max_regions, topk, paired_heads, device):
        if max_regions > topk:
            q = torch.zeros((1, 1, 8, 256), device=device, dtype=torch.float8_e4m3fn)
            pages = torch.zeros((1, 64, 1, 260), device=device, dtype=torch.uint8)
            self._logits(
                q, pages, torch.ones((1, 8), device=device),
                torch.zeros((1, 1), device=device, dtype=torch.int32),
                torch.ones(1, device=device, dtype=torch.int32), 1,
            )

    def run_attention(
        self, query, kv_cache, regions, block_table, requests, positions, out, scale,
        *, prefill_chunks=None, k_scale=None, v_scale=None,
    ):
        # vLLM calls this once per KV group, including for noncontiguous group
        # views. Each prefill row gets its request's page table and absolute
        # position. The upstream paged kernel masks future tokens in the last
        # selected region and applies the same attention scale as decode.
        if kv_cache.shape[1] != 1:
            raise ValueError("Step-5 RTX prefill expects one KV group per call")
        if block_table.shape[0] == 1:
            tables = block_table.expand(query.shape[0], -1)
        else:
            tables = block_table.index_select(0, requests.long())
        sparse_decode_attention(
            query, kv_cache, regions, tables, positions.contiguous(),
            positions >= 0, out, scale=scale, query_len=1,
            splits=sparse_decode_splits(query.shape[0]), k_scale=k_scale, v_scale=v_scale,
        )


def select_rtx_regions(scores, current, topk):
    """Stable top-k historical IDs, left-padded, followed by the current region."""
    width = scores.shape[1]
    k = min(topk, width)
    current = current.long().reshape(-1, 1)
    ids = torch.arange(width, device=scores.device)
    if width <= topk:
        history = ids - (k - current.clamp(0, k))
    else:
        # Stable descending order makes smaller IDs win at an equal cutoff.
        live_scores = scores.masked_fill(ids >= current, -float("inf"))
        history = torch.argsort(live_scores, dim=-1, descending=True, stable=True)[:, :k]
    history = torch.where((history >= 0) & (history < current), history, -1)
    if width > topk:
        history = torch.sort(history, dim=-1).values
    return torch.cat((history, current), dim=-1)


class RTXSlidingWindowAttention(Step5SplitKVFlashAttentionImpl):
    def forward(
        self, layer, query, key, value, kv_cache, attn_metadata,
        output=None, output_scale=None, output_block_scale=None,
    ):
        if output_scale is not None or output_block_scale is not None:
            raise ValueError("Step-5 RTX requires BF16 attention outputs")
        if output is None:
            output = torch.empty_like(query)
        if attn_metadata is None or not attn_metadata.num_actual_tokens:
            return output.zero_()
        if kv_cache.dtype != torch.bfloat16 or query.dtype != torch.bfloat16:
            raise ValueError("Step-5 RTX requires a BF16 KV cache")
        n = attn_metadata.num_actual_tokens
        output[n:].zero_()
        keys, values = self._split_kv_cache(kv_cache)
        run_window_attention(query[:n], keys, values, output[:n], attn_metadata,
                             self.scale, self.sliding_window, self.logits_soft_cap)
        return output


def run_window_attention(query, keys, values, output, metadata, scale, window, softcap=0.0):
    unified_attention(
        q=query, k=keys, v=values, out=output,
        cu_seqlens_q=metadata.query_start_loc, max_seqlen_q=metadata.max_query_len,
        seqused_k=metadata.seq_lens, max_seqlen_k=metadata.max_seq_len,
        softmax_scale=scale, causal=metadata.causal,
        window_size=window, block_table=metadata.block_table,
        softcap=softcap, q_descale=None, k_descale=None, v_descale=None,
    )
