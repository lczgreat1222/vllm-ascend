# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Exact HiF4 Q/K simulation for DeepSeek-V4.1 Lightning Indexer on Ascend A5.

Instead of feeding HiF4-dequantized Q/K into the A5 MXFP4 indexer op (which
would double-quantize HiF4 -> MXFP4 and degrade TopK recall), this module:
  1. Applies exact HiF4 quantize-dequantize (`quant_dequant_hif4`) to BF16
     indexer Q and K along head_dim=128 (2 x 64-element HiF4 blocks).
  2. Stores the HiF4-QDQ'd BF16 K rows into the strided paged index cache.
  3. Runs native BF16 `torch_npu.npu_lightning_indexer` (`layout_query="TND"`,
     `layout_key="PA_BSND"`, `sparse_mode=3`), achieving 100% bit-exact TopK
     selection with respect to exact HiF4 Q/K dot products and full ACLGraph
     compatibility.
"""

from __future__ import annotations

import torch
import torch_npu
from vllm.triton_utils import tl, triton

from vllm_ascend.ops.triton.prepare_indexer_indices import prepare_indexer_indices
from vllm_ascend.ops.triton.triton_utils import get_vectorcore_num
from vllm_ascend.quantization.methods.w4a4.w4a4_hifp4 import quant_dequant_hif4

_INDEXER_WIDTH = 128


@triton.jit
def _scatter_bf16_indexer_cache_kernel(
    input_ptr,
    slots_ptr,
    cache_ptr,
    num_rows,
    PAGE_STRIDE,
    ROW_STRIDE,
    BLOCK_WIDTH: tl.constexpr,
):
    pid = tl.program_id(0)
    num_progs = tl.num_programs(0)
    offsets = tl.arange(0, BLOCK_WIDTH)
    page_stride = PAGE_STRIDE.to(tl.int64)
    row_stride = ROW_STRIDE.to(tl.int64)
    row = pid
    while row < num_rows:
        page = tl.load(slots_ptr + row * 2).to(tl.int64)
        slot = tl.load(slots_ptr + row * 2 + 1).to(tl.int64)
        valid = (page >= 0) & (slot >= 0)
        vals = tl.load(input_ptr + row * BLOCK_WIDTH + offsets)
        dst_base = page * page_stride + slot * row_stride
        tl.store(cache_ptr + dst_base + offsets, vals, mask=valid)
        row += num_progs


def quant_dequant_hif4_indexer_query(query: torch.Tensor) -> tuple[torch.Tensor, None]:
    """Apply exact HiF4 pseudo-quantization to indexer Q [..., 128]."""
    if query.shape[-1] != _INDEXER_WIDTH:
        raise ValueError(f"HiF4 indexer query width must be {_INDEXER_WIDTH}, got {query.shape[-1]}")
    if query.numel() == 0:
        return query, None
    q_bf16 = query if query.dtype == torch.bfloat16 else query.to(torch.bfloat16)
    q_qdq = quant_dequant_hif4(q_bf16.contiguous(), use_triton=True)
    return q_qdq, None


def write_hif4_bf16_indexer_cache(
    x: torch.Tensor,
    slots: torch.Tensor,
    bf16_cache: torch.Tensor,
) -> None:
    """Apply exact HiF4 QDQ to K[T, 128] and scatter into strided BF16 PA_BSND cache."""
    if x.ndim != 2 or x.shape[1] != _INDEXER_WIDTH:
        raise ValueError(f"index K must be [T,{_INDEXER_WIDTH}], got {tuple(x.shape)}")
    if slots.shape != (x.shape[0], 2) or slots.dtype not in (torch.int32, torch.int64):
        raise ValueError(f"slots must be INT32/64[T,2], got {slots.dtype}{tuple(slots.shape)}")
    expected_tail = (1, _INDEXER_WIDTH)
    if bf16_cache.ndim != 4 or tuple(bf16_cache.shape[2:]) != expected_tail:
        raise ValueError(f"BF16 index cache must end in {expected_tail}, got {tuple(bf16_cache.shape)}")
    if bf16_cache.dtype != torch.bfloat16:
        raise ValueError(f"HiF4 index cache must be bfloat16, got {bf16_cache.dtype}")
    num_rows = x.shape[0]
    if num_rows == 0:
        return

    x_bf16 = x if x.dtype == torch.bfloat16 else x.to(torch.bfloat16)
    x_qdq = quant_dequant_hif4(x_bf16.contiguous(), use_triton=True)

    if x_qdq.device.type == "npu":
        grid = (min(num_rows, get_vectorcore_num()),)
        _scatter_bf16_indexer_cache_kernel[grid](
            x_qdq,
            slots.contiguous(),
            bf16_cache,
            num_rows,
            int(bf16_cache.stride(0)),
            int(bf16_cache.stride(1)),
            BLOCK_WIDTH=_INDEXER_WIDTH,
        )
        return

    # CPU fallback for unit tests.
    pages = slots[:, 0].to(torch.long)
    offsets = slots[:, 1].to(torch.long)
    valid = (pages >= 0) & (offsets >= 0)
    if valid.any():
        bf16_cache[pages[valid], offsets[valid], 0] = x_qdq[valid]


def _run_lightning_indexer_bf16(
    q: torch.Tensor,
    k_cache: torch.Tensor,
    w: torch.Tensor,
    actual_seq_lengths_query: torch.Tensor,
    actual_seq_lengths_key: torch.Tensor,
    block_table: torch.Tensor,
    topk: int,
) -> torch.Tensor:
    indices, _ = torch_npu.npu_lightning_indexer(
        q,
        k_cache,
        w,
        actual_seq_lengths_query=actual_seq_lengths_query,
        actual_seq_lengths_key=actual_seq_lengths_key,
        block_table=block_table,
        layout_query="TND",
        layout_key="PA_BSND",
        sparse_count=topk,
        sparse_mode=3,
    )
    return indices.squeeze(1)


def run_hif4_bf16_indexer(
    query: torch.Tensor,
    weights: torch.Tensor,
    positions: torch.Tensor,
    source_cache: tuple[torch.Tensor, ...],
    source_metadata,
    *,
    topk: int,
    compress_ratio: int,
    candidates: torch.Tensor | None,
    topk_lengths: torch.Tensor | None,
    indices_output: torch.Tensor | None,
    quantized_query: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor | None]:
    """Run exact BF16 `npu_lightning_indexer` on HiF4-QDQ'd Q and paged K cache."""
    if quantized_query is None:
        q, _ = quant_dequant_hif4_indexer_query(query)
    else:
        q = quantized_query
    if q.dtype != torch.bfloat16 or not q.is_contiguous():
        q = q.to(torch.bfloat16).contiguous()
    w = weights.to(torch.bfloat16).contiguous()
    k_cache = source_cache[0]

    num_reqs = int(source_metadata.cache_seq_lens.shape[0])
    block_table = source_metadata.block_table[:num_reqs]
    if block_table.dtype != torch.int32:
        block_table = block_table.to(torch.int32)

    max_query_len = int(getattr(source_metadata, "max_query_len", 1))
    if compress_ratio == 1 or max_query_len <= 1:
        # Exact single-call path for all decode / ACLGraph steps and all compress_ratio == 1 layers.
        aq = source_metadata.query_start_loc[1 : num_reqs + 1]
        if aq.dtype != torch.int32:
            aq = aq.to(torch.int32)
        ak = source_metadata.cache_seq_lens[:num_reqs]
        if ak.dtype != torch.int32:
            ak = ak.to(torch.int32)
        raw_indices = _run_lightning_indexer_bf16(q, k_cache, w, aq, ak, block_table, topk)
    else:
        # Eager prefill / chunked-prefill / mixed-batch path for compress_ratio > 1.
        # Within each phase p in [0, compress_ratio), token positions advance by
        # `compress_ratio` per step, so visible compressed K count `(pos + 1) // compress_ratio`
        # increases by exactly +1 per step — matching `sparse_mode=3` right-aligned causal masking.
        device = q.device
        raw_indices = torch.full((q.shape[0], topk), -1, dtype=torch.int32, device=device)
        qsl_cpu = getattr(source_metadata, "query_start_loc_cpu", None)
        if qsl_cpu is None or qsl_cpu.numel() < num_reqs + 1:
            qsl_cpu = source_metadata.query_start_loc[: num_reqs + 1].cpu()
        qsl_list = qsl_cpu[: num_reqs + 1].tolist()

        for phase in range(compress_ratio):
            tok_indices: list[int] = []
            req_indices: list[int] = []
            cum_q_lens: list[int] = []
            last_tok_indices: list[int] = []
            running_q = 0
            for r in range(num_reqs):
                start = qsl_list[r]
                end = qsl_list[r + 1]
                first = start + phase
                if first >= end:
                    continue
                phase_toks = list(range(first, end, compress_ratio))
                tok_indices.extend(phase_toks)
                req_indices.append(r)
                running_q += len(phase_toks)
                cum_q_lens.append(running_q)
                last_tok_indices.append(phase_toks[-1])
            if not tok_indices:
                continue

            tok_idx_t = torch.tensor(tok_indices, dtype=torch.long, device=device)
            req_idx_t = torch.tensor(req_indices, dtype=torch.long, device=device)
            last_idx_t = torch.tensor(last_tok_indices, dtype=torch.long, device=device)
            aq_p = torch.tensor(cum_q_lens, dtype=torch.int32, device=device)
            ak_p = ((positions.index_select(0, last_idx_t) + 1) // compress_ratio).to(torch.int32)
            bt_p = block_table.index_select(0, req_idx_t)
            q_p = q.index_select(0, tok_idx_t).contiguous()
            w_p = w.index_select(0, tok_idx_t).contiguous()
            idx_p = _run_lightning_indexer_bf16(q_p, k_cache, w_p, aq_p, ak_p, bt_p, topk)
            raw_indices.index_copy_(0, tok_idx_t, idx_p)

    selected = prepare_indexer_indices(
        raw_indices,
        positions,
        compress_ratio,
        lengths_output=topk_lengths,
        indices_output=indices_output,
    )
    return selected, candidates
