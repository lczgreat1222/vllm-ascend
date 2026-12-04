# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Unit tests for exact HiF4 Q/K simulation in DeepSeek-V4.1 Lightning Indexer."""

from types import SimpleNamespace
from unittest.mock import patch

import pytest
import torch

from vllm_ascend.models.deepseek_v41.cache_config import make_index_cache_spec
from vllm_ascend.ops.triton.hif4_indexer import (
    quant_dequant_hif4_indexer_query,
    run_hif4_bf16_indexer,
    write_hif4_bf16_indexer_cache,
)
from vllm_ascend.ops.triton.triton_utils import init_device_properties_triton
from vllm_ascend.quantization.methods.w4a4.w4a4_hifp4 import quant_dequant_hif4

_HAS_NPU = hasattr(torch, "npu") and torch.npu.is_available()


@pytest.fixture(scope="module", autouse=True)
def _init_triton_device_props():
    if _HAS_NPU:
        init_device_properties_triton()


def _make_strided_bf16_cache(num_blocks: int, block_size: int, head_dim: int, extra_elems: int, device):
    """Create a page-strided PA_BSND BF16 cache matching DeepSeek-V4.1 shared pool layout."""
    block_elems = block_size * head_dim
    stride0 = block_elems + extra_elems
    backing = torch.full((num_blocks * stride0,), -9.0, dtype=torch.bfloat16, device=device)
    view = torch.as_strided(
        backing,
        (num_blocks, block_size, 1, head_dim),
        (stride0, head_dim, head_dim, 1),
    )
    return backing, view


def _pytorch_ref_indexer_topk(
    q_qdq: torch.Tensor,
    k_flat_qdq: list[torch.Tensor],
    w: torch.Tensor,
    qsl: list[int],
    positions: list[int],
    compress_ratio: int,
    topk: int,
):
    """Exact PyTorch reference for lightning indexer ReLU(Q @ K^T) weighted sum."""
    ref_sets = []
    ref_lens = []
    num_reqs = len(qsl) - 1
    for r in range(num_reqs):
        start, end = qsl[r], qsl[r + 1]
        k_req = k_flat_qdq[r].float()  # [S_k, D]
        for tok in range(start, end):
            pos = positions[tok]
            vis = min((pos + 1) // compress_ratio, k_req.shape[0])
            ref_lens.append(min(vis, topk))
            if vis == 0:
                ref_sets.append(set())
                continue
            q_tok = q_qdq[tok].float()  # [H, D]
            w_tok = w[tok].float()  # [H]
            scores = torch.relu(q_tok @ k_req[:vis].T)  # [H, vis]
            agg = (scores * w_tok[:, None]).sum(dim=0)  # [vis]
            k_take = min(vis, topk)
            _, idx = torch.topk(agg, k_take)
            ref_sets.append(set(idx.cpu().tolist()))
    return ref_sets, ref_lens


def test_make_index_cache_spec_hif4(monkeypatch):
    with patch("vllm_ascend.models.deepseek_v41.cache_config.uses_a5_packed_cache", return_value=True):
        monkeypatch.setenv("VLLM_ASCEND_HIF4_INDEXER", "0")
        spec_mxfp4 = make_index_cache_spec(block_size=128, head_size=128, compress_ratio=1)
        assert spec_mxfp4.dtype == torch.uint8
        assert spec_mxfp4.head_size == 64
        assert spec_mxfp4.scale_dim == 4

        monkeypatch.setenv("VLLM_ASCEND_HIF4_INDEXER", "1")
        spec_hif4 = make_index_cache_spec(block_size=128, head_size=128, compress_ratio=1)
        assert spec_hif4.dtype == torch.bfloat16
        assert spec_hif4.head_size == 128
        assert spec_hif4.scale_dim == 1
        assert spec_hif4.scale_dtype == torch.float16


@pytest.mark.parametrize("device", ["cpu", pytest.param("npu", marks=pytest.mark.skipif(not _HAS_NPU, reason="NPU required"))])
def test_quant_dequant_hif4_indexer_query_and_strided_cache(device):
    torch.manual_seed(42)
    q = torch.randn(6, 32, 128, dtype=torch.bfloat16, device=device)
    q_qdq, q_scale = quant_dequant_hif4_indexer_query(q)
    assert q_scale is None
    assert q_qdq.dtype == torch.bfloat16
    assert torch.equal(q_qdq, quant_dequant_hif4(q, use_triton=(device == "npu")))

    # Strided PA_BSND cache with non-contiguous page stride + invalid (-1) slots.
    num_blocks, block_size, head_dim = 4, 8, 128
    backing, cache_view = _make_strided_bf16_cache(num_blocks, block_size, head_dim, extra_elems=64, device=device)
    k_in = torch.randn(5, 128, dtype=torch.bfloat16, device=device)
    slots = torch.tensor([[0, 2], [-1, -1], [2, 7], [3, -1], [1, 0]], dtype=torch.int32, device=device)
    write_hif4_bf16_indexer_cache(k_in, slots, cache_view)

    k_expected = quant_dequant_hif4(k_in, use_triton=(device == "npu"))
    assert torch.equal(cache_view[0, 2, 0], k_expected[0])
    assert torch.equal(cache_view[2, 7, 0], k_expected[2])
    assert torch.equal(cache_view[1, 0, 0], k_expected[4])
    # Untouched sentinel slots stay -9.0
    assert torch.all(cache_view[0, 0, 0] == -9.0)
    assert torch.all(cache_view[3, 0, 0] == -9.0)


@pytest.mark.skipif(not _HAS_NPU, reason="NPU required for npu_lightning_indexer")
@pytest.mark.parametrize(
    "compress_ratio,q_lens,start_positions,k_lens",
    [
        # compress_ratio=1 prefill & chunked prefill
        (1, [12, 5], [0, 80], [12, 85]),
        # compress_ratio=1 decode including ak=0 padded dummy req
        (1, [1, 1, 1], [319, 1023, 0], [320, 1024, 0]),
        # compress_ratio=2 decode (even/odd positions + ak=0 dummy)
        (2, [1, 1, 1], [600, 601, 0], [300, 301, 0]),
        # compress_ratio=2 prefill (p0=0, odd and even q_lens)
        (2, [9, 6], [0, 0], [4, 3]),
        # compress_ratio=2 mixed batch + chunked prefill with odd & even p0
        (2, [1, 7, 1, 6], [50, 1, 0, 20], [25, 4, 0, 13]),
    ],
)
def test_run_hif4_bf16_indexer_npu_exact(compress_ratio, q_lens, start_positions, k_lens):
    torch.manual_seed(123)
    device = torch.device("npu")
    block_size = 64
    head_dim = 128
    num_heads = 32
    topk = 16
    num_reqs = len(q_lens)

    blocks_per_req = max(1, (max(k_lens) + block_size - 1) // block_size)
    total_blocks = num_reqs * blocks_per_req + 2
    _, k_cache = _make_strided_bf16_cache(total_blocks, block_size, head_dim, extra_elems=128, device=device)
    scale_dummy = torch.zeros((total_blocks, block_size, 1, 1), dtype=torch.float16, device=device)

    block_table = torch.zeros((num_reqs, blocks_per_req), dtype=torch.int32, device=device)
    k_flat_qdq: list[torch.Tensor] = []
    next_block = 0
    for r, sk in enumerate(k_lens):
        if sk == 0:
            k_flat_qdq.append(torch.empty((0, head_dim), dtype=torch.bfloat16, device=device))
            continue
        k_req = torch.randn(sk, head_dim, dtype=torch.bfloat16, device=device) * 0.5
        n_b = (sk + block_size - 1) // block_size
        pages = list(range(next_block, next_block + n_b))
        next_block += n_b
        for bi, p in enumerate(pages):
            block_table[r, bi] = p
        slots = torch.tensor(
            [[pages[i // block_size], i % block_size] for i in range(sk)],
            dtype=torch.int32,
            device=device,
        )
        write_hif4_bf16_indexer_cache(k_req, slots, k_cache)
        k_flat_qdq.append(quant_dequant_hif4(k_req, use_triton=True))

    qsl = [0]
    pos_list: list[int] = []
    for ql, p0 in zip(q_lens, start_positions):
        qsl.append(qsl[-1] + ql)
        pos_list.extend(range(p0, p0 + ql))
    total_q = qsl[-1]

    q = torch.randn(total_q, num_heads, head_dim, dtype=torch.bfloat16, device=device) * 0.5
    w = torch.rand(total_q, num_heads, dtype=torch.float32, device=device) + 0.1
    positions = torch.tensor(pos_list, dtype=torch.int64, device=device)

    q_qdq, _ = quant_dequant_hif4_indexer_query(q)
    meta = SimpleNamespace(
        query_start_loc=torch.tensor(qsl, dtype=torch.int32, device=device),
        query_start_loc_cpu=torch.tensor(qsl, dtype=torch.int32),
        cache_seq_lens=torch.tensor(k_lens, dtype=torch.int32, device=device),
        block_table=block_table,
        max_query_len=max(q_lens),
        max_cache_seq_len=max(k_lens),
    )

    indices_out = torch.full((total_q, topk), -1, dtype=torch.int32, device=device)
    lengths_out = torch.zeros((total_q, 1), dtype=torch.int32, device=device)
    selected, _ = run_hif4_bf16_indexer(
        q,
        w,
        positions,
        (k_cache, scale_dummy),
        meta,
        topk=topk,
        compress_ratio=compress_ratio,
        candidates=None,
        topk_lengths=lengths_out,
        indices_output=indices_out,
        quantized_query=q_qdq,
    )

    ref_sets, ref_lens = _pytorch_ref_indexer_topk(
        q_qdq, k_flat_qdq, w.to(torch.bfloat16), qsl, pos_list, compress_ratio, topk
    )
    assert lengths_out.squeeze(-1).cpu().tolist() == ref_lens
    for tok in range(total_q):
        expected_len = ref_lens[tok]
        got_row = selected[tok].cpu().tolist()
        valid_got = got_row[:expected_len]
        pad_got = got_row[expected_len:]
        assert all(v == -1 for v in pad_got), f"tok {tok}: expected -1 padding, got {pad_got}"
        if expected_len > 0:
            vis_bound = (pos_list[tok] + 1) // compress_ratio
            assert all(0 <= v < vis_bound for v in valid_got), f"tok {tok}: causal leak {valid_got} >= {vis_bound}"
            overlap = len(set(valid_got) & ref_sets[tok]) / expected_len
            assert overlap >= 0.99, f"tok {tok}: recall {overlap:.4f} too low"


@pytest.mark.skipif(not _HAS_NPU, reason="NPU required for NPUGraph test")
def test_run_hif4_bf16_indexer_npugraph():
    torch.manual_seed(7)
    device = torch.device("npu")
    B, block_size, head_dim, num_heads, topk = 4, 64, 128, 32, 32
    _, k_cache = _make_strided_bf16_cache(16, block_size, head_dim, extra_elems=64, device=device)
    scale_dummy = torch.zeros((16, block_size, 1, 1), dtype=torch.float16, device=device)

    # Pre-populate 2 blocks per active request.
    k_init = torch.randn(3 * 128, head_dim, dtype=torch.bfloat16, device=device)
    slots_init = torch.tensor([[i // block_size, i % block_size] for i in range(3 * 128)], dtype=torch.int32, device=device)
    write_hif4_bf16_indexer_cache(k_init, slots_init, k_cache)

    # Static buffers for ACLGraph capture (includes ak=0 padded dummy request at index 3).
    q_buf = torch.randn(B, num_heads, head_dim, dtype=torch.bfloat16, device=device)
    w_buf = torch.rand(B, num_heads, dtype=torch.float32, device=device) + 0.1
    k_new_buf = torch.randn(B, head_dim, dtype=torch.bfloat16, device=device)
    slots_new_buf = torch.tensor([[6, 0], [6, 1], [6, 2], [-1, -1]], dtype=torch.int32, device=device)
    pos_buf = torch.tensor([127, 127, 127, 0], dtype=torch.int64, device=device)
    qsl_buf = torch.arange(0, B + 1, dtype=torch.int32, device=device)
    ak_buf = torch.tensor([128, 128, 128, 0], dtype=torch.int32, device=device)
    bt_buf = torch.tensor([[0, 1], [2, 3], [4, 5], [0, 0]], dtype=torch.int32, device=device)
    idx_out_buf = torch.full((B, topk), -1, dtype=torch.int32, device=device)
    len_out_buf = torch.zeros((B, 1), dtype=torch.int32, device=device)
    meta = SimpleNamespace(
        query_start_loc=qsl_buf,
        query_start_loc_cpu=None,
        cache_seq_lens=ak_buf,
        block_table=bt_buf,
        max_query_len=1,
        max_cache_seq_len=128,
    )

    def step():
        write_hif4_bf16_indexer_cache(k_new_buf, slots_new_buf, k_cache)
        q_qdq, _ = quant_dequant_hif4_indexer_query(q_buf)
        run_hif4_bf16_indexer(
            q_buf,
            w_buf,
            pos_buf,
            (k_cache, scale_dummy),
            meta,
            topk=topk,
            compress_ratio=1,
            candidates=None,
            topk_lengths=len_out_buf,
            indices_output=idx_out_buf,
            quantized_query=q_qdq,
        )

    # Warmup then capture.
    step()
    torch.npu.synchronize()
    graph = torch.npu.NPUGraph()
    with torch.npu.graph(graph):
        step()
    torch.npu.synchronize()

    # Mutate inputs and verify graph replay matches eager bit-for-bit.
    q_buf.copy_(torch.randn_like(q_buf))
    w_buf.copy_(torch.rand_like(w_buf) + 0.1)
    k_new_buf.copy_(torch.randn_like(k_new_buf))
    graph.replay()
    torch.npu.synchronize()
    graph_idx = idx_out_buf.clone()
    graph_len = len_out_buf.clone()

    idx_out_buf.fill_(-1)
    len_out_buf.zero_()
    step()
    torch.npu.synchronize()
    assert torch.equal(graph_idx, idx_out_buf)
    assert torch.equal(graph_len, len_out_buf)
    assert graph_len.squeeze(-1).cpu().tolist() == [topk, topk, topk, 0]
