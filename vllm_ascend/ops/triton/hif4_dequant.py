#
# Copyright (c) 2026 Huawei Technologies Co., Ltd. All Rights Reserved.
# This file is a part of the vllm-ascend project.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
#
"""Ascend Triton kernels for HiF4 (W4A4_HIFP4) online MoE dequantization and QDQ.

Design highlights for ACLGraph + active-expert-only execution:
  1. ``compute_active_experts_triton`` scans ``group_list`` on device (supporting
     both cumulative MC2 ``group_list_type=0`` and count ``group_list_type=1``)
     and writes ``active_ids[E]`` plus ``meta = [num_active, total_valid_rows]``
     with zero CPU-NPU synchronization.
  2. ``dequantize_hif4_bt_triton`` decodes byte-major ``[E, IN/2, OUT]`` packed
     weights directly into contiguous ``[E, IN, OUT]`` BF16 with a static grid
     (``get_vectorcore_num()``) and device-side loop bound ``meta[0]``. Both
     little-endian (msmodelslim >= 10056b09 / device layout) and legacy
     big-endian scale words are supported natively without load-time bit flips.
  3. ``quant_dequant_hif4_triton`` fuses the ~35-op three-level HiF4 activation
     fake-quantization chain into a single persistent VectorCore kernel and
     optionally bounds work to ``valid_rows_ptr`` (``meta[1]``) so padded MC2
     tail rows are skipped while keeping ACLGraph shapes and grids static.
"""

import torch
from vllm.triton_utils import tl, triton

from vllm_ascend.ops.triton.triton_utils import get_vectorcore_num

_QDQ_BLOCK_G = 32


@triton.jit
def _hif4_active_index_kernel(
    group_list,
    active_ids,
    meta,
    NUM_EXPERTS: tl.constexpr,
    BLOCK: tl.constexpr,
    CUMULATIVE: tl.constexpr,
):
    """Collect active expert IDs and total valid token count on device.

    Writes:
      - ``active_ids[:num_active]``: indices of experts with > 0 routed rows.
      - ``meta[0]``: ``num_active`` (int64).
      - ``meta[1]``: ``total_valid_rows`` across all local experts (int64).
    """
    idx = tl.arange(0, BLOCK)
    valid = idx < NUM_EXPERTS
    current = tl.load(group_list + idx, mask=valid, other=0).to(tl.int64)
    if CUMULATIVE:
        previous = tl.load(group_list + idx - 1, mask=valid & (idx > 0), other=0).to(tl.int64)
        counts = current - previous
        total_rows = tl.load(group_list + (NUM_EXPERTS - 1)).to(tl.int64)
    else:
        counts = current
        total_rows = tl.sum(counts, 0)
    active = valid & (counts > 0)
    rank = tl.cumsum(active.to(tl.int64), 0) - 1
    tl.store(active_ids + rank, idx.to(tl.int32), mask=active)
    tl.store(meta, tl.sum(active.to(tl.int64), 0))
    tl.store(meta + 1, total_rows)


def compute_active_experts_triton(
    group_list: torch.Tensor,
    group_list_type: int,
    num_experts: int,
    *,
    active_ids: torch.Tensor | None = None,
    meta: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Compute compact active expert IDs and ``meta=[num_active, total_valid_rows]`` on NPU."""
    if group_list.numel() != num_experts:
        raise ValueError(
            f"HiF4 active index expects one group entry per expert, got {group_list.numel()} for {num_experts} experts"
        )
    device = group_list.device
    if active_ids is None:
        active_ids = torch.empty(num_experts, dtype=torch.int32, device=device)
    if meta is None:
        meta = torch.empty(2, dtype=torch.int64, device=device)
    if num_experts == 0:
        meta.zero_()
        return active_ids, meta
    group_list = group_list.contiguous()
    block = max(16, triton.next_power_of_2(num_experts))
    _hif4_active_index_kernel[(1,)](
        group_list,
        active_ids,
        meta,
        NUM_EXPERTS=num_experts,
        BLOCK=block,
        CUMULATIVE=int(group_list_type) == 0,
        enable_fp_fusion=False,
    )
    return active_ids, meta


@triton.jit
def _hif4_dequant_bt_kernel(
    packed,
    scales,
    active_ids,
    meta,
    output,
    IN: tl.constexpr,
    OUT: tl.constexpr,
    BLOCK_O: tl.constexpr,
    G_TILE: tl.constexpr,
    LITTLE_ENDIAN: tl.constexpr,
    ALL_EXPERTS: tl.constexpr,
    NUM_EXPERTS: tl.constexpr,
):
    """Decode byte-major packed weights ``[E, IN/2, OUT]`` straight into ``[E, IN, OUT]`` BF16.

    Each packed byte ``packed[e, b, o]`` holds two adjacent 4-bit sign-magnitude
    nibbles for inputs ``2b`` (low) and ``2b + 1`` (high) along output ``o``.
    Because ``(2b) // 4 == (2b + 1) // 4 == b // 2`` and ``(2b) // 8 == b // 4``,
    both nibbles in a byte ALWAYS share the exact same Lv1, Lv2, and Lv3 scale.
    Furthermore, ``Lv2 * Lv3 * 0.25 = 2^(k2 + k3 - 2)`` is folded directly into
    the IEEE-754 FP32 exponent of the E6M2 base factor with a single integer add
    and bitcast (zero FP32 scale multiplies, bit-exact in BF16).
    """
    HALF_IN: tl.constexpr = IN // 2
    GROUPS: tl.constexpr = IN // 64
    O_TILES: tl.constexpr = (OUT + BLOCK_O - 1) // BLOCK_O
    G_BLOCKS: tl.constexpr = (GROUPS + G_TILE - 1) // G_TILE
    WORK_PER_EXPERT: tl.constexpr = G_BLOCKS * O_TILES

    j = tl.arange(0, 32)
    o_off = tl.arange(0, BLOCK_O)
    if LITTLE_ENDIAN:
        # Device layout (msmodelslim >= 10056b09):
        #   bits [0:8]   = Lv1 E6M2
        #   bits [8:16]  = Lv2 (LSB first, 8 groups of 4 bytes)
        #   bits [16:32] = Lv3 low+high bytes (LSB first, 16 groups of 2 bytes)
        lv2_shift = 8 + j // 4
        lv3_shift = 16 + j // 2
    else:
        # Legacy big-endian layout:
        #   bits [24:32] = Lv1 E6M2
        #   bits [16:24] = Lv2 (MSB first)
        #   bits [0:8]   = Lv3 low byte (sub-groups 0..7, MSB first)
        #   bits [8:16]  = Lv3 high byte (sub-groups 8..15, MSB first)
        lv2_shift = 23 - j // 4
        lv3_shift = tl.where(j < 16, 7 - j // 2, 23 - j // 2)

    if ALL_EXPERTS:
        total = NUM_EXPERTS * WORK_PER_EXPERT
    else:
        total = tl.load(meta).to(tl.int64) * WORK_PER_EXPERT

    for idx in range(tl.program_id(0), total, tl.num_programs(0)):
        slot = idx // WORK_PER_EXPERT
        rem = idx % WORK_PER_EXPERT
        gb = rem // O_TILES
        o = (rem % O_TILES) * BLOCK_O + o_off
        omask = o < OUT
        if ALL_EXPERTS:
            expert = tl.cast(slot, tl.int64)
        else:
            expert = tl.load(active_ids + slot).to(tl.int64)
        for t in tl.static_range(G_TILE):
            group = gb * G_TILE + t
            if group < GROUPS:
                raw = tl.load(
                    packed + expert * (HALF_IN * OUT) + (group * 32 + j)[:, None] * OUT + o[None, :],
                    mask=omask[None, :],
                    other=0,
                ).to(tl.int32)
                bits = tl.load(
                    scales + expert * (GROUPS * OUT) + group * OUT + o,
                    mask=omask,
                    other=0,
                ).to(tl.uint32)

                if LITTLE_ENDIAN:
                    factor_bits = (bits & 255).to(tl.int32)
                else:
                    factor_bits = ((bits >> 24) & 255).to(tl.int32)

                # E6M2 bias 48 -> FP32 bias 127 (+79), with *0.25 (-2) folded in -> +77.
                # Exponent range [77..142] is always normal positive FP32 (sign bit 0).
                base_fp32_bits = ((((factor_bits >> 2) & 63) + 77) << 23) | ((factor_bits & 3) << 21)
                k2 = ((bits[None, :] >> lv2_shift[:, None]) & 1).to(tl.int32)
                k3 = ((bits[None, :] >> lv3_shift[:, None]) & 1).to(tl.int32)
                scale = (base_fp32_bits[None, :] + ((k2 + k3) << 23)).to(tl.float32, bitcast=True)

                lo = raw & 15
                hi = (raw >> 4) & 15
                v_lo = (lo & 7).to(tl.float32) * scale
                v_hi = (hi & 7).to(tl.float32) * scale
                v_lo = tl.where(((lo >> 3) & 1) == 1, -v_lo, v_lo)
                v_hi = tl.where(((hi >> 3) & 1) == 1, -v_hi, v_hi)

                out_base = expert * (IN * OUT)
                row = 2 * (group * 32 + j)
                tl.store(
                    output + out_base + row[:, None] * OUT + o[None, :],
                    v_lo.to(tl.bfloat16),
                    mask=omask[None, :],
                )
                tl.store(
                    output + out_base + (row + 1)[:, None] * OUT + o[None, :],
                    v_hi.to(tl.bfloat16),
                    mask=omask[None, :],
                )


def dequantize_hif4_bt_triton(
    packed_weight: torch.Tensor,
    packed_scale: torch.Tensor,
    *,
    little_endian: bool = True,
    active_ids: torch.Tensor | None = None,
    meta: torch.Tensor | None = None,
    group_list: torch.Tensor | None = None,
    group_list_type: int = 0,
    out: torch.Tensor | None = None,
    block_o: int | None = None,
    g_tile: int = 1,
) -> torch.Tensor:
    """Decode byte-major packed experts ``[E, IN/2, OUT]`` into ``[E, IN, OUT]`` BF16.

    When ``active_ids`` and ``meta`` are supplied (or derived from ``group_list``),
    only experts owning at least one routed row are decoded while keeping output
    shape and launch grid static for ACLGraph capture/replay.
    """
    if packed_weight.dim() != 3 or packed_scale.dim() != 3:
        raise ValueError("HiF4 byte-major decode expects 3D packed weight and scale")
    num_experts, half_in, out_dim = packed_weight.shape
    in_dim = half_in * 2
    if in_dim % 64 != 0:
        raise ValueError(f"HiF4 input dimension must be divisible by 64, got {in_dim}")
    expected_scale_shape = (num_experts, in_dim // 64, out_dim)
    if tuple(packed_scale.shape) != expected_scale_shape:
        raise ValueError(f"HiF4 byte-major scale must be {expected_scale_shape}, got {tuple(packed_scale.shape)}")

    if out is None:
        output = torch.empty((num_experts, in_dim, out_dim), dtype=torch.bfloat16, device=packed_weight.device)
    else:
        expected_out_shape = (num_experts, in_dim, out_dim)
        if tuple(out.shape) != expected_out_shape or out.dtype != torch.bfloat16 or not out.is_contiguous():
            raise ValueError(
                f"HiF4 output buffer must be contiguous BF16 {expected_out_shape}, "
                f"got {tuple(out.shape)} {out.dtype} contiguous={out.is_contiguous()}"
            )
        output = out

    if output.numel() == 0:
        return output

    all_experts = False
    if active_ids is None or meta is None:
        if group_list is None or not torch.is_tensor(group_list) or group_list.numel() == 0:
            all_experts = True
            # Dummy pointers never dereferenced when ALL_EXPERTS=True.
            active_ids = packed_weight
            meta = packed_weight
        else:
            active_ids, meta = compute_active_experts_triton(
                group_list,
                group_list_type,
                num_experts,
            )

    if block_o is None:
        block_o = min(512, max(64, triton.next_power_of_2(out_dim)))

    _hif4_dequant_bt_kernel[(get_vectorcore_num(),)](
        packed_weight,
        packed_scale.view(torch.int32),
        active_ids,
        meta,
        output,
        IN=in_dim,
        OUT=out_dim,
        BLOCK_O=block_o,
        G_TILE=g_tile,
        LITTLE_ENDIAN=little_endian,
        ALL_EXPERTS=all_experts,
        NUM_EXPERTS=num_experts,
        enable_fp_fusion=False,
    )
    return output


@triton.jit
def _bf16(x):
    """Round an FP32 value the way a BF16 elementwise op would."""
    return x.to(tl.bfloat16).to(tl.float32)


@triton.jit
def _round_half_even(x):
    """Match ``torch.round()`` (round half to even)."""
    floor = tl.floor(x)
    frac = x - floor
    bump = (frac > 0.5) | ((frac == 0.5) & ((floor % 2.0) != 0.0))
    return tl.where(bump, floor + 1.0, floor)


@triton.jit(do_not_specialize=["max_groups"])
def _hif4_qdq_kernel(
    x_ptr,
    out_ptr,
    valid_rows_ptr,
    max_groups,
    GROUPS_PER_ROW: tl.constexpr,
    BLOCK_G: tl.constexpr,
    USE_VALID_ROWS: tl.constexpr,
):
    """Persistent three-level HiF4 fake-quantization kernel along groups of 64.

    Mirrors ``_quantize_hif4_kernel`` bit-for-bit on BF16 inputs. When
    ``USE_VALID_ROWS=True``, reads ``valid_rows`` from device memory and stops
    at ``valid_rows * GROUPS_PER_ROW``, skipping padded MC2 tail rows while
    keeping shapes and launch grids static for ACLGraph.
    """
    max_groups_i64 = tl.cast(max_groups, tl.int64)
    if USE_VALID_ROWS:
        valid_rows = tl.load(valid_rows_ptr).to(tl.int64)
        total_groups = tl.minimum(valid_rows * GROUPS_PER_ROW, max_groups_i64)
    else:
        total_groups = max_groups_i64

    num_blocks = (total_groups + BLOCK_G - 1) // BLOCK_G
    cols = tl.arange(0, 64)
    # bf16(1/7) = 0.142578125; inlined so constant folding never keeps fp32 1/7.
    div7 = tl.full((1,), 0.142578125, tl.float32)

    for block in range(tl.program_id(0), num_blocks, tl.num_programs(0)):
        gid = tl.cast(block, tl.int64) * BLOCK_G + tl.arange(0, BLOCK_G)
        gmask = gid < total_groups
        ptr = x_ptr + gid[:, None] * 64 + cols[None, :]
        x = tl.load(ptr, mask=gmask[:, None], other=0.0).to(tl.float32)

        x_abs = tl.abs(x)
        sign = tl.where(x < 0.0, -1.0, tl.where(x > 0.0, 1.0, 0.0))

        xa = tl.reshape(x_abs, [BLOCK_G, 8, 2, 4])
        sg = tl.reshape(sign, [BLOCK_G, 8, 2, 4])
        m3 = tl.max(xa, axis=3)  # [G, 8, 2] per 4 values
        m2 = tl.max(m3, axis=2)  # [G, 8]    per 8 values
        m1 = tl.max(m2, axis=1)  # [G]       per 64 values

        sf = _bf16(m1 * div7)
        sf = tl.maximum(sf, 3.552713678800501e-15)  # 2**-48

        # Stage 1: BF16 mantissa pre-rounding (matches reference FP32 formula).
        e_sf = tl.floor(tl.log2(sf))
        exp2_e = tl.exp2(e_sf)
        mant_sf = sf / exp2_e * 128.0
        sf = _round_half_even(mant_sf) / 128.0 * exp2_e

        # Stage 2: E6M2 rounding (2-bit mantissa).
        e_sf2 = tl.floor(tl.log2(sf))
        sf = _round_half_even(sf * tl.exp2(2.0 - e_sf2)) * tl.exp2(e_sf2 - 2.0)

        rec_sf = _bf16(1.0 / sf)

        lv2 = _bf16(m2 * rec_sf[:, None])
        lv2 = tl.where(lv2 >= 4.0, 2.0, 1.0)
        lv3 = _bf16(_bf16(m3 * rec_sf[:, None, None]) / lv2[:, :, None])
        lv3 = tl.where(lv3 >= 2.0, 2.0, 1.0)

        lv2_b = lv2[:, :, None, None]
        lv3_b = lv3[:, :, :, None]
        val = _bf16(xa / lv2_b)
        val = _bf16(val / lv3_b)
        val = _bf16(val * rec_sf[:, None, None, None])
        val = _bf16(val * 4.0 + 0.5)
        val = _bf16(tl.floor(val) * 0.25)
        val = tl.minimum(val, 1.75)

        y = _bf16(sg * val)
        y = _bf16(y * lv2_b)
        y = _bf16(y * lv3_b)
        y = y * sf[:, None, None, None]  # bf16 * fp32 -> fp32, rounded to bf16 on store
        flat = tl.reshape(y, [BLOCK_G, 64])
        tl.store(out_ptr + gid[:, None] * 64 + cols[None, :], flat.to(tl.bfloat16), mask=gmask[:, None])


def quant_dequant_hif4_triton(
    x: torch.Tensor,
    *,
    valid_rows_ptr: torch.Tensor | None = None,
    block_g: int = _QDQ_BLOCK_G,
) -> torch.Tensor:
    """Fused Triton replacement for ``quant_dequant_hif4`` on contiguous BF16 NPU tensors."""
    shape = x.shape
    last = shape[-1]
    if last % 64 != 0:
        raise ValueError(f"HiF4 pseudo quantization needs a multiple of 64, got {last}")
    flat = x.reshape(-1, last)
    out = torch.empty_like(flat)
    if flat.numel() == 0:
        return out.view(shape)
    max_groups = flat.numel() // 64
    groups_per_row = last // 64
    max_blocks = triton.cdiv(max_groups, block_g)
    grid = (min(max_blocks, get_vectorcore_num()),)
    use_valid_rows = valid_rows_ptr is not None
    _hif4_qdq_kernel[grid](
        flat,
        out,
        valid_rows_ptr if use_valid_rows else flat,
        max_groups,
        GROUPS_PER_ROW=groups_per_row,
        BLOCK_G=block_g,
        USE_VALID_ROWS=use_valid_rows,
        enable_fp_fusion=False,
    )
    return out.view(shape)
