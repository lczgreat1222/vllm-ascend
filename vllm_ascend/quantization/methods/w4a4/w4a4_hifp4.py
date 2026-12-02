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

from typing import TYPE_CHECKING, Any

import torch
import torch.nn.functional as F
from vllm.config import get_current_vllm_config
from vllm.logger import logger

import vllm_ascend.envs as envs_ascend
from vllm_ascend.ascend_forward_context import _EXTRA_CTX, MoECommType
from vllm_ascend.ops.fused_moe.dataclass.fused_experts import build_fused_experts_input
from vllm_ascend.ops.fused_moe.dataclass.moe_mlp import MoEMlpComputeInput
from vllm_ascend.utils import maybe_trans_nz

from ..base import AscendLinearScheme, AscendMoEScheme, QuantType
from ..registry import register_scheme

try:
    import torch_npu
except ImportError:
    torch_npu = None  # type: ignore[assignment]

if TYPE_CHECKING:
    from vllm_ascend.ops.fused_moe.routed_experts import AscendRoutedExperts

_HIF4_BLOCK_SIZE = 64
_HIF4_SCALE_MIN_EXP = -48
_HIF4_E6M2_BIAS = 48
_BIT_WEIGHTS_LE = (1, 2, 4, 8, 16, 32, 64, 128)
_BIT_WEIGHTS_BE = (128, 64, 32, 16, 8, 4, 2, 1)
# Pre-allocated device caches so ACLGraph capture never triggers H2D aclrtMemcpy
# and online dequantization replaces ~25 elementwise kernels with 3 tiny L1 LUTs.
_BIT_MASK_CACHE: dict[tuple[torch.device, bool], torch.Tensor] = {}
_HIF4_BYTE_LUT_CACHE: dict[tuple[torch.device, torch.dtype], torch.Tensor] = {}
_E6M2_LUT_CACHE: dict[tuple[torch.device, int, torch.dtype], torch.Tensor] = {}
_BITS8_LUT_CACHE: dict[tuple[torch.device, bool, torch.dtype], torch.Tensor] = {}


def _get_bit_masks(device: torch.device, little_endian: bool) -> torch.Tensor:
    key = (device, little_endian)
    masks = _BIT_MASK_CACHE.get(key)
    if masks is None:
        bit_weights = _BIT_WEIGHTS_LE if little_endian else _BIT_WEIGHTS_BE
        masks = torch.tensor(bit_weights, dtype=torch.uint8, device=device)
        _BIT_MASK_CACHE[key] = masks
    return masks


def _get_hif4_byte_lut(device: torch.device, out_dtype: torch.dtype) -> torch.Tensor:
    """Return cached [256, 2] LUT mapping each packed uint8 byte -> (low_val, high_val)."""
    key = (device, out_dtype)
    lut = _HIF4_BYTE_LUT_CACHE.get(key)
    if lut is None:
        vals = torch.arange(256, dtype=torch.int32)
        low_nib = vals & 0x0F
        low_sign = 1.0 - 2.0 * ((low_nib >> 3) & 0x01).to(out_dtype)
        low_val = (low_nib & 0x07).to(out_dtype) * 0.25 * low_sign

        high_nib = (vals >> 4) & 0x0F
        high_sign = 1.0 - 2.0 * ((high_nib >> 3) & 0x01).to(out_dtype)
        high_val = (high_nib & 0x07).to(out_dtype) * 0.25 * high_sign

        lut = torch.stack((low_val, high_val), dim=-1).to(device=device).contiguous()
        _HIF4_BYTE_LUT_CACHE[key] = lut
    return lut


def _get_e6m2_lut(device: torch.device, bias: int, out_dtype: torch.dtype) -> torch.Tensor:
    """Return cached [256, 1] LUT mapping each unsigned E6M2 byte -> base scale."""
    key = (device, bias, out_dtype)
    lut = _E6M2_LUT_CACHE.get(key)
    if lut is None:
        vals = torch.arange(256, dtype=torch.int32)
        exp = ((vals >> 2) & 0x3F).to(torch.float32) - bias
        mant = (vals & 0x03).to(torch.float32) * 0.25 + 1.0
        lut = (mant * torch.exp2(exp)).to(out_dtype).unsqueeze(-1).to(device=device).contiguous()
        _E6M2_LUT_CACHE[key] = lut
    return lut


def _get_bits8_lut(device: torch.device, little_endian: bool, out_dtype: torch.dtype) -> torch.Tensor:
    """Return cached [256, 8] LUT mapping each uint8 byte -> 8 scale factors in {1.0, 2.0}."""
    key = (device, little_endian, out_dtype)
    lut = _BITS8_LUT_CACHE.get(key)
    if lut is None:
        vals = torch.arange(256, dtype=torch.uint8)
        bit_weights = _BIT_WEIGHTS_LE if little_endian else _BIT_WEIGHTS_BE
        masks = torch.tensor(bit_weights, dtype=torch.uint8)
        lut = (vals.unsqueeze(-1).bitwise_and(masks).ne(0).to(out_dtype) + 1.0).to(device=device).contiguous()
        _BITS8_LUT_CACHE[key] = lut
    return lut


def _prepopulate_hif4_luts(device: torch.device, little_endian: bool, out_dtype: torch.dtype = torch.bfloat16) -> None:
    """Pre-allocate all device LUTs before ACLGraph capture."""
    _get_bit_masks(device, little_endian)
    _get_hif4_byte_lut(device, out_dtype)
    _get_e6m2_lut(device, _HIF4_E6M2_BIAS, out_dtype)
    _get_bits8_lut(device, little_endian, out_dtype)


def _is_npu_stream_capturing() -> bool:
    if torch_npu is None:
        return False
    try:
        return bool(torch.npu.is_current_stream_capturing())
    except Exception:
        return False


def _quantize_hif4_kernel(x: torch.Tensor, qdim: int) -> torch.Tensor:
    """Core three-level HiF4 fake-quantization kernel along ``qdim``."""
    if x.shape[qdim] % _HIF4_BLOCK_SIZE != 0:
        raise ValueError(f"HiF4 quantization dimension must be divisible by {_HIF4_BLOCK_SIZE}, got {x.shape[qdim]}")

    x_unflat = x.unflatten(qdim, (-1, 8, 2, 4))
    man_bits = 3
    x_unsigned = torch.abs(x_unflat)
    sign = torch.sign(x_unflat)

    # Three-level max hierarchy: innermost 4 / middle 8 / outer 64 elements.
    max_lv3 = torch.max(x_unsigned, dim=qdim, keepdim=True)[0]
    max_lv2 = torch.max(max_lv3, dim=qdim - 1, keepdim=True)[0]
    max_lv1 = torch.max(max_lv2, dim=qdim - 2, keepdim=True)[0]

    # div7 = 1/7 allows L2 and L3 to each scale by up to 2x so the largest
    # value lands in [0, 2) after scaling, ready for 3-bit mantissa quant.
    div7 = torch.ones_like(max_lv1) / 7.0
    div7 = div7.to(torch.bfloat16).to(x.dtype)

    # Keep scale arithmetic in FP32 to avoid FP16 overflow during E6M2 rounding.
    scale_factor = (max_lv1 * div7).float()
    min_scale = max(2.0**_HIF4_SCALE_MIN_EXP, torch.finfo(x.dtype).tiny)
    scale_factor = scale_factor.clamp_min(min_scale)

    # Round scale_factor to BF16 mantissa (simulate hardware scale pre-rounding).
    e_sf = torch.floor(torch.log2(scale_factor))
    mant_sf = scale_factor / torch.exp2(e_sf) * 128.0
    scale_factor = torch.round(mant_sf) / 128.0 * torch.exp2(e_sf)

    # Round scale_factor to E6M2 (6-bit exponent with bias 48, 2-bit mantissa).
    e_sf = torch.floor(torch.log2(scale_factor))
    scale_factor = torch.round(scale_factor * torch.exp2(2.0 - e_sf)) * torch.exp2(e_sf - 2.0)

    # Per-sub-block dynamic 1-bit shifts (Lv2: 1 or 2, Lv3: 1 or 2).
    rec_sf = (1.0 / scale_factor).to(torch.bfloat16).to(x.dtype)
    scale_lv2 = torch.exp2((torch.clamp(max_lv2 * rec_sf, 0.0, 4.0) / 4.0).floor())
    scale_lv3 = torch.exp2((torch.clamp(max_lv3 * rec_sf / scale_lv2, 0.0, 2.0) / 2.0).floor())

    # 3-bit unsigned mantissa quantization: {0, 0.25, 0.5, ..., 1.75}.
    mant = x_unsigned / scale_lv2 / scale_lv3 * rec_sf
    mant = torch.floor(mant * (2 ** (man_bits - 1)) + 0.5) / (2 ** (man_bits - 1))
    upper_bound = 2.0 - 2.0 ** (-man_bits + 1)
    mant = torch.clamp_max(mant, max=upper_bound)

    out = sign * mant * scale_lv2 * scale_lv3 * scale_factor
    return out.flatten(qdim - 3, qdim)


def quant_dequant_hif4(x: torch.Tensor, quant_type: str = "hifx4", axe: int = -1) -> torch.Tensor:
    """Simulate a HiF4 quantize-dequantize round trip along ``axe``.

    HiF4 uses a three-level scale hierarchy per 64 values (8 x 2 x 4). Non-multiple
    dimensions are zero-padded to 64 and cropped back after fake quantization.
    """
    del quant_type  # Kept for caller compatibility.
    if x.ndim == 0:
        raise ValueError("HiF4 pseudo quantization requires a tensor with at least one dimension")
    if not -x.ndim <= axe < x.ndim:
        raise IndexError(f"HiF4 quantization axis {axe} is out of range for a {x.ndim}D tensor")
    if not x.is_floating_point():
        raise TypeError(f"HiF4 pseudo quantization requires a floating-point tensor, got {x.dtype}")
    if x.numel() == 0:
        return x

    axis = axe % x.ndim
    original_size = x.shape[axis]
    x_last = x.movedim(axis, -1) if axis != x.ndim - 1 else x
    padding = (-original_size) % _HIF4_BLOCK_SIZE
    if padding:
        pad_shape = (*x_last.shape[:-1], padding)
        x_last = torch.cat((x_last, x_last.new_zeros(pad_shape)), dim=-1)

    qdq_out = _quantize_hif4_kernel(x_last, -1)[..., :original_size]
    if axis != x.ndim - 1:
        qdq_out = qdq_out.movedim(-1, axis)
    return qdq_out.to(x.dtype)


def _unpack_uint8_to_bits_graph(
    u8_tensor: torch.Tensor,
    *,
    little_endian: bool = True,
    out_dtype: torch.dtype = torch.bfloat16,
) -> torch.Tensor:
    """Unpack each uint8 byte into 8 scale factors in {1.0, 2.0} via a 256x8 L1 LUT."""
    lut = _get_bits8_lut(u8_tensor.device, little_endian, out_dtype)
    return F.embedding(u8_tensor.to(torch.int32), lut)


def _decode_e6m2_bits_graph(
    f_u8: torch.Tensor,
    bias: int = _HIF4_E6M2_BIAS,
    out_dtype: torch.dtype = torch.bfloat16,
) -> torch.Tensor:
    """Decode unsigned E6M2 byte into floating-point base scale via a 256x1 L1 LUT."""
    lut = _get_e6m2_lut(f_u8.device, bias, out_dtype)
    return F.embedding(f_u8.to(torch.int32), lut).squeeze(-1)


def unpack_dynamic_hif4_tensor(
    packed_tensor: torch.Tensor,
    out_dtype: torch.dtype = torch.bfloat16,
) -> torch.Tensor:
    """Unpack uint8 HiF4 nibble-packed tensor (2 x 4-bit per byte) into signed mantissa values.

    Each 4-bit nibble uses sign-magnitude encoding:
      - bit 3: sign (0 -> +1, 1 -> -1)
      - bits [0:3]: unsigned 3-bit magnitude scaled by 0.25 -> {0, 0.25, ..., 1.75}
    """
    init_shape = packed_tensor.shape
    target_shape = init_shape[:-1] + (init_shape[-1] * 2,)
    packed_u8 = packed_tensor.view(torch.uint8) if packed_tensor.dtype == torch.int8 else packed_tensor.to(torch.uint8)

    # Low nibble -> even indices, high nibble -> odd indices.
    # Single 256x2 L1 LUT gather replaces 11 bitwise/shift/float/stack kernels
    # while remaining bit-exact and ACLGraph-safe.
    lut = _get_hif4_byte_lut(packed_u8.device, out_dtype)
    return F.embedding(packed_u8.to(torch.int32), lut).reshape(target_shape)


def unpack_hif4_scale_from_fp32_graph(
    weight: torch.Tensor,
    packed_scale_fp32: torch.Tensor,
    bias: int = _HIF4_E6M2_BIAS,
    little_endian: bool = True,
    out_dtype: torch.dtype = torch.bfloat16,
) -> torch.Tensor:
    """Apply packed FP32 three-level HiF4 scales to unpacked HiF4 weights.

    Supports arbitrary leading dimensions ``[..., G]`` where ``G = K // 64``.

    Scale word bit layout (32 bits viewed as int32):
      - ``little_endian=True`` (msmodelslim >= commit 10056b09 / device layout):
          bits [0:8]   = Lv1 E6M2 scale_factor
          bits [8:16]  = Lv2 8x 1-bit flags (LSB first)
          bits [16:24] = Lv3 low byte (sub-groups 0..7, LSB first)
          bits [24:32] = Lv3 high byte (sub-groups 8..15, LSB first)
      - ``little_endian=False`` (legacy big-endian layout):
          bits [24:32] = Lv1 E6M2 scale_factor
          bits [16:24] = Lv2 8x 1-bit flags (MSB first)
          bits [0:8]   = Lv3 low byte (MSB first)
          bits [8:16]  = Lv3 high byte (MSB first)
    """
    weight_ori = weight.shape
    weight_unflat = (weight if weight.dtype == out_dtype else weight.to(out_dtype)).unflatten(-1, (-1, 8, 2, 4))

    leading_shape = packed_scale_fp32.shape[:-1]
    num_groups = packed_scale_fp32.shape[-1]
    # Zero-shift byte view on little-endian CPU/NPU: splits each 32-bit scale word into 4 uint8 bytes.
    bytes_u8 = packed_scale_fp32.contiguous().view(torch.uint8).reshape(*leading_shape, num_groups, 4)

    if little_endian:
        f_u8 = bytes_u8[..., 0]
        l2_u8 = bytes_u8[..., 1]
        l3_u8 = bytes_u8[..., 2:4]
    else:
        f_u8 = bytes_u8[..., 3]
        l2_u8 = bytes_u8[..., 2]
        l3_u8 = bytes_u8[..., 0:2]

    scale_factor = _decode_e6m2_bits_graph(f_u8, bias=bias, out_dtype=out_dtype)
    scale_lv2 = _unpack_uint8_to_bits_graph(l2_u8, little_endian=little_endian, out_dtype=out_dtype)
    scale_lv3 = _unpack_uint8_to_bits_graph(l3_u8, little_endian=little_endian, out_dtype=out_dtype)
    del f_u8, l2_u8, l3_u8, bytes_u8

    scale_factor = scale_factor.reshape(*leading_shape, num_groups, 1, 1, 1)
    scale_lv2 = scale_lv2.reshape(*leading_shape, num_groups, 8, 1, 1)
    scale_lv3 = scale_lv3.reshape(*leading_shape, num_groups, 8, 2, 1)

    # Combine the 3-level scale hierarchy at 1/4th weight size first (Lv2/Lv3 are exact powers of 2: {1.0, 2.0})
    # so only a single full-size multiply touches weight_unflat.
    combined_scale = scale_factor * scale_lv2 * scale_lv3
    recovered = weight_unflat * combined_scale
    return recovered.reshape(weight_ori)


def dequantize_hif4_weight(
    packed_weight: torch.Tensor,
    packed_scale_fp32: torch.Tensor,
    *,
    little_endian: bool = True,
    out_dtype: torch.dtype = torch.bfloat16,
) -> torch.Tensor:
    """Unpack packed uint8 HiF4 weights and apply packed FP32 scales in one helper."""
    unpacked = unpack_dynamic_hif4_tensor(packed_weight, out_dtype=out_dtype)
    return unpack_hif4_scale_from_fp32_graph(
        unpacked,
        packed_scale_fp32,
        little_endian=little_endian,
        out_dtype=out_dtype,
    )


def _get_hif4_group_size() -> int:
    try:
        vllm_config = get_current_vllm_config()
        quant_config = getattr(vllm_config, "quant_config", None)
        quant_description = getattr(quant_config, "quant_description", None)
        if isinstance(quant_description, dict):
            return int(quant_description.get("group_size", _HIF4_BLOCK_SIZE))
    except Exception:
        pass
    return _HIF4_BLOCK_SIZE


@register_scheme("W4A4_HIFP4", "linear")
class AscendW4A4HiFPDynamicLinearMethod(AscendLinearScheme):
    """Linear fake-quantization simulation scheme for Ascend W4A4_HIFP4."""

    def __init__(self):
        self.group_size = _get_hif4_group_size()
        self.little_endian = envs_ascend.VLLM_ASCEND_HIF4_SCALE_LITTLE_ENDIAN
        self.enable_act_quant = envs_ascend.VLLM_ASCEND_HIF4_ACT_QUANT

    @staticmethod
    def get_weight(input_size: int, output_size: int, params_dtype: torch.dtype) -> dict[str, Any]:
        return {"weight": torch.empty(output_size, input_size // 2, dtype=torch.uint8)}

    def get_pergroup_param(
        self, input_size: int, output_size: int, params_dtype: torch.dtype, layer_type: str | None = None
    ) -> dict[str, Any]:
        return {"weight_scale": torch.empty(output_size, input_size // self.group_size, dtype=torch.float32)}

    def apply(
        self,
        layer: torch.nn.Module,
        x: torch.Tensor,
        bias: torch.Tensor | None = None,
        tp_rank: int | None = 0,
    ) -> torch.Tensor:
        x_q = quant_dequant_hif4(x) if self.enable_act_quant else x
        weight = layer.weight
        if weight.dtype != x_q.dtype:
            weight = weight.to(x_q.dtype)
        return F.linear(x_q, weight, bias)

    def process_weights_after_loading(self, layer: torch.nn.Module) -> None:
        layer.weight.data = dequantize_hif4_weight(
            layer.weight.data,
            layer.weight_scale.data,
            little_endian=self.little_endian,
            out_dtype=torch.bfloat16,
        )
        if hasattr(layer, "weight_scale"):
            del layer.weight_scale


@register_scheme("W4A4_HIFP4", "moe")
class AscendW4A4HiFPDynamicFusedMoEMethod(AscendMoEScheme):
    """FusedMoE fake-quantization simulation scheme for Ascend W4A4_HIFP4.

    Designed for large MoE models such as DeepSeek-V4.1-Flash (552B) where only
    routed experts are quantized to HiF4 (4-bit weight + 4-bit activation):
      - Stores packed ``uint8`` weights and ``float32`` 3-level HiF4 scales in HBM
        when ``online_dequant=True`` (default) so 552B routed experts fit cleanly
        on 8x 98GB Ascend950DT (~35GB vs ~130GB if pre-expanded to BF16).
      - Applies HiF4 fake quantization to BOTH GMM1 (gate+up) input activations
        and GMM2 (down) post-activation hidden states via ``apply_moe_mlp`` hooks.
      - Leaves ``supports_fused_activation`` False so ``_unified_apply_activation``
        handles DeepSeek-V4.1's ``swiglu_limit=10.0`` automatically.
    """

    model_dtype = None
    quant_type: QuantType = QuantType.NONE
    fused_activations: frozenset[str] = frozenset()
    supports_eplb = False

    def __init__(self):
        self.group_size = _get_hif4_group_size()
        self.little_endian = envs_ascend.VLLM_ASCEND_HIF4_SCALE_LITTLE_ENDIAN
        self.online_dequant = envs_ascend.VLLM_ASCEND_HIF4_ONLINE_DEQUANT
        self.enable_act_quant = envs_ascend.VLLM_ASCEND_HIF4_ACT_QUANT

    @staticmethod
    def get_weight(
        num_experts: int, intermediate_size_per_partition: int, hidden_sizes: int, params_dtype: torch.dtype
    ) -> dict[str, Any]:
        return {
            "w13_weight": torch.empty(
                num_experts, 2 * intermediate_size_per_partition, hidden_sizes // 2, dtype=torch.uint8
            ),
            "w2_weight": torch.empty(
                num_experts, hidden_sizes, intermediate_size_per_partition // 2, dtype=torch.uint8
            ),
        }

    def get_dynamic_quant_param(
        self, num_experts: int, intermediate_size_per_partition: int, hidden_sizes: int, params_dtype: torch.dtype
    ) -> dict[str, Any]:
        return {
            "w13_weight_scale": torch.empty(
                num_experts, 2 * intermediate_size_per_partition, hidden_sizes // self.group_size, dtype=torch.float32
            ),
            "w2_weight_scale": torch.empty(
                num_experts, hidden_sizes, intermediate_size_per_partition // self.group_size, dtype=torch.float32
            ),
        }

    def supports_fused_activation(self, activation) -> bool:
        return False

    def get_mlp_weights(self, layer: torch.nn.Module) -> tuple[torch.Tensor, torch.Tensor]:
        return layer.w13_weight, layer.w2_weight

    def _get_gmm_weight(
        self,
        weight: torch.Tensor,
        weight_scale: torch.Tensor | None,
        *,
        out_dtype: torch.dtype,
        need_trans: bool,
        active_ids: torch.Tensor | None = None,
    ) -> torch.Tensor:
        if self.online_dequant:
            assert weight_scale is not None, "HiF4 online dequantization requires packed FP32 weight_scale"
            if active_ids is not None:
                weight = weight.index_select(0, active_ids)
                weight_scale = weight_scale.index_select(0, active_ids)
            w = dequantize_hif4_weight(
                weight,
                weight_scale,
                little_endian=self.little_endian,
                out_dtype=out_dtype,
            )
            # Loaded shape is (E, N, K); npu_grouped_matmul expects (E, K, N).
            w = w.transpose(1, 2)
        else:
            w = weight if weight.dtype == out_dtype else weight.to(out_dtype)
            if active_ids is not None:
                w = w.index_select(0, active_ids)
        if need_trans:
            w = w.transpose(1, 2)
        return w

    def _select_active_experts(
        self,
        group_list: torch.Tensor | None,
        group_list_type: int,
        num_experts: int,
    ) -> tuple[torch.Tensor | None, torch.Tensor | None, int]:
        """Return (active_ids, active_group_list, num_active) for sparse online dequant.

        During decode with EP=8 (48 local experts/rank) and top-6 routing, typically only
        2-6 local experts receive tokens. Dequantizing only active experts is bit-exact
        and cuts online HiF4 weight unpacking work by ~8-20x. Disabled during ACLGraph
        capture to keep graph shapes static.
        """
        if not self.online_dequant or group_list is None or group_list.numel() != num_experts:
            return None, group_list, num_experts
        if _is_npu_stream_capturing():
            return None, group_list, num_experts

        if group_list_type == 0:
            counts = torch.diff(group_list, prepend=group_list.new_zeros(1))
        else:
            counts = group_list

        active_ids = torch.nonzero(counts > 0, as_tuple=False).squeeze(-1)
        num_active = int(active_ids.numel())
        if num_active == 0:
            return active_ids, None, 0
        if num_active < num_experts:
            return active_ids, group_list.index_select(0, active_ids), num_active
        return None, group_list, num_experts

    def process_weights_after_loading(self, layer: torch.nn.Module) -> None:
        logger.info_once(
            "HiF4 W4A4 MoE simulation active: group_size=%d, online_dequant=%s, "
            "scale_little_endian=%s, act_quant=%s",
            self.group_size,
            self.online_dequant,
            self.little_endian,
            self.enable_act_quant,
        )
        if self.online_dequant:
            # Pre-populate the NPU LUT tensors before ACLGraph capture so
            # online dequant never triggers a host-to-device memcpy during capture.
            _prepopulate_hif4_luts(layer.w13_weight.device, self.little_endian)
            # Keep packed uint8 weights and FP32 scales in HBM to avoid OOM on
            # 552B-class MoE models; dequantize per layer inside apply_gmm1/2.
            return

        layer.w13_weight.data = (
            dequantize_hif4_weight(
                layer.w13_weight.data,
                layer.w13_weight_scale.data,
                little_endian=self.little_endian,
                out_dtype=torch.bfloat16,
            )
            .transpose(1, 2)
            .contiguous()
        )
        layer.w2_weight.data = (
            dequantize_hif4_weight(
                layer.w2_weight.data,
                layer.w2_weight_scale.data,
                little_endian=self.little_endian,
                out_dtype=torch.bfloat16,
            )
            .transpose(1, 2)
            .contiguous()
        )
        layer.w13_weight.data = maybe_trans_nz(layer.w13_weight.data)
        layer.w2_weight.data = maybe_trans_nz(layer.w2_weight.data)
        if hasattr(layer, "w13_weight_scale"):
            del layer.w13_weight_scale
        if hasattr(layer, "w2_weight_scale"):
            del layer.w2_weight_scale

    def apply(
        self,
        layer: "AscendRoutedExperts",
        x: torch.Tensor,
        topk_weights: torch.Tensor,
        topk_ids: torch.Tensor,
        shared_experts: Any | None,
        shared_experts_input: torch.Tensor | None,
    ) -> torch.Tensor:
        if _EXTRA_CTX.moe_comm_type == MoECommType.FUSED_MC2:
            raise RuntimeError(
                "AscendW4A4HiFPDynamicFusedMoEMethod (HiF4 W4A4 fake-quant simulation) "
                "cannot run with FUSED_MC2/MegaMoE because MegaMoE bypasses per-stage "
                "fake-quant hooks. Please set additional_config.enable_fused_mc2=0."
            )

        activation = getattr(layer, "activation", "silu")
        if getattr(layer, "swigluoai_uninterleave", False):
            activation = "swigluoai_uninterleave"

        moe_comm_method = _EXTRA_CTX.moe_comm_method
        return moe_comm_method.fused_experts(
            fused_experts_input=build_fused_experts_input(
                hidden_states=x,
                topk_weights=topk_weights,
                topk_ids=topk_ids,
                layer=layer,
                quant_type=QuantType.NONE,
                expert_map=layer.ascend_expert_map,
                global_redundant_expert_num=layer.global_redundant_expert_num,
                mc2_mask=layer.ascend_mc2_mask,
                apply_router_weight_on_input=layer.apply_router_weight_on_input,
                pertoken_scale=layer.ascend_pertoken_scale,
                activation=activation,
            ),
            quant_method=self,
        )

    def apply_gmm1(self, mlp_compute_input: MoEMlpComputeInput) -> torch.Tensor:
        layer = mlp_compute_input.layer
        assert layer is not None
        hidden_states = mlp_compute_input.hidden_states
        active_ids, active_group_list, num_active = self._select_active_experts(
            mlp_compute_input.group_list,
            mlp_compute_input.group_list_type,
            layer.w13_weight.shape[0],
        )
        if num_active == 0:
            out_dim = layer.w13_weight.shape[2] * 2 if mlp_compute_input.need_trans else layer.w13_weight.shape[1]
            return hidden_states.new_zeros((hidden_states.shape[0], out_dim))

        x_q = quant_dequant_hif4(hidden_states) if self.enable_act_quant else hidden_states
        w1 = self._get_gmm_weight(
            layer.w13_weight,
            getattr(layer, "w13_weight_scale", None),
            out_dtype=x_q.dtype,
            need_trans=mlp_compute_input.need_trans,
            active_ids=active_ids,
        )
        w1_bias = getattr(layer, "w13_bias", None)
        if w1_bias is not None and active_ids is not None:
            w1_bias = w1_bias.index_select(0, active_ids)
        # Use split_item=3 (single concatenated input & output tensor): with
        # split_item=2 + group_list_type=0 (MC2 cumsum) + online-dequantized
        # transposed weight views, NPUGraph replay corrupts GMM output on A5.
        gate_up_out = torch_npu.npu_grouped_matmul(
            x=[x_q],
            weight=[w1],
            bias=[w1_bias.to(dtype=torch.float32)] if w1_bias is not None else None,
            split_item=3,
            group_list_type=mlp_compute_input.group_list_type,
            group_type=0,
            group_list=active_group_list,
        )[0]
        del w1
        return gate_up_out

    def apply_act_quant(
        self, mlp_compute_input: MoEMlpComputeInput, hidden_states: torch.Tensor
    ) -> tuple[torch.Tensor, None]:
        if mlp_compute_input.topk_scales is not None:
            hidden_states = hidden_states * mlp_compute_input.topk_scales
        if self.enable_act_quant:
            hidden_states = quant_dequant_hif4(hidden_states)
        return hidden_states, None

    def apply_gmm2(
        self, mlp_compute_input: MoEMlpComputeInput, hidden_states: torch.Tensor, act_out_scale: Any
    ) -> torch.Tensor:
        del act_out_scale
        layer = mlp_compute_input.layer
        assert layer is not None
        active_ids, active_group_list, num_active = self._select_active_experts(
            mlp_compute_input.group_list,
            mlp_compute_input.group_list_type,
            layer.w2_weight.shape[0],
        )
        if num_active == 0:
            out_dim = layer.w2_weight.shape[2] * 2 if mlp_compute_input.need_trans else layer.w2_weight.shape[1]
            return hidden_states.new_zeros((hidden_states.shape[0], out_dim))

        w2 = self._get_gmm_weight(
            layer.w2_weight,
            getattr(layer, "w2_weight_scale", None),
            out_dtype=hidden_states.dtype,
            need_trans=mlp_compute_input.need_trans,
            active_ids=active_ids,
        )
        w2_bias = getattr(layer, "w2_bias", None)
        if w2_bias is not None and active_ids is not None:
            w2_bias = w2_bias.index_select(0, active_ids)
        out = torch_npu.npu_grouped_matmul(
            x=[hidden_states],
            weight=[w2],
            bias=[w2_bias.to(dtype=torch.float32)] if w2_bias is not None else None,
            split_item=3,
            group_list_type=mlp_compute_input.group_list_type,
            group_type=0,
            group_list=active_group_list,
        )[0]
        del w2
        return out
