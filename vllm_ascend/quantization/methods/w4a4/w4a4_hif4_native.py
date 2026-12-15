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
"""Universal native Ascend 960DT W4A4_HIFP4 / W4A4_HIF4 quantization schemes.

Works with standard ModelSlim ``--quantization ascend`` checkpoints
(``quant_model_description.json`` declaring ``W4A4_HIFP4`` or ``W4A4_HIF4``),
covering GLM-5.3-Flash (43L MoE + 43L shared experts + 3L dense MLP),
DeepSeek-V4.1-Flash ModelSlim exports, Qwen dense/MoE models, etc.

Verified Ascend 960DT (CANN 9.3.0) hardware contracts preserved here:
  - Fixed hardware block size ``group_size = 64`` (never overridden by mixed
    ``W8A8_MXFP8`` ``group_size: 32`` entries in ``quant_model_description.json``).
  - NO bit-repacking of packed ``uint8`` HiFloat4 weights.
  - Non-contiguous transposed views (ZERO copy, ZERO ``.contiguous()``):
      * Linear (``npu_quant_matmul``):
          ``weight``       : ``[N, K/2] uint8 -> [K/2, N]``
          ``weight_scale`` : ``[N, K/64] float32 -> [K/64, N, 1]``
          ``group_sizes=[1, 1, 64]``, ``_input_dim=1`` for ``RowParallelLinear``.
      * Routed MoE (``npu_grouped_matmul``):
          ``w*_weight``       : ``[E, N, K/2] uint8 -> [E, K/2, N]``
          ``w*_weight_scale`` : ``[E, N, K/64] float32 -> [E, K/64, N, 1]``
  - Dynamic activation quantization uses ``torch.ops.cann_ops_nn.dynamic_hi_f4_quant``
    and optional fused ``torch.ops.cann_ops_nn.swiglu_hi_f4_quant`` (bypassing
    ``torch_npu.npu_*_hi_f4_quant`` wrapper SIGSEGVs).
  - 100% ACLGraph (``torch.npu.NPUGraph``) compatible.

Environment toggles:
  - ``VLLM_ASCEND_HIF4_FUSED_SWIGLU=1`` (default 1) | ``0``:
      Fuse MoE SwiGLU + HiF4 quantization via ``cann_ops_nn.swiglu_hi_f4_quant``.
  - ``VLLM_ASCEND_HIF4_FORCE_FAKEQUANT=0`` (default 0) | ``1``:
      Force A5 software/Triton fake-quant even when ``torch_npu.hifloat4_x2`` exists.
  - ``HIF4_SCALE_FIX=none`` (default) | ``legacy_be`` | ``byte2_bitrev``:
      Optional load-time scale byte-order compatibility conversion for legacy
      ModelSlim checkpoints (verify with ``check_modelslim_hif4_compat.py``).
  - ``HIF4_SWIGLU_ACTIVATE_LEFT=1`` (default 1), ``HIF4_SWIGLU_MODE=0``,
    ``HIF4_SWIGLU_CLAMP_LIMIT=65504.0``, ``HIF4_SCALE_ALG=0``.
"""

from __future__ import annotations

import os
from typing import Any

import torch
import torch.nn.functional as F
from vllm.logger import logger

from vllm_ascend.ascend_forward_context import _EXTRA_CTX
from vllm_ascend.ops.fused_moe.dataclass.fused_experts import build_fused_experts_input
from vllm_ascend.ops.fused_moe.dataclass.moe_mlp import MoEMlpComputeInput
from vllm_ascend.utils import dispose_tensor

from ..base import AscendLinearScheme, AscendMoEScheme, QuantType
from ..registry import register_scheme

try:
    import torch_npu
except ImportError:
    torch_npu = None  # type: ignore[assignment]

_HIF4_GROUP_SIZE = 64
_ACL_BF16 = 27
_DYN_HIF4_FN = None
_ANTI_HIF4_FN = None
_SWIGLU_HIF4_FN = None
_BITREV_LUT_CACHE: dict[torch.device, torch.Tensor] = {}


def _env_flag(names: tuple[str, ...], default: bool) -> bool:
    for name in names:
        val = os.environ.get(name)
        if val is not None:
            return val.strip().lower() not in ("0", "false", "no", "off", "")
    return default


def has_native_hif4_hardware() -> bool:
    """Return True when Ascend 960DT native HiF4 runtime dtypes are available."""
    if _env_flag(("VLLM_ASCEND_HIF4_FORCE_FAKEQUANT",), default=False):
        return False
    if torch_npu is None:
        return False
    return hasattr(torch_npu, "hifloat4_x2") and hasattr(torch_npu, "hifloat4_scale")


def _get_dyn_hif4():
    global _DYN_HIF4_FN
    if _DYN_HIF4_FN is None:
        import cann_ops_nn.ops.quant.dynamic_hi_f4_quant  # noqa: F401

        fn = getattr(getattr(torch.ops, "cann_ops_nn", None), "dynamic_hi_f4_quant", None)
        if fn is None:
            raise RuntimeError("torch.ops.cann_ops_nn.dynamic_hi_f4_quant is unavailable")
        _DYN_HIF4_FN = fn
    return _DYN_HIF4_FN


def _get_anti_hif4():
    global _ANTI_HIF4_FN
    if _ANTI_HIF4_FN is None:
        import cann_ops_nn.ops.quant.anti_hi_f4_quant  # noqa: F401

        fn = getattr(getattr(torch.ops, "cann_ops_nn", None), "anti_hi_f4_quant", None)
        if fn is None:
            raise RuntimeError("torch.ops.cann_ops_nn.anti_hi_f4_quant is unavailable")
        _ANTI_HIF4_FN = fn
    return _ANTI_HIF4_FN


def _get_swiglu_hif4():
    global _SWIGLU_HIF4_FN
    if _SWIGLU_HIF4_FN is None:
        import cann_ops_nn.ops.quant.swiglu_hi_f4_quant  # noqa: F401

        fn = getattr(getattr(torch.ops, "cann_ops_nn", None), "swiglu_hi_f4_quant", None)
        if fn is None:
            raise RuntimeError("torch.ops.cann_ops_nn.swiglu_hi_f4_quant is unavailable")
        _SWIGLU_HIF4_FN = fn
    return _SWIGLU_HIF4_FN


def _get_bitrev_lut(device: torch.device) -> torch.Tensor:
    lut = _BITREV_LUT_CACHE.get(device)
    if lut is None:
        vals = [int(f"{i:08b}"[::-1], 2) for i in range(256)]
        lut = torch.tensor(vals, dtype=torch.uint8, device=device)
        _BITREV_LUT_CACHE[device] = lut
    return lut


def maybe_fix_hif4_scale_layout(scale_f32: torch.Tensor, mode: str | None = None) -> torch.Tensor:
    """Optional load-time conversion for legacy ModelSlim HiF4 scale layouts.

    - ``none`` (default): pass through untouched (matches ``cann_ops_nn`` and
      modern ModelSlim little-endian device layout).
    - ``legacy_be``: converts big-endian ModelSlim scales
      ``[Lv3_lo(MSB), Lv3_hi(MSB), Lv2(MSB), Lv1]`` into native device layout
      ``[Lv1, Lv2(LSB), Lv3_lo(LSB), Lv3_hi(LSB)]``.
    - ``byte2_bitrev``: reverses bits of byte 2 only (diagnostic/compat hook).
    """
    if mode is None:
        mode = os.environ.get("HIF4_SCALE_FIX", "none").strip().lower()
        if mode in ("", "0", "false", "off"):
            mode = "none"
    if mode == "none":
        return scale_f32

    s = scale_f32.contiguous()
    b = s.view(torch.uint8).reshape(*s.shape, 4).clone()
    lut = _get_bitrev_lut(s.device)
    if mode == "legacy_be":
        lv1 = b[..., 3]
        lv2 = lut[b[..., 2].long()]
        lv3_lo = lut[b[..., 0].long()]
        lv3_hi = lut[b[..., 1].long()]
        fixed = torch.stack((lv1, lv2, lv3_lo, lv3_hi), dim=-1).contiguous()
        return fixed.view(torch.float32).reshape(s.shape)
    if mode == "byte2_bitrev":
        b[..., 2] = lut[b[..., 2].long()]
        return b.contiguous().view(torch.float32).reshape(s.shape)
    raise ValueError(f"Unsupported HIF4_SCALE_FIX={mode!r}; expected 'none', 'legacy_be', or 'byte2_bitrev'.")


def hw_hif4_qdq(x: torch.Tensor, scale_alg: int = 0) -> torch.Tensor:
    """Hardware-exact 960DT HiF4 QDQ along last dim (must be a multiple of 64).

    Pads the flattened row dimension to a multiple of 64 as required by
    ``cann_ops_nn.anti_hi_f4_quant``, then slices back to ``x.shape``.
    """
    if x.numel() == 0:
        return x
    orig_shape = x.shape
    orig_dtype = x.dtype
    d_last = orig_shape[-1]
    assert d_last % _HIF4_GROUP_SIZE == 0, f"hw_hif4_qdq requires last dim % 64 == 0, got {d_last}"

    x_bf16 = x if x.dtype == torch.bfloat16 else x.to(torch.bfloat16)
    x2 = x_bf16.reshape(-1, d_last).contiguous()
    rows = x2.shape[0]
    pad = (-rows) % _HIF4_GROUP_SIZE
    if pad:
        x2 = F.pad(x2, (0, 0, 0, pad))

    if scale_alg != 0:
        q, s = _get_dyn_hif4()(x2, axis=-1, scale_alg=scale_alg)
    else:
        q, s = _get_dyn_hif4()(x2, axis=-1)
    dq = _get_anti_hif4()(q, s, dst_type=_ACL_BF16)
    out = dq[:rows].reshape(orig_shape)
    return out if out.dtype == orig_dtype else out.to(orig_dtype)


def _quant_act_hif4(x2d: torch.Tensor, scale_alg: int = 0) -> tuple[torch.Tensor, torch.Tensor]:
    if not x2d.is_contiguous():
        x2d = x2d.contiguous()
    fn = _get_dyn_hif4()
    if scale_alg != 0:
        return fn(x2d, axis=-1, scale_alg=scale_alg)
    return fn(x2d, axis=-1)


# ---------------------------------------------------------------------------
# Universal Native 960DT ModelSlim HiF4 Linear Scheme
# ---------------------------------------------------------------------------
@register_scheme("W4A4_HIF4", "linear")
class AscendW4A4HiF4NativeLinearMethod(AscendLinearScheme):
    """Universal native Ascend 960DT W4A4_HIFP4 / W4A4_HIF4 linear scheme.

    Supports ``ColumnParallelLinear``, ``MergedColumnParallelLinear``,
    ``RowParallelLinear`` (via ``_input_dim=1``), and ``ReplicatedLinear`` for
    standard ModelSlim checkpoints (GLM-5.3-Flash dense MLP & shared experts,
    DeepSeek-V4.1-Flash shared experts, Qwen dense MLP, etc.).
    """

    model_dtype = None
    quant_type: QuantType = QuantType.NONE

    def __init__(self):
        # Always 64 on Ascend 960DT hardware; never inherit group_size=32 from
        # mixed W8A8_MXFP8 + W4A4_HIFP4 quant_model_description.json files.
        self.group_size = _HIF4_GROUP_SIZE
        self._scale_alg = int(os.environ.get("HIF4_SCALE_ALG", "0"))
        self._debug_calls = 0 if os.environ.get("HIF4_DEBUG", "0") == "1" else 999999

    def get_weight(
        self, input_size: int, output_size: int, params_dtype: torch.dtype
    ) -> dict[str, Any]:
        del params_dtype
        assert input_size % 2 == 0, f"HiF4 linear requires even input_size, got {input_size}"
        return {"weight": torch.empty(output_size, input_size // 2, dtype=torch.uint8)}

    def get_pergroup_param(
        self,
        input_size: int,
        output_size: int,
        params_dtype: torch.dtype,
        layer_type: str | None = None,
    ) -> dict[str, Any]:
        del params_dtype, layer_type
        assert input_size % self.group_size == 0, (
            f"HiF4 linear requires input_size % 64 == 0, got {input_size}"
        )
        # `_input_dim: 1` tells AscendLinearMethod to shard weight_scale along
        # dim 1 for RowParallelLinear (e.g. down_proj / o_proj).
        return {
            "weight_scale": torch.empty(output_size, input_size // self.group_size, dtype=torch.float32),
            "_input_dim": 1,
        }

    def process_weights_after_loading(self, layer: torch.nn.Module) -> None:
        if getattr(layer, "_hif4_native_linear_transformed", False):
            return
        w_u8 = layer.weight.data.view(torch.uint8)
        s_f32 = layer.weight_scale.data.to(torch.float32)
        if not w_u8.is_contiguous():
            w_u8 = w_u8.contiguous()
        if not s_f32.is_contiguous():
            s_f32 = s_f32.contiguous()
        s_f32 = maybe_fix_hif4_scale_layout(s_f32)
        # Verified 960DT npu_quant_matmul(hifloat4_x2) contract:
        #   weight      : [N, K/2] uint8    -> [K/2, N] (non-contiguous view)
        #   weight_scale: [N, K/64] float32 -> [K/64, N, 1] (non-contiguous view)
        layer.weight = torch.nn.Parameter(w_u8.transpose(0, 1), requires_grad=False)
        layer.weight_scale = torch.nn.Parameter(s_f32.unsqueeze(-1).transpose(0, 1), requires_grad=False)
        layer._hif4_native_linear_transformed = True
        logger.info_once("[W4A4_HIF4_NATIVE] Loaded native 960DT HiF4 linear scheme (group_size=64).")

    def apply(
        self,
        layer: torch.nn.Module,
        x: torch.Tensor,
        bias: torch.Tensor | None = None,
        tp_rank: int | None = 0,
    ) -> torch.Tensor:
        del tp_rank
        orig_shape = x.shape
        out_dim = layer.weight.shape[1]
        if x.numel() == 0:
            return x.new_empty((*orig_shape[:-1], out_dim), dtype=x.dtype)

        x2d = x.reshape(-1, orig_shape[-1])
        if x2d.dtype not in (torch.bfloat16, torch.float16):
            x2d = x2d.to(torch.bfloat16)

        if self._debug_calls < 4:
            self._debug_calls += 1
            print(
                f"[HIF4_NATIVE_LINEAR] #{self._debug_calls}: x={tuple(x2d.shape)} "
                f"w={tuple(layer.weight.shape)} s={tuple(layer.weight_scale.shape)}",
                flush=True,
            )

        q_x, s_x = _quant_act_hif4(x2d, scale_alg=self._scale_alg)
        if bias is not None and bias.dtype != torch.float32:
            bias = bias.to(torch.float32)

        out_dtype = x.dtype if x.dtype in (torch.bfloat16, torch.float16) else torch.bfloat16
        out = torch_npu.npu_quant_matmul(
            q_x,
            layer.weight,
            layer.weight_scale,
            scale_dtype=torch_npu.hifloat4_scale,
            pertoken_scale=s_x,
            pertoken_scale_dtype=torch_npu.hifloat4_scale,
            bias=bias,
            output_dtype=out_dtype,
            x1_dtype=torch_npu.hifloat4_x2,
            x2_dtype=torch_npu.hifloat4_x2,
            group_sizes=[1, 1, self.group_size],
        )
        if len(orig_shape) > 2:
            out = out.reshape(*orig_shape[:-1], out_dim)
        return out


# ---------------------------------------------------------------------------
# Universal Native 960DT ModelSlim HiF4 Routed-MoE Scheme
# ---------------------------------------------------------------------------
@register_scheme("W4A4_HIF4", "moe")
class AscendW4A4HiF4NativeFusedMoEMethod(AscendMoEScheme):
    """Universal native Ascend 960DT W4A4_HIFP4 / W4A4_HIF4 FusedMoE scheme.

    Loads standard ModelSlim packed HiF4 routed-expert weights directly:
      - ``w13_weight``       : ``[E, 2*I_part, H/2] uint8``
      - ``w13_weight_scale`` : ``[E, 2*I_part, H/64] float32``
      - ``w2_weight``        : ``[E, H, I_part/2] uint8``
      - ``w2_weight_scale``  : ``[E, H, I_part/64] float32``

    Zero-copy transposes weights and scales to non-contiguous views in
    ``process_weights_after_loading`` and runs native 960DT
    ``npu_grouped_matmul(hifloat4_x2)`` + optional fused
    ``cann_ops_nn.swiglu_hi_f4_quant``.
    """

    supports_eplb = False
    model_dtype = None
    quant_type: QuantType = QuantType.NONE
    fused_activations = frozenset({"silu"})

    def __init__(self):
        self.group_size = _HIF4_GROUP_SIZE
        self.dynamic_eplb = False
        self.use_expert_weight_list = False
        self._debug_calls = 0 if os.environ.get("HIF4_DEBUG", "0") == "1" else 999999
        self._use_fused_swiglu = _env_flag(
            ("VLLM_ASCEND_HIF4_FUSED_SWIGLU", "DSV41_HIF4_FUSED_SWIGLU"),
            default=True,
        )
        self._swiglu_activate_left = _env_flag(("HIF4_SWIGLU_ACTIVATE_LEFT",), default=True)
        self._swiglu_mode = int(os.environ.get("HIF4_SWIGLU_MODE", "0"))
        self._swiglu_clamp_limit = float(os.environ.get("HIF4_SWIGLU_CLAMP_LIMIT", "65504.0"))
        self._scale_alg = int(os.environ.get("HIF4_SCALE_ALG", "0"))

    def supports_fused_activation(self, activation) -> bool:
        if not self._use_fused_swiglu:
            return False
        return getattr(activation, "value", activation) in self.fused_activations

    @staticmethod
    def get_weight(
        num_experts: int,
        intermediate_size_per_partition: int,
        hidden_sizes: int,
        params_dtype: torch.dtype,
    ) -> dict[str, Any]:
        del params_dtype
        assert hidden_sizes % 2 == 0 and intermediate_size_per_partition % 2 == 0, (
            f"HiF4 MoE requires even dims, got hidden={hidden_sizes}, inter={intermediate_size_per_partition}"
        )
        return {
            "w13_weight": torch.empty(
                num_experts, 2 * intermediate_size_per_partition, hidden_sizes // 2, dtype=torch.uint8
            ),
            "w2_weight": torch.empty(
                num_experts, hidden_sizes, intermediate_size_per_partition // 2, dtype=torch.uint8
            ),
        }

    def get_dynamic_quant_param(
        self,
        num_experts: int,
        intermediate_size_per_partition: int,
        hidden_sizes: int,
        params_dtype: torch.dtype,
    ) -> dict[str, Any]:
        del params_dtype
        assert hidden_sizes % self.group_size == 0 and intermediate_size_per_partition % self.group_size == 0, (
            f"HiF4 MoE requires dims % 64 == 0, got hidden={hidden_sizes}, inter={intermediate_size_per_partition}"
        )
        return {
            "w13_weight_scale": torch.empty(
                num_experts,
                2 * intermediate_size_per_partition,
                hidden_sizes // self.group_size,
                dtype=torch.float32,
            ),
            "w2_weight_scale": torch.empty(
                num_experts,
                hidden_sizes,
                intermediate_size_per_partition // self.group_size,
                dtype=torch.float32,
            ),
        }

    def process_weights_after_loading(self, layer: torch.nn.Module) -> None:
        if getattr(layer, "_hif4_native_moe_transformed", False):
            return
        w13 = layer.w13_weight.data.view(torch.uint8)
        s13 = maybe_fix_hif4_scale_layout(layer.w13_weight_scale.data.to(torch.float32))
        w2 = layer.w2_weight.data.view(torch.uint8)
        s2 = maybe_fix_hif4_scale_layout(layer.w2_weight_scale.data.to(torch.float32))
        if not w13.is_contiguous():
            w13 = w13.contiguous()
        if not w2.is_contiguous():
            w2 = w2.contiguous()
        if not s13.is_contiguous():
            s13 = s13.contiguous()
        if not s2.is_contiguous():
            s2 = s2.contiguous()
        # Non-contiguous transpose views (CRITICAL: do NOT call .contiguous() after transpose!)
        layer.w13_weight = torch.nn.Parameter(w13.transpose(1, 2), requires_grad=False)
        layer.w13_weight_scale = torch.nn.Parameter(s13.transpose(1, 2).unsqueeze(-1), requires_grad=False)
        layer.w2_weight = torch.nn.Parameter(w2.transpose(1, 2), requires_grad=False)
        layer.w2_weight_scale = torch.nn.Parameter(s2.transpose(1, 2).unsqueeze(-1), requires_grad=False)
        layer._hif4_native_moe_transformed = True
        logger.info_once(
            "[W4A4_HIF4_NATIVE] Loaded native 960DT HiF4 FusedMoE scheme "
            "(group_size=64, fused_swiglu=%s).",
            self._use_fused_swiglu,
        )

    @staticmethod
    def get_eplb_weight_views(layer: torch.nn.Module) -> list:
        del layer
        return []

    def apply(
        self,
        layer: Any,
        x: torch.Tensor,
        topk_weights: torch.Tensor,
        topk_ids: torch.Tensor,
        shared_experts: Any | None,
        shared_experts_input: torch.Tensor | None,
    ) -> torch.Tensor:
        moe_comm_method = _EXTRA_CTX.moe_comm_method
        return moe_comm_method.fused_experts(
            fused_experts_input=build_fused_experts_input(
                hidden_states=x,
                topk_weights=topk_weights,
                topk_ids=topk_ids,
                layer=layer,
                quant_type=self.quant_type,
                dynamic_eplb=False,
                expert_map=layer.ascend_expert_map,
                global_redundant_expert_num=layer.global_redundant_expert_num,
                mc2_mask=layer.ascend_mc2_mask,
                apply_router_weight_on_input=layer.apply_router_weight_on_input,
                pertoken_scale=layer.ascend_pertoken_scale,
                activation=layer.activation,
            ),
            quant_method=self,
        )

    def apply_gmm1(self, mlp_compute_input: MoEMlpComputeInput) -> torch.Tensor:
        layer = mlp_compute_input.layer
        assert layer is not None
        hidden_states = mlp_compute_input.hidden_states
        out_dim = layer.w13_weight.shape[2]
        if hidden_states.shape[0] == 0:
            return hidden_states.new_empty((0, out_dim), dtype=torch.bfloat16)

        if self._debug_calls < 4:
            self._debug_calls += 1
            print(
                f"[HIF4_NATIVE_MOE] gmm1 #{self._debug_calls}: x={tuple(hidden_states.shape)} "
                f"w13={tuple(layer.w13_weight.shape)} s13={tuple(layer.w13_weight_scale.shape)} "
                f"glt={mlp_compute_input.group_list_type} fused_swiglu={self._use_fused_swiglu}",
                flush=True,
            )

        q_x, s_x = _quant_act_hif4(hidden_states, scale_alg=self._scale_alg)
        dispose_tensor(mlp_compute_input.hidden_states)
        return torch_npu.npu_grouped_matmul(
            x=[q_x],
            weight=[layer.w13_weight],
            scale=[layer.w13_weight_scale],
            per_token_scale=[s_x],
            split_item=2,
            group_type=0,
            group_list=mlp_compute_input.group_list,
            group_list_type=mlp_compute_input.group_list_type,
            output_dtype=torch.bfloat16,
            x_dtype=torch_npu.hifloat4_x2,
            weight_dtype=torch_npu.hifloat4_x2,
            scale_dtype=torch_npu.hifloat4_scale,
            per_token_scale_dtype=torch_npu.hifloat4_scale,
        )[0]

    def apply_gmm1_act_quant(
        self, mlp_compute_input: MoEMlpComputeInput
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        hidden_states = self.apply_gmm1(mlp_compute_input)
        if hidden_states.shape[0] == 0:
            return hidden_states.new_empty((0, hidden_states.shape[-1] // 4), dtype=torch.uint8), None

        swiglu_limit = getattr(mlp_compute_input, "swiglu_limit", 0.0)
        if swiglu_limit and swiglu_limit > 0:
            gate, up = hidden_states.chunk(2, dim=-1)
            gate.clamp_(max=swiglu_limit)
            up.clamp_(min=-swiglu_limit, max=swiglu_limit)

        if not hidden_states.is_contiguous():
            hidden_states = hidden_states.contiguous()

        q_act, s_act = _get_swiglu_hif4()(
            hidden_states,
            activate_dim=-1,
            activate_left=self._swiglu_activate_left,
            swiglu_mode=self._swiglu_mode,
            clamp_limit=self._swiglu_clamp_limit,
            axis=-1,
            scale_alg=self._scale_alg,
        )
        dispose_tensor(hidden_states)
        return q_act, s_act

    def apply_act_quant(
        self, mlp_compute_input: MoEMlpComputeInput, hidden_states: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        del mlp_compute_input
        if hidden_states.shape[0] == 0:
            return hidden_states, None
        return _quant_act_hif4(hidden_states, scale_alg=self._scale_alg)

    def apply_gmm2(
        self,
        mlp_compute_input: MoEMlpComputeInput,
        hidden_states: torch.Tensor,
        act_out_scale: torch.Tensor | None,
    ) -> torch.Tensor:
        layer = mlp_compute_input.layer
        assert layer is not None
        out_dim = layer.w2_weight.shape[2]
        if hidden_states.shape[0] == 0 or act_out_scale is None:
            return hidden_states.new_empty((0, out_dim), dtype=torch.bfloat16)

        return torch_npu.npu_grouped_matmul(
            x=[hidden_states],
            weight=[layer.w2_weight],
            scale=[layer.w2_weight_scale],
            per_token_scale=[act_out_scale],
            bias=None,
            split_item=2,
            group_type=0,
            group_list=mlp_compute_input.group_list,
            group_list_type=mlp_compute_input.group_list_type,
            output_dtype=torch.bfloat16,
            x_dtype=torch_npu.hifloat4_x2,
            weight_dtype=torch_npu.hifloat4_x2,
            scale_dtype=torch_npu.hifloat4_scale,
            per_token_scale_dtype=torch_npu.hifloat4_scale,
        )[0]
