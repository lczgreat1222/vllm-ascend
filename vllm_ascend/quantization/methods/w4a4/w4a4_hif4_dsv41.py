"""Native Ascend 960DT HiF4 schemes for DeepSeek-V4.1-Flash (V4-Flash parity).

Supports offline-exported native 960DT HiF4 checkpoints (zero online
requantization at serving time!):
  1. ``AscendW4A4HiF4DSPreQuantFusedMoEMethod``:
       Loads pre-quantized HiF4 routed-expert weights (uint8 [E, N, K/2]) and
       scales (float32 [E, N, K/64]) directly from safetensors, zero-copy
       transposes views in ``process_weights_after_loading``, and runs real
       960DT ``cann_ops_nn.dynamic_hi_f4_quant`` + ``npu_grouped_matmul(HiF4)``.
       When ``DSV41_HIF4_FUSED_SWIGLU=1`` (default), fuses ``npu_swiglu`` +
       ``dynamic_hi_f4_quant`` into CANN 9.3.0 ``cann_ops_nn.swiglu_hi_f4_quant``
       via ``apply_gmm1_act_quant`` (set ``DSV41_HIF4_FUSED_SWIGLU=0`` for A/B).
  2. ``AscendW4A4HiF4DSPreQuantLinearMethod``:
       Loads pre-quantized HiF4 shared-expert weights (uint8 [N, K/2]) and
       scales (float32 [N, K/64]) directly from safetensors, zero-copy
       transposes views in ``process_weights_after_loading``, and runs real
       960DT ``cann_ops_nn.dynamic_hi_f4_quant`` + ``npu_quant_matmul(HiF4)``.
  3. ``hw_hif4_qdq``:
       Hardware-exact 960DT HiF4 quantize-dequantize via
       ``cann_ops_nn.dynamic_hi_f4_quant`` + ``cann_ops_nn.anti_hi_f4_quant``
       used by ``DeepseekV41Indexer`` for ``HIF4_DYNAMIC`` Q/K quantization.

Also preserves ``AscendW4A4HiF4DSDynamicFusedMoEMethod`` (legacy online requant
fallback when ``DSV41_ROUTED_MOE_HIF4=1`` is used on an un-exported MXFP4 ckpt).
"""

from __future__ import annotations

import os
from typing import Any

import torch
import torch.nn.functional as F
import torch_npu
from vllm_ascend.ascend_forward_context import _EXTRA_CTX
from vllm_ascend.ops.fused_moe.dataclass.fused_experts import build_fused_experts_input
from vllm_ascend.ops.fused_moe.dataclass.moe_mlp import MoEMlpComputeInput
from vllm_ascend.utils import dispose_tensor

from ..base import AscendLinearScheme, AscendMoEScheme, QuantType
from ..registry import register_scheme

_HIF4_GROUP_SIZE = 64
_MXFP4_GROUP_SIZE = 32
_ACL_BF16 = 27
_DYN_HIF4_FN = None
_ANTI_HIF4_FN = None
_SWIGLU_HIF4_FN = None
_E2M1_LUTS: dict[torch.device, torch.Tensor] = {}


def _env_flag(names: tuple[str, ...], default: bool) -> bool:
    for name in names:
        val = os.environ.get(name)
        if val is not None:
            return val.strip().lower() not in ("0", "false", "no", "off", "")
    return default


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
    """Return CANN 9.3.0 fused ``torch.ops.cann_ops_nn.swiglu_hi_f4_quant``.

    Uses the CANN Python OpBuilder wrapper (manual DT_HIFLOAT4 / DT_HIFLOAT4_SCALE
    tagging on uint8 / float32 tensors), avoiding the torch_npu wrapper SIGSEGV.
    """
    global _SWIGLU_HIF4_FN
    if _SWIGLU_HIF4_FN is None:
        import cann_ops_nn.ops.quant.swiglu_hi_f4_quant  # noqa: F401

        fn = getattr(getattr(torch.ops, "cann_ops_nn", None), "swiglu_hi_f4_quant", None)
        if fn is None:
            raise RuntimeError("torch.ops.cann_ops_nn.swiglu_hi_f4_quant is unavailable")
        _SWIGLU_HIF4_FN = fn
    return _SWIGLU_HIF4_FN


def hw_hif4_qdq(x: torch.Tensor) -> torch.Tensor:
    """Hardware-exact 960DT HiF4 QDQ along last dim (must be a multiple of 64).

    Pads the flattened row dimension to a multiple of 64 as required by
    ``cann_ops_nn.anti_hi_f4_quant``, then slices back to the original shape.
    """
    if x.numel() == 0:
        return x
    orig_shape = x.shape
    orig_dtype = x.dtype
    D = orig_shape[-1]
    assert D % _HIF4_GROUP_SIZE == 0, f"hw_hif4_qdq requires last dim % 64 == 0, got {D}"

    x_bf16 = x if x.dtype == torch.bfloat16 else x.to(torch.bfloat16)
    x2 = x_bf16.reshape(-1, D).contiguous()
    R = x2.shape[0]
    pad = (-R) % _HIF4_GROUP_SIZE
    if pad:
        x2 = F.pad(x2, (0, 0, 0, pad))

    q, s = _get_dyn_hif4()(x2, axis=-1)
    dq = _get_anti_hif4()(q, s, dst_type=_ACL_BF16)
    out = dq[:R].reshape(orig_shape)
    return out if out.dtype == orig_dtype else out.to(orig_dtype)


# ---------------------------------------------------------------------------
# Direct-Load Pre-Quantized Native 960DT HiF4 Shared-Experts Linear Scheme
# ---------------------------------------------------------------------------
@register_scheme("deepseek_v4_hif4", "ds_w4a4_hif4_linear")
class AscendW4A4HiF4DSPreQuantLinearMethod(AscendLinearScheme):
    """Direct-load native 960DT W4A4_HIFP4 linear scheme (ZERO online requant).

    Loads offline-exported HiF4 weight (uint8 [N, K/2]) and weight_scale
    (float32 [N, K/64]) directly from safetensors, zero-copy transposes them
    in ``process_weights_after_loading``, and runs ``npu_quant_matmul(HiF4)``.
    """

    model_dtype = None

    def __init__(self):
        self.group_size = _HIF4_GROUP_SIZE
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
        # dim 1 for RowParallelLinear (e.g. shared_experts.down_proj).
        return {
            "weight_scale": torch.empty(output_size, input_size // self.group_size, dtype=torch.float32),
            "_input_dim": 1,
        }

    def process_weights_after_loading(self, layer: torch.nn.Module) -> None:
        if getattr(layer, "_dsv41_hif4_linear_transformed", False):
            return
        # Zero-copy non-contiguous transpose views matching verified 960DT
        # npu_quant_matmul(hifloat4_x2) contract (cos=0.9931 vs BF16):
        #   weight      : [N, K/2] uint8    -> [K/2, N] (non-contiguous view)
        #   weight_scale: [N, K/64] float32 -> [K/64, N, 1] (non-contiguous view)
        w_u8 = layer.weight.data.view(torch.uint8)
        s_f32 = layer.weight_scale.data.to(torch.float32)
        if not w_u8.is_contiguous():
            w_u8 = w_u8.contiguous()
        if not s_f32.is_contiguous():
            s_f32 = s_f32.contiguous()
        layer.weight = torch.nn.Parameter(w_u8.transpose(0, 1), requires_grad=False)
        layer.weight_scale = torch.nn.Parameter(s_f32.unsqueeze(-1).transpose(0, 1), requires_grad=False)
        layer._dsv41_hif4_linear_transformed = True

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
        if x2d.dtype != torch.bfloat16:
            x2d = x2d.to(torch.bfloat16)
        if not x2d.is_contiguous():
            x2d = x2d.contiguous()

        if self._debug_calls < 4:
            self._debug_calls += 1
            print(
                f"[DSV41_HIF4_LINEAR] #{self._debug_calls}: x={tuple(x2d.shape)} "
                f"w={tuple(layer.weight.shape)} s={tuple(layer.weight_scale.shape)}",
                flush=True,
            )

        q_x, s_x = _get_dyn_hif4()(x2d, axis=-1)
        if bias is not None and bias.dtype != torch.float32:
            bias = bias.to(torch.float32)
        out = torch_npu.npu_quant_matmul(
            q_x,
            layer.weight,
            layer.weight_scale,
            scale_dtype=torch_npu.hifloat4_scale,
            pertoken_scale=s_x,
            pertoken_scale_dtype=torch_npu.hifloat4_scale,
            bias=bias,
            output_dtype=x.dtype if x.dtype in (torch.bfloat16, torch.float16) else torch.bfloat16,
            x1_dtype=torch_npu.hifloat4_x2,
            x2_dtype=torch_npu.hifloat4_x2,
            group_sizes=[1, 1, self.group_size],
        )
        if len(orig_shape) > 2:
            out = out.reshape(*orig_shape[:-1], out_dim)
        return out


# ---------------------------------------------------------------------------
# Direct-Load Pre-Quantized Native 960DT HiF4 Routed-MoE Scheme
# ---------------------------------------------------------------------------
@register_scheme("deepseek_v4_hif4", "ds_w4a4_hif4_prequant_moe")
class AscendW4A4HiF4DSPreQuantFusedMoEMethod(AscendMoEScheme):
    """Direct-load native 960DT W4A4_HIFP4 routed-MoE scheme (ZERO online requant).

    Loads offline-exported HiF4 weights (uint8) and scales (float32, group=64)
    straight from safetensors, zero-copy transposes them after loading, and
    executes every MoE forward with real 960DT HiF4 grouped matmul.

    SwiGLU+HiF4 fusion:
      - Controlled by ``DSV41_HIF4_FUSED_SWIGLU`` / ``VLLM_ASCEND_HIF4_FUSED_SWIGLU``
        (default ``1``). When enabled, ``apply_gmm1_act_quant`` executes
        ``apply_gmm1`` followed by ``torch.ops.cann_ops_nn.swiglu_hi_f4_quant``
        in one fused kernel, eliminating the intermediate BF16 write/read of
        ``npu_swiglu`` + ``dynamic_hi_f4_quant``.
      - Set ``DSV41_HIF4_FUSED_SWIGLU=0`` for instant A/B fallback to unfused
        ``npu_swiglu`` + ``dynamic_hi_f4_quant``.
      - Override op knobs if needed via ``HIF4_SWIGLU_ACTIVATE_LEFT`` (default 1),
        ``HIF4_SWIGLU_MODE`` (default 0), ``HIF4_SWIGLU_CLAMP_LIMIT`` (default 65504.0),
        ``HIF4_SCALE_ALG`` (default 0).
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
            ("DSV41_HIF4_FUSED_SWIGLU", "VLLM_ASCEND_HIF4_FUSED_SWIGLU"),
            default=True,
        )
        # vLLM w13 packs [gate, up] -> gate is the LEFT half (activate_left=True).
        # Verify on NPU with tools/test_swiglu_hi_f4_quant.py.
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
        num_experts: int, intermediate_size_per_partition: int, hidden_sizes: int, params_dtype: torch.dtype
    ) -> dict[str, Any]:
        del params_dtype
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
        del params_dtype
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
        if getattr(layer, "_dsv41_hif4_transformed", False):
            return
        # Pure zero-copy view transpose (NO dequant / NO requant!).
        #   weight: [E, N, K/2]  -> [E, K/2, N]
        #   scale : [E, N, K/64] -> [E, K/64, N, 1]
        w13 = layer.w13_weight.data.view(torch.uint8)
        s13 = layer.w13_weight_scale.data.to(torch.float32)
        w2 = layer.w2_weight.data.view(torch.uint8)
        s2 = layer.w2_weight_scale.data.to(torch.float32)
        layer.w13_weight = torch.nn.Parameter(w13.transpose(1, 2), requires_grad=False)
        layer.w13_weight_scale = torch.nn.Parameter(s13.transpose(1, 2).unsqueeze(-1), requires_grad=False)
        layer.w2_weight = torch.nn.Parameter(w2.transpose(1, 2), requires_grad=False)
        layer.w2_weight_scale = torch.nn.Parameter(s2.transpose(1, 2).unsqueeze(-1), requires_grad=False)
        layer._dsv41_hif4_transformed = True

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
                f"[DSV41_HIF4_PREQUANT_MOE] gmm1 #{self._debug_calls}: x={tuple(hidden_states.shape)} "
                f"w13={tuple(layer.w13_weight.shape)} s13={tuple(layer.w13_weight_scale.shape)} "
                f"glt={mlp_compute_input.group_list_type} fused_swiglu={self._use_fused_swiglu}",
                flush=True,
            )

        dyn_hif4 = _get_dyn_hif4()
        if not hidden_states.is_contiguous():
            hidden_states = hidden_states.contiguous()
        q_x, s_x = dyn_hif4(hidden_states, axis=-1)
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
        """Execute GMM1 followed by fused ``cann_ops_nn.swiglu_hi_f4_quant``."""
        hidden_states = self.apply_gmm1(mlp_compute_input)
        if hidden_states.shape[0] == 0:
            half_packed = hidden_states.shape[-1] // 4
            return hidden_states.new_empty((0, half_packed), dtype=torch.uint8), None

        # Preserve DeepSeek-V4.1 swiglu_limit clamping (matches moe_mlp.py).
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
        dyn_hif4 = _get_dyn_hif4()
        if not hidden_states.is_contiguous():
            hidden_states = hidden_states.contiguous()
        return dyn_hif4(hidden_states, axis=-1)

    def apply_gmm2(
        self, mlp_compute_input: MoEMlpComputeInput, hidden_states: torch.Tensor, act_out_scale: torch.Tensor | None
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


# ---------------------------------------------------------------------------
# Legacy Online-Requant Routed-MoE Scheme (retained for compatibility)
# ---------------------------------------------------------------------------
def _get_e2m1_lut(device: torch.device) -> torch.Tensor:
    lut = _E2M1_LUTS.get(device)
    if lut is None:
        lut = torch.tensor(
            [
                0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0,
                -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0,
            ],
            dtype=torch.float32,
            device=device,
        )
        _E2M1_LUTS[device] = lut
    return lut


@torch.no_grad()
def _dequant_mxfp4_chunk(w_u8: torch.Tensor, s_u8: torch.Tensor) -> torch.Tensor:
    B, N, Kh = w_u8.shape
    lut = _get_e2m1_lut(w_u8.device)
    lo = (w_u8 & 0x0F).long()
    hi = ((w_u8 >> 4) & 0x0F).long()
    vals = torch.stack((lut[lo], lut[hi]), dim=-1).reshape(B, N, -1, _MXFP4_GROUP_SIZE)
    exp = s_u8.to(torch.int32) - 127
    scale = torch.where(s_u8 == 0, torch.zeros_like(exp, dtype=torch.float32), torch.exp2(exp.float()))
    return (vals * scale.unsqueeze(-1)).reshape(B, N, Kh * 2).to(torch.bfloat16)


@torch.no_grad()
def _requant_experts_mxfp4_to_hif4(
    w_param: torch.Tensor, s_param: torch.Tensor, chunk_experts: int = 16
) -> tuple[torch.Tensor, torch.Tensor]:
    dyn_hif4 = _get_dyn_hif4()
    w_u8 = w_param.view(torch.uint8)
    s_u8 = s_param.view(torch.uint8)
    E, N, Kh = w_u8.shape
    K = Kh * 2
    hif4_scale = torch.empty((E, N, K // _HIF4_GROUP_SIZE), dtype=torch.float32, device=w_u8.device)
    for start in range(0, E, chunk_experts):
        end = min(start + chunk_experts, E)
        bf16 = _dequant_mxfp4_chunk(w_u8[start:end], s_u8[start:end])
        q_c, s_c = dyn_hif4(bf16.reshape(-1, K), axis=-1)
        w_u8[start:end].copy_(q_c.reshape(end - start, N, Kh))
        hif4_scale[start:end].copy_(s_c.reshape(end - start, N, K // _HIF4_GROUP_SIZE))
        del bf16, q_c, s_c
    return w_u8.transpose(1, 2), hif4_scale.transpose(1, 2).unsqueeze(-1)


@register_scheme("deepseek_v4_hif4", "ds_w4a4_hif4_moe")
class AscendW4A4HiF4DSDynamicFusedMoEMethod(AscendW4A4HiF4DSPreQuantFusedMoEMethod):
    """Legacy online-requant fallback (only when serving un-exported MXFP4 ckpt)."""

    def __init__(self):
        super().__init__()
        self.group_size = _MXFP4_GROUP_SIZE

    def get_dynamic_quant_param(
        self, num_experts: int, intermediate_size_per_partition: int, hidden_sizes: int, params_dtype: torch.dtype
    ) -> dict[str, Any]:
        del params_dtype
        return {
            "w13_weight_scale": torch.empty(
                num_experts,
                2 * intermediate_size_per_partition,
                hidden_sizes // self.group_size,
                dtype=torch.float8_e8m0fnu,
            ),
            "w2_weight_scale": torch.empty(
                num_experts,
                hidden_sizes,
                intermediate_size_per_partition // self.group_size,
                dtype=torch.float8_e8m0fnu,
            ),
        }

    def process_weights_after_loading(self, layer: torch.nn.Module) -> None:
        if getattr(layer, "_dsv41_hif4_transformed", False):
            return
        w13_nt, s13_nt = _requant_experts_mxfp4_to_hif4(layer.w13_weight.data, layer.w13_weight_scale.data)
        layer.w13_weight.data = w13_nt
        layer.w13_weight_scale = torch.nn.Parameter(s13_nt, requires_grad=False)
        w2_nt, s2_nt = _requant_experts_mxfp4_to_hif4(layer.w2_weight.data, layer.w2_weight_scale.data)
        layer.w2_weight.data = w2_nt
        layer.w2_weight_scale = torch.nn.Parameter(s2_nt, requires_grad=False)
        torch.npu.empty_cache()
        layer._dsv41_hif4_transformed = True
