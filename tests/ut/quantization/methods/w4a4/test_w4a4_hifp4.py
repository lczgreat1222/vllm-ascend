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

import struct
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import pytest
import torch

from vllm_ascend.quantization.methods import get_scheme_class, is_mx_quant_type
from vllm_ascend.quantization.methods.w4a4 import (
    AscendW4A4HiFPDynamicFusedMoEMethod,
    AscendW4A4HiFPDynamicLinearMethod,
)
from vllm_ascend.quantization.methods.w4a4.w4a4_hifp4 import (
    dequantize_hif4_weight,
    quant_dequant_hif4,
    unpack_dynamic_hif4_tensor,
    unpack_hif4_scale_from_fp32_graph,
)


def _pack_hif4_scale_word(
    f_u8: int,
    lv2_bits: list[int],
    lv3_bits: list[int],
    *,
    little_endian: bool = True,
) -> torch.Tensor:
    """Reference encoder for a single 32-bit HiF4 scale word (64 values)."""
    assert len(lv2_bits) == 8 and len(lv3_bits) == 16
    if little_endian:
        l2 = sum((b & 1) << i for i, b in enumerate(lv2_bits))
        l3_lo = sum((b & 1) << i for i, b in enumerate(lv3_bits[:8]))
        l3_hi = sum((b & 1) << i for i, b in enumerate(lv3_bits[8:]))
        word = ((l3_hi & 0xFF) << 24) | ((l3_lo & 0xFF) << 16) | ((l2 & 0xFF) << 8) | (f_u8 & 0xFF)
    else:
        l2 = sum((b & 1) << (7 - i) for i, b in enumerate(lv2_bits))
        l3_lo = sum((b & 1) << (7 - i) for i, b in enumerate(lv3_bits[:8]))
        l3_hi = sum((b & 1) << (7 - i) for i, b in enumerate(lv3_bits[8:]))
        word = ((f_u8 & 0xFF) << 24) | ((l2 & 0xFF) << 16) | ((l3_hi & 0xFF) << 8) | (l3_lo & 0xFF)
    fp32_val = struct.unpack("<f", struct.pack("<I", word))[0]
    return torch.tensor(fp32_val, dtype=torch.float32)


class TestHiF4Primitives:
    def test_quant_dequant_hif4_accuracy_and_shapes(self):
        torch.manual_seed(42)
        x = torch.randn(8, 256, dtype=torch.bfloat16)
        out = quant_dequant_hif4(x)
        assert out.shape == x.shape
        assert out.dtype == x.dtype
        assert torch.isfinite(out).all()
        cos = torch.nn.functional.cosine_similarity(x.float().flatten(), out.float().flatten(), dim=0)
        assert cos > 0.97

    def test_quant_dequant_hif4_padding_zero_and_empty(self):
        # Non-multiple of 64
        x_odd = torch.randn(3, 70, dtype=torch.bfloat16)
        out_odd = quant_dequant_hif4(x_odd, axe=-1)
        assert out_odd.shape == x_odd.shape
        assert torch.isfinite(out_odd).all()

        # Non-last axis
        x_3d = torch.randn(2, 128, 5, dtype=torch.bfloat16)
        out_3d = quant_dequant_hif4(x_3d, axe=1)
        assert out_3d.shape == x_3d.shape
        assert torch.isfinite(out_3d).all()

        # All-zero block must not produce NaN/Inf
        zeros = torch.zeros(4, 128, dtype=torch.bfloat16)
        out_zeros = quant_dequant_hif4(zeros)
        assert torch.equal(out_zeros, zeros)

        # Empty tensor (e.g. EP rank with 0 routed tokens)
        empty = torch.empty(0, 5120, dtype=torch.bfloat16)
        out_empty = quant_dequant_hif4(empty)
        assert out_empty.shape == empty.shape

    @pytest.mark.parametrize("little_endian", [True, False])
    def test_unpack_hif4_scale_exact_bit_layout(self, little_endian):
        # Lv1: exp_code=48 (exp=0), mant_code=2 (1.5) -> f_u8 = (48 << 2) | 2 = 0xC2 -> base=1.5
        f_u8 = (48 << 2) | 2
        lv2_bits = [1, 0, 1, 1, 0, 0, 1, 0]
        lv3_bits = [0, 1, 1, 0, 1, 0, 0, 1, 1, 1, 0, 0, 0, 1, 1, 0]
        packed_scale = _pack_hif4_scale_word(f_u8, lv2_bits, lv3_bits, little_endian=little_endian).reshape(1, 1)

        # Fill all 64 weights with +1.0 (nibble 0x4 -> 4 * 0.25 = 1.0, packed byte 0x44)
        packed_w = torch.full((1, 32), 0x44, dtype=torch.uint8)
        rec = dequantize_hif4_weight(packed_w, packed_scale, little_endian=little_endian, out_dtype=torch.float32)

        expected = []
        for idx in range(64):
            s2 = 2.0 if lv2_bits[idx // 8] else 1.0
            s3 = 2.0 if lv3_bits[idx // 4] else 1.0
            expected.append(1.5 * s2 * s3)
        expected_t = torch.tensor(expected, dtype=torch.float32).reshape(1, 64)
        assert torch.allclose(rec, expected_t, atol=0.0, rtol=0.0)

    def test_unpack_msmodelslim_device_reference_word(self):
        # Verify against Ascend/msmodelslim commit 10056b09 reference word 0x3C4741C0
        # Bytes (LE): C0 (Lv1), 41 (Lv2), 47 (Lv3 lo), 3C (Lv3 hi)
        word = 0x3C4741C0
        fp32_val = struct.unpack("<f", struct.pack("<I", word))[0]
        packed_scale = torch.tensor([[fp32_val]], dtype=torch.float32)
        packed_w = torch.full((1, 32), 0x44, dtype=torch.uint8)  # all +1.0
        rec = dequantize_hif4_weight(packed_w, packed_scale, little_endian=True, out_dtype=torch.float32)

        # Lv1 = 0xC0 -> exp = (0xC0 >> 2) - 48 = 0, mant = 1.0 -> base = 1.0
        # Lv2 = 0x41 -> bits 0 and 6 are 1
        # Lv3_lo = 0x47 -> bits 0, 1, 2, 6 are 1; Lv3_hi = 0x3C -> bits 2, 3, 4, 5 (global 10..13) are 1
        for idx in range(64):
            s2 = 2.0 if (0x41 >> (idx // 8)) & 1 else 1.0
            g3 = idx // 4
            s3_byte = 0x47 if g3 < 8 else 0x3C
            s3 = 2.0 if (s3_byte >> (g3 % 8)) & 1 else 1.0
            assert rec[0, idx].item() == 1.0 * s2 * s3

    def test_bf16_dequant_matches_fp32_bit_for_bit(self):
        torch.manual_seed(7)
        # Random packed uint8 weights and valid E6M2+Lv2+Lv3 scale words
        packed_w = torch.randint(0, 256, (2, 16, 64), dtype=torch.uint8)
        raw_i32 = torch.randint(-(2**31), 2**31 - 1, (2, 16, 2), dtype=torch.int32)
        packed_s = raw_i32.view(torch.float32)

        rec_bf16 = dequantize_hif4_weight(packed_w, packed_s, little_endian=True, out_dtype=torch.bfloat16)
        rec_fp32 = dequantize_hif4_weight(packed_w, packed_s, little_endian=True, out_dtype=torch.float32).to(
            torch.bfloat16
        )
        assert torch.equal(rec_bf16, rec_fp32)

    def test_unpack_dynamic_hif4_sign_magnitude_nibble_order(self):
        # Low nibble = 0x5 (+1.25), High nibble = 0xB (-0.75) -> byte 0xB5
        packed = torch.tensor([[0xB5]], dtype=torch.uint8)
        unpacked = unpack_dynamic_hif4_tensor(packed, out_dtype=torch.float32)
        assert torch.allclose(unpacked, torch.tensor([[1.25, -0.75]], dtype=torch.float32))


class TestAscendW4A4HiFPDynamicFusedMoEMethod:
    def test_scheme_registration_and_shapes(self):
        assert get_scheme_class("W4A4_HIFP4", "moe") is AscendW4A4HiFPDynamicFusedMoEMethod
        assert get_scheme_class("W4A4_HIFP4", "linear") is AscendW4A4HiFPDynamicLinearMethod

        method = AscendW4A4HiFPDynamicFusedMoEMethod()
        assert is_mx_quant_type(method)
        assert method.group_size == 64

        # DeepSeek-V4.1-Flash dimensions: hidden=5120, inter=2304
        w = method.get_weight(num_experts=2, intermediate_size_per_partition=2304, hidden_sizes=5120, params_dtype=torch.bfloat16)
        s = method.get_dynamic_quant_param(
            num_experts=2, intermediate_size_per_partition=2304, hidden_sizes=5120, params_dtype=torch.bfloat16
        )
        assert w["w13_weight"].shape == (2, 4608, 2560)
        assert w["w13_weight"].dtype == torch.uint8
        assert w["w2_weight"].shape == (2, 5120, 1152)
        assert w["w2_weight"].dtype == torch.uint8
        assert s["w13_weight_scale"].shape == (2, 4608, 80)
        assert s["w13_weight_scale"].dtype == torch.float32
        assert s["w2_weight_scale"].shape == (2, 5120, 36)
        assert s["w2_weight_scale"].dtype == torch.float32

    def test_online_vs_preunpack_moe_mlp_equivalence(self, monkeypatch):
        torch.manual_seed(123)
        num_experts, hidden, inter = 2, 128, 64
        num_tokens = 4

        w13_packed = torch.randint(0, 256, (num_experts, 2 * inter, hidden // 2), dtype=torch.uint8)
        w2_packed = torch.randint(0, 256, (num_experts, hidden, inter // 2), dtype=torch.uint8)
        # Keep E6M2 exponents moderate (exp_code in [40, 50]) so values stay well-conditioned
        def _rand_scales(shape):
            f_u8 = (torch.randint(40, 50, shape, dtype=torch.int32) << 2) | torch.randint(0, 4, shape, dtype=torch.int32)
            l2 = torch.randint(0, 256, shape, dtype=torch.int32)
            l3 = torch.randint(0, 65536, shape, dtype=torch.int32)
            return ((l3 << 16) | (l2 << 8) | f_u8).view(torch.float32)

        w13_scale = _rand_scales((num_experts, 2 * inter, hidden // 64))
        w2_scale = _rand_scales((num_experts, hidden, inter // 64))
        x = torch.randn(num_tokens, hidden, dtype=torch.bfloat16)
        group_list = torch.tensor([2, 2], dtype=torch.int64)  # count mode (group_list_type=1)

        def fake_grouped_matmul(x, weight, bias=None, split_item=2, group_list_type=1, group_type=0, group_list=None):
            x_in = x[0]
            w_in = weight[0]  # (E, K, N)
            outs = []
            offset = 0
            for e, cnt in enumerate(group_list.tolist()):
                outs.append(torch.matmul(x_in[offset : offset + cnt], w_in[e]))
                offset += cnt
            return [torch.cat(outs, dim=0)]

        fake_npu = SimpleNamespace(npu_grouped_matmul=fake_grouped_matmul)

        def run_mode(online_dequant: bool):
            monkeypatch.setenv("VLLM_ASCEND_HIF4_ONLINE_DEQUANT", "1" if online_dequant else "0")
            monkeypatch.setenv("VLLM_ASCEND_HIF4_SCALE_LITTLE_ENDIAN", "1")
            monkeypatch.setenv("VLLM_ASCEND_HIF4_ACT_QUANT", "1")
            method = AscendW4A4HiFPDynamicFusedMoEMethod()
            layer = torch.nn.Module()
            layer.w13_weight = torch.nn.Parameter(w13_packed.clone(), requires_grad=False)
            layer.w2_weight = torch.nn.Parameter(w2_packed.clone(), requires_grad=False)
            layer.w13_weight_scale = torch.nn.Parameter(w13_scale.clone(), requires_grad=False)
            layer.w2_weight_scale = torch.nn.Parameter(w2_scale.clone(), requires_grad=False)

            with patch("vllm_ascend.quantization.methods.w4a4.w4a4_hifp4.maybe_trans_nz", side_effect=lambda t: t):
                method.process_weights_after_loading(layer)

            if online_dequant:
                assert layer.w13_weight.dtype == torch.uint8
                assert hasattr(layer, "w13_weight_scale")
            else:
                assert layer.w13_weight.dtype == torch.bfloat16
                assert not hasattr(layer, "w13_weight_scale")

            mlp_in = SimpleNamespace(
                layer=layer,
                hidden_states=x.clone(),
                group_list=group_list,
                group_list_type=1,
                need_trans=False,
                topk_scales=None,
            )
            with patch("vllm_ascend.quantization.methods.w4a4.w4a4_hifp4.torch_npu", fake_npu):
                g1 = method.apply_gmm1(mlp_in)
                # Clipped SwiGLU (swiglu_limit=10.0)
                gate, up = g1.chunk(2, dim=-1)
                act = torch.nn.functional.silu(gate.clamp(max=10.0)) * up.clamp(min=-10.0, max=10.0)
                act_q, scale = method.apply_act_quant(mlp_in, act)
                assert scale is None
                # Verify activation going into gmm2 was HiF4 fake-quantized
                assert torch.equal(act_q, quant_dequant_hif4(act))
                out = method.apply_gmm2(mlp_in, act_q, scale)
            return out

        out_online = run_mode(online_dequant=True)
        out_pre = run_mode(online_dequant=False)
        assert out_online.shape == (num_tokens, hidden)
        assert torch.equal(out_online, out_pre)

    def test_fused_mc2_guard_raises(self):
        method = AscendW4A4HiFPDynamicFusedMoEMethod()
        from vllm_ascend.ascend_forward_context import MoECommType

        fake_ctx = SimpleNamespace(moe_comm_type=MoECommType.FUSED_MC2)
        with patch("vllm_ascend.quantization.methods.w4a4.w4a4_hifp4._EXTRA_CTX", fake_ctx):
            with pytest.raises(RuntimeError, match="FUSED_MC2"):
                method.apply(MagicMock(), torch.zeros(1, 64), torch.ones(1, 1), torch.zeros(1, 1, dtype=torch.int32), None, None)

    def test_apply_builds_fused_experts_input(self):
        from vllm_ascend.ascend_forward_context import MoECommType

        method = AscendW4A4HiFPDynamicFusedMoEMethod()
        comm = MagicMock()
        comm.fused_experts.return_value = "ok"
        fake_ctx = SimpleNamespace(moe_comm_type=MoECommType.MC2, moe_comm_method=comm)
        layer = SimpleNamespace(
            activation="silu",
            swigluoai_uninterleave=False,
            ascend_expert_map=None,
            global_redundant_expert_num=0,
            ascend_mc2_mask=None,
            apply_router_weight_on_input=False,
            ascend_pertoken_scale=None,
        )
        with patch("vllm_ascend.quantization.methods.w4a4.w4a4_hifp4._EXTRA_CTX", fake_ctx):
            res = method.apply(
                layer,
                torch.zeros(2, 64, dtype=torch.bfloat16),
                torch.ones(2, 2, dtype=torch.float32),
                torch.zeros(2, 2, dtype=torch.int32),
                None,
                None,
            )
        assert res == "ok"
        comm.fused_experts.assert_called_once()

    def test_deepseek_v4_fp8_config_routes_hif4_routed_experts_only(self):
        from vllm_ascend.quantization.configs.fp8_config import AscendDeepseekV4FP8Config
        from vllm_ascend.quantization.methods.w4a8 import AscendW4A8MXFPDSDynamicFusedMoEMethod
        from vllm_ascend.quantization.methods.w8a8 import AscendW8A8MXFP8DSDynamicLinearMethod

        cfg = AscendDeepseekV4FP8Config.__new__(AscendDeepseekV4FP8Config)
        cfg.quant_description = {}
        cfg.weight_block_size = [32, 32]
        cfg._resolved_expert_dtype = "fp4"
        cfg._resolved_moe_quant_algo = "HIF4"

        fake_vllm_cfg = SimpleNamespace(
            quant_config=SimpleNamespace(quant_description={}, get_name=lambda: "deepseek_v4_fp8"),
            parallel_config=SimpleNamespace(enable_eplb=False),
            model_config=SimpleNamespace(
                architectures=["DeepseekV41ForCausalLM"],
                hf_config=SimpleNamespace(model_type="deepseek_v41", o_lora_rank=1024),
                hf_text_config=SimpleNamespace(model_type="deepseek_v41_text"),
            ),
            use_v2_model_runner=True,
        )

        moe_layer = MagicMock()
        moe_layer.moe_config = MagicMock()
        with (
            patch("vllm_ascend.quantization.configs.fp8_config.isinstance", return_value=False),
            patch("vllm_ascend.quantization.configs.fp8_config.is_fused_moe_layer", return_value=True),
            patch("vllm_ascend.quantization.methods.w4a8.w4a8_mxfp4.get_current_vllm_config", return_value=fake_vllm_cfg),
        ):
            qm_hif4 = cfg.get_quant_method(moe_layer, "model.layers.0.mlp.experts")
            assert isinstance(qm_hif4.quant_method, AscendW4A4HiFPDynamicFusedMoEMethod)

            # Without moe_quant_algo="HIF4", routed experts fall back to native ds_w4a8_moe
            cfg._resolved_moe_quant_algo = ""
            qm_default = cfg.get_quant_method(moe_layer, "model.layers.0.mlp.experts")
            assert isinstance(qm_default.quant_method, AscendW4A8MXFPDSDynamicFusedMoEMethod)

        # Non-MoE linear layers (attention, shared experts) must remain on native ds_linear
        cfg._resolved_moe_quant_algo = "HIF4"
        linear_layer = MagicMock()
        with (
            patch("vllm_ascend.quantization.configs.fp8_config.isinstance", return_value=True),
            patch("vllm_ascend.quantization.methods.w8a8.w8a8_mxfp8.get_current_vllm_config", return_value=fake_vllm_cfg),
        ):
            qm_linear = cfg.get_quant_method(linear_layer, "model.layers.0.mlp.shared_experts.gate_up_proj")
            assert isinstance(qm_linear.quant_method, AscendW8A8MXFP8DSDynamicLinearMethod)

    @pytest.mark.parametrize("group_list_type", [0, 1])
    def test_sparse_active_expert_online_dequant_bit_exact(self, monkeypatch, group_list_type):
        torch.manual_seed(99)
        num_experts, hidden, inter = 6, 128, 64
        counts = [0, 2, 0, 0, 1, 0]  # Only 2 of 6 experts active, 3 valid tokens
        m_buf = 6  # Simulate padded MC2 buffer > valid tokens (3)

        w13_packed = torch.randint(0, 256, (num_experts, 2 * inter, hidden // 2), dtype=torch.uint8)
        w2_packed = torch.randint(0, 256, (num_experts, hidden, inter // 2), dtype=torch.uint8)

        def _rand_scales(shape):
            f_u8 = (torch.randint(40, 50, shape, dtype=torch.int32) << 2) | torch.randint(0, 4, shape, dtype=torch.int32)
            l2 = torch.randint(0, 256, shape, dtype=torch.int32)
            l3 = torch.randint(0, 65536, shape, dtype=torch.int32)
            return ((l3 << 16) | (l2 << 8) | f_u8).view(torch.float32)

        w13_scale = _rand_scales((num_experts, 2 * inter, hidden // 64))
        w2_scale = _rand_scales((num_experts, hidden, inter // 64))
        x = torch.randn(m_buf, hidden, dtype=torch.bfloat16)
        group_list = (
            torch.tensor(counts, dtype=torch.int64).cumsum(0)
            if group_list_type == 0
            else torch.tensor(counts, dtype=torch.int64)
        )

        seen_weight_experts = []

        def fake_grouped_matmul(x, weight, bias=None, split_item=3, group_list_type=0, group_type=0, group_list=None):
            x_in = x[0]
            w_in = weight[0]  # (E_passed, K, N)
            seen_weight_experts.append(w_in.shape[0])
            out = x_in.new_zeros((x_in.shape[0], w_in.shape[2]))
            gl = group_list.tolist()
            prev = 0
            for e, val in enumerate(gl):
                end = val if group_list_type == 0 else prev + val
                if end > prev:
                    out[prev:end] = torch.matmul(x_in[prev:end], w_in[e])
                prev = end
            return [out]

        fake_npu = SimpleNamespace(npu_grouped_matmul=fake_grouped_matmul)

        def run(online_dequant: bool):
            seen_weight_experts.clear()
            monkeypatch.setenv("VLLM_ASCEND_HIF4_ONLINE_DEQUANT", "1" if online_dequant else "0")
            monkeypatch.setenv("VLLM_ASCEND_HIF4_SCALE_LITTLE_ENDIAN", "1")
            monkeypatch.setenv("VLLM_ASCEND_HIF4_ACT_QUANT", "1")
            method = AscendW4A4HiFPDynamicFusedMoEMethod()
            layer = torch.nn.Module()
            layer.w13_weight = torch.nn.Parameter(w13_packed.clone(), requires_grad=False)
            layer.w2_weight = torch.nn.Parameter(w2_packed.clone(), requires_grad=False)
            layer.w13_weight_scale = torch.nn.Parameter(w13_scale.clone(), requires_grad=False)
            layer.w2_weight_scale = torch.nn.Parameter(w2_scale.clone(), requires_grad=False)
            with patch("vllm_ascend.quantization.methods.w4a4.w4a4_hifp4.maybe_trans_nz", side_effect=lambda t: t):
                method.process_weights_after_loading(layer)
            mlp_in = SimpleNamespace(
                layer=layer,
                hidden_states=x.clone(),
                group_list=group_list,
                group_list_type=group_list_type,
                need_trans=False,
                topk_scales=None,
            )
            with (
                patch("vllm_ascend.quantization.methods.w4a4.w4a4_hifp4.torch_npu", fake_npu),
                patch("vllm_ascend.quantization.methods.w4a4.w4a4_hifp4._is_npu_stream_capturing", return_value=False),
            ):
                g1 = method.apply_gmm1(mlp_in)
                gate, up = g1.chunk(2, dim=-1)
                act = torch.nn.functional.silu(gate) * up
                act_q, scale = method.apply_act_quant(mlp_in, act)
                out = method.apply_gmm2(mlp_in, act_q, scale)
            return out, list(seen_weight_experts)

        out_online, experts_online = run(online_dequant=True)
        out_pre, experts_pre = run(online_dequant=False)
        assert experts_online == [2, 2]
        assert experts_pre == [6, 6]
        assert torch.equal(out_online[:3], out_pre[:3])

    def test_zero_active_experts_short_circuits_online_dequant(self, monkeypatch):
        monkeypatch.setenv("VLLM_ASCEND_HIF4_ONLINE_DEQUANT", "1")
        method = AscendW4A4HiFPDynamicFusedMoEMethod()
        layer = torch.nn.Module()
        layer.w13_weight = torch.nn.Parameter(torch.zeros((4, 128, 32), dtype=torch.uint8), requires_grad=False)
        layer.w2_weight = torch.nn.Parameter(torch.zeros((4, 64, 32), dtype=torch.uint8), requires_grad=False)
        layer.w13_weight_scale = torch.nn.Parameter(torch.zeros((4, 128, 1), dtype=torch.float32), requires_grad=False)
        layer.w2_weight_scale = torch.nn.Parameter(torch.zeros((4, 64, 1), dtype=torch.float32), requires_grad=False)

        x = torch.randn(4, 64, dtype=torch.bfloat16)
        zero_gl = torch.zeros(4, dtype=torch.int64)
        mlp_in = SimpleNamespace(
            layer=layer, hidden_states=x, group_list=zero_gl, group_list_type=0, need_trans=False, topk_scales=None
        )
        fake_npu = MagicMock()
        with (
            patch("vllm_ascend.quantization.methods.w4a4.w4a4_hifp4.torch_npu", fake_npu),
            patch("vllm_ascend.quantization.methods.w4a4.w4a4_hifp4._is_npu_stream_capturing", return_value=False),
        ):
            g1 = method.apply_gmm1(mlp_in)
            g2 = method.apply_gmm2(mlp_in, torch.zeros(4, 64, dtype=torch.bfloat16), None)
        assert g1.shape == (4, 128) and torch.equal(g1, torch.zeros_like(g1))
        assert g2.shape == (4, 64) and torch.equal(g2, torch.zeros_like(g2))
        fake_npu.npu_grouped_matmul.assert_not_called()

    @pytest.mark.parametrize("apply_router_weight_on_input", [False, True])
    def test_apply_hoists_gmm1_act_quant_before_dispatch(self, monkeypatch, apply_router_weight_on_input):
        from vllm_ascend.ascend_forward_context import MoECommType

        monkeypatch.setenv("VLLM_ASCEND_HIF4_ACT_QUANT", "1")
        monkeypatch.setenv("VLLM_ASCEND_HIF4_USE_TRITON", "0")
        method = AscendW4A4HiFPDynamicFusedMoEMethod()
        x = torch.randn(3, 64, dtype=torch.bfloat16)
        x_q_expected = quant_dequant_hif4(x)

        seen_inputs = []

        def fake_fused_experts(fused_experts_input, quant_method):
            seen_inputs.append((fused_experts_input.hidden_states, quant_method._gmm1_act_prequantized))
            return fused_experts_input.hidden_states

        comm = SimpleNamespace(fused_experts=fake_fused_experts)
        fake_ctx = SimpleNamespace(moe_comm_type=MoECommType.MC2, moe_comm_method=comm)
        layer = SimpleNamespace(
            activation="silu",
            swigluoai_uninterleave=False,
            ascend_expert_map=None,
            global_redundant_expert_num=0,
            ascend_mc2_mask=None,
            apply_router_weight_on_input=apply_router_weight_on_input,
            ascend_pertoken_scale=None,
        )
        with patch("vllm_ascend.quantization.methods.w4a4.w4a4_hifp4._EXTRA_CTX", fake_ctx):
            method.apply(
                layer,
                x,
                torch.ones(3, 2, dtype=torch.float32),
                torch.zeros(3, 2, dtype=torch.int32),
                None,
                None,
            )

        assert len(seen_inputs) == 1
        dispatched_x, was_prequantized = seen_inputs[0]
        assert method._gmm1_act_prequantized is False
        if apply_router_weight_on_input:
            assert was_prequantized is False
            assert torch.equal(dispatched_x, x)
        else:
            assert was_prequantized is True
            assert torch.equal(dispatched_x, x_q_expected)

    @pytest.mark.parametrize("group_list_type", [0, 1])
    def test_triton_byte_major_active_routing_and_scratch_reuse(self, monkeypatch, group_list_type):
        import sys
        import types

        torch.manual_seed(77)
        num_experts, hidden, inter = 4, 128, 64
        counts = [0, 2, 0, 1]
        m_buf = 6

        w13_packed = torch.randint(0, 256, (num_experts, 2 * inter, hidden // 2), dtype=torch.uint8)
        w2_packed = torch.randint(0, 256, (num_experts, hidden, inter // 2), dtype=torch.uint8)

        def _rand_scales(shape):
            f_u8 = (torch.randint(40, 50, shape, dtype=torch.int32) << 2) | torch.randint(0, 4, shape, dtype=torch.int32)
            l2 = torch.randint(0, 256, shape, dtype=torch.int32)
            l3 = torch.randint(0, 65536, shape, dtype=torch.int32)
            return ((l3 << 16) | (l2 << 8) | f_u8).view(torch.float32)

        w13_scale = _rand_scales((num_experts, 2 * inter, hidden // 64))
        w2_scale = _rand_scales((num_experts, hidden, inter // 64))
        x = torch.randn(m_buf, hidden, dtype=torch.bfloat16)
        group_list = (
            torch.tensor(counts, dtype=torch.int64).cumsum(0)
            if group_list_type == 0
            else torch.tensor(counts, dtype=torch.int64)
        )

        # Reference output from pre-unpacked weights.
        w13_ref = dequantize_hif4_weight(w13_packed, w13_scale, little_endian=True, out_dtype=torch.bfloat16).transpose(
            1, 2
        )
        w2_ref = dequantize_hif4_weight(w2_packed, w2_scale, little_endian=True, out_dtype=torch.bfloat16).transpose(
            1, 2
        )

        routing_calls = 0
        valid_rows_seen = []
        scratch_ptrs = []
        gmm_split_items = []

        def fake_compute_active(gl, gl_type, n_exp, *, active_ids=None, meta=None):
            nonlocal routing_calls
            routing_calls += 1
            c = torch.diff(gl, prepend=gl.new_zeros(1)) if gl_type == 0 else gl
            act = torch.nonzero(c > 0, as_tuple=False).squeeze(-1).to(torch.int32)
            active_ids[: act.numel()] = act
            meta[0] = act.numel()
            meta[1] = gl[-1] if gl_type == 0 else gl.sum()
            return active_ids, meta

        def fake_dequant_bt(packed_w, packed_s, *, little_endian=True, active_ids=None, meta=None, out=None, **kw):
            scratch_ptrs.append(out.data_ptr())
            n_act = int(meta[0].item())
            for slot in range(n_act):
                e = int(active_ids[slot].item())
                w_e = packed_w[e].transpose(0, 1).contiguous()
                s_e = packed_s[e].transpose(0, 1).contiguous()
                out[e].copy_(
                    dequantize_hif4_weight(w_e, s_e, little_endian=little_endian, out_dtype=torch.bfloat16).transpose(
                        0, 1
                    )
                )
            return out

        def fake_qdq_triton(tensor, *, valid_rows_ptr=None):
            valid_rows_seen.append(None if valid_rows_ptr is None else int(valid_rows_ptr.item()))
            out = torch.empty_like(tensor)
            rows = tensor.shape[0] if valid_rows_ptr is None else int(valid_rows_ptr.item())
            if rows > 0:
                out[:rows] = quant_dequant_hif4(tensor[:rows], use_triton=False)
            return out

        def fake_grouped_matmul(x, weight, bias=None, split_item=3, group_list_type=0, group_type=0, group_list=None):
            gmm_split_items.append(split_item)
            x_in, w_in = x[0], weight[0]
            out = x_in.new_zeros((x_in.shape[0], w_in.shape[2]))
            prev = 0
            for e, val in enumerate(group_list.tolist()):
                end = val if group_list_type == 0 else prev + val
                if end > prev:
                    out[prev:end] = torch.matmul(x_in[prev:end], w_in[e])
                prev = end
            return [out]

        fake_triton_mod = types.ModuleType("vllm_ascend.ops.triton.hif4_dequant")
        fake_triton_mod.compute_active_experts_triton = fake_compute_active
        fake_triton_mod.dequantize_hif4_bt_triton = fake_dequant_bt
        fake_triton_mod.quant_dequant_hif4_triton = fake_qdq_triton

        monkeypatch.setenv("VLLM_ASCEND_HIF4_ONLINE_DEQUANT", "1")
        monkeypatch.setenv("VLLM_ASCEND_HIF4_SCALE_LITTLE_ENDIAN", "1")
        monkeypatch.setenv("VLLM_ASCEND_HIF4_ACT_QUANT", "1")
        monkeypatch.setenv("VLLM_ASCEND_HIF4_USE_TRITON", "1")
        method = AscendW4A4HiFPDynamicFusedMoEMethod()
        layer = torch.nn.Module()
        layer.w13_weight = torch.nn.Parameter(w13_packed.clone(), requires_grad=False)
        layer.w2_weight = torch.nn.Parameter(w2_packed.clone(), requires_grad=False)
        layer.w13_weight_scale = torch.nn.Parameter(w13_scale.clone(), requires_grad=False)
        layer.w2_weight_scale = torch.nn.Parameter(w2_scale.clone(), requires_grad=False)

        with (
            patch(
                "vllm_ascend.quantization.methods.w4a4.w4a4_hifp4._can_use_triton",
                side_effect=lambda device, use_triton=True: bool(use_triton),
            ),
            patch(
                "vllm_ascend.quantization.methods.w4a4.w4a4_hifp4.torch_npu",
                SimpleNamespace(npu_grouped_matmul=fake_grouped_matmul),
            ),
            patch.dict(sys.modules, {"vllm_ascend.ops.triton.hif4_dequant": fake_triton_mod}),
        ):
            method.process_weights_after_loading(layer)
            assert getattr(layer, "_hif4_byte_major", False) is True
            assert layer.w13_weight.shape == (num_experts, hidden // 2, 2 * inter)
            assert layer.w2_weight.shape == (num_experts, inter // 2, hidden)
            assert layer.w13_weight_scale.shape == (num_experts, hidden // 64, 2 * inter)
            assert layer.w2_weight_scale.shape == (num_experts, inter // 64, hidden)
            # Calling process_weights_after_loading twice must be idempotent.
            method.process_weights_after_loading(layer)
            assert layer.w13_weight.shape == (num_experts, hidden // 2, 2 * inter)

            mlp_in = SimpleNamespace(
                layer=layer,
                hidden_states=x.clone(),
                group_list=group_list,
                group_list_type=group_list_type,
                need_trans=False,
                topk_scales=None,
            )
            g1 = method.apply_gmm1(mlp_in)
            gate, up = g1.chunk(2, dim=-1)
            act = torch.nn.functional.silu(gate) * up
            act_q, scale = method.apply_act_quant(mlp_in, act)
            out = method.apply_gmm2(mlp_in, act_q, scale)

        assert routing_calls == 1
        assert valid_rows_seen == [3, 3]
        assert len(scratch_ptrs) == 2 and scratch_ptrs[0] == scratch_ptrs[1]
        assert gmm_split_items == [3, 3]

        # Compare first 3 valid rows against reference BF16 calculation.
        x_q_ref = quant_dequant_hif4(x[:3], use_triton=False)
        g1_ref = fake_grouped_matmul([x_q_ref], [w13_ref], group_list_type=group_list_type, group_list=group_list)[0]
        gate_r, up_r = g1_ref.chunk(2, dim=-1)
        act_q_ref = quant_dequant_hif4(torch.nn.functional.silu(gate_r) * up_r, use_triton=False)
        out_ref = fake_grouped_matmul([act_q_ref], [w2_ref], group_list_type=group_list_type, group_list=group_list)[0]
        assert torch.equal(out[:3], out_ref[:3])

    def test_eager_routing_cached_across_gmm1_and_gmm2(self, monkeypatch):
        monkeypatch.setenv("VLLM_ASCEND_HIF4_ONLINE_DEQUANT", "1")
        monkeypatch.setenv("VLLM_ASCEND_HIF4_USE_TRITON", "0")
        method = AscendW4A4HiFPDynamicFusedMoEMethod()
        gl = torch.tensor([0, 2, 2, 3], dtype=torch.int64)
        with (
            patch("vllm_ascend.quantization.methods.w4a4.w4a4_hifp4._is_npu_stream_capturing", return_value=False),
            patch("torch.nonzero", wraps=torch.nonzero) as spy_nonzero,
        ):
            r1 = method._select_active_experts(gl, 0, 4)
            r2 = method._select_active_experts(gl, 0, 4)
        assert spy_nonzero.call_count == 1
        assert r1[2] == 2 and r2[2] == 2
        assert torch.equal(r1[0], r2[0])
        assert torch.equal(r1[1], r2[1])
