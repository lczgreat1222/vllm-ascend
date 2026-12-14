#!/usr/bin/env python3
"""Offline native Ascend 960DT HiF4 checkpoint exporter for DeepSeek-V4.1-Flash.

Exports a standalone, directly loadable HiF4 safetensors checkpoint matching
DeepSeek-V4-Flash's expanded HiF4 quantization scope (zero online requantization
at serving time):
  - Routed MoE experts (40 layers x 384 experts, w1/w2/w3): W4A4_HIFP4
      weight: uint8 [N, K/2]   (native 960DT cann_ops_nn.dynamic_hi_f4_quant)
      scale : float32 [N, K/64] (native 960DT hifloat4_scale)
  - Shared experts (40 layers, w1/w2/w3): W4A4_HIFP4 (directly from FP8 32x32)
      weight: uint8 [N, K/2]
      scale : float32 [N, K/64]
  - Lightning Indexer (8 indexer layers): marked HIF4_DYNAMIC in config/QMD
  - Attention linear projections (wq_a/wq_b/wkv/wo_a/wo_b/indexer.wq_b):
      preserved in native FP8/MXFP8 (matching V4-Flash W8A8_MXFP8)
  - Unchanged shards (including 189 GiB Engram shards): symlinked to save space.

Supports 2-NPU multiprocessing (e.g. ASCEND_RT_VISIBLE_DEVICES=2,3) for ~3-4 min
full 475 GiB model export.
"""

from __future__ import annotations

import argparse
import json
import os
import pathlib
import re
import time
import multiprocessing as mp
from collections import defaultdict

import torch
import torch_npu  # noqa: F401
from safetensors import safe_open
from safetensors.torch import save_file

_HIF4_GROUP = 64
_MXFP4_GROUP = 32
_FP8_BLOCK = 32

_ROUTED_RE = re.compile(r"^layers\.(\d+)\.ffn\.experts\.(\d+)\.(w[123])\.(weight|scale)$")
_SHARED_RE = re.compile(r"^layers\.(\d+)\.ffn\.shared_experts\.(w[123])\.(weight|scale)$")


def _is_target_weight(k: str) -> str | None:
    """Return 'routed' or 'shared' if k is a target .weight tensor, else None."""
    m = _ROUTED_RE.match(k)
    if m and m.group(4) == "weight":
        return "routed"
    m = _SHARED_RE.match(k)
    if m and m.group(3) == "weight":
        return "shared"
    return None


def _is_target_scale(k: str) -> bool:
    m = _ROUTED_RE.match(k)
    if m and m.group(4) == "scale":
        return True
    m = _SHARED_RE.match(k)
    if m and m.group(3) == "scale":
        return True
    return False


def _worker_export(
    rank: int,
    shards: list[str],
    src_dir_str: str,
    dst_dir_str: str,
    weight_map: dict[str, str],
    shard_to_keys: dict[str, list[str]],
    result_queue: mp.Queue,
) -> None:
    """Worker bound to local NPU device `rank` (within ASCEND_RT_VISIBLE_DEVICES)."""
    import cann_ops_nn.ops.quant.dynamic_hi_f4_quant  # noqa: F401

    torch.npu.set_device(rank)
    dev = f"npu:{rank}"
    dyn_hif4 = torch.ops.cann_ops_nn.dynamic_hi_f4_quant
    lut = torch.tensor(
        [
            0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0,
            -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0,
        ],
        dtype=torch.float32,
        device=dev,
    )

    src_dir = pathlib.Path(src_dir_str)
    dst_dir = pathlib.Path(dst_dir_str)

    @torch.no_grad()
    def dequant_mxfp4_to_bf16(w_i8: torch.Tensor, s_e8m0: torch.Tensor) -> torch.Tensor:
        w_u8 = w_i8.to(dev, non_blocking=False).view(torch.uint8)
        s_u8 = s_e8m0.to(dev, non_blocking=False).view(torch.uint8)
        N, Kh = w_u8.shape
        lo = (w_u8 & 0x0F).long()
        hi = ((w_u8 >> 4) & 0x0F).long()
        vals = torch.stack((lut[lo], lut[hi]), dim=-1).reshape(N, -1, _MXFP4_GROUP)
        exp = s_u8.to(torch.int32) - 127
        scale = torch.where(s_u8 == 0, torch.zeros_like(exp, dtype=torch.float32), torch.exp2(exp.float()))
        return (vals * scale.unsqueeze(-1)).reshape(N, Kh * 2).to(torch.bfloat16)

    @torch.no_grad()
    def dequant_fp8_block32_to_bf16(w_fp8: torch.Tensor, s_e8m0: torch.Tensor) -> torch.Tensor:
        wf = w_fp8.to(dev).float()
        s_u8 = s_e8m0.to(dev).view(torch.uint8)
        N, K = wf.shape
        exp = s_u8.to(torch.int32) - 127
        scale = torch.where(s_u8 == 0, torch.zeros_like(exp, dtype=torch.float32), torch.exp2(exp.float()))
        return (
            wf.reshape(N // _FP8_BLOCK, _FP8_BLOCK, K // _FP8_BLOCK, _FP8_BLOCK)
            * scale[:, None, :, None]
        ).reshape(N, K).to(torch.bfloat16)

    @torch.no_grad()
    def quant_bf16_to_hif4_cpu(w_bf16: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        N, K = w_bf16.shape
        assert K % _HIF4_GROUP == 0, f"HiF4 requires K%64==0, got {K}"
        qw, sw = dyn_hif4(w_bf16.contiguous(), axis=-1)
        # qw: [N, K/2] uint8, sw: [N, K/64, 1] float32 -> save [N, K/64] float32
        return qw.cpu().contiguous(), sw.squeeze(-1).cpu().contiguous()

    # Cache handles for cross-shard scale lookups if any
    extra_handles: dict[str, object] = {}

    def load_tensor(key: str, cur_shard: str, cur_handle) -> torch.Tensor:
        sh = weight_map[key]
        if sh == cur_shard:
            return cur_handle.get_tensor(key)
        if sh not in extra_handles:
            extra_handles[sh] = safe_open(src_dir / sh, framework="pt")
        return extra_handles[sh].get_tensor(key)

    local_map: dict[str, str] = {}
    local_stats = {"routed": 0, "shared": 0, "copied": 0, "bytes": 0}

    for idx_s, shard_name in enumerate(shards):
        t0 = time.perf_counter()
        out_tensors: dict[str, torch.Tensor] = {}
        keys = shard_to_keys[shard_name]
        n_routed = 0
        n_shared = 0

        with safe_open(src_dir / shard_name, framework="pt") as fh:
            # Batch routed experts of the same shape for ultra-fast NPU vectorization
            routed_groups: dict[tuple[int, int], list[tuple[str, str]]] = defaultdict(list)
            for k in keys:
                kind = _is_target_weight(k)
                if kind == "routed":
                    s_key = k[:-len(".weight")] + ".scale"
                    # group by shape after peeking? Just convert in batches of 32 of same w1/w2/w3!
                    proj = k.split(".")[-2]
                    routed_groups[(proj, 0)].append((k, s_key))
                elif kind == "shared":
                    s_key = k[:-len(".weight")] + ".scale"
                    w_raw = fh.get_tensor(k)
                    s_raw = load_tensor(s_key, shard_name, fh)
                    w_bf16 = dequant_fp8_block32_to_bf16(w_raw, s_raw)
                    qw, sw = quant_bf16_to_hif4_cpu(w_bf16)
                    out_tensors[k] = qw
                    out_tensors[s_key] = sw
                    del w_bf16
                    n_shared += 1
                elif _is_target_scale(k):
                    # Emitted together with its matching .weight tensor
                    continue
                else:
                    out_tensors[k] = fh.get_tensor(k)
                    local_stats["copied"] += 1

            # Process routed experts in batches of 32 per projection type on NPU
            BATCH = 32
            for (_, _), pairs in routed_groups.items():
                for start in range(0, len(pairs), BATCH):
                    batch = pairs[start : start + BATCH]
                    w_list = [fh.get_tensor(wk).view(torch.uint8) for wk, _ in batch]
                    s_list = [load_tensor(sk, shard_name, fh).view(torch.uint8) for _, sk in batch]
                    w_stk = torch.stack(w_list, dim=0).to(dev)  # [B, N, K/2]
                    s_stk = torch.stack(s_list, dim=0).to(dev)  # [B, N, K/32]
                    B, N, Kh = w_stk.shape
                    lo = (w_stk & 0x0F).long()
                    hi = ((w_stk >> 4) & 0x0F).long()
                    vals = torch.stack((lut[lo], lut[hi]), dim=-1).reshape(B, N, -1, _MXFP4_GROUP)
                    exp = s_stk.to(torch.int32) - 127
                    scale = torch.where(
                        s_stk == 0,
                        torch.zeros_like(exp, dtype=torch.float32),
                        torch.exp2(exp.float()),
                    )
                    bf16 = (vals * scale.unsqueeze(-1)).reshape(B * N, Kh * 2).to(torch.bfloat16)
                    qw_b, sw_b = dyn_hif4(bf16, axis=-1)
                    qw_cpu = qw_b.reshape(B, N, Kh).cpu()
                    sw_cpu = sw_b.reshape(B, N, (Kh * 2) // _HIF4_GROUP).cpu()
                    for bi, (wk, sk) in enumerate(batch):
                        out_tensors[wk] = qw_cpu[bi].contiguous()
                        out_tensors[sk] = sw_cpu[bi].contiguous()
                    del w_stk, s_stk, lo, hi, vals, exp, scale, bf16, qw_b, sw_b
                    n_routed += len(batch)

        save_file(out_tensors, str(dst_dir / shard_name))
        sz = (dst_dir / shard_name).stat().st_size
        local_stats["routed"] += n_routed
        local_stats["shared"] += n_shared
        local_stats["bytes"] += sz
        for k in out_tensors:
            local_map[k] = shard_name
        del out_tensors
        torch.npu.empty_cache()
        dt = time.perf_counter() - t0
        print(
            f"[rank {rank}] {idx_s + 1:2d}/{len(shards)} {shard_name} | "
            f"routed={n_routed} shared={n_shared} | {sz / 1e9:.2f}GB | {dt:.1f}s",
            flush=True,
        )

    result_queue.put((rank, local_map, local_stats))


def build_quant_model_description(weight_map: dict[str, str], src_dir: pathlib.Path | str = "") -> dict:
    """Emit V4-Flash-compatible quant_model_description.json."""
    desc: dict[str, object] = {
        "model_quant_type": "W4A4_HIFP4",
        "quant_type": "C8",
        "group_size": _HIF4_GROUP,
        "version": "1.0.0",
        "metadata": {
            "source_model": str(src_dir),
            "exporter": "export_dsv41_hif4.py (Ascend 960DT cann_ops_nn.dynamic_hi_f4_quant)",
        },
        "optional": {},
    }
    indexer_layers = set()
    attn_layers = set()
    for k in sorted(weight_map):
        if _ROUTED_RE.match(k):
            desc[k] = "W4A4_HIFP4"
        elif _SHARED_RE.match(k):
            desc[k] = "W4A4_HIFP4"
        elif ".attn.indexer." in k:
            m = re.match(r"^layers\.(\d+)\.", k)
            if m:
                indexer_layers.add(int(m.group(1)))
            if ".wq_b." in k:
                desc[k] = "W8A8_MXFP8"
            else:
                desc[k] = "FLOAT"
        elif ".attn." in k and any(p in k for p in (".wq_a.", ".wq_b.", ".wkv.", ".wo_a.", ".wo_b.")):
            m = re.match(r"^layers\.(\d+)\.", k)
            if m:
                attn_layers.add(int(m.group(1)))
            desc[k] = "W8A8_MXFP8"
        elif k.startswith("mtp.") and ".ffn.experts." in k:
            desc[k] = "W4A8_MXFP"
        else:
            desc[k] = "FLOAT"
    for L in sorted(attn_layers):
        desc[f"layers.{L}.attn.quant_type"] = "KV_FP8_PER_TOKEN"
    for L in sorted(indexer_layers):
        desc[f"layers.{L}.attn.indexer.quant_type"] = "HIF4_DYNAMIC"
    return desc


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", required=True, help="Source DeepSeek-V4.1-Flash checkpoint directory")
    ap.add_argument("--dst", required=True, help="Output directory for exported offline HiF4 checkpoint")
    ap.add_argument("--num-npus", type=int, default=2)
    args = ap.parse_args()

    t_all = time.perf_counter()
    src_dir = pathlib.Path(args.src)
    dst_dir = pathlib.Path(args.dst)
    dst_dir.mkdir(parents=True, exist_ok=True)

    src_index = json.loads((src_dir / "model.safetensors.index.json").read_text())
    weight_map: dict[str, str] = src_index["weight_map"]
    shard_to_keys: dict[str, list[str]] = defaultdict(list)
    for k, s in weight_map.items():
        shard_to_keys[s].append(k)

    unchanged_shards = []
    modified_shards = []
    for s in sorted(shard_to_keys):
        if any(_is_target_weight(k) or _is_target_scale(k) for k in shard_to_keys[s]):
            modified_shards.append(s)
        else:
            unchanged_shards.append(s)

    print(
        f"[export] src={src_dir} -> dst={dst_dir} | "
        f"total_shards={len(shard_to_keys)} symlink={len(unchanged_shards)} convert={len(modified_shards)} npus={args.num_npus}",
        flush=True,
    )

    new_weight_map: dict[str, str] = {}
    total_bytes = 0

    # 1. Symlink unchanged shards (saves 195+ GiB for Engram + vision + head)
    for s in unchanged_shards:
        dst_path = dst_dir / s
        if dst_path.exists() or dst_path.is_symlink():
            dst_path.unlink()
        os.symlink(src_dir / s, dst_path)
        total_bytes += (src_dir / s).stat().st_size
        for k in shard_to_keys[s]:
            new_weight_map[k] = s

    # 2. Symlink auxiliary non-safetensors files (tokenizer, README, etc.)
    skip_files = {"config.json", "model.safetensors.index.json", "quant_model_description.json", ".git"}
    for entry in sorted(src_dir.iterdir()):
        if entry.name.endswith(".safetensors") or entry.name in skip_files:
            continue
        dst_entry = dst_dir / entry.name
        if dst_entry.exists() or dst_entry.is_symlink():
            if dst_entry.is_symlink() or dst_entry.is_file():
                dst_entry.unlink()
            else:
                continue
        os.symlink(entry, dst_entry)

    # 3. Convert modified shards in parallel across NPUs
    mp.set_start_method("spawn", force=True)
    buckets = [modified_shards[i::args.num_npus] for i in range(args.num_npus)]
    q: mp.Queue = mp.Queue()
    procs = []
    for r in range(args.num_npus):
        p = mp.Process(
            target=_worker_export,
            args=(r, buckets[r], str(src_dir), str(dst_dir), weight_map, dict(shard_to_keys), q),
        )
        p.start()
        procs.append(p)

    tot_routed = 0
    tot_shared = 0
    for _ in range(args.num_npus):
        r, lmap, lstats = q.get()
        new_weight_map.update(lmap)
        tot_routed += lstats["routed"]
        tot_shared += lstats["shared"]
        total_bytes += lstats["bytes"]

    for p in procs:
        p.join()
        if p.exitcode != 0:
            raise RuntimeError(f"Exporter worker exited with code {p.exitcode}")

    assert len(new_weight_map) == len(weight_map), (
        f"Tensor count mismatch: {len(new_weight_map)} vs {len(weight_map)}"
    )

    # 4. Write model.safetensors.index.json, config.json, quant_model_description.json
    new_index = {
        "metadata": {"total_size": total_bytes},
        "weight_map": dict(sorted(new_weight_map.items())),
    }
    (dst_dir / "model.safetensors.index.json").write_text(
        json.dumps(new_index, indent=2) + "\n", encoding="utf-8"
    )

    cfg = json.loads((src_dir / "config.json").read_text(encoding="utf-8"))
    qc = dict(cfg.get("quantization_config") or {})
    qc["hif4_export"] = {
        "routed_experts": "W4A4_HIFP4",
        "shared_experts": "W4A4_HIFP4",
        "indexer": "HIF4_DYNAMIC",
        "group_size": _HIF4_GROUP,
        "weight_format": "cann_ops_nn.dynamic_hi_f4_quant",
        "online_requant": False,
    }
    cfg["quantization_config"] = qc
    (dst_dir / "config.json").write_text(json.dumps(cfg, indent=2) + "\n", encoding="utf-8")

    qmd = build_quant_model_description(new_weight_map, src_dir=src_dir)
    (dst_dir / "quant_model_description.json").write_text(
        json.dumps(qmd, indent=2) + "\n", encoding="utf-8"
    )

    dt_all = time.perf_counter() - t_all
    print(
        f"[export] DONE in {dt_all:.1f}s! routed_tensors={tot_routed} shared_tensors={tot_shared} "
        f"total_tensors={len(new_weight_map)} total_size={total_bytes / 1e9:.2f}GB -> {dst_dir}",
        flush=True,
    )


if __name__ == "__main__":
    main()
