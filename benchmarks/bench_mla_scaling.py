"""Benchmark 2: DeepSeek-V3 MLA Scaling, Split-KV SM Occupancy & Roofline Benchmark.

Experiments:
  A. Microarchitectural tile & Split-KV sweep (num_splits=1..128, BLOCK_H=16/32/64) at B=1, L=32768
  B. Context scaling L=1K..128K (B=1) and L=1K..32K (B=8) across:
     - Baseline_MHA128_SDPA
     - Baseline_GQA8_Default (exposes PyTorch 2.11 Windows MATH fallback bug!)
     - Baseline_GQA8_cuDNN9  (fair cuDNN 9 FMHA baseline)
     - V0_Unabsorbed_PyTorch
     - V1_Absorbed_PyTorch
     - V2_Triton_SinglePass  (BF16, SM-starved at B=1)
     - V3_Triton_SplitK_BF16 (BF16, 36-SM saturated)
     - V4a_Triton_SplitK_FP8_Dequant (G=64 online dequant to BF16)
     - V4b_Triton_SplitK_FP8_NativeTC (Blackwell sm_120 native FP8 Tensor Core MMA!)
     - V5_Triton_SplitK_INT4 (G=64 half-split bit-packed INT4 + BF16 RoPE)
  C. End-to-End breakdown (Query Absorption + Attention Core + Latent UV Projection)
  D. 61-Layer DeepSeek-V3 full-model KV-Cache VRAM projection

Outputs: results/mla_scaling_bench.json
"""

from __future__ import annotations

import gc
import json
import math
import sys
import traceback
from pathlib import Path
import torch
from torch.nn.attention import sdpa_kernel, SDPBackend

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from flash_mla import (
    MLAConfig,
    mla_unabsorbed_pytorch,
    mla_absorbed_pytorch,
    gqa_decode_pytorch,
    mha_decode_pytorch,
    quantize_kv_fp8_pertoken,
    quantize_kv_fp8,
    quantize_kv_int4_packed,
    flash_mla_single_pass,
    flash_mla_splitk,
    flash_mla_splitk_fp8,
    flash_mla_splitk_fp8_tc,
    flash_mla_splitk_int4,
)
from flash_mla.reference import absorb_query, project_latent_output
from flash_mla.hardware import _time_cuda_op


def _reset_vram():
    gc.collect()
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()


def _mla_decode_flops(b: int, h: int, l: int, cfg: MLAConfig) -> float:
    return float(2 * b * h * l * (2 * cfg.d_c + cfg.d_rope))


def _gqa_or_mha_flops(b: int, h: int, l: int, d_head: int) -> float:
    return float(4 * b * h * l * d_head)


def run_tile_and_splitk_ablation(cfg: MLAConfig) -> dict:
    """Experiment A: Sweep BLOCK_H, BLOCK_N, and num_splits on 36-SM RTX 5060 Ti."""
    b, h, l = 1, cfg.num_heads, 32768
    q_abs = torch.randn((b, h, cfg.d_c), device="cuda", dtype=torch.bfloat16) * 0.25
    q_rope = torch.randn((b, h, cfg.d_rope), device="cuda", dtype=torch.bfloat16) * 0.25
    c_kv = torch.randn((b, l, cfg.d_c), device="cuda", dtype=torch.bfloat16) * 0.25
    k_rope = torch.randn((b, l, cfg.d_rope), device="cuda", dtype=torch.bfloat16) * 0.25
    c_fp8, s_fp8 = quantize_kv_fp8(c_kv, 64)
    c_fp8_pt, s_fp8_pt = quantize_kv_fp8_pertoken(c_kv)
    c_i4, s_i4, z_i4 = quantize_kv_int4_packed(c_kv, 64)

    flops = _mla_decode_flops(b, h, l, cfg)
    bytes_bf16 = l * cfg.kv_bytes_per_token("mla_bf16")
    bytes_fp8_pt = l * cfg.kv_bytes_per_token("mla_fp8_pt")
    bytes_int4 = l * cfg.kv_bytes_per_token("mla_int4_g64")

    tile_sweep = []
    for bh in (16, 32, 64):
        for bn in (32, 64):
            splits = 18
            try:
                ms = _time_cuda_op(
                    lambda: flash_mla_splitk(q_abs, q_rope, c_kv, k_rope, cfg.sm_scale, num_splits=splits, block_h=bh, block_n=bn),
                    warmup=10,
                    iters=35,
                )
                ms_fp8_tc = _time_cuda_op(
                    lambda: flash_mla_splitk_fp8_tc(q_abs, q_rope, c_fp8_pt, s_fp8_pt, k_rope, cfg.sm_scale, num_splits=splits, block_h=bh, block_n=bn),
                    warmup=10,
                    iters=35,
                )
                ms_i4 = _time_cuda_op(
                    lambda: flash_mla_splitk_int4(q_abs, q_rope, c_i4, s_i4, z_i4, k_rope, cfg.sm_scale, num_splits=splits, block_h=bh, block_n=bn),
                    warmup=10,
                    iters=35,
                )
                tile_sweep.append({
                    "block_h": bh,
                    "block_n": bn,
                    "num_splits": splits,
                    "bf16_ms": round(ms, 4),
                    "fp8_tc_ms": round(ms_fp8_tc, 4),
                    "int4_ms": round(ms_i4, 4),
                    "bf16_tflops": round((flops / (ms * 1e-3)) / 1e12, 2),
                    "fp8_tc_tflops": round((flops / (ms_fp8_tc * 1e-3)) / 1e12, 2),
                    "int4_tflops": round((flops / (ms_i4 * 1e-3)) / 1e12, 2),
                })
                print(
                    f"  [Tile bh={bh:2d}, bn={bn:2d}] BF16={ms:.3f}ms ({tile_sweep[-1]['bf16_tflops']} TF) | "
                    f"FP8_TC={ms_fp8_tc:.3f}ms ({tile_sweep[-1]['fp8_tc_tflops']} TF) | "
                    f"INT4={ms_i4:.3f}ms ({tile_sweep[-1]['int4_tflops']} TF)"
                )
            except Exception as e:
                print(f"  [Tile bh={bh:2d}, bn={bn:2d}] FAILED: {e}")

    best_tile = min(tile_sweep, key=lambda r: r["bf16_ms"])
    best_bh, best_bn = best_tile["block_h"], best_tile["block_n"]
    print(f"  -> Selected optimal tile: BLOCK_H={best_bh}, BLOCK_N={best_bn}")

    split_sweep = []
    head_blocks = math.ceil(h / best_bh)
    for splits in (1, 2, 4, 8, 12, 18, 24, 32, 36, 48, 64, 96, 128):
        ctas = b * head_blocks * splits
        ms_bf16 = _time_cuda_op(
            lambda: flash_mla_splitk(q_abs, q_rope, c_kv, k_rope, cfg.sm_scale, num_splits=splits, block_h=best_bh, block_n=best_bn),
            warmup=10,
            iters=40,
        )
        ms_fp8_tc = _time_cuda_op(
            lambda: flash_mla_splitk_fp8_tc(q_abs, q_rope, c_fp8_pt, s_fp8_pt, k_rope, cfg.sm_scale, num_splits=splits, block_h=best_bh, block_n=best_bn),
            warmup=10,
            iters=40,
        )
        ms_i4 = _time_cuda_op(
            lambda: flash_mla_splitk_int4(q_abs, q_rope, c_i4, s_i4, z_i4, k_rope, cfg.sm_scale, num_splits=splits, block_h=best_bh, block_n=best_bn),
            warmup=10,
            iters=40,
        )
        rec = {
            "num_splits": splits,
            "total_ctas": ctas,
            "sm_occupancy_ratio": round(min(ctas, 36) / 36.0, 3),
            "bf16_ms": round(ms_bf16, 4),
            "fp8_tc_ms": round(ms_fp8_tc, 4),
            "int4_ms": round(ms_i4, 4),
            "bf16_tflops": round((flops / (ms_bf16 * 1e-3)) / 1e12, 2),
            "fp8_tc_tflops": round((flops / (ms_fp8_tc * 1e-3)) / 1e12, 2),
            "int4_tflops": round((flops / (ms_i4 * 1e-3)) / 1e12, 2),
            "bf16_eff_bw_gb_s": round((bytes_bf16 / (ms_bf16 * 1e-3)) / 1e9, 2),
            "fp8_tc_eff_bw_gb_s": round((bytes_fp8_pt / (ms_fp8_tc * 1e-3)) / 1e9, 2),
            "int4_eff_bw_gb_s": round((bytes_int4 / (ms_i4 * 1e-3)) / 1e9, 2),
        }
        split_sweep.append(rec)
        print(
            f"  [Split S={splits:3d}, CTAs={ctas:3d}] "
            f"BF16={ms_bf16:.3f}ms ({rec['bf16_tflops']:5.2f} TF) | "
            f"FP8_TC={ms_fp8_tc:.3f}ms ({rec['fp8_tc_tflops']:5.2f} TF) | "
            f"INT4={ms_i4:.3f}ms ({rec['int4_tflops']:5.2f} TF)"
        )

    del q_abs, q_rope, c_kv, k_rope, c_fp8, s_fp8, c_fp8_pt, s_fp8_pt, c_i4, s_i4, z_i4
    _reset_vram()
    return {
        "seq_len": l,
        "batch_size": b,
        "best_block_h": best_bh,
        "best_block_n": best_bn,
        "tile_sweep": tile_sweep,
        "split_sweep": split_sweep,
    }


def run_scaling_suite(
    cfg: MLAConfig,
    batch_size: int,
    seq_lens: list[int],
    block_h: int,
    block_n: int,
) -> list[dict]:
    h = cfg.num_heads
    rows = []

    scale_w = 1.0 / math.sqrt(cfg.d_c)
    w_uk = torch.randn((h, cfg.d_nope, cfg.d_c), device="cuda", dtype=torch.bfloat16) * scale_w
    w_uv = torch.randn((h, cfg.d_v, cfg.d_c), device="cuda", dtype=torch.bfloat16) * scale_w
    q_nope = torch.randn((batch_size, h, cfg.d_nope), device="cuda", dtype=torch.bfloat16) * 0.25
    q_rope = torch.randn((batch_size, h, cfg.d_rope), device="cuda", dtype=torch.bfloat16) * 0.25
    q_abs = absorb_query(q_nope, w_uk, compute_dtype=torch.float32)

    o_lat_dummy = torch.randn((batch_size, h, cfg.d_c), device="cuda", dtype=torch.bfloat16)
    ms_absorb = _time_cuda_op(lambda: absorb_query(q_nope, w_uk), warmup=15, iters=50)
    ms_uv_proj = _time_cuda_op(lambda: project_latent_output(o_lat_dummy, w_uv), warmup=15, iters=50)
    ms_proj_total = ms_absorb + ms_uv_proj
    del o_lat_dummy
    print(f"\n=== Scaling Suite B={batch_size} (O(1) absorb+uv proj overhead = {ms_proj_total:.4f} ms) ===")

    for l in seq_lens:
        print(f"\n--- B={batch_size}, L={l:,} ---")
        mla_flops = _mla_decode_flops(batch_size, h, l, cfg)
        gqa_flops = _gqa_or_mha_flops(batch_size, h, l, cfg.d_nope)

        c_kv = torch.randn((batch_size, l, cfg.d_c), device="cuda", dtype=torch.bfloat16) * 0.25
        k_rope = torch.randn((batch_size, l, cfg.d_rope), device="cuda", dtype=torch.bfloat16) * 0.25
        c_fp8, s_fp8 = quantize_kv_fp8(c_kv, 64)
        c_fp8_pt, s_fp8_pt = quantize_kv_fp8_pertoken(c_kv)
        c_i4, s_i4, z_i4 = quantize_kv_int4_packed(c_kv, 64)

        head_blocks = math.ceil(h / block_h)
        opt_splits = min(max(1, math.ceil(72 / (batch_size * head_blocks))), max(1, l // 256), 64)

        entry = {
            "batch_size": batch_size,
            "seq_len": l,
            "opt_splits": opt_splits,
            "proj_overhead_ms": round(ms_proj_total, 4),
            "mla_flops": mla_flops,
            "methods": {},
        }

        def _record(name: str, ms: float | None, kv_bytes: int, flops: float, status: str = "ok", peak_mb: float | None = None):
            if ms is None:
                entry["methods"][name] = {
                    "status": status,
                    "latency_ms": None,
                    "kv_cache_mb": round(kv_bytes / (1024**2), 3),
                }
                print(f"  {name:30s}: {status} (KV={kv_bytes/(1024**2):.1f} MB)")
                return
            tflops = (flops / (ms * 1e-3)) / 1e12
            eff_bw = (kv_bytes / (ms * 1e-3)) / 1e9
            ai = flops / max(kv_bytes, 1)
            entry["methods"][name] = {
                "status": status,
                "latency_ms": round(ms, 4),
                "e2e_ms": round(ms + (ms_proj_total if name.startswith("V") and name != "V0_Unabsorbed_PyTorch" else 0.0), 4),
                "kv_cache_mb": round(kv_bytes / (1024**2), 3),
                "achieved_tflops": round(tflops, 2),
                "effective_bw_gb_s": round(eff_bw, 2),
                "arithmetic_intensity": round(ai, 2),
                "peak_vram_mb": round(peak_mb, 1) if peak_mb is not None else None,
            }
            print(
                f"  {name:30s}: {ms:7.3f} ms | AI={ai:6.1f} F/B | "
                f"{tflops:6.2f} TF | effBW={eff_bw:6.1f} GB/s | KV={kv_bytes/(1024**2):7.2f} MB"
            )

        kv_mla_bf16 = batch_size * l * cfg.kv_bytes_per_token("mla_bf16")
        kv_mla_fp8 = batch_size * l * cfg.kv_bytes_per_token("mla_fp8_g64")
        kv_mla_fp8_pt = batch_size * l * cfg.kv_bytes_per_token("mla_fp8_pt")
        kv_mla_int4 = batch_size * l * cfg.kv_bytes_per_token("mla_int4_g64")

        # V1 Absorbed PyTorch
        v1_extra_bytes = batch_size * h * l * 4 * 2
        if v1_extra_bytes < 6 * 1024**3:
            try:
                ms_v1 = _time_cuda_op(
                    lambda: mla_absorbed_pytorch(q_abs, q_rope, c_kv, k_rope, cfg.sm_scale),
                    warmup=8,
                    iters=25,
                )
                _record("V1_Absorbed_PyTorch", ms_v1, kv_mla_bf16, mla_flops)
            except torch.cuda.OutOfMemoryError as exc:
                traceback.clear_frames(exc.__traceback__)
                _reset_vram()
                _record("V1_Absorbed_PyTorch", None, kv_mla_bf16, mla_flops, status="OOM")
        else:
            _record("V1_Absorbed_PyTorch", None, kv_mla_bf16, mla_flops, status="OOM")

        # V2 Triton Single-Pass BF16
        ms_v2 = _time_cuda_op(
            lambda: flash_mla_single_pass(q_abs, q_rope, c_kv, k_rope, cfg.sm_scale, block_h=block_h, block_n=block_n),
            warmup=8,
            iters=30,
        )
        _record("V2_Triton_SinglePass", ms_v2, kv_mla_bf16, mla_flops)

        # V3 Triton Split-KV BF16
        ms_v3 = _time_cuda_op(
            lambda: flash_mla_splitk(q_abs, q_rope, c_kv, k_rope, cfg.sm_scale, num_splits=opt_splits, block_h=block_h, block_n=block_n),
            warmup=10,
            iters=40,
        )
        _record("V3_Triton_SplitK_BF16", ms_v3, kv_mla_bf16, mla_flops)

        # V4a Triton Split-KV FP8 Online Dequant (G=64)
        ms_v4a = _time_cuda_op(
            lambda: flash_mla_splitk_fp8(q_abs, q_rope, c_fp8, s_fp8, k_rope, cfg.sm_scale, num_splits=opt_splits, block_h=block_h, block_n=block_n),
            warmup=10,
            iters=40,
        )
        _record("V4a_Triton_FP8_G64_Dequant", ms_v4a, kv_mla_fp8, mla_flops)

        # V4b Blackwell Native FP8 Tensor Core Split-KV
        ms_v4b = _time_cuda_op(
            lambda: flash_mla_splitk_fp8_tc(q_abs, q_rope, c_fp8_pt, s_fp8_pt, k_rope, cfg.sm_scale, num_splits=opt_splits, block_h=block_h, block_n=block_n),
            warmup=10,
            iters=40,
        )
        _record("V4b_Triton_FP8_NativeTC", ms_v4b, kv_mla_fp8_pt, mla_flops)

        # V5 Triton Split-KV Bit-Packed INT4 (G=64)
        ms_v5 = _time_cuda_op(
            lambda: flash_mla_splitk_int4(q_abs, q_rope, c_i4, s_i4, z_i4, k_rope, cfg.sm_scale, num_splits=opt_splits, block_h=block_h, block_n=block_n),
            warmup=10,
            iters=40,
        )
        _record("V5_Triton_SplitK_INT4", ms_v5, kv_mla_int4, mla_flops)

        # V0 Unabsorbed PyTorch MLA
        v0_need_bytes = batch_size * l * h * (cfg.d_nope + cfg.d_v + cfg.d_nope + cfg.d_rope) * 2
        if v0_need_bytes < 10.5 * 1024**3:
            try:
                torch.cuda.reset_peak_memory_stats()
                ms_v0 = _time_cuda_op(
                    lambda: mla_unabsorbed_pytorch(q_nope, q_rope, c_kv, k_rope, w_uk, w_uv, cfg.sm_scale),
                    warmup=3,
                    iters=10,
                )
                peak_mb = torch.cuda.max_memory_allocated() / (1024**2)
                v0_flops = float(2 * batch_size * l * h * cfg.d_c * (cfg.d_nope + cfg.d_v) + 2 * batch_size * h * l * (cfg.d_nope + cfg.d_rope + cfg.d_v))
                _record("V0_Unabsorbed_PyTorch", ms_v0, kv_mla_bf16, v0_flops, peak_mb=peak_mb)
            except torch.cuda.OutOfMemoryError as exc:
                traceback.clear_frames(exc.__traceback__)
                _reset_vram()
                _record("V0_Unabsorbed_PyTorch", None, kv_mla_bf16, mla_flops, status="OOM")
        else:
            _record("V0_Unabsorbed_PyTorch", None, kv_mla_bf16, mla_flops, status="OOM_SKIPPED(>10.5GB)")

        del c_kv, k_rope, c_fp8, s_fp8, c_fp8_pt, s_fp8_pt, c_i4, s_i4, z_i4
        _reset_vram()

        # GQA-8 Default (exposes PyTorch 2.11 Windows MATH fallback bug) & GQA-8 cuDNN 9 (fair baseline!)
        kv_gqa8 = batch_size * l * cfg.kv_bytes_per_token("gqa8_bf16")
        if kv_gqa8 < 11.5 * 1024**3:
            q_gqa = torch.randn((batch_size, h, 1, cfg.d_nope), device="cuda", dtype=torch.bfloat16)
            k_gqa = torch.randn((batch_size, 8, l, cfg.d_nope), device="cuda", dtype=torch.bfloat16)
            v_gqa = torch.randn((batch_size, 8, l, cfg.d_nope), device="cuda", dtype=torch.bfloat16)
            try:
                with sdpa_kernel(SDPBackend.CUDNN_ATTENTION):
                    ms_gqa_cudnn = _time_cuda_op(
                        lambda: gqa_decode_pytorch(q_gqa, k_gqa, v_gqa, 1.0 / math.sqrt(cfg.d_nope)),
                        warmup=8,
                        iters=30,
                    )
                _record("Baseline_GQA8_cuDNN9", ms_gqa_cudnn, kv_gqa8, gqa_flops)
            except Exception:
                _record("Baseline_GQA8_cuDNN9", None, kv_gqa8, gqa_flops, status="FAIL")

            try:
                ms_gqa_def = _time_cuda_op(
                    lambda: gqa_decode_pytorch(q_gqa, k_gqa, v_gqa, 1.0 / math.sqrt(cfg.d_nope)),
                    warmup=4,
                    iters=12,
                )
                _record("Baseline_GQA8_PyTorchDef", ms_gqa_def, kv_gqa8, gqa_flops)
            except torch.cuda.OutOfMemoryError as exc:
                traceback.clear_frames(exc.__traceback__)
                _reset_vram()
                _record("Baseline_GQA8_PyTorchDef", None, kv_gqa8, gqa_flops, status="OOM")
            del q_gqa, k_gqa, v_gqa
            _reset_vram()
        else:
            _record("Baseline_GQA8_cuDNN9", None, kv_gqa8, gqa_flops, status="OOM_SKIPPED")
            _record("Baseline_GQA8_PyTorchDef", None, kv_gqa8, gqa_flops, status="OOM_SKIPPED")

        # MHA-128 (BF16 SDPA)
        kv_mha = batch_size * l * cfg.kv_bytes_per_token("mha_bf16")
        if kv_mha < 11.5 * 1024**3:
            try:
                q_mha = torch.randn((batch_size, h, 1, cfg.d_nope), device="cuda", dtype=torch.bfloat16)
                k_mha = torch.randn((batch_size, h, l, cfg.d_nope), device="cuda", dtype=torch.bfloat16)
                v_mha = torch.randn((batch_size, h, l, cfg.d_nope), device="cuda", dtype=torch.bfloat16)
                ms_mha = _time_cuda_op(
                    lambda: mha_decode_pytorch(q_mha, k_mha, v_mha, 1.0 / math.sqrt(cfg.d_nope)),
                    warmup=8,
                    iters=30,
                )
                _record("Baseline_MHA128_SDPA", ms_mha, kv_mha, gqa_flops)
                del q_mha, k_mha, v_mha
                _reset_vram()
            except torch.cuda.OutOfMemoryError as exc:
                traceback.clear_frames(exc.__traceback__)
                _reset_vram()
                _record("Baseline_MHA128_SDPA", None, kv_mha, gqa_flops, status="OOM")
        else:
            _record("Baseline_MHA128_SDPA", None, kv_mha, gqa_flops, status="OOM_SKIPPED(>11.5GB)")

        rows.append(entry)

    del w_uk, w_uv, q_nope, q_rope, q_abs
    _reset_vram()
    return rows


def build_61layer_projection(cfg: MLAConfig) -> list[dict]:
    modes = ["mha_bf16", "gqa8_bf16", "mla_bf16", "mla_fp8_pt", "mla_fp8_g64", "mla_int4_g64"]
    out = []
    for l in (4096, 16384, 32768, 65536, 131072):
        row = {"seq_len": l}
        for m in modes:
            gb_1x = (cfg.num_layers_full_model * l * cfg.kv_bytes_per_token(m)) / (1024**3)
            row[f"{m}_gb_b1"] = round(gb_1x, 3)
            row[f"{m}_gb_b16"] = round(gb_1x * 16, 2)
        row["ratio_mla_bf16_vs_mha"] = round(cfg.kv_bytes_per_token("mha_bf16") / cfg.kv_bytes_per_token("mla_bf16"), 2)
        row["ratio_mla_fp8_pt_vs_mha"] = round(cfg.kv_bytes_per_token("mha_bf16") / cfg.kv_bytes_per_token("mla_fp8_pt"), 2)
        row["ratio_mla_int4_vs_mha"] = round(cfg.kv_bytes_per_token("mha_bf16") / cfg.kv_bytes_per_token("mla_int4_g64"), 2)
        out.append(row)
    return out


def main():
    torch.cuda.set_per_process_memory_fraction(0.92, 0)
    cfg = MLAConfig()

    print("=== Experiment A: Microarchitectural Tile & Split-KV Sweep (RTX 5060 Ti, 36 SMs) ===")
    ablation_a = run_tile_and_splitk_ablation(cfg)
    bh = ablation_a["best_block_h"]
    bn = ablation_a["best_block_n"]

    print("\n=== Experiment B1: Context Scaling B=1 (1K -> 128K) ===")
    scaling_b1 = run_scaling_suite(
        cfg, batch_size=1, seq_lens=[1024, 2048, 4096, 8192, 16384, 32768, 65536, 131072], block_h=bh, block_n=bn
    )

    print("\n=== Experiment B2: Context Scaling B=8 (1K -> 32K) ===")
    scaling_b8 = run_scaling_suite(
        cfg, batch_size=8, seq_lens=[1024, 2048, 4096, 8192, 16384, 32768], block_h=bh, block_n=bn
    )

    proj_61 = build_61layer_projection(cfg)

    out_dir = ROOT / "results"
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / "mla_scaling_bench.json"
    payload = {
        "config": {
            "num_heads": cfg.num_heads,
            "d_nope": cfg.d_nope,
            "d_rope": cfg.d_rope,
            "d_c": cfg.d_c,
            "d_v": cfg.d_v,
            "num_layers_full_model": cfg.num_layers_full_model,
            "bytes_per_token": {
                m: cfg.kv_bytes_per_token(m)
                for m in ("mha_bf16", "gqa8_bf16", "mla_bf16", "mla_fp8_pt", "mla_fp8_g64", "mla_int4_g64")
            },
        },
        "ablation_tile_and_splitk": ablation_a,
        "scaling_b1": scaling_b1,
        "scaling_b8": scaling_b8,
        "projection_61_layers": proj_61,
    }
    out_path.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"\nSaved full scaling benchmark -> {out_path}")


if __name__ == "__main__":
    main()
