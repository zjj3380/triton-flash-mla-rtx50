"""Strict numerical correctness test suite for Triton Absorbed Flash-MLA (V0..V5).

Verifies:
  1. Exact algebraic equivalence between Unabsorbed and Absorbed MLA in float64 (~1e-13)
  2. V2 Single-Pass BF16 Triton kernel vs float64 Gold Reference (ragged L, multi-batch)
  3. V3 Split-KV BF16 Triton kernel (including empty-split edge case num_splits > L)
  4. V4 Split-KV FP8 E4M3 Online-Dequant kernel vs dequantized reference & float64 gold
  5. V5 Split-KV Bit-Packed INT4 Online-Dequant kernel vs dequantized reference & float64 gold
"""

from __future__ import annotations

import math
import sys
from pathlib import Path
import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from flash_mla import (
    MLAConfig,
    apply_rope,
    build_rope_cache,
    mla_gold_float64,
    mla_unabsorbed_pytorch,
    mla_absorbed_pytorch,
    quantize_kv_fp8_pertoken,
    quantize_kv_fp8,
    dequantize_kv_fp8,
    quantize_kv_int4_packed,
    dequantize_kv_int4_packed,
    flash_mla_single_pass,
    flash_mla_splitk,
    flash_mla_splitk_fp8,
    flash_mla_splitk_fp8_tc,
    flash_mla_splitk_int4,
)
from flash_mla.reference import absorb_query, project_latent_output


def rel_l2(a: torch.Tensor, b: torch.Tensor) -> float:
    af, bf = a.double(), b.double()
    return float(torch.linalg.norm(af - bf) / (torch.linalg.norm(bf) + 1e-12))


def cos_sim(a: torch.Tensor, b: torch.Tensor) -> float:
    af, bf = a.double().flatten(), b.double().flatten()
    return float(torch.nn.functional.cosine_similarity(af.unsqueeze(0), bf.unsqueeze(0)).item())


def make_inputs(b: int, h: int, l: int, cfg: MLAConfig, seed: int = 42):
    g = torch.Generator(device="cuda").manual_seed(seed)
    scale_w = 1.0 / math.sqrt(cfg.d_c)
    q_nope = torch.randn((b, h, cfg.d_nope), generator=g, device="cuda", dtype=torch.bfloat16) * 0.5
    q_rope_raw = torch.randn((b, h, cfg.d_rope), generator=g, device="cuda", dtype=torch.bfloat16) * 0.5
    c_kv = torch.randn((b, l, cfg.d_c), generator=g, device="cuda", dtype=torch.bfloat16) * 0.5
    k_rope_raw = torch.randn((b, l, cfg.d_rope), generator=g, device="cuda", dtype=torch.bfloat16) * 0.5
    w_uk = torch.randn((h, cfg.d_nope, cfg.d_c), generator=g, device="cuda", dtype=torch.bfloat16) * scale_w
    w_uv = torch.randn((h, cfg.d_v, cfg.d_c), generator=g, device="cuda", dtype=torch.bfloat16) * scale_w

    cos, sin = build_rope_cache(l + 1, cfg.d_rope, device="cuda")
    k_rope = apply_rope(k_rope_raw, cos[:l].unsqueeze(0), sin[:l].unsqueeze(0))
    q_rope = apply_rope(q_rope_raw, cos[l : l + 1].unsqueeze(0), sin[l : l + 1].unsqueeze(0))
    return q_nope, q_rope, c_kv, k_rope, w_uk, w_uv


def test_algebraic_identity_fp64():
    cfg = MLAConfig(num_heads=16)
    q_nope, q_rope, c_kv, k_rope, w_uk, w_uv = make_inputs(2, 16, 128, cfg, seed=101)
    # Explicit unabsorbed in fp64
    k_nope = torch.einsum("bld,hnd->blhn", c_kv.double(), w_uk.double())
    v_full = torch.einsum("bld,hvd->blhv", c_kv.double(), w_uv.double())
    s_nope = torch.einsum("bhn,blhn->bhl", q_nope.double(), k_nope)
    s_rope = torch.einsum("bhr,blr->bhl", q_rope.double(), k_rope.double())
    probs = torch.softmax((s_nope + s_rope) * cfg.sm_scale, dim=-1)
    out_unabs = torch.einsum("bhl,blhv->bhv", probs, v_full)

    out_abs = mla_gold_float64(q_nope, q_rope, c_kv, k_rope, w_uk, w_uv, cfg.sm_scale)
    err = rel_l2(out_unabs, out_abs)
    print(f"[PASS-check] FP64 Algebraic Identity (Unabsorbed vs Absorbed): rel_L2 = {err:.3e}")
    assert err < 1e-12, f"Algebraic identity violated: {err}"


def test_all_kernels():
    cfg = MLAConfig()
    cases = [
        (1, 128, 17, 32),   # Ragged short L < num_splits (tests empty splits!)
        (1, 128, 64, 8),
        (2, 128, 513, 16),  # Ragged non-power-of-2 L, batch=2
        (1, 128, 2048, 32), # Realistic DeepSeek-V3 head count H=128
        (1, 64, 1025, 18),  # Non-power-of-2 splits
    ]

    for b, h, l, splits in cases:
        q_nope, q_rope, c_kv, k_rope, w_uk, w_uv = make_inputs(b, h, l, cfg, seed=42 + l)
        gold_o = mla_gold_float64(q_nope, q_rope, c_kv, k_rope, w_uk, w_uv, cfg.sm_scale)

        # V0 Unabsorbed (only for small L to avoid giant intermediate)
        if l <= 513:
            v0_o = mla_unabsorbed_pytorch(q_nope, q_rope, c_kv, k_rope, w_uk, w_uv, cfg.sm_scale)
            err_v0 = rel_l2(v0_o, gold_o)
            assert err_v0 < 1.5e-2, f"V0 err too high: {err_v0}"
        else:
            err_v0 = float("nan")

        # Absorbed query in fp32 -> bf16 (avoiding bf16 matmul drift)
        q_abs = absorb_query(q_nope, w_uk, compute_dtype=torch.float32)

        # V1 Absorbed PyTorch
        v1_lat = mla_absorbed_pytorch(q_abs, q_rope, c_kv, k_rope, cfg.sm_scale)
        v1_o = project_latent_output(v1_lat, w_uv, compute_dtype=torch.float32)
        err_v1 = rel_l2(v1_o, gold_o)

        # V2 Triton Single-Pass BF16
        v2_lat = flash_mla_single_pass(q_abs, q_rope, c_kv, k_rope, cfg.sm_scale)
        v2_o = project_latent_output(v2_lat, w_uv, compute_dtype=torch.float32)
        err_v2 = rel_l2(v2_o, gold_o)

        # V3 Triton Split-KV BF16
        v3_lat = flash_mla_splitk(q_abs, q_rope, c_kv, k_rope, cfg.sm_scale, num_splits=splits)
        v3_o = project_latent_output(v3_lat, w_uv, compute_dtype=torch.float32)
        err_v3 = rel_l2(v3_o, gold_o)
        err_v3_vs_v2 = rel_l2(v3_lat, v2_lat)

        # V4 Triton Split-KV FP8 Online Dequant
        c_fp8, s_fp8 = quantize_kv_fp8(c_kv, group_size=64)
        c_fp8_ref = dequantize_kv_fp8(c_fp8, s_fp8, group_size=64, out_dtype=torch.bfloat16)
        v4_ref_lat = mla_absorbed_pytorch(q_abs, q_rope, c_fp8_ref, k_rope, cfg.sm_scale)
        v4_lat = flash_mla_splitk_fp8(q_abs, q_rope, c_fp8, s_fp8, k_rope, cfg.sm_scale, num_splits=splits)
        v4_o = project_latent_output(v4_lat, w_uv, compute_dtype=torch.float32)
        err_v4_kernel = rel_l2(v4_lat, v4_ref_lat)
        err_v4_gold = rel_l2(v4_o, gold_o)
        cos_v4 = cos_sim(v4_o, gold_o)

        # V4b Blackwell Native FP8 Tensor-Core (per-token scale factored outside tl.dot)
        c_fp8_pt, s_fp8_pt = quantize_kv_fp8_pertoken(c_kv)
        v4b_lat = flash_mla_splitk_fp8_tc(q_abs, q_rope, c_fp8_pt, s_fp8_pt, k_rope, cfg.sm_scale, num_splits=splits, block_h=32, block_n=32)
        v4b_o = project_latent_output(v4b_lat, w_uv, compute_dtype=torch.float32)
        err_v4b_gold = rel_l2(v4b_o, gold_o)
        cos_v4b = cos_sim(v4b_o, gold_o)

        # V5 Triton Split-KV Bit-Packed INT4 Online Dequant
        c_int4, s_int4, z_int4 = quantize_kv_int4_packed(c_kv, group_size=64)
        c_int4_ref = dequantize_kv_int4_packed(c_int4, s_int4, z_int4, group_size=64, out_dtype=torch.bfloat16)
        v5_ref_lat = mla_absorbed_pytorch(q_abs, q_rope, c_int4_ref, k_rope, cfg.sm_scale)
        v5_lat = flash_mla_splitk_int4(q_abs, q_rope, c_int4, s_int4, z_int4, k_rope, cfg.sm_scale, num_splits=splits)
        v5_o = project_latent_output(v5_lat, w_uv, compute_dtype=torch.float32)
        err_v5_kernel = rel_l2(v5_lat, v5_ref_lat)
        err_v5_gold = rel_l2(v5_o, gold_o)
        cos_v5 = cos_sim(v5_o, gold_o)

        print(
            f"[B={b}, H={h:3d}, L={l:4d}, S={splits:2d}] "
            f"V1={err_v1:.2e} | V2={err_v2:.2e} | V3={err_v3:.2e} (vsV2={err_v3_vs_v2:.2e}) | "
            f"V4_dq={err_v4_gold:.2e} cos={cos_v4:.6f} | "
            f"V4b_TC={err_v4b_gold:.2e} cos={cos_v4b:.6f} | "
            f"V5_i4={err_v5_gold:.2e} cos={cos_v5:.6f}"
        )

        assert err_v1 < 1.5e-2, f"V1 error too high: {err_v1}"
        assert err_v2 < 1.5e-2, f"V2 error too high: {err_v2}"
        assert err_v3 < 1.5e-2, f"V3 error too high: {err_v3}"
        assert err_v3_vs_v2 < 8e-3, f"V3 vs V2 mismatch: {err_v3_vs_v2}"
        assert err_v4_kernel < 8e-3, f"V4 fused vs dequant ref mismatch: {err_v4_kernel}"
        assert err_v5_kernel < 8e-3, f"V5 fused vs dequant ref mismatch: {err_v5_kernel}"
        assert cos_v4 > 0.998, f"V4 cosine similarity too low: {cos_v4}"
        assert cos_v4b > 0.997, f"V4b Native FP8 TC cosine similarity too low: {cos_v4b}"
        assert cos_v5 > 0.985, f"V5 cosine similarity too low: {cos_v5}"

    print("\nALL CORRECTNESS TESTS PASSED!")


if __name__ == "__main__":
    test_algebraic_identity_fp64()
    test_all_kernels()
