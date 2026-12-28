"""Benchmark 3: SCI-Grade Numerical Precision Traps Audit for Absorbed MLA.

Audits 3 critical real-world precision pitfalls against an exact float64 Gold Reference
using realistic heavy-tailed LLM activations (channel outliers + long-context attention
sink + Needle-in-a-Haystack retrieval signal at L=16,384):

  Trap 1: Decoupled RoPE Quantization Collapse
          Compares keeping k_rope in BF16 (Ours V4/V5) vs naively quantizing k_rope to FP8/INT4
          across outlier magnitudes [1x, 5x, 10x, 20x].
  Trap 2: Group-Size Ablation (G=32, 64, 128, 256, 512 per-token) under Heavy-Tail Outliers
          Quantifies why per-token quantization fails while G=64 hits the Pareto knee.
  Trap 3: Matrix Absorption & Online Softmax Accumulation Precision (BF16 vs FP32)
          Measures numerical drift when computing q_abs = q_nope @ W_uk and softmax in pure BF16
          vs FP32 accumulation across ill-conditioned projection spectra & context lengths.

Outputs: results/precision_traps.json
"""

from __future__ import annotations

import json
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
    mla_absorbed_pytorch,
    quantize_kv_fp8_pertoken,
    quantize_kv_fp8,
    quantize_kv_int4_packed,
    flash_mla_splitk,
    flash_mla_splitk_fp8,
    flash_mla_splitk_fp8_tc,
    flash_mla_splitk_int4,
)
from flash_mla.quantize import quantize_tensor_fp8_sim, quantize_tensor_int4_sim
from flash_mla.reference import absorb_query, project_latent_output


def compute_metrics(
    out_approx: torch.Tensor,
    out_gold: torch.Tensor,
    probs_approx: torch.Tensor | None = None,
    probs_gold: torch.Tensor | None = None,
) -> dict:
    a = out_approx.double()
    g = out_gold.double()
    rel_l2 = float(torch.linalg.norm(a - g) / (torch.linalg.norm(g) + 1e-12))
    max_abs = float((a - g).abs().max().item())
    cos = float(torch.nn.functional.cosine_similarity(a.flatten().unsqueeze(0), g.flatten().unsqueeze(0)).item())

    res = {
        "rel_l2_pct": round(rel_l2 * 100.0, 4),
        "max_abs_err": round(max_abs, 6),
        "cosine_sim": round(cos, 6),
    }
    if probs_approx is not None and probs_gold is not None:
        pg = probs_gold.double().clamp(min=1e-12)
        pa = probs_approx.double().clamp(min=1e-12)
        kl = float((pg * (pg.log() - pa.log())).sum(dim=-1).mean().item())
        top1_match = float((probs_gold.argmax(dim=-1) == probs_approx.argmax(dim=-1)).float().mean().item() * 100.0)
        res["kl_divergence"] = round(kl, 6)
        res["top1_retrieval_match_pct"] = round(top1_match, 2)
    return res


def make_realistic_llm_mla_state(
    cfg: MLAConfig,
    seq_len: int = 16384,
    outlier_scale: float = 10.0,
    rope_outlier_scale: float = 8.0,
    needle_pos: int = 7319,
    seed: int = 2026,
):
    """Synthesize realistic heavy-tailed LLM MLA activations with:
      - 2% systematic outlier channels in c_kv (mimicking DeepSeek/LLaMA RMSNorm outliers)
      - High-magnitude low-frequency positional channels in k_rope (classic RoPE outlier channels)
      - Attention sink at pos=0 and sharp Needle-in-a-Haystack retrieval target at needle_pos
    """
    b, h = 1, cfg.num_heads
    gen = torch.Generator(device="cuda").manual_seed(seed)
    scale_w = 1.0 / math.sqrt(cfg.d_c)

    q_nope = torch.randn((b, h, cfg.d_nope), generator=gen, device="cuda", dtype=torch.float32) * 0.45
    q_rope_raw = torch.randn((b, h, cfg.d_rope), generator=gen, device="cuda", dtype=torch.float32) * 0.65
    c_kv = torch.randn((b, seq_len, cfg.d_c), generator=gen, device="cuda", dtype=torch.float32) * 0.45
    k_rope_raw = torch.randn((b, seq_len, cfg.d_rope), generator=gen, device="cuda", dtype=torch.float32) * 0.65

    w_uk = torch.randn((h, cfg.d_nope, cfg.d_c), generator=gen, device="cuda", dtype=torch.float32) * scale_w
    w_uv = torch.randn((h, cfg.d_v, cfg.d_c), generator=gen, device="cuda", dtype=torch.float32) * scale_w

    # Inject systematic channel outliers (observed in real DeepSeek-V3 / LLaMA hidden states)
    if outlier_scale > 1.0:
        outlier_ch = [3, 19, 67, 131, 195, 259, 323, 387, 451, 507]  # spread across all 8 groups
        c_kv[:, :, outlier_ch] *= outlier_scale

    # Inject RoPE low-frequency outlier channels (channels 0..3 carry highest magnitude in real LLMs)
    if rope_outlier_scale > 1.0:
        k_rope_raw[:, :, 0:4] *= rope_outlier_scale
        q_rope_raw[:, :, 0:4] *= 2.0

    # Apply RoPE
    cos, sin = build_rope_cache(seq_len + 1, cfg.d_rope, base=10000.0, device="cuda", dtype=torch.float32)
    k_rope = apply_rope(k_rope_raw, cos[:seq_len].unsqueeze(0), sin[:seq_len].unsqueeze(0))
    q_rope = apply_rope(q_rope_raw, cos[seq_len : seq_len + 1].unsqueeze(0), sin[seq_len : seq_len + 1].unsqueeze(0))

    # Plant subtle Needle-in-a-Haystack alignment across heads so RoPE + NoPE jointly determine Top-1
    q_abs_fp32 = torch.einsum("bhn,hnd->bhd", q_nope, w_uk)
    mean_q_dir = q_abs_fp32.mean(dim=1)  # [B, d_c]
    mean_q_dir = mean_q_dir / (torch.linalg.norm(mean_q_dir, dim=-1, keepdim=True) + 1e-8)
    c_kv[:, needle_pos, :] += mean_q_dir * 3.8

    mean_qr_dir = q_rope.mean(dim=1)  # [B, d_rope]
    mean_qr_dir = mean_qr_dir / (torch.linalg.norm(mean_qr_dir, dim=-1, keepdim=True) + 1e-8)
    k_rope[:, needle_pos, :] += mean_qr_dir * 3.2
    # Add a competing distractor with similar NoPE but shifted RoPE phase (tests RoPE precision!)
    distractor_pos = needle_pos - 137
    c_kv[:, distractor_pos, :] += mean_q_dir * 3.8
    k_rope[:, distractor_pos, :] += mean_qr_dir * 2.5

    return (
        q_nope.to(torch.bfloat16),
        q_rope.to(torch.bfloat16),
        c_kv.to(torch.bfloat16),
        k_rope.to(torch.bfloat16),
        w_uk.to(torch.bfloat16),
        w_uv.to(torch.bfloat16),
    )


def _eval_probs_from_tensors(q_abs, q_rope, c_kv, k_rope, sm_scale):
    scores = (
        torch.einsum("bhd,bld->bhl", q_abs.float(), c_kv.float())
        + torch.einsum("bhr,blr->bhl", q_rope.float(), k_rope.float())
    ) * sm_scale
    return torch.softmax(scores, dim=-1)


def audit_trap1_rope_quantization(cfg: MLAConfig) -> list[dict]:
    """Trap 1: Why quantizing shared k_rope destroys precision while keeping k_rope BF16 stays safe."""
    print("\n=== Trap 1: Decoupled RoPE Quantization Collapse Audit (L=16,384, H=128) ===")
    rows = []
    for outlier_scale in (1.0, 5.0, 10.0, 20.0):
        q_nope, q_rope, c_kv, k_rope, w_uk, w_uv = make_realistic_llm_mla_state(
            cfg, seq_len=16384, outlier_scale=outlier_scale, rope_outlier_scale=max(1.0, outlier_scale * 0.8)
        )
        gold_o, gold_p = mla_gold_float64(q_nope, q_rope, c_kv, k_rope, w_uk, w_uv, cfg.sm_scale, return_probs=True)
        q_abs = absorb_query(q_nope, w_uk, compute_dtype=torch.float32)

        # 1) BF16 Split-K (V3)
        o_v3 = project_latent_output(flash_mla_splitk(q_abs, q_rope, c_kv, k_rope, cfg.sm_scale), w_uv, compute_dtype=torch.float32)
        p_v3 = _eval_probs_from_tensors(q_abs, q_rope, c_kv, k_rope, cfg.sm_scale)

        # 2a) Ours V4a: FP8 c_kv (G=64) + BF16 k_rope
        c_fp8, s_fp8 = quantize_kv_fp8(c_kv, 64)
        o_v4 = project_latent_output(flash_mla_splitk_fp8(q_abs, q_rope, c_fp8, s_fp8, k_rope, cfg.sm_scale), w_uv, compute_dtype=torch.float32)
        c_fp8_dq = (c_fp8.float().view(1, -1, 8, 64) * s_fp8.float().unsqueeze(-1)).view_as(c_kv).to(torch.bfloat16)
        p_v4 = _eval_probs_from_tensors(q_abs, q_rope, c_fp8_dq, k_rope, cfg.sm_scale)

        # 2b) Ours V4b: Native FP8 TC (Per-Token c_kv) + BF16 k_rope
        c_fp8_pt, s_fp8_pt = quantize_kv_fp8_pertoken(c_kv)
        o_v4b = project_latent_output(flash_mla_splitk_fp8_tc(q_abs, q_rope, c_fp8_pt, s_fp8_pt, k_rope, cfg.sm_scale), w_uv, compute_dtype=torch.float32)
        c_fp8_pt_dq = (c_fp8_pt.float() * s_fp8_pt.unsqueeze(-1)).to(torch.bfloat16)
        p_v4b = _eval_probs_from_tensors(q_abs, q_rope, c_fp8_pt_dq, k_rope, cfg.sm_scale)

        # 3) Naive Full FP8: FP8 c_kv + FP8 k_rope
        kr_fp8 = quantize_tensor_fp8_sim(k_rope, group_size=64)
        o_v4_bad = project_latent_output(flash_mla_splitk_fp8(q_abs, q_rope, c_fp8, s_fp8, kr_fp8, cfg.sm_scale), w_uv, compute_dtype=torch.float32)
        p_v4_bad = _eval_probs_from_tensors(q_abs, q_rope, c_fp8_dq, kr_fp8, cfg.sm_scale)

        # 4) Ours V5: INT4 c_kv (G=64) + BF16 k_rope
        c_i4, s_i4, z_i4 = quantize_kv_int4_packed(c_kv, 64)
        o_v5 = project_latent_output(flash_mla_splitk_int4(q_abs, q_rope, c_i4, s_i4, z_i4, k_rope, cfg.sm_scale), w_uv, compute_dtype=torch.float32)
        from flash_mla.quantize import dequantize_kv_int4_packed
        c_i4_dq = dequantize_kv_int4_packed(c_i4, s_i4, z_i4, 64, torch.bfloat16)
        p_v5 = _eval_probs_from_tensors(q_abs, q_rope, c_i4_dq, k_rope, cfg.sm_scale)

        # 5) Naive Full INT4: INT4 c_kv + INT4 k_rope (THE TRAP!)
        kr_i4 = quantize_tensor_int4_sim(k_rope, group_size=64)
        o_v5_bad = project_latent_output(flash_mla_splitk_int4(q_abs, q_rope, c_i4, s_i4, z_i4, kr_i4, cfg.sm_scale), w_uv, compute_dtype=torch.float32)
        p_v5_bad = _eval_probs_from_tensors(q_abs, q_rope, c_i4_dq, kr_i4, cfg.sm_scale)

        rec = {
            "outlier_scale": outlier_scale,
            "V3_BF16": compute_metrics(o_v3, gold_o, p_v3, gold_p),
            "V4a_FP8_G64_BF16_RoPE": compute_metrics(o_v4, gold_o, p_v4, gold_p),
            "V4b_FP8_NativeTC_BF16_RoPE": compute_metrics(o_v4b, gold_o, p_v4b, gold_p),
            "Naive_FP8_cKV_FP8_RoPE": compute_metrics(o_v4_bad, gold_o, p_v4_bad, gold_p),
            "V5_INT4_cKV_BF16_RoPE": compute_metrics(o_v5, gold_o, p_v5, gold_p),
            "Naive_INT4_cKV_INT4_RoPE": compute_metrics(o_v5_bad, gold_o, p_v5_bad, gold_p),
        }
        rows.append(rec)
        print(
            f"  [Outlier={outlier_scale:4.1f}x] "
            f"V4a(G64)={rec['V4a_FP8_G64_BF16_RoPE']['rel_l2_pct']:5.2f}% | "
            f"V4b(TC)={rec['V4b_FP8_NativeTC_BF16_RoPE']['rel_l2_pct']:5.2f}% (Top1={rec['V4b_FP8_NativeTC_BF16_RoPE']['top1_retrieval_match_pct']:5.1f}%) | "
            f"V5(INT4)={rec['V5_INT4_cKV_BF16_RoPE']['rel_l2_pct']:5.2f}% (Top1={rec['V5_INT4_cKV_BF16_RoPE']['top1_retrieval_match_pct']:5.1f}%) | "
            f"Trap(INT4-RoPE)={rec['Naive_INT4_cKV_INT4_RoPE']['rel_l2_pct']:5.2f}% (Top1={rec['Naive_INT4_cKV_INT4_RoPE']['top1_retrieval_match_pct']:5.1f}%)"
        )
    return rows


def audit_trap2_group_size(cfg: MLAConfig) -> list[dict]:
    """Trap 2: Group-size ablation G in {32, 64, 128, 256, 512(per-token)} under 10x outliers."""
    print("\n=== Trap 2: Quantization Group-Size Ablation (10x Channel Outliers, L=8,192) ===")
    q_nope, q_rope, c_kv, k_rope, w_uk, w_uv = make_realistic_llm_mla_state(
        cfg, seq_len=8192, outlier_scale=10.0, rope_outlier_scale=8.0, seed=777
    )
    gold_o, gold_p = mla_gold_float64(q_nope, q_rope, c_kv, k_rope, w_uk, w_uv, cfg.sm_scale, return_probs=True)
    q_abs = absorb_query(q_nope, w_uk, compute_dtype=torch.float32)

    rows = []
    for g in (32, 64, 128, 256, 512):
        # FP8 with group g
        c_fp8_sim = quantize_tensor_fp8_sim(c_kv, group_size=g)
        o_fp8 = project_latent_output(mla_absorbed_pytorch(q_abs, q_rope, c_fp8_sim, k_rope, cfg.sm_scale), w_uv, compute_dtype=torch.float32)
        p_fp8 = _eval_probs_from_tensors(q_abs, q_rope, c_fp8_sim, k_rope, cfg.sm_scale)
        bytes_fp8 = cfg.d_c + (cfg.d_c // g) * 2 + cfg.d_rope * 2

        # INT4 with group g
        c_i4_sim = quantize_tensor_int4_sim(c_kv, group_size=g)
        o_i4 = project_latent_output(mla_absorbed_pytorch(q_abs, q_rope, c_i4_sim, k_rope, cfg.sm_scale), w_uv, compute_dtype=torch.float32)
        p_i4 = _eval_probs_from_tensors(q_abs, q_rope, c_i4_sim, k_rope, cfg.sm_scale)
        bytes_i4 = (cfg.d_c // 2) + (cfg.d_c // g) * 4 + cfg.d_rope * 2

        rec = {
            "group_size": g,
            "num_groups": cfg.d_c // g,
            "fp8_bytes_per_token": bytes_fp8,
            "int4_bytes_per_token": bytes_i4,
            "fp8": compute_metrics(o_fp8, gold_o, p_fp8, gold_p),
            "int4": compute_metrics(o_i4, gold_o, p_i4, gold_p),
        }
        rows.append(rec)
        print(
            f"  [G={g:3d}] FP8: {bytes_fp8:3d} B/tok, err={rec['fp8']['rel_l2_pct']:6.3f}%, Top1={rec['fp8']['top1_retrieval_match_pct']:5.1f}% | "
            f"INT4: {bytes_i4:3d} B/tok, err={rec['int4']['rel_l2_pct']:6.3f}%, Top1={rec['int4']['top1_retrieval_match_pct']:5.1f}%"
        )
    return rows


def audit_trap3_bf16_absorption_and_softmax(cfg: MLAConfig) -> list[dict]:
    """Trap 3: Pure BF16 query absorption + BF16 softmax drift vs FP32 accumulation across L."""
    print("\n=== Trap 3: BF16 Softmax & Absorption Accumulation Drift (L=1K -> 32K) ===")
    rows = []
    for l in (1024, 4096, 16384, 32768):
        q_nope, q_rope, c_kv, k_rope, w_uk, w_uv = make_realistic_llm_mla_state(
            cfg, seq_len=l, outlier_scale=12.0, rope_outlier_scale=10.0, needle_pos=l // 2 + 17, seed=900 + l
        )
        gold_o = mla_gold_float64(q_nope, q_rope, c_kv, k_rope, w_uk, w_uv, cfg.sm_scale)

        # Bad: pure bf16 absorption + pure bf16 softmax
        q_abs_bf16 = absorb_query(q_nope, w_uk, compute_dtype=None)
        lat_bad = mla_absorbed_pytorch(q_abs_bf16, q_rope, c_kv, k_rope, cfg.sm_scale, softmax_fp32=False)
        o_bad = project_latent_output(lat_bad, w_uv, compute_dtype=None)

        # Partial fix: bf16 absorption + fp32 softmax
        lat_mid = mla_absorbed_pytorch(q_abs_bf16, q_rope, c_kv, k_rope, cfg.sm_scale, softmax_fp32=True)
        o_mid = project_latent_output(lat_mid, w_uv, compute_dtype=torch.float32)

        # Full fix: fp32 absorption + Triton fp32 online-softmax Split-KV (V3)
        q_abs_fp32 = absorb_query(q_nope, w_uk, compute_dtype=torch.float32)
        lat_triton = flash_mla_splitk(q_abs_fp32, q_rope, c_kv, k_rope, cfg.sm_scale)
        o_triton = project_latent_output(lat_triton, w_uv, compute_dtype=torch.float32)

        rec = {
            "seq_len": l,
            "bf16_absorb_bf16_softmax": compute_metrics(o_bad, gold_o),
            "bf16_absorb_fp32_softmax": compute_metrics(o_mid, gold_o),
            "fp32_absorb_triton_fp32_accum": compute_metrics(o_triton, gold_o),
        }
        rows.append(rec)
        print(
            f"  [L={l:5d}] Pure-BF16={rec['bf16_absorb_bf16_softmax']['rel_l2_pct']:6.3f}% | "
            f"BF16-Abs+FP32-SM={rec['bf16_absorb_fp32_softmax']['rel_l2_pct']:6.3f}% | "
            f"Triton-FP32-Accum={rec['fp32_absorb_triton_fp32_accum']['rel_l2_pct']:6.3f}%"
        )
    return rows


def main():
    cfg = MLAConfig()
    t1 = audit_trap1_rope_quantization(cfg)
    t2 = audit_trap2_group_size(cfg)
    t3 = audit_trap3_bf16_absorption_and_softmax(cfg)

    out_dir = ROOT / "results"
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / "precision_traps.json"
    out_path.write_text(
        json.dumps(
            {
                "trap1_rope_quantization": t1,
                "trap2_group_size_ablation": t2,
                "trap3_bf16_accumulation": t3,
            },
            indent=2,
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )
    print(f"\nSaved precision traps audit -> {out_path}")


if __name__ == "__main__":
    main()
