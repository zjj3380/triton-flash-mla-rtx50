"""Benchmark 4: Prefill vs Decode Matrix Absorption Crossover Audit on RTX 5060 Ti.

Compares Unabsorbed MLA (reconstruct K_nope, V once per sequence -> cuDNN 9 SDPA in d=192/128)
vs Absorbed MLA (project Q_nope -> d_c=512 -> attend directly on c_kv in d=576/512)
across query lengths q_len in {1, 4, 16, 32, 64, 128, 256, 512, 1024, 2048} at context L=4096.

Outputs: results/prefill_decode_crossover.json
"""

from __future__ import annotations

import json
import math
import sys
from pathlib import Path
import torch
import torch.nn.functional as F
from torch.nn.attention import sdpa_kernel, SDPBackend

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from flash_mla import MLAConfig
from flash_mla.hardware import _time_cuda_op


def mla_unabsorbed_chunk(q_nope, q_rope, c_kv, k_rope, w_uk, w_uv, sm_scale):
    """Unabsorbed MLA for arbitrary q_len: reconstruct K_nope & V once, run SDPA (EFFICIENT_ATTENTION; cuDNN caps head_dim<=128)."""
    b, h, q_len, _ = q_nope.shape
    l = c_kv.shape[1]
    k_nope = torch.einsum("bld,hnd->bhln", c_kv, w_uk)
    v_full = torch.einsum("bld,hvd->bhlv", c_kv, w_uv)
    k_rope_exp = k_rope.unsqueeze(1).expand(-1, h, -1, -1)
    k_full = torch.cat([k_nope, k_rope_exp], dim=-1)
    q_full = torch.cat([q_nope, q_rope], dim=-1)
    out = F.scaled_dot_product_attention(q_full, k_full, v_full, scale=sm_scale)
    return out


def mla_absorbed_chunk(q_nope, q_rope, c_kv, k_rope, w_uk, w_uv, sm_scale):
    """Absorbed MLA for arbitrary q_len: absorb W_uk into Q, run attention in d_c=512 latent space."""
    q_abs = torch.einsum("bhqn,hnd->bhqd", q_nope, w_uk)
    # Scores: [B, H, Q, L]
    scores = (
        torch.einsum("bhqd,bld->bhql", q_abs, c_kv)
        + torch.einsum("bhqr,blr->bhql", q_rope, k_rope)
    ) * sm_scale
    probs = torch.softmax(scores.float(), dim=-1).to(c_kv.dtype)
    o_lat = torch.einsum("bhql,bld->bhqd", probs, c_kv)
    return torch.einsum("bhqd,hvd->bhqv", o_lat, w_uv)


def main():
    cfg = MLAConfig()
    b, h, l = 1, cfg.num_heads, 4096
    scale_w = 1.0 / math.sqrt(cfg.d_c)

    c_kv = torch.randn((b, l, cfg.d_c), device="cuda", dtype=torch.bfloat16) * 0.25
    k_rope = torch.randn((b, l, cfg.d_rope), device="cuda", dtype=torch.bfloat16) * 0.25
    w_uk = torch.randn((h, cfg.d_nope, cfg.d_c), device="cuda", dtype=torch.bfloat16) * scale_w
    w_uv = torch.randn((h, cfg.d_v, cfg.d_c), device="cuda", dtype=torch.bfloat16) * scale_w

    rows = []
    print(f"=== Prefill vs Decode Matrix Absorption Crossover (B=1, H=128, L={l}) ===")
    for q_len in (1, 4, 16, 32, 64, 128, 256, 512, 1024):
        q_nope = torch.randn((b, h, q_len, cfg.d_nope), device="cuda", dtype=torch.bfloat16) * 0.25
        q_rope = torch.randn((b, h, q_len, cfg.d_rope), device="cuda", dtype=torch.bfloat16) * 0.25

        # Exact FLOPs breakdown
        # Unabsorbed: up-project K,V (2*L*H*d_c*(d_nope+d_v)) + Attn (2*H*q_len*L*(d_nope+d_rope+d_v))
        flops_unabs = 2 * h * l * cfg.d_c * (cfg.d_nope + cfg.d_v) + 2 * h * q_len * l * (cfg.d_nope + cfg.d_rope + cfg.d_v)
        # Absorbed: Q_abs & O_uv (2*q_len*H*d_c*(d_nope+d_v)) + Attn in d_c=512 (2*H*q_len*L*(2*d_c+d_rope))
        flops_abs = 2 * h * q_len * cfg.d_c * (cfg.d_nope + cfg.d_v) + 2 * h * q_len * l * (2 * cfg.d_c + cfg.d_rope)

        ms_unabs = _time_cuda_op(
            lambda: mla_unabsorbed_chunk(q_nope, q_rope, c_kv, k_rope, w_uk, w_uv, cfg.sm_scale),
            warmup=6, iters=20,
        )
        ms_abs = _time_cuda_op(
            lambda: mla_absorbed_chunk(q_nope, q_rope, c_kv, k_rope, w_uk, w_uv, cfg.sm_scale),
            warmup=6, iters=20,
        )
        winner = "Absorbed" if ms_abs < ms_unabs else "Unabsorbed"
        ratio = round(ms_unabs / ms_abs, 2)
        rows.append({
            "q_len": q_len,
            "seq_len": l,
            "flops_unabs_g": round(flops_unabs / 1e9, 2),
            "flops_abs_g": round(flops_abs / 1e9, 2),
            "ms_unabs_cudnn9": round(ms_unabs, 3),
            "ms_abs_eager": round(ms_abs, 3),
            "speedup_abs_vs_unabs": ratio,
            "winner": winner,
        })
        print(
            f"  q_len={q_len:4d} | FLOPs Unabs={flops_unabs/1e9:7.2f}G vs Abs={flops_abs/1e9:7.2f}G | "
            f"Time Unabs={ms_unabs:7.3f}ms vs Abs={ms_abs:7.3f}ms | Abs/Unabs={ratio:5.2f}x ({winner})"
        )

    out_path = ROOT / "results" / "prefill_decode_crossover.json"
    out_path.write_text(json.dumps(rows, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"Saved -> {out_path}")


if __name__ == "__main__":
    main()
