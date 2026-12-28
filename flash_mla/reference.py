"""Mathematical reference implementations for DeepSeek MLA, Matrix Absorption, MHA, and GQA.

Provides:
1. float64 Gold Reference (exact ground truth for numerical error auditing)
2. V0: Unabsorbed PyTorch MLA (explicitly materializes K_nope and V from c_kv)
3. V1: Absorbed PyTorch MLA (associative weight absorption, eager PyTorch)
4. Standard MHA and GQA-8 baselines for KV-Cache & Roofline comparison
"""

from __future__ import annotations

from dataclasses import dataclass
import math
import torch
import torch.nn.functional as F


@dataclass
class MLAConfig:
    """Default dimensions match DeepSeek-V3 / R1 single-layer MLA geometry."""

    num_heads: int = 128
    d_nope: int = 128
    d_rope: int = 64
    d_c: int = 512
    d_v: int = 128
    num_layers_full_model: int = 61  # DeepSeek-V3 671B layer count for system projection

    @property
    def sm_scale(self) -> float:
        return 1.0 / math.sqrt(self.d_nope + self.d_rope)

    def kv_bytes_per_token(self, mode: str) -> int:
        """Exact single-layer KV-Cache footprint in bytes per token."""
        if mode == "mha_bf16":
            return 2 * self.num_heads * self.d_nope * 2
        if mode == "gqa8_bf16":
            return 2 * 8 * self.d_nope * 2
        if mode == "mla_bf16":
            return (self.d_c + self.d_rope) * 2
        if mode == "mla_fp8_g64":
            # c_kv in fp8 (512 B) + 8 fp16 scales (16 B) + k_rope in bf16 (128 B)
            return self.d_c + (self.d_c // 64) * 2 + self.d_rope * 2
        if mode == "mla_fp8_pt":
            # c_kv in fp8 (512 B) + 1 fp32 scale (4 B) + k_rope in bf16 (128 B)
            return self.d_c + 4 + self.d_rope * 2
        if mode == "mla_int4_g64":
            # c_kv packed int4 (256 B) + 8 fp16 scales + 8 fp16 zeros (32 B) + k_rope bf16 (128 B)
            return (self.d_c // 2) + (self.d_c // 64) * 4 + self.d_rope * 2
        raise ValueError(f"Unknown mode: {mode}")


def build_rope_cache(
    max_seq_len: int,
    d_rope: int,
    base: float = 10000.0,
    device: str | torch.device = "cuda",
    dtype: torch.dtype = torch.float32,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Build RoPE cos/sin tables in float32 for precision."""
    inv_freq = 1.0 / (
        base ** (torch.arange(0, d_rope, 2, device=device, dtype=torch.float32) / d_rope)
    )
    positions = torch.arange(max_seq_len, device=device, dtype=torch.float32)
    freqs = torch.outer(positions, inv_freq)  # [L, d_rope/2]
    return torch.cos(freqs).to(dtype), torch.sin(freqs).to(dtype)


def apply_rope(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    """Apply rotary position embedding on the last dimension (interleaved pairs).

    x: [..., d_rope], cos/sin: broadcastable to [..., d_rope/2].
    """
    orig_dtype = x.dtype
    xf = x.float()
    x1 = xf[..., 0::2]
    x2 = xf[..., 1::2]
    c = cos.float()
    s = sin.float()
    y1 = x1 * c - x2 * s
    y2 = x1 * s + x2 * c
    out = torch.stack((y1, y2), dim=-1).flatten(-2)
    return out.to(orig_dtype)


def absorb_query(
    q_nope: torch.Tensor,
    w_uk: torch.Tensor,
    compute_dtype: torch.dtype | None = None,
) -> torch.Tensor:
    """Compute absorbed query q_abs[b, h, d_c] = sum_n q_nope[b, h, n] * w_uk[h, n, d_c]."""
    if compute_dtype is not None:
        q_abs = torch.einsum("bhn,hnd->bhd", q_nope.to(compute_dtype), w_uk.to(compute_dtype))
        return q_abs.to(q_nope.dtype)
    return torch.einsum("bhn,hnd->bhd", q_nope, w_uk)


def project_latent_output(
    o_latent: torch.Tensor,
    w_uv: torch.Tensor,
    compute_dtype: torch.dtype | None = None,
) -> torch.Tensor:
    """Project absorbed latent output o[b, h, v] = sum_d o_latent[b, h, d] * w_uv[h, v, d]."""
    if compute_dtype is not None:
        o = torch.einsum("bhd,hvd->bhv", o_latent.to(compute_dtype), w_uv.to(compute_dtype))
        return o.to(o_latent.dtype)
    return torch.einsum("bhd,hvd->bhv", o_latent, w_uv)


def mla_gold_float64(
    q_nope: torch.Tensor,
    q_rope: torch.Tensor,
    c_kv: torch.Tensor,
    k_rope: torch.Tensor,
    w_uk: torch.Tensor,
    w_uv: torch.Tensor,
    sm_scale: float,
    return_probs: bool = False,
) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
    """Exact float64 reference via unabsorbed algebraic definition.

    Shapes:
      q_nope: [B, H, d_nope]
      q_rope: [B, H, d_rope]
      c_kv:   [B, L, d_c]
      k_rope: [B, L, d_rope]
      w_uk:   [H, d_nope, d_c]
      w_uv:   [H, d_v, d_c]
    """
    qn = q_nope.double()
    qr = q_rope.double()
    ckv = c_kv.double()
    kr = k_rope.double()
    wuk = w_uk.double()
    wuv = w_uv.double()

    # Use associative equivalence in fp64 (avoids O(L*H*d_nope) intermediate OOM at large L,
    # while unit tests verify unabsorbed fp64 == absorbed fp64 to ~1e-13).
    q_abs = torch.einsum("bhn,hnd->bhd", qn, wuk)  # [B, H, d_c]
    scores_nope = torch.einsum("bhd,bld->bhl", q_abs, ckv)
    scores_rope = torch.einsum("bhr,blr->bhl", qr, kr)
    scores = (scores_nope + scores_rope) * sm_scale
    probs = torch.softmax(scores, dim=-1)
    o_latent = torch.einsum("bhl,bld->bhd", probs, ckv)
    out = torch.einsum("bhd,hvd->bhv", o_latent, wuv)
    if return_probs:
        return out, probs
    return out


def mla_unabsorbed_pytorch(
    q_nope: torch.Tensor,
    q_rope: torch.Tensor,
    c_kv: torch.Tensor,
    k_rope: torch.Tensor,
    w_uk: torch.Tensor,
    w_uv: torch.Tensor,
    sm_scale: float,
) -> torch.Tensor:
    """V0: Naive unabsorbed MLA — reconstructs full K_nope and V across the entire cache."""
    # Up-project every cached token across all H heads: O(B * L * H * d_c * (d_nope + d_v))
    k_nope = torch.einsum("bld,hnd->blhn", c_kv, w_uk)  # [B, L, H, d_nope]
    v_full = torch.einsum("bld,hvd->blhv", c_kv, w_uv)  # [B, L, H, d_v]

    # Concatenate shared RoPE key to every head
    k_rope_exp = k_rope.unsqueeze(2).expand(-1, -1, q_nope.shape[1], -1)
    k_full = torch.cat([k_nope, k_rope_exp], dim=-1)  # [B, L, H, d_nope + d_rope]
    q_full = torch.cat([q_nope, q_rope], dim=-1).unsqueeze(2)  # [B, H, 1, d_nope + d_rope]

    # PyTorch SDPA layout: [B, H, S, D]
    k_sdpa = k_full.transpose(1, 2)
    v_sdpa = v_full.transpose(1, 2)
    out = F.scaled_dot_product_attention(q_full, k_sdpa, v_sdpa, scale=sm_scale)
    return out.squeeze(2)  # [B, H, d_v]


def mla_absorbed_pytorch(
    q_absorbed: torch.Tensor,
    q_rope: torch.Tensor,
    c_kv: torch.Tensor,
    k_rope: torch.Tensor,
    sm_scale: float,
    softmax_fp32: bool = True,
) -> torch.Tensor:
    """V1: Eager PyTorch Matrix-Absorbed MLA returning o_latent [B, H, d_c].

    Reads c_kv TWICE from HBM and materializes [B, H, L] attention weights in HBM.
    """
    scores = torch.bmm(q_absorbed, c_kv.transpose(1, 2))
    scores = scores + torch.bmm(q_rope, k_rope.transpose(1, 2))
    scores = scores * sm_scale
    if softmax_fp32:
        probs = torch.softmax(scores.float(), dim=-1).to(c_kv.dtype)
    else:
        probs = torch.softmax(scores, dim=-1)
    o_latent = torch.bmm(probs, c_kv)
    return o_latent


def mha_decode_pytorch(
    q: torch.Tensor,
    k_cache: torch.Tensor,
    v_cache: torch.Tensor,
    sm_scale: float,
) -> torch.Tensor:
    """Standard MHA decode baseline via PyTorch SDPA.

    q: [B, H, 1, D], k_cache/v_cache: [B, H, L, D].
    """
    return F.scaled_dot_product_attention(q, k_cache, v_cache, scale=sm_scale).squeeze(2)


def gqa_decode_pytorch(
    q: torch.Tensor,
    k_cache: torch.Tensor,
    v_cache: torch.Tensor,
    sm_scale: float,
) -> torch.Tensor:
    """Standard GQA-8 decode baseline via PyTorch SDPA (enable_gqa=True).

    q: [B, H, 1, D], k_cache/v_cache: [B, H_kv, L, D].
    """
    return F.scaled_dot_product_attention(
        q, k_cache, v_cache, scale=sm_scale, enable_gqa=True
    ).squeeze(2)
