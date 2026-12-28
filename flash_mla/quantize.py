"""FP8 (E4M3) and Half-Split Bit-Packed INT4 (Group-wise Asymmetric) KV-Cache quantizers.

Key Triton-friendly bit-packing layout for INT4 (d_c=512, group_size=64 -> 8 groups):
  - Low  nibble (bits 0..3) of byte j in [0..255]: element j       (first half  0..255, groups 0..3)
  - High nibble (bits 4..7) of byte j in [0..255]: element j + 256 (second half 256..511, groups 4..7)
This enables ONE coalesced [BLOCK_N, 256] uint8 load in Triton to unpack directly into
two contiguous Tensor-Core-ready [BLOCK_N, 256] tiles (c_lo, c_hi) with zero scatter/interleave.
"""

from __future__ import annotations

import torch


FP8_E4M3_MAX = 448.0


def quantize_kv_fp8_pertoken(
    c_kv: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Quantize c_kv [B, L, D] to per-token symmetric FP8 E4M3 for native FP8 Tensor-Core MMA.

    Returns:
      c_fp8:  [B, L, D] torch.float8_e4m3fn
      scales: [B, L] torch.float32 (single scalar per token factored outside tl.dot!)
    """
    x = c_kv.float()
    amax = x.abs().amax(dim=-1)  # [B, L]
    scales = (amax / FP8_E4M3_MAX).clamp(min=1e-7)
    scaled = (x / scales.unsqueeze(-1)).clamp(-FP8_E4M3_MAX, FP8_E4M3_MAX)
    return scaled.to(torch.float8_e4m3fn).contiguous(), scales.contiguous()


def quantize_kv_fp8(
    c_kv: torch.Tensor,
    group_size: int = 64,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Quantize c_kv [B, L, D] to group-wise symmetric FP8 E4M3.

    Returns:
      c_fp8:  [B, L, D] torch.float8_e4m3fn
      scales: [B, L, D // group_size] torch.float16
    """
    b, l, d = c_kv.shape
    assert d % group_size == 0, f"d={d} must be divisible by group_size={group_size}"
    num_groups = d // group_size
    x = c_kv.float().view(b, l, num_groups, group_size)
    amax = x.abs().amax(dim=-1)  # [B, L, num_groups]
    scales = (amax / FP8_E4M3_MAX).clamp(min=1e-7)
    scaled = (x / scales.unsqueeze(-1)).clamp(-FP8_E4M3_MAX, FP8_E4M3_MAX)
    c_fp8 = scaled.view(b, l, d).to(torch.float8_e4m3fn)
    return c_fp8.contiguous(), scales.to(torch.float16).contiguous()


def dequantize_kv_fp8(
    c_fp8: torch.Tensor,
    scales: torch.Tensor,
    group_size: int = 64,
    out_dtype: torch.dtype = torch.bfloat16,
) -> torch.Tensor:
    """Reference dequantizer for group-wise FP8 E4M3."""
    b, l, d = c_fp8.shape
    num_groups = d // group_size
    x = c_fp8.float().view(b, l, num_groups, group_size)
    y = x * scales.float().unsqueeze(-1)
    return y.view(b, l, d).to(out_dtype)


def quantize_kv_int4_packed(
    c_kv: torch.Tensor,
    group_size: int = 64,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Quantize c_kv [B, L, D] to half-split bit-packed unsigned INT4 (0..15).

    Returns:
      c_packed: [B, L, D // 2] torch.uint8 (low nibble = [0:D/2], high nibble = [D/2:D])
      scales:   [B, L, D // group_size] torch.float16
      zeros:    [B, L, D // group_size] torch.float16
    """
    b, l, d = c_kv.shape
    assert d % (2 * group_size) == 0, f"d={d} must be divisible by 2*group_size={2 * group_size}"
    num_groups = d // group_size
    d_half = d // 2

    x = c_kv.float().view(b, l, num_groups, group_size)
    v_min = x.amin(dim=-1)  # [B, L, num_groups]
    v_max = x.amax(dim=-1)
    scales = ((v_max - v_min) / 15.0).clamp(min=1e-7)
    q = torch.round((x - v_min.unsqueeze(-1)) / scales.unsqueeze(-1)).clamp(0, 15).to(torch.uint8)
    q_flat = q.view(b, l, d)

    lo = q_flat[:, :, :d_half]
    hi = q_flat[:, :, d_half:]
    packed = (lo | (hi << 4)).contiguous()

    return (
        packed,
        scales.to(torch.float16).contiguous(),
        v_min.to(torch.float16).contiguous(),
    )


def dequantize_kv_int4_packed(
    c_packed: torch.Tensor,
    scales: torch.Tensor,
    zeros: torch.Tensor,
    group_size: int = 64,
    out_dtype: torch.dtype = torch.bfloat16,
) -> torch.Tensor:
    """Reference dequantizer for half-split bit-packed INT4."""
    b, l, d_half = c_packed.shape
    d = d_half * 2
    num_groups = d // group_size

    lo = (c_packed & 0x0F).float()
    hi = ((c_packed >> 4) & 0x0F).float()
    q = torch.cat((lo, hi), dim=-1).view(b, l, num_groups, group_size)
    y = q * scales.float().unsqueeze(-1) + zeros.float().unsqueeze(-1)
    return y.view(b, l, d).to(out_dtype)


def quantize_tensor_int4_sim(
    x: torch.Tensor,
    group_size: int = 64,
) -> torch.Tensor:
    """Simulate group-wise asymmetric INT4 quantization on any tensor (for RoPE trap audit)."""
    orig_shape = x.shape
    d = orig_shape[-1]
    assert d % group_size == 0
    num_groups = d // group_size
    xf = x.float().view(*orig_shape[:-1], num_groups, group_size)
    v_min = xf.amin(dim=-1, keepdim=True)
    v_max = xf.amax(dim=-1, keepdim=True)
    scale = ((v_max - v_min) / 15.0).clamp(min=1e-7)
    q = torch.round((xf - v_min) / scale).clamp(0, 15)
    y = q * scale + v_min
    return y.view(*orig_shape).to(x.dtype)


def quantize_tensor_fp8_sim(
    x: torch.Tensor,
    group_size: int = 64,
) -> torch.Tensor:
    """Simulate group-wise symmetric FP8 E4M3 quantization on any tensor (for RoPE trap audit)."""
    orig_shape = x.shape
    d = orig_shape[-1]
    assert d % group_size == 0
    num_groups = d // group_size
    xf = x.float().view(*orig_shape[:-1], num_groups, group_size)
    amax = xf.abs().amax(dim=-1, keepdim=True)
    scale = (amax / FP8_E4M3_MAX).clamp(min=1e-7)
    q = (xf / scale).clamp(-FP8_E4M3_MAX, FP8_E4M3_MAX).to(torch.float8_e4m3fn)
    y = q.float() * scale
    return y.view(*orig_shape).to(x.dtype)
