"""Fused Triton Absorbed Flash-MLA Decode Kernels for Blackwell / Ampere+ GPUs.

Implements 4 progressive kernel stages:
  V2: Single-Pass Fused Absorbed Flash-MLA (BF16) — exposes B=1 SM underutilization
  V3: Split-KV Two-Stage Absorbed Flash-MLA (BF16) — saturates all 36 SMs on RTX 5060 Ti
  V4: Split-KV Absorbed Flash-MLA with Fused Online FP8 (E4M3, group=64) KV Dequantization
  V5: Split-KV Absorbed Flash-MLA with Fused Online Bit-Packed INT4 (group=64) KV Dequantization

All kernels:
  - Load each compressed KV latent tile c_kv ONLY ONCE from GDDR7/HBM for both QK and PV
  - Keep Decoupled RoPE key k_rope in full BF16 to prevent cross-head positional logit collapse
  - Accumulate online softmax and latent output in FP32 to prevent BF16 drift at 128K context
"""

from __future__ import annotations

import math
import torch
import triton
import triton.language as tl

LOG2E = 1.4426950408889634


def _next_pow2(x: int) -> int:
    return 1 << (x - 1).bit_length() if x > 1 else 1


def select_num_splits(batch_size: int, num_heads: int, seq_len: int, block_h: int = 32, sm_count: int = 36) -> int:
    """Heuristically choose Split-KV partitions to saturate all SMs without starving chunk size."""
    head_blocks = triton.cdiv(num_heads, block_h)
    base_blocks = batch_size * head_blocks
    # Target >= 2 waves across SMs (72 blocks on 36-SM RTX 5060 Ti)
    target_blocks = sm_count * 2
    desired_splits = max(1, triton.cdiv(target_blocks, base_blocks))
    # Ensure each split processes at least 128 tokens (2-4 KV tiles) so reduction doesn't dominate
    max_useful_splits = max(1, seq_len // 128)
    splits = min(desired_splits, max_useful_splits, 64)
    return max(1, splits)


# =============================================================================
# Stage-2 Log-Sum-Exp Split-KV Reduction Kernel (shared by V3, V4, V5)
# =============================================================================

@triton.jit
def _flash_mla_splitk_reduce_kernel(
    PARTIAL_O,        # [B, H, num_splits, D_C] fp32
    PARTIAL_LSE,      # [B, H, num_splits] fp32 (log2 space)
    OUT,              # [B, H, D_C] bf16
    stride_pob, stride_poh, stride_pos, stride_pod,
    stride_lb, stride_lh, stride_ls,
    stride_ob, stride_oh, stride_od,
    NUM_SPLITS: tl.constexpr,
    NUM_SPLITS_PAD: tl.constexpr,
    D_C: tl.constexpr,
    BLOCK_D: tl.constexpr,
):
    pid_bh = tl.program_id(0)
    pid_d = tl.program_id(1)
    # Recover (b, h) from flattened B*H grid
    # Note: caller passes stride_poh and stride_pob via flat reshape [B*H, ...]
    offs_s = tl.arange(0, NUM_SPLITS_PAD)
    mask_s = offs_s < NUM_SPLITS

    lse_ptrs = PARTIAL_LSE + pid_bh * stride_lh + offs_s * stride_ls
    lse = tl.load(lse_ptrs, mask=mask_s, other=-float("inf"))
    m_global = tl.max(lse, axis=0)
    w = tl.math.exp2(lse - m_global)
    w = tl.where(mask_s, w, 0.0)
    w_sum = tl.sum(w, axis=0)
    w_norm = w / tl.maximum(w_sum, 1e-30)

    offs_d = pid_d * BLOCK_D + tl.arange(0, BLOCK_D)
    mask_d = offs_d < D_C

    po_ptrs = (
        PARTIAL_O
        + pid_bh * stride_poh
        + offs_s[:, None] * stride_pos
        + offs_d[None, :] * stride_pod
    )
    po = tl.load(po_ptrs, mask=mask_s[:, None] & mask_d[None, :], other=0.0)
    o_final = tl.sum(po * w_norm[:, None], axis=0)

    out_ptrs = OUT + pid_bh * stride_oh + offs_d * stride_od
    tl.store(out_ptrs, o_final.to(OUT.dtype.element_ty), mask=mask_d)


def _run_splitk_reduce(partial_o: torch.Tensor, partial_lse: torch.Tensor, out_dtype: torch.dtype) -> torch.Tensor:
    b, h, num_splits, d_c = partial_o.shape
    out = torch.empty((b, h, d_c), dtype=out_dtype, device=partial_o.device)
    po_flat = partial_o.view(b * h, num_splits, d_c)
    lse_flat = partial_lse.view(b * h, num_splits)
    out_flat = out.view(b * h, d_c)

    block_d = 128
    grid = (b * h, triton.cdiv(d_c, block_d))
    _flash_mla_splitk_reduce_kernel[grid](
        po_flat,
        lse_flat,
        out_flat,
        0, po_flat.stride(0), po_flat.stride(1), po_flat.stride(2),
        0, lse_flat.stride(0), lse_flat.stride(1),
        0, out_flat.stride(0), out_flat.stride(1),
        NUM_SPLITS=num_splits,
        NUM_SPLITS_PAD=_next_pow2(num_splits),
        D_C=d_c,
        BLOCK_D=block_d,
        num_warps=4,
    )
    return out


# =============================================================================
# V2 & V3: BF16 Absorbed Flash-MLA (Single-Pass when NUM_SPLITS=1, Split-KV when >1)
# Splits D_C=512 into two contiguous 256-dim halves (lo/hi) for optimal register balance
# while loading each c_kv tile strictly ONCE from GDDR7/HBM.
# =============================================================================

@triton.jit
def _flash_mla_bf16_stage1_kernel(
    Q_ABS,            # [B, H, D_C] bf16
    Q_ROPE,           # [B, H, D_ROPE] bf16
    C_KV,             # [B, L, D_C] bf16
    K_ROPE,           # [B, L, D_ROPE] bf16
    PARTIAL_O,        # [B, H, NUM_SPLITS, D_C] fp32 (or OUT directly when SINGLE_PASS=True)
    PARTIAL_LSE,      # [B, H, NUM_SPLITS] fp32 (unused when SINGLE_PASS=True)
    stride_qb, stride_qh, stride_qd,
    stride_qrb, stride_qrh, stride_qrd,
    stride_cb, stride_cl, stride_cd,
    stride_krb, stride_krl, stride_krd,
    stride_pob, stride_poh, stride_pos, stride_pod,
    stride_lb, stride_lh, stride_ls,
    SEQ_LEN,
    H_TOTAL,
    QK_SCALE_LOG2,
    NUM_SPLITS: tl.constexpr,
    SINGLE_PASS: tl.constexpr,
    D_HALF: tl.constexpr,      # 256
    D_ROPE: tl.constexpr,      # 64
    BLOCK_H: tl.constexpr,     # 32 or 64
    BLOCK_N: tl.constexpr,     # 32 or 64
):
    pid_h = tl.program_id(0)
    pid_s = tl.program_id(1)
    pid_b = tl.program_id(2)

    chunk_len = tl.cdiv(SEQ_LEN, NUM_SPLITS)
    n_start = pid_s * chunk_len
    n_end = tl.minimum(n_start + chunk_len, SEQ_LEN)

    offs_h = pid_h * BLOCK_H + tl.arange(0, BLOCK_H)
    mask_h = offs_h < H_TOTAL
    offs_d = tl.arange(0, D_HALF)
    offs_r = tl.arange(0, D_ROPE)

    if n_start >= SEQ_LEN:
        if not SINGLE_PASS:
            lse_ptrs = PARTIAL_LSE + pid_b * stride_lb + offs_h * stride_lh + pid_s * stride_ls
            tl.store(lse_ptrs, -float("inf"), mask=mask_h)
            po_base = PARTIAL_O + pid_b * stride_pob + offs_h[:, None] * stride_poh + pid_s * stride_pos
            tl.store(po_base + offs_d[None, :] * stride_pod, 0.0, mask=mask_h[:, None])
            tl.store(po_base + (D_HALF + offs_d[None, :]) * stride_pod, 0.0, mask=mask_h[:, None])
        return

    # Load query tiles once into registers / L1
    q_base = Q_ABS + pid_b * stride_qb + offs_h[:, None] * stride_qh
    q_lo = tl.load(q_base + offs_d[None, :] * stride_qd, mask=mask_h[:, None], other=0.0)
    q_hi = tl.load(q_base + (D_HALF + offs_d[None, :]) * stride_qd, mask=mask_h[:, None], other=0.0)
    qr_ptrs = Q_ROPE + pid_b * stride_qrb + offs_h[:, None] * stride_qrh + offs_r[None, :] * stride_qrd
    q_r = tl.load(qr_ptrs, mask=mask_h[:, None], other=0.0)

    # Online softmax accumulators (strictly fp32)
    m_i = tl.full([BLOCK_H], -float("inf"), dtype=tl.float32)
    l_i = tl.zeros([BLOCK_H], dtype=tl.float32)
    acc_lo = tl.zeros([BLOCK_H, D_HALF], dtype=tl.float32)
    acc_hi = tl.zeros([BLOCK_H, D_HALF], dtype=tl.float32)

    c_base_b = C_KV + pid_b * stride_cb
    kr_base_b = K_ROPE + pid_b * stride_krb

    for start_n in range(n_start, n_end, BLOCK_N):
        offs_n = start_n + tl.arange(0, BLOCK_N)
        mask_n = offs_n < n_end

        # Load compressed KV latent tile ONCE (shared by QK and PV!)
        c_ptrs_lo = c_base_b + offs_n[:, None] * stride_cl + offs_d[None, :] * stride_cd
        c_ptrs_hi = c_base_b + offs_n[:, None] * stride_cl + (D_HALF + offs_d[None, :]) * stride_cd
        c_lo = tl.load(c_ptrs_lo, mask=mask_n[:, None], other=0.0)
        c_hi = tl.load(c_ptrs_hi, mask=mask_n[:, None], other=0.0)

        kr_ptrs = kr_base_b + offs_n[:, None] * stride_krl + offs_r[None, :] * stride_krd
        k_r = tl.load(kr_ptrs, mask=mask_n[:, None], other=0.0)

        # Tensor-Core QK^T in fp32 accumulation
        scores = tl.dot(q_lo, tl.trans(c_lo))
        scores += tl.dot(q_hi, tl.trans(c_hi))
        scores += tl.dot(q_r, tl.trans(k_r))
        scores = scores * QK_SCALE_LOG2
        scores = tl.where(mask_n[None, :], scores, -float("inf"))

        m_ij = tl.max(scores, axis=1)
        m_new = tl.maximum(m_i, m_ij)
        alpha = tl.math.exp2(m_i - m_new)
        p = tl.math.exp2(scores - m_new[:, None])

        l_i = l_i * alpha + tl.sum(p, axis=1)
        p_bf16 = p.to(q_lo.dtype)
        acc_lo = acc_lo * alpha[:, None] + tl.dot(p_bf16, c_lo)
        acc_hi = acc_hi * alpha[:, None] + tl.dot(p_bf16, c_hi)
        m_i = m_new

    inv_l = 1.0 / tl.maximum(l_i, 1e-30)
    o_lo = acc_lo * inv_l[:, None]
    o_hi = acc_hi * inv_l[:, None]

    if SINGLE_PASS:
        out_base = PARTIAL_O + pid_b * stride_pob + offs_h[:, None] * stride_poh
        tl.store(out_base + offs_d[None, :] * stride_pod, o_lo.to(PARTIAL_O.dtype.element_ty), mask=mask_h[:, None])
        tl.store(out_base + (D_HALF + offs_d[None, :]) * stride_pod, o_hi.to(PARTIAL_O.dtype.element_ty), mask=mask_h[:, None])
    else:
        lse = m_i + tl.math.log2(tl.maximum(l_i, 1e-30))
        lse_ptrs = PARTIAL_LSE + pid_b * stride_lb + offs_h * stride_lh + pid_s * stride_ls
        tl.store(lse_ptrs, lse, mask=mask_h)
        po_base = PARTIAL_O + pid_b * stride_pob + offs_h[:, None] * stride_poh + pid_s * stride_pos
        tl.store(po_base + offs_d[None, :] * stride_pod, o_lo, mask=mask_h[:, None])
        tl.store(po_base + (D_HALF + offs_d[None, :]) * stride_pod, o_hi, mask=mask_h[:, None])


def flash_mla_single_pass(
    q_absorbed: torch.Tensor,
    q_rope: torch.Tensor,
    c_kv: torch.Tensor,
    k_rope: torch.Tensor,
    sm_scale: float,
    block_h: int = 32,
    block_n: int = 32,
) -> torch.Tensor:
    """V2: Single-pass fused Triton Flash-MLA (no Split-KV)."""
    b, h, d_c = q_absorbed.shape
    l = c_kv.shape[1]
    d_rope = q_rope.shape[-1]
    assert d_c % 2 == 0
    out = torch.empty((b, h, d_c), dtype=q_absorbed.dtype, device=q_absorbed.device)
    dummy_lse = torch.empty((1,), dtype=torch.float32, device=q_absorbed.device)

    grid = (triton.cdiv(h, block_h), 1, b)
    _flash_mla_bf16_stage1_kernel[grid](
        q_absorbed, q_rope, c_kv, k_rope, out, dummy_lse,
        q_absorbed.stride(0), q_absorbed.stride(1), q_absorbed.stride(2),
        q_rope.stride(0), q_rope.stride(1), q_rope.stride(2),
        c_kv.stride(0), c_kv.stride(1), c_kv.stride(2),
        k_rope.stride(0), k_rope.stride(1), k_rope.stride(2),
        out.stride(0), out.stride(1), 0, out.stride(2),
        0, 0, 0,
        SEQ_LEN=l,
        H_TOTAL=h,
        QK_SCALE_LOG2=sm_scale * LOG2E,
        NUM_SPLITS=1,
        SINGLE_PASS=True,
        D_HALF=d_c // 2,
        D_ROPE=d_rope,
        BLOCK_H=block_h,
        BLOCK_N=block_n,
        num_warps=4,
        num_stages=2,
    )
    return out


def flash_mla_splitk(
    q_absorbed: torch.Tensor,
    q_rope: torch.Tensor,
    c_kv: torch.Tensor,
    k_rope: torch.Tensor,
    sm_scale: float,
    num_splits: int | None = None,
    block_h: int = 32,
    block_n: int = 32,
) -> torch.Tensor:
    """V3: Two-stage Split-KV Fused Triton Absorbed Flash-MLA (BF16)."""
    b, h, d_c = q_absorbed.shape
    l = c_kv.shape[1]
    d_rope = q_rope.shape[-1]
    if num_splits is None:
        num_splits = select_num_splits(b, h, l, block_h=block_h)
    if num_splits <= 1:
        return flash_mla_single_pass(q_absorbed, q_rope, c_kv, k_rope, sm_scale, block_h, block_n)

    partial_o = torch.empty((b, h, num_splits, d_c), dtype=torch.float32, device=q_absorbed.device)
    partial_lse = torch.empty((b, h, num_splits), dtype=torch.float32, device=q_absorbed.device)

    grid = (triton.cdiv(h, block_h), num_splits, b)
    _flash_mla_bf16_stage1_kernel[grid](
        q_absorbed, q_rope, c_kv, k_rope, partial_o, partial_lse,
        q_absorbed.stride(0), q_absorbed.stride(1), q_absorbed.stride(2),
        q_rope.stride(0), q_rope.stride(1), q_rope.stride(2),
        c_kv.stride(0), c_kv.stride(1), c_kv.stride(2),
        k_rope.stride(0), k_rope.stride(1), k_rope.stride(2),
        partial_o.stride(0), partial_o.stride(1), partial_o.stride(2), partial_o.stride(3),
        partial_lse.stride(0), partial_lse.stride(1), partial_lse.stride(2),
        SEQ_LEN=l,
        H_TOTAL=h,
        QK_SCALE_LOG2=sm_scale * LOG2E,
        NUM_SPLITS=num_splits,
        SINGLE_PASS=False,
        D_HALF=d_c // 2,
        D_ROPE=d_rope,
        BLOCK_H=block_h,
        BLOCK_N=block_n,
        num_warps=4,
        num_stages=2,
    )
    return _run_splitk_reduce(partial_o, partial_lse, out_dtype=q_absorbed.dtype)


# =============================================================================
# V4: Split-KV Absorbed Flash-MLA with Fused Online FP8 E4M3 (group=64) Dequant
# =============================================================================

@triton.jit
def _flash_mla_fp8_stage1_kernel(
    Q_ABS,            # [B, H, D_C] bf16
    Q_ROPE,           # [B, H, D_ROPE] bf16
    C_FP8,            # [B, L, D_C] float8_e4m3fn
    C_SCALES,         # [B, L, D_C // GROUP_SIZE] fp16
    K_ROPE,           # [B, L, D_ROPE] bf16
    PARTIAL_O,        # [B, H, NUM_SPLITS, D_C] fp32
    PARTIAL_LSE,      # [B, H, NUM_SPLITS] fp32
    stride_qb, stride_qh, stride_qd,
    stride_qrb, stride_qrh, stride_qrd,
    stride_cb, stride_cl, stride_cd,
    stride_sb, stride_sl, stride_sg,
    stride_krb, stride_krl, stride_krd,
    stride_pob, stride_poh, stride_pos, stride_pod,
    stride_lb, stride_lh, stride_ls,
    SEQ_LEN,
    H_TOTAL,
    QK_SCALE_LOG2,
    NUM_SPLITS: tl.constexpr,
    GROUP_SIZE: tl.constexpr,  # 64
    D_HALF: tl.constexpr,      # 256
    D_ROPE: tl.constexpr,      # 64
    BLOCK_H: tl.constexpr,     # 32
    BLOCK_N: tl.constexpr,     # 32
):
    pid_h = tl.program_id(0)
    pid_s = tl.program_id(1)
    pid_b = tl.program_id(2)

    chunk_len = tl.cdiv(SEQ_LEN, NUM_SPLITS)
    n_start = pid_s * chunk_len
    n_end = tl.minimum(n_start + chunk_len, SEQ_LEN)

    offs_h = pid_h * BLOCK_H + tl.arange(0, BLOCK_H)
    mask_h = offs_h < H_TOTAL
    offs_d = tl.arange(0, D_HALF)
    offs_r = tl.arange(0, D_ROPE)

    if n_start >= SEQ_LEN:
        lse_ptrs = PARTIAL_LSE + pid_b * stride_lb + offs_h * stride_lh + pid_s * stride_ls
        tl.store(lse_ptrs, -float("inf"), mask=mask_h)
        po_base = PARTIAL_O + pid_b * stride_pob + offs_h[:, None] * stride_poh + pid_s * stride_pos
        tl.store(po_base + offs_d[None, :] * stride_pod, 0.0, mask=mask_h[:, None])
        tl.store(po_base + (D_HALF + offs_d[None, :]) * stride_pod, 0.0, mask=mask_h[:, None])
        return

    q_base = Q_ABS + pid_b * stride_qb + offs_h[:, None] * stride_qh
    q_lo = tl.load(q_base + offs_d[None, :] * stride_qd, mask=mask_h[:, None], other=0.0)
    q_hi = tl.load(q_base + (D_HALF + offs_d[None, :]) * stride_qd, mask=mask_h[:, None], other=0.0)
    qr_ptrs = Q_ROPE + pid_b * stride_qrb + offs_h[:, None] * stride_qrh + offs_r[None, :] * stride_qrd
    q_r = tl.load(qr_ptrs, mask=mask_h[:, None], other=0.0)

    offs_g4 = tl.arange(0, 4)

    m_i = tl.full([BLOCK_H], -float("inf"), dtype=tl.float32)
    l_i = tl.zeros([BLOCK_H], dtype=tl.float32)
    acc_lo = tl.zeros([BLOCK_H, D_HALF], dtype=tl.float32)
    acc_hi = tl.zeros([BLOCK_H, D_HALF], dtype=tl.float32)

    c_base_b = C_FP8 + pid_b * stride_cb
    s_base_b = C_SCALES + pid_b * stride_sb
    kr_base_b = K_ROPE + pid_b * stride_krb

    for start_n in range(n_start, n_end, BLOCK_N):
        offs_n = start_n + tl.arange(0, BLOCK_N)
        mask_n = offs_n < n_end

        # Load FP8 compressed KV tile (2x smaller GDDR7 footprint!) + compact [BLOCK_N, 4] scales
        c_lo_fp8 = tl.load(
            c_base_b + offs_n[:, None] * stride_cl + offs_d[None, :] * stride_cd,
            mask=mask_n[:, None],
            other=0.0,
        )
        c_hi_fp8 = tl.load(
            c_base_b + offs_n[:, None] * stride_cl + (D_HALF + offs_d[None, :]) * stride_cd,
            mask=mask_n[:, None],
            other=0.0,
        )
        s_lo4 = tl.load(
            s_base_b + offs_n[:, None] * stride_sl + offs_g4[None, :] * stride_sg,
            mask=mask_n[:, None],
            other=0.0,
        ).to(tl.bfloat16)
        s_hi4 = tl.load(
            s_base_b + offs_n[:, None] * stride_sl + (4 + offs_g4[None, :]) * stride_sg,
            mask=mask_n[:, None],
            other=0.0,
        ).to(tl.bfloat16)

        # Online register-level dequantization to BF16
        c_lo = tl.reshape(tl.reshape(c_lo_fp8.to(tl.bfloat16), (BLOCK_N, 4, GROUP_SIZE)) * tl.reshape(s_lo4, (BLOCK_N, 4, 1)), (BLOCK_N, D_HALF))
        c_hi = tl.reshape(tl.reshape(c_hi_fp8.to(tl.bfloat16), (BLOCK_N, 4, GROUP_SIZE)) * tl.reshape(s_hi4, (BLOCK_N, 4, 1)), (BLOCK_N, D_HALF))

        k_r = tl.load(
            kr_base_b + offs_n[:, None] * stride_krl + offs_r[None, :] * stride_krd,
            mask=mask_n[:, None],
            other=0.0,
        )

        scores = tl.dot(q_lo, tl.trans(c_lo))
        scores += tl.dot(q_hi, tl.trans(c_hi))
        scores += tl.dot(q_r, tl.trans(k_r))
        scores = scores * QK_SCALE_LOG2
        scores = tl.where(mask_n[None, :], scores, -float("inf"))

        m_ij = tl.max(scores, axis=1)
        m_new = tl.maximum(m_i, m_ij)
        alpha = tl.math.exp2(m_i - m_new)
        p = tl.math.exp2(scores - m_new[:, None])

        l_i = l_i * alpha + tl.sum(p, axis=1)
        p_bf16 = p.to(tl.bfloat16)
        acc_lo = acc_lo * alpha[:, None] + tl.dot(p_bf16, c_lo)
        acc_hi = acc_hi * alpha[:, None] + tl.dot(p_bf16, c_hi)
        m_i = m_new

    inv_l = 1.0 / tl.maximum(l_i, 1e-30)
    o_lo = acc_lo * inv_l[:, None]
    o_hi = acc_hi * inv_l[:, None]
    lse = m_i + tl.math.log2(tl.maximum(l_i, 1e-30))

    lse_ptrs = PARTIAL_LSE + pid_b * stride_lb + offs_h * stride_lh + pid_s * stride_ls
    tl.store(lse_ptrs, lse, mask=mask_h)
    po_base = PARTIAL_O + pid_b * stride_pob + offs_h[:, None] * stride_poh + pid_s * stride_pos
    tl.store(po_base + offs_d[None, :] * stride_pod, o_lo, mask=mask_h[:, None])
    tl.store(po_base + (D_HALF + offs_d[None, :]) * stride_pod, o_hi, mask=mask_h[:, None])


def flash_mla_splitk_fp8(
    q_absorbed: torch.Tensor,
    q_rope: torch.Tensor,
    c_fp8: torch.Tensor,
    c_scales: torch.Tensor,
    k_rope: torch.Tensor,
    sm_scale: float,
    group_size: int = 64,
    num_splits: int | None = None,
    block_h: int = 32,
    block_n: int = 32,
) -> torch.Tensor:
    """V4: Split-KV Absorbed Flash-MLA with Fused Online FP8 E4M3 KV Dequantization."""
    b, h, d_c = q_absorbed.shape
    l = c_fp8.shape[1]
    d_rope = q_rope.shape[-1]
    if num_splits is None:
        num_splits = select_num_splits(b, h, l, block_h=block_h)

    partial_o = torch.empty((b, h, num_splits, d_c), dtype=torch.float32, device=q_absorbed.device)
    partial_lse = torch.empty((b, h, num_splits), dtype=torch.float32, device=q_absorbed.device)

    grid = (triton.cdiv(h, block_h), num_splits, b)
    _flash_mla_fp8_stage1_kernel[grid](
        q_absorbed, q_rope, c_fp8, c_scales, k_rope, partial_o, partial_lse,
        q_absorbed.stride(0), q_absorbed.stride(1), q_absorbed.stride(2),
        q_rope.stride(0), q_rope.stride(1), q_rope.stride(2),
        c_fp8.stride(0), c_fp8.stride(1), c_fp8.stride(2),
        c_scales.stride(0), c_scales.stride(1), c_scales.stride(2),
        k_rope.stride(0), k_rope.stride(1), k_rope.stride(2),
        partial_o.stride(0), partial_o.stride(1), partial_o.stride(2), partial_o.stride(3),
        partial_lse.stride(0), partial_lse.stride(1), partial_lse.stride(2),
        SEQ_LEN=l,
        H_TOTAL=h,
        QK_SCALE_LOG2=sm_scale * LOG2E,
        NUM_SPLITS=num_splits,
        GROUP_SIZE=group_size,
        D_HALF=d_c // 2,
        D_ROPE=d_rope,
        BLOCK_H=block_h,
        BLOCK_N=block_n,
        num_warps=4,
        num_stages=2,
    )
    return _run_splitk_reduce(partial_o, partial_lse, out_dtype=q_absorbed.dtype)


# =============================================================================
# V4b: Blackwell Native FP8 Tensor-Core Split-KV Flash-MLA (Scale-Factored MMA!)
# Factors per-token c_kv scale & per-head q_abs scale OUTSIDE tl.dot so BOTH
# QK^T and PV execute natively on Blackwell sm_120 FP8 Tensor Cores (99.15 TFLOPS)
# with ZERO per-element FP8->FP32->BF16 dequantization overhead!
# =============================================================================

@triton.jit
def _flash_mla_fp8_tc_stage1_kernel(
    Q_FP8,            # [B, H, D_C] float8_e4m3fn
    Q_SCALE,          # [B, H] fp32
    Q_ROPE,           # [B, H, D_ROPE] bf16
    C_FP8,            # [B, L, D_C] float8_e4m3fn
    C_SCALE,          # [B, L] fp32
    K_ROPE,           # [B, L, D_ROPE] bf16 (lossless!)
    PARTIAL_O,        # [B, H, NUM_SPLITS, D_C] fp32
    PARTIAL_LSE,      # [B, H, NUM_SPLITS] fp32
    stride_qb, stride_qh, stride_qd,
    stride_qsb, stride_qsh,
    stride_qrb, stride_qrh, stride_qrd,
    stride_cb, stride_cl, stride_cd,
    stride_csb, stride_csl,
    stride_krb, stride_krl, stride_krd,
    stride_pob, stride_poh, stride_pos, stride_pod,
    stride_lb, stride_lh, stride_ls,
    SEQ_LEN,
    H_TOTAL,
    QK_SCALE_LOG2,
    NUM_SPLITS: tl.constexpr,
    D_HALF: tl.constexpr,      # 256
    D_ROPE: tl.constexpr,      # 64
    BLOCK_H: tl.constexpr,     # 32 or 64
    BLOCK_N: tl.constexpr,     # 32 or 64
):
    pid_h = tl.program_id(0)
    pid_s = tl.program_id(1)
    pid_b = tl.program_id(2)

    chunk_len = tl.cdiv(SEQ_LEN, NUM_SPLITS)
    n_start = pid_s * chunk_len
    n_end = tl.minimum(n_start + chunk_len, SEQ_LEN)

    offs_h = pid_h * BLOCK_H + tl.arange(0, BLOCK_H)
    mask_h = offs_h < H_TOTAL
    offs_d = tl.arange(0, D_HALF)
    offs_r = tl.arange(0, D_ROPE)

    if n_start >= SEQ_LEN:
        lse_ptrs = PARTIAL_LSE + pid_b * stride_lb + offs_h * stride_lh + pid_s * stride_ls
        tl.store(lse_ptrs, -float("inf"), mask=mask_h)
        po_base = PARTIAL_O + pid_b * stride_pob + offs_h[:, None] * stride_poh + pid_s * stride_pos
        tl.store(po_base + offs_d[None, :] * stride_pod, 0.0, mask=mask_h[:, None])
        tl.store(po_base + (D_HALF + offs_d[None, :]) * stride_pod, 0.0, mask=mask_h[:, None])
        return

    q_base = Q_FP8 + pid_b * stride_qb + offs_h[:, None] * stride_qh
    q_lo = tl.load(q_base + offs_d[None, :] * stride_qd, mask=mask_h[:, None], other=0.0)
    q_hi = tl.load(q_base + (D_HALF + offs_d[None, :]) * stride_qd, mask=mask_h[:, None], other=0.0)
    qs = tl.load(Q_SCALE + pid_b * stride_qsb + offs_h * stride_qsh, mask=mask_h, other=0.0)
    qr_ptrs = Q_ROPE + pid_b * stride_qrb + offs_h[:, None] * stride_qrh + offs_r[None, :] * stride_qrd
    q_r = tl.load(qr_ptrs, mask=mask_h[:, None], other=0.0)

    m_i = tl.full([BLOCK_H], -float("inf"), dtype=tl.float32)
    l_i = tl.zeros([BLOCK_H], dtype=tl.float32)
    acc_lo = tl.zeros([BLOCK_H, D_HALF], dtype=tl.float32)
    acc_hi = tl.zeros([BLOCK_H, D_HALF], dtype=tl.float32)

    c_base_b = C_FP8 + pid_b * stride_cb
    cs_base_b = C_SCALE + pid_b * stride_csb
    kr_base_b = K_ROPE + pid_b * stride_krb

    for start_n in range(n_start, n_end, BLOCK_N):
        offs_n = start_n + tl.arange(0, BLOCK_N)
        mask_n = offs_n < n_end

        # Load pure FP8 latent tiles (1 byte/elem!) + 1 scalar scale per token
        c_lo = tl.load(c_base_b + offs_n[:, None] * stride_cl + offs_d[None, :] * stride_cd, mask=mask_n[:, None], other=0.0)
        c_hi = tl.load(c_base_b + offs_n[:, None] * stride_cl + (D_HALF + offs_d[None, :]) * stride_cd, mask=mask_n[:, None], other=0.0)
        cs = tl.load(cs_base_b + offs_n * stride_csl, mask=mask_n, other=0.0)
        k_r = tl.load(kr_base_b + offs_n[:, None] * stride_krl + offs_r[None, :] * stride_krd, mask=mask_n[:, None], other=0.0)

        # Native FP8xFP8 Tensor-Core QK^T! Scale applied ONLY on tiny [BLOCK_H, BLOCK_N] scores!
        scores_nope = tl.dot(q_lo, tl.trans(c_lo))
        scores_nope += tl.dot(q_hi, tl.trans(c_hi))
        scores_nope = scores_nope * (qs[:, None] * cs[None, :])

        # Lossless BF16 RoPE QK^T
        scores_rope = tl.dot(q_r, tl.trans(k_r))
        scores = (scores_nope + scores_rope) * QK_SCALE_LOG2
        scores = tl.where(mask_n[None, :], scores, -float("inf"))

        m_ij = tl.max(scores, axis=1)
        m_new = tl.maximum(m_i, m_ij)
        alpha = tl.math.exp2(m_i - m_new)
        p = tl.math.exp2(scores - m_new[:, None])

        l_i = l_i * alpha + tl.sum(p, axis=1)

        # Scale-factored Native FP8xFP8 Tensor-Core PV!
        # Absorb per-token c_scale into p_scaled = p * cs, dynamically scale per-row to E4M3
        p_scaled = p * cs[None, :]
        p_amax = tl.max(p_scaled, axis=1)
        p_scale = tl.maximum(p_amax / 448.0, 1e-12)
        p_fp8 = (p_scaled / p_scale[:, None]).to(tl.float8e4nv)

        acc_lo = acc_lo * alpha[:, None] + tl.dot(p_fp8, c_lo) * p_scale[:, None]
        acc_hi = acc_hi * alpha[:, None] + tl.dot(p_fp8, c_hi) * p_scale[:, None]
        m_i = m_new

    inv_l = 1.0 / tl.maximum(l_i, 1e-30)
    o_lo = acc_lo * inv_l[:, None]
    o_hi = acc_hi * inv_l[:, None]
    lse = m_i + tl.math.log2(tl.maximum(l_i, 1e-30))

    lse_ptrs = PARTIAL_LSE + pid_b * stride_lb + offs_h * stride_lh + pid_s * stride_ls
    tl.store(lse_ptrs, lse, mask=mask_h)
    po_base = PARTIAL_O + pid_b * stride_pob + offs_h[:, None] * stride_poh + pid_s * stride_pos
    tl.store(po_base + offs_d[None, :] * stride_pod, o_lo, mask=mask_h[:, None])
    tl.store(po_base + (D_HALF + offs_d[None, :]) * stride_pod, o_hi, mask=mask_h[:, None])


def flash_mla_splitk_fp8_tc(
    q_absorbed: torch.Tensor,
    q_rope: torch.Tensor,
    c_fp8: torch.Tensor,
    c_scales: torch.Tensor,
    k_rope: torch.Tensor,
    sm_scale: float,
    num_splits: int | None = None,
    block_h: int = 32,
    block_n: int = 32,
) -> torch.Tensor:
    """V4b: Blackwell Native FP8 Tensor-Core Split-KV Flash-MLA (per-token scale factored outside MMA)."""
    b, h, d_c = q_absorbed.shape
    l = c_fp8.shape[1]
    d_rope = q_rope.shape[-1]
    if num_splits is None:
        num_splits = select_num_splits(b, h, l, block_h=block_h)

    # Tiny O(B*H*D_C) per-head quantization of query (microsecond cost)
    qf = q_absorbed.float()
    q_scale = (qf.abs().amax(dim=-1) / 448.0).clamp(min=1e-7).contiguous()
    q_fp8 = (qf / q_scale.unsqueeze(-1)).clamp(-448.0, 448.0).to(torch.float8_e4m3fn).contiguous()

    partial_o = torch.empty((b, h, num_splits, d_c), dtype=torch.float32, device=q_absorbed.device)
    partial_lse = torch.empty((b, h, num_splits), dtype=torch.float32, device=q_absorbed.device)

    grid = (triton.cdiv(h, block_h), num_splits, b)
    _flash_mla_fp8_tc_stage1_kernel[grid](
        q_fp8, q_scale, q_rope, c_fp8, c_scales, k_rope, partial_o, partial_lse,
        q_fp8.stride(0), q_fp8.stride(1), q_fp8.stride(2),
        q_scale.stride(0), q_scale.stride(1),
        q_rope.stride(0), q_rope.stride(1), q_rope.stride(2),
        c_fp8.stride(0), c_fp8.stride(1), c_fp8.stride(2),
        c_scales.stride(0), c_scales.stride(1),
        k_rope.stride(0), k_rope.stride(1), k_rope.stride(2),
        partial_o.stride(0), partial_o.stride(1), partial_o.stride(2), partial_o.stride(3),
        partial_lse.stride(0), partial_lse.stride(1), partial_lse.stride(2),
        SEQ_LEN=l,
        H_TOTAL=h,
        QK_SCALE_LOG2=sm_scale * LOG2E,
        NUM_SPLITS=num_splits,
        D_HALF=d_c // 2,
        D_ROPE=d_rope,
        BLOCK_H=block_h,
        BLOCK_N=block_n,
        num_warps=4,
        num_stages=2,
    )
    return _run_splitk_reduce(partial_o, partial_lse, out_dtype=q_absorbed.dtype)


# =============================================================================
# V5: Split-KV Absorbed Flash-MLA with Fused Online Bit-Packed INT4 (group=64)
# =============================================================================

@triton.jit
def _flash_mla_int4_stage1_kernel(
    Q_ABS,            # [B, H, D_C] bf16
    Q_ROPE,           # [B, H, D_ROPE] bf16
    C_PACKED,         # [B, L, D_HALF] uint8 (lo nibble = 0..255, hi nibble = 256..511)
    C_SCALES,         # [B, L, D_C // GROUP_SIZE] fp16
    C_ZEROS,          # [B, L, D_C // GROUP_SIZE] fp16
    K_ROPE,           # [B, L, D_ROPE] bf16 (lossless!)
    PARTIAL_O,        # [B, H, NUM_SPLITS, D_C] fp32
    PARTIAL_LSE,      # [B, H, NUM_SPLITS] fp32
    stride_qb, stride_qh, stride_qd,
    stride_qrb, stride_qrh, stride_qrd,
    stride_cb, stride_cl, stride_cd,
    stride_sb, stride_sl, stride_sg,
    stride_zb, stride_zl, stride_zg,
    stride_krb, stride_krl, stride_krd,
    stride_pob, stride_poh, stride_pos, stride_pod,
    stride_lb, stride_lh, stride_ls,
    SEQ_LEN,
    H_TOTAL,
    QK_SCALE_LOG2,
    NUM_SPLITS: tl.constexpr,
    GROUP_SIZE: tl.constexpr,  # 64
    D_HALF: tl.constexpr,      # 256
    D_ROPE: tl.constexpr,      # 64
    BLOCK_H: tl.constexpr,     # 32
    BLOCK_N: tl.constexpr,     # 32
):
    pid_h = tl.program_id(0)
    pid_s = tl.program_id(1)
    pid_b = tl.program_id(2)

    chunk_len = tl.cdiv(SEQ_LEN, NUM_SPLITS)
    n_start = pid_s * chunk_len
    n_end = tl.minimum(n_start + chunk_len, SEQ_LEN)

    offs_h = pid_h * BLOCK_H + tl.arange(0, BLOCK_H)
    mask_h = offs_h < H_TOTAL
    offs_d = tl.arange(0, D_HALF)
    offs_r = tl.arange(0, D_ROPE)

    if n_start >= SEQ_LEN:
        lse_ptrs = PARTIAL_LSE + pid_b * stride_lb + offs_h * stride_lh + pid_s * stride_ls
        tl.store(lse_ptrs, -float("inf"), mask=mask_h)
        po_base = PARTIAL_O + pid_b * stride_pob + offs_h[:, None] * stride_poh + pid_s * stride_pos
        tl.store(po_base + offs_d[None, :] * stride_pod, 0.0, mask=mask_h[:, None])
        tl.store(po_base + (D_HALF + offs_d[None, :]) * stride_pod, 0.0, mask=mask_h[:, None])
        return

    q_base = Q_ABS + pid_b * stride_qb + offs_h[:, None] * stride_qh
    q_lo = tl.load(q_base + offs_d[None, :] * stride_qd, mask=mask_h[:, None], other=0.0)
    q_hi = tl.load(q_base + (D_HALF + offs_d[None, :]) * stride_qd, mask=mask_h[:, None], other=0.0)
    qr_ptrs = Q_ROPE + pid_b * stride_qrb + offs_h[:, None] * stride_qrh + offs_r[None, :] * stride_qrd
    q_r = tl.load(qr_ptrs, mask=mask_h[:, None], other=0.0)

    offs_g4 = tl.arange(0, 4)

    m_i = tl.full([BLOCK_H], -float("inf"), dtype=tl.float32)
    l_i = tl.zeros([BLOCK_H], dtype=tl.float32)
    acc_lo = tl.zeros([BLOCK_H, D_HALF], dtype=tl.float32)
    acc_hi = tl.zeros([BLOCK_H, D_HALF], dtype=tl.float32)

    c_base_b = C_PACKED + pid_b * stride_cb
    s_base_b = C_SCALES + pid_b * stride_sb
    z_base_b = C_ZEROS + pid_b * stride_zb
    kr_base_b = K_ROPE + pid_b * stride_krb

    for start_n in range(n_start, n_end, BLOCK_N):
        offs_n = start_n + tl.arange(0, BLOCK_N)
        mask_n = offs_n < n_end

        # ONE coalesced [BLOCK_N, 256] uint8 load (4x smaller than BF16 c_kv!)
        packed = tl.load(
            c_base_b + offs_n[:, None] * stride_cl + offs_d[None, :] * stride_cd,
            mask=mask_n[:, None],
            other=0,
        )
        # Load only [BLOCK_N, 4] compact group scales/zeros (64x fewer L1 loads!)
        s_lo4 = tl.load(s_base_b + offs_n[:, None] * stride_sl + offs_g4[None, :] * stride_sg, mask=mask_n[:, None], other=0.0).to(tl.bfloat16)
        z_lo4 = tl.load(z_base_b + offs_n[:, None] * stride_zl + offs_g4[None, :] * stride_zg, mask=mask_n[:, None], other=0.0).to(tl.bfloat16)
        s_hi4 = tl.load(s_base_b + offs_n[:, None] * stride_sl + (4 + offs_g4[None, :]) * stride_sg, mask=mask_n[:, None], other=0.0).to(tl.bfloat16)
        z_hi4 = tl.load(z_base_b + offs_n[:, None] * stride_zl + (4 + offs_g4[None, :]) * stride_zg, mask=mask_n[:, None], other=0.0).to(tl.bfloat16)

        # Register-level bitwise unpack + broadcast group affine dequant in native BF16 FMA
        u_lo = tl.reshape((packed & 0x0F).to(tl.bfloat16), (BLOCK_N, 4, GROUP_SIZE))
        u_hi = tl.reshape(((packed >> 4) & 0x0F).to(tl.bfloat16), (BLOCK_N, 4, GROUP_SIZE))
        c_lo = tl.reshape(u_lo * tl.reshape(s_lo4, (BLOCK_N, 4, 1)) + tl.reshape(z_lo4, (BLOCK_N, 4, 1)), (BLOCK_N, D_HALF))
        c_hi = tl.reshape(u_hi * tl.reshape(s_hi4, (BLOCK_N, 4, 1)) + tl.reshape(z_hi4, (BLOCK_N, 4, 1)), (BLOCK_N, D_HALF))

        k_r = tl.load(
            kr_base_b + offs_n[:, None] * stride_krl + offs_r[None, :] * stride_krd,
            mask=mask_n[:, None],
            other=0.0,
        )

        scores = tl.dot(q_lo, tl.trans(c_lo))
        scores += tl.dot(q_hi, tl.trans(c_hi))
        scores += tl.dot(q_r, tl.trans(k_r))
        scores = scores * QK_SCALE_LOG2
        scores = tl.where(mask_n[None, :], scores, -float("inf"))

        m_ij = tl.max(scores, axis=1)
        m_new = tl.maximum(m_i, m_ij)
        alpha = tl.math.exp2(m_i - m_new)
        p = tl.math.exp2(scores - m_new[:, None])

        l_i = l_i * alpha + tl.sum(p, axis=1)
        p_bf16 = p.to(tl.bfloat16)
        acc_lo = acc_lo * alpha[:, None] + tl.dot(p_bf16, c_lo)
        acc_hi = acc_hi * alpha[:, None] + tl.dot(p_bf16, c_hi)
        m_i = m_new

    inv_l = 1.0 / tl.maximum(l_i, 1e-30)
    o_lo = acc_lo * inv_l[:, None]
    o_hi = acc_hi * inv_l[:, None]
    lse = m_i + tl.math.log2(tl.maximum(l_i, 1e-30))

    lse_ptrs = PARTIAL_LSE + pid_b * stride_lb + offs_h * stride_lh + pid_s * stride_ls
    tl.store(lse_ptrs, lse, mask=mask_h)
    po_base = PARTIAL_O + pid_b * stride_pob + offs_h[:, None] * stride_poh + pid_s * stride_pos
    tl.store(po_base + offs_d[None, :] * stride_pod, o_lo, mask=mask_h[:, None])
    tl.store(po_base + (D_HALF + offs_d[None, :]) * stride_pod, o_hi, mask=mask_h[:, None])


def flash_mla_splitk_int4(
    q_absorbed: torch.Tensor,
    q_rope: torch.Tensor,
    c_packed: torch.Tensor,
    c_scales: torch.Tensor,
    c_zeros: torch.Tensor,
    k_rope: torch.Tensor,
    sm_scale: float,
    group_size: int = 64,
    num_splits: int | None = None,
    block_h: int = 32,
    block_n: int = 32,
) -> torch.Tensor:
    """V5: Split-KV Absorbed Flash-MLA with Fused Online Bit-Packed INT4 KV Dequantization."""
    b, h, d_c = q_absorbed.shape
    l = c_packed.shape[1]
    d_rope = q_rope.shape[-1]
    if num_splits is None:
        num_splits = select_num_splits(b, h, l, block_h=block_h)

    partial_o = torch.empty((b, h, num_splits, d_c), dtype=torch.float32, device=q_absorbed.device)
    partial_lse = torch.empty((b, h, num_splits), dtype=torch.float32, device=q_absorbed.device)

    grid = (triton.cdiv(h, block_h), num_splits, b)
    _flash_mla_int4_stage1_kernel[grid](
        q_absorbed, q_rope, c_packed, c_scales, c_zeros, k_rope, partial_o, partial_lse,
        q_absorbed.stride(0), q_absorbed.stride(1), q_absorbed.stride(2),
        q_rope.stride(0), q_rope.stride(1), q_rope.stride(2),
        c_packed.stride(0), c_packed.stride(1), c_packed.stride(2),
        c_scales.stride(0), c_scales.stride(1), c_scales.stride(2),
        c_zeros.stride(0), c_zeros.stride(1), c_zeros.stride(2),
        k_rope.stride(0), k_rope.stride(1), k_rope.stride(2),
        partial_o.stride(0), partial_o.stride(1), partial_o.stride(2), partial_o.stride(3),
        partial_lse.stride(0), partial_lse.stride(1), partial_lse.stride(2),
        SEQ_LEN=l,
        H_TOTAL=h,
        QK_SCALE_LOG2=sm_scale * LOG2E,
        NUM_SPLITS=num_splits,
        GROUP_SIZE=group_size,
        D_HALF=d_c // 2,
        D_ROPE=d_rope,
        BLOCK_H=block_h,
        BLOCK_N=block_n,
        num_warps=4,
        num_stages=2,
    )
    return _run_splitk_reduce(partial_o, partial_lse, out_dtype=q_absorbed.dtype)
