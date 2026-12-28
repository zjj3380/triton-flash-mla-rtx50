"""Generate 5 Publication-Grade 300 DPI Figures for DeepSeek MLA on RTX 5060 Ti (sm_120).

Reads verified JSON telemetry from results/ and renders:
  fig1_mla_architecture_and_kv_compression.png
  fig2_rtx5060ti_roofline_analysis.png
  fig3_splitk_occupancy_and_tile_ablation.png
  fig4_context_scaling_1k_to_128k.png
  fig5_precision_traps_audit.png
"""

from __future__ import annotations

import json
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch

ROOT = Path(__file__).resolve().parents[1]
RES_DIR = ROOT / "results"
FIG_DIR = ROOT / "figures"
FIG_DIR.mkdir(parents=True, exist_ok=True)

# Clean publication styling with crisp Chinese + English font fallback on Windows
plt.rcParams.update({
    "font.sans-serif": ["Microsoft YaHei", "SimHei", "DejaVu Sans"],
    "axes.unicode_minus": False,
    "figure.dpi": 300,
    "savefig.dpi": 300,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.grid": True,
    "grid.alpha": 0.25,
    "grid.linestyle": "--",
    "font.size": 10.5,
    "axes.titlesize": 12,
    "axes.titleweight": "bold",
    "axes.labelsize": 10.5,
    "legend.fontsize": 9.0,
})

# Colorblind-safe Okabe-Ito / Nature palette
C_NAVY = "#1B365D"
C_BLUE = "#0072B2"
C_TEAL = "#009E73"
C_ORANGE = "#E69F00"
C_VERM = "#D55E00"
C_PURPLE = "#7B3294"
C_RED = "#C0392B"
C_GRAY = "#6C7A89"
C_LIGHT = "#F4F6F9"


def load_data():
    hw = json.loads((RES_DIR / "hardware_roofline.json").read_text(encoding="utf-8"))
    sc = json.loads((RES_DIR / "mla_scaling_bench.json").read_text(encoding="utf-8"))
    pr = json.loads((RES_DIR / "precision_traps.json").read_text(encoding="utf-8"))
    return hw, sc, pr


def _box(ax, x, y, w, h, title, subtitle="", fc="#FFFFFF", ec=C_NAVY, title_color=C_NAVY, lw=1.4, fontsize=9.2):
    p = FancyBboxPatch(
        (x, y), w, h,
        boxstyle="round,pad=0.015,rounding_size=0.025",
        facecolor=fc, edgecolor=ec, linewidth=lw, zorder=3,
    )
    ax.add_patch(p)
    if subtitle:
        ax.text(x + w / 2, y + h * 0.65, title, ha="center", va="center",
                fontsize=fontsize, fontweight="bold", color=title_color, zorder=4)
        ax.text(x + w / 2, y + h * 0.28, subtitle, ha="center", va="center",
                fontsize=fontsize - 1.3, color="#333333", zorder=4)
    else:
        ax.text(x + w / 2, y + h / 2, title, ha="center", va="center",
                fontsize=fontsize, fontweight="bold", color=title_color, zorder=4)


def _arrow(ax, x1, y1, x2, y2, color=C_NAVY, lw=1.5, rad=0.0):
    arr = FancyArrowPatch(
        (x1, y1), (x2, y2),
        arrowstyle="-|>,head_length=5.5,head_width=3.2",
        connectionstyle=f"arc3,rad={rad}",
        color=color, linewidth=lw, zorder=5,
    )
    ax.add_patch(arr)


def plot_fig1(sc):
    """Fig 1: Hero Architecture Schematic + 61-Layer DeepSeek-V3 128K KV-Cache Compression."""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14.6, 5.6), gridspec_kw={"width_ratios": [1.38, 1.0]})

    # --- Panel (a): Vector Architecture Schematic ---
    ax1.set_xlim(-0.02, 1.02)
    ax1.set_ylim(0, 1.0)
    ax1.axis("off")
    ax1.set_title("(a) DeepSeek MLA 矩阵吸收 + Blackwell Split-KV 融合算子数据流", pad=10, loc="left")

    # Background container for SRAM Fused Kernel
    sram_bg = FancyBboxPatch(
        (0.26, 0.14), 0.48, 0.72,
        boxstyle="round,pad=0.015,rounding_size=0.03",
        facecolor="#EEF5FC", edgecolor=C_BLUE, linewidth=1.6, linestyle="--", zorder=1,
    )
    ax1.add_patch(sram_bg)
    ax1.text(0.50, 0.835, "Stage-1 Triton Fused Kernel (On-Chip SRAM / 36 SMs x 2 Waves)",
             ha="center", va="center", fontsize=8.8, fontweight="bold", color=C_BLUE, zorder=2)

    # Left column: Inputs
    _box(ax1, 0.01, 0.67, 0.20, 0.16, "Query 权重吸收", r"$\tilde{Q}=Q_{\mathrm{nope}}W_{UK}$" + "\n[B, 128, 512]", fc="#FFF8EB", ec=C_ORANGE, title_color="#9A5B00", fontsize=8.6)
    _box(ax1, 0.01, 0.43, 0.20, 0.17, "压缩潜在 KV Cache", r"$c_{KV}$ [B, L, 512]" + "\nBF16 / FP8 / INT4", fc="#EAF7F0", ec=C_TEAL, title_color="#00664B", fontsize=8.6)
    _box(ax1, 0.01, 0.19, 0.20, 0.16, "解耦共享 RoPE 键", r"$k_{\mathrm{rope}}$ [B, L, 64]" + "\n严格保持 BF16 无损", fc="#FBECEC", ec=C_RED, title_color=C_RED, fontsize=8.6)

    # Inside SRAM: Single-Read + Dual Matmul + Online Softmax
    _box(ax1, 0.29, 0.56, 0.42, 0.20, "单次 GDDR7 加载 + 寄存器复用 (256+256 分块)",
         "FP8 原生 Tensor Core MMA (Scale 外提) 或 INT4 位解包\n" + r"$S = (\tilde{Q} c_{KV}^T + Q_{\mathrm{rope}} k_{\mathrm{rope}}^T)/\sqrt{d}$",
         fc="#FFFFFF", ec=C_BLUE, title_color=C_NAVY, fontsize=8.5)
    _box(ax1, 0.29, 0.35, 0.42, 0.15, "FP32 在线 Softmax (防 128K 精度漂移)",
         r"$m_i, l_i$ 严格 FP32 维护 + 动态 E4M3 缩放 $P_{\mathrm{fp8}}$",
         fc="#FFFFFF", ec=C_PURPLE, title_color=C_PURPLE, fontsize=8.5)
    _box(ax1, 0.29, 0.17, 0.42, 0.13, "同一份 SRAM 潜在块 $c_{KV}$ 复用计算 PV",
         r"$O_{\mathrm{partial}} \leftarrow \alpha O + P \cdot c_{KV}$ (零二次 HBM 读)",
         fc="#FFFFFF", ec=C_TEAL, title_color="#00664B", fontsize=8.5)

    # Right column: Stage-2 Reduce + UV Projection
    _box(ax1, 0.78, 0.52, 0.21, 0.22, "Stage-2 LSE 归约", "跨 S=18 分区精确合并\nLog-Sum-Exp 重加权\n[B, 128, 512]", fc="#F3ECF9", ec=C_PURPLE, title_color=C_PURPLE, fontsize=8.5)
    _box(ax1, 0.78, 0.21, 0.21, 0.20, "输出低秩映射", r"$O = O_{\mathrm{lat}} W_{UV}$" + "\n[B, 128, 128]\n仅 O(1) 固定开销", fc="#FFF8EB", ec=C_ORANGE, title_color="#9A5B00", fontsize=8.5)

    # Arrows
    _arrow(ax1, 0.21, 0.75, 0.29, 0.69, C_ORANGE)
    _arrow(ax1, 0.21, 0.52, 0.29, 0.63, C_TEAL)
    _arrow(ax1, 0.21, 0.27, 0.29, 0.59, C_RED, rad=0.12)
    _arrow(ax1, 0.50, 0.56, 0.50, 0.50, C_NAVY)
    _arrow(ax1, 0.50, 0.35, 0.50, 0.30, C_NAVY)
    _arrow(ax1, 0.71, 0.24, 0.78, 0.58, C_PURPLE, rad=-0.12)
    _arrow(ax1, 0.885, 0.52, 0.885, 0.41, C_ORANGE)

    # Bottom callout badge
    ax1.text(0.50, 0.06, "核心洞察：矩阵吸收将解码计算访存比从 MHA 的 1.0 F/B 推高 242x 至 241.8 F/B，跨过 5060 Ti 屋脊点！",
             ha="center", va="center", fontsize=8.8, fontweight="bold", color=C_NAVY,
             bbox=dict(boxstyle="round,pad=0.35", facecolor="#FFF3CD", edgecolor=C_ORANGE, lw=1.1))

    # --- Panel (b): 61-Layer 128K KV-Cache Compression ---
    row128 = [r for r in sc["projection_61_layers"] if r["seq_len"] == 131072][0]
    labels = ["MHA-128\n(BF16)", "GQA-8\n(BF16)", "MLA-BF16\n(V3)", "MLA-FP8 TC\n(V4b)", "MLA-INT4\n(V5, G=64)"]
    vals = [
        row128["mha_bf16_gb_b1"],
        row128["gqa8_bf16_gb_b1"],
        row128["mla_bf16_gb_b1"],
        row128["mla_fp8_pt_gb_b1"],
        row128["mla_int4_g64_gb_b1"],
    ]
    ratios = ["1.0x", "16.0x", f"{row128['ratio_mla_bf16_vs_mha']:.1f}x", f"{row128['ratio_mla_fp8_pt_vs_mha']:.1f}x", f"{row128['ratio_mla_int4_vs_mha']:.1f}x"]
    colors = [C_GRAY, C_ORANGE, C_BLUE, C_TEAL, C_PURPLE]

    x = np.arange(len(labels))
    bars = ax2.bar(x, vals, width=0.58, color=colors, edgecolor="#222222", linewidth=0.8, zorder=3)
    ax2.set_yscale("log")
    ax2.set_ylim(1.0, 1500)
    ax2.axhline(16.0, color=C_RED, linestyle="--", linewidth=1.6, zorder=4)
    ax2.text(4.42, 18.2, "单卡 RTX 5060 Ti 16 GB 红线", ha="right", va="bottom",
             fontsize=8.8, fontweight="bold", color=C_RED)

    for bar, v, r in zip(bars, vals, ratios):
        ax2.text(
            bar.get_x() + bar.get_width() / 2,
            v * 1.15,
            f"{v:.2f} GB\n({r}↓)" if r != "1.0x" else f"{v:.0f} GB\n(基准)",
            ha="center", va="bottom", fontsize=8.4, fontweight="bold", color="#1A1A1A",
        )

    ax2.set_xticks(x)
    ax2.set_xticklabels(labels, fontsize=9.0)
    ax2.set_ylabel("全模型 61 层 KV-Cache 显存占用 (GB, 对数坐标)")
    ax2.set_title("(b) DeepSeek-V3 全 61 层 128K 上下文 KV 显存压缩实算 (B=1)", pad=10, loc="left")

    fig.tight_layout()
    out = FIG_DIR / "fig1_mla_architecture_and_kv_compression.png"
    fig.savefig(out, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved {out}")


def plot_fig2(hw, sc):
    """Fig 2: Empirical RTX 5060 Ti Roofline Analysis (128K B=1)."""
    fig, ax = plt.subplots(figsize=(10.8, 6.2))

    bw = hw["empirical_bw_gb_s"]         # 385.83 GB/s
    peak_bf16 = hw["empirical_bf16_tflops"]  # 48.97 TFLOPS
    peak_fp8 = hw["empirical_fp8_tflops"]    # 99.15 TFLOPS
    ridge_bf16 = hw["ridge_bf16_flops_per_byte"]  # 126.92
    ridge_fp8 = hw["ridge_fp8_flops_per_byte"]    # 256.98

    ai_grid = np.logspace(-0.2, 3.3, 400)
    roof_bf16 = np.minimum(ai_grid * bw / 1e3, peak_bf16)
    roof_fp8 = np.minimum(ai_grid * bw / 1e3, peak_fp8)

    # Shaded regions
    ax.axvspan(0.6, ridge_bf16, color="#FCEAEA", alpha=0.35, zorder=1)
    ax.axvspan(ridge_bf16, 2600, color="#EAF4FC", alpha=0.35, zorder=1)
    ax.text(2.5, 195, "显存带宽受限区 (Memory-Bound)\n传统 MHA / GQA 均困死于此",
            fontsize=9.2, fontweight="bold", color=C_RED, ha="left", va="top")
    ax.text(145, 195, "算力受限区 (Compute-Bound)\n吸收式 MLA 跨越脊点，须动用原生 FP8 Tensor Core！",
            fontsize=9.2, fontweight="bold", color=C_NAVY, ha="left", va="top")

    # Roofline curves
    ax.loglog(ai_grid, roof_fp8, color=C_TEAL, lw=2.3, linestyle="--",
              label=f"Blackwell FP8 实测屋顶 ({peak_fp8:.2f} TFLOPS, 脊点 {ridge_fp8:.1f} F/B)")
    ax.loglog(ai_grid, roof_bf16, color=C_NAVY, lw=2.6,
              label=f"BF16 稠密实测屋顶 ({peak_bf16:.2f} TFLOPS, 脊点 {ridge_bf16:.1f} F/B | 带宽 {bw:.1f} GB/s)")

    ax.axvline(ridge_bf16, color=C_NAVY, linestyle=":", lw=1.3, alpha=0.8)
    ax.axvline(ridge_fp8, color=C_TEAL, linestyle=":", lw=1.3, alpha=0.8)

    # Extract B=1, L=131072 points
    row128 = [r for r in sc["scaling_b1"] if r["seq_len"] == 131072][0]["methods"]
    pts = [
        ("Baseline_MHA128_SDPA", "MHA-128 SDPA\n(0.26 TF, 32.87ms)", C_GRAY, "s", (12, 12)),
        ("Baseline_GQA8_cuDNN9", "GQA-8 cuDNN 9\n(6.77 TF, 1.27ms, 打满 GDDR7)", C_ORANGE, "D", (12, -26)),
        ("V2_Triton_SinglePass", "V2 Triton 单通\n(3.59 TF, 4 CTA 饥饿)", C_RED, "v", (-132, -12)),
        ("V1_Absorbed_PyTorch", "V1 PyTorch 吸收\n(14.93 TF, 2次 HBM 读)", "#8E44AD", "^", (-142, -6)),
        ("V3_Triton_SplitK_BF16", "V3 Triton Split-KV BF16\n(32.60 TF, 1.12ms)", C_BLUE, "o", (-152, 12)),
        ("V4a_Triton_FP8_G64_Dequant", "V4a FP8→BF16 反量化\n(26.06 TF, 1.40ms, 算力侧负优化!)", "#D35400", "P", (-45, -52)),
        ("V4b_Triton_FP8_NativeTC", "V4b Blackwell 原生 FP8 TC\n(43.12 TF, 0.85ms ★)", C_TEAL, "*", (18, 22)),
        ("V5_Triton_SplitK_INT4", "V5 INT4 G64 位解包\n(24.95 TF, 1.46ms, 157.5×省显存)", C_PURPLE, "X", (18, -12)),
    ]

    for key, txt, col, mk, offset in pts:
        d = row128[key]
        msz = 16 if mk == "*" else 9.5
        ax.plot(d["arithmetic_intensity"], d["achieved_tflops"], marker=mk, markersize=msz,
                color=col, markeredgecolor="#111111", markeredgewidth=0.9, zorder=6)
        ax.annotate(
            txt,
            xy=(d["arithmetic_intensity"], d["achieved_tflops"]),
            xytext=offset, textcoords="offset points",
            fontsize=8.3, fontweight="bold" if key in ("V4b_Triton_FP8_NativeTC", "V3_Triton_SplitK_BF16") else "normal",
            color=col if key != C_GRAY else "#333333",
            bbox=dict(boxstyle="round,pad=0.22", facecolor="white", edgecolor=col, alpha=0.92, lw=0.9),
            arrowprops=dict(arrowstyle="->", color=col, lw=1.1),
            zorder=7,
        )

    ax.set_xlim(0.65, 2600)
    ax.set_ylim(0.15, 240)
    ax.set_xlabel("计算访存比 Arithmetic Intensity (FLOPs / Byte of KV-Cache Read)")
    ax.set_ylabel("实测持续算力吞吐 Achieved Throughput (TFLOPS)")
    ax.set_title("RTX 5060 Ti (Blackwell sm_120) 实测 Roofline 硬件天花板分析 (128K Decode, B=1, H=128)", pad=12)
    ax.legend(loc="lower right", frameon=True, facecolor="white", framealpha=0.92)

    fig.tight_layout()
    out = FIG_DIR / "fig2_rtx5060ti_roofline_analysis.png"
    fig.savefig(out, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved {out}")


def plot_fig3(sc):
    """Fig 3: Split-KV Wave Quantization & Shared-Memory Tile Ablation."""
    ab = sc["ablation_tile_and_splitk"]
    sw = ab["split_sweep"]
    ts = ab["tile_sweep"]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14.0, 5.2), gridspec_kw={"width_ratios": [1.35, 1.0]})

    # --- Panel (a): Split-KV Sweep ---
    splits = [r["num_splits"] for r in sw]
    bf16_tf = [r["bf16_tflops"] for r in sw]
    fp8_tf = [r["fp8_tc_tflops"] for r in sw]
    i4_tf = [r["int4_tflops"] for r in sw]

    ax1.plot(splits, fp8_tf, marker="*", markersize=10, lw=2.3, color=C_TEAL, label="V4b 原生 FP8 TC (峰值 37.51 TF @ S=18)")
    ax1.plot(splits, bf16_tf, marker="o", markersize=6.5, lw=2.1, color=C_BLUE, label="V3 Split-KV BF16 (峰值 28.66 TF @ S=18)")
    ax1.plot(splits, i4_tf, marker="s", markersize=6.0, lw=2.0, color=C_PURPLE, label="V5 INT4 G64 (峰值 25.54 TF @ S=18)")

    ax1.set_xscale("log", base=2)
    ax1.set_xticks([1, 2, 4, 8, 12, 18, 24, 32, 48, 64, 96, 128])
    ax1.get_xaxis().set_major_formatter(matplotlib.ticker.ScalarFormatter())
    ax1.axvline(18, color=C_TEAL, linestyle="--", lw=1.4, alpha=0.8)
    ax1.annotate("最优双波饱和点\nS=18 → 72 CTAs = 2×36 SMs\n无尾波浪费",
                 xy=(18, 37.51), xytext=(24, 36.2), fontsize=8.6, fontweight="bold", color="#00664B",
                 bbox=dict(boxstyle="round,pad=0.25", facecolor="#EAF7F0", edgecolor=C_TEAL),
                 arrowprops=dict(arrowstyle="->", color=C_TEAL, lw=1.2))
    ax1.annotate("S=1: 仅 4 CTAs\n88.9% SM 闲置!",
                 xy=(1, 3.81), xytext=(1.4, 10.5), fontsize=8.6, fontweight="bold", color=C_RED,
                 bbox=dict(boxstyle="round,pad=0.25", facecolor="#FCEAEA", edgecolor=C_RED),
                 arrowprops=dict(arrowstyle="->", color=C_RED, lw=1.2))
    ax1.annotate("S=12 (48 CTAs)\n波量化抖动 (1.33 Waves)",
                 xy=(12, 21.79), xytext=(2.8, 31.8), fontsize=8.2, color=C_VERM,
                 bbox=dict(boxstyle="round,pad=0.2", facecolor="#FFF8EB", edgecolor=C_VERM, lw=0.8),
                 arrowprops=dict(arrowstyle="->", color=C_VERM, lw=1.1))

    ax1.set_xlabel("Split-KV 分区数 num_splits (总 CTA 数 = 4 × num_splits, 对数坐标)")
    ax1.set_ylabel("实测算力吞吐 (TFLOPS)")
    ax1.set_ylim(0, 44)
    ax1.set_title("(a) 36-SM 占用率与波量化 (Wave Quantization) 实测 (B=1, L=32K)", loc="left")
    ax1.legend(loc="lower right", frameon=True, facecolor="white")

    # --- Panel (b): Tile Geometry & SMEM Hardware Wall ---
    tile_labels = ["16×32\n(OK)", "16×64\n(OK)", "32×32\n(最优 ★)", "32×64\n(超 SMEM)", "64×32\n(超 SMEM)", "64×64\n(超 SMEM)"]
    x = np.arange(len(tile_labels))
    w = 0.26

    bf_vals = [ts[0]["bf16_tflops"], ts[1]["bf16_tflops"], ts[2]["bf16_tflops"], 0, 0, 0]
    fp_vals = [ts[0]["fp8_tc_tflops"], ts[1]["fp8_tc_tflops"], ts[2]["fp8_tc_tflops"], 0, 0, 0]
    i4_vals = [ts[0]["int4_tflops"], ts[1]["int4_tflops"], ts[2]["int4_tflops"], 0, 0, 0]

    ax2.bar(x[:3] - w, bf_vals[:3], width=w, color=C_BLUE, edgecolor="#222", lw=0.7, label="V3 BF16")
    ax2.bar(x[:3], fp_vals[:3], width=w, color=C_TEAL, edgecolor="#222", lw=0.7, label="V4b 原生 FP8 TC")
    ax2.bar(x[:3] + w, i4_vals[:3], width=w, color=C_PURPLE, edgecolor="#222", lw=0.7, label="V5 INT4 G64")

    for i in range(3):
        ax2.text(x[i] + 0.04, fp_vals[i] + 0.8, f"{fp_vals[i]:.1f}", ha="center", va="bottom", fontsize=8.0, fontweight="bold", color="#00664B")
        ax2.text(x[i] - w - 0.04, bf_vals[i] + 0.8, f"{bf_vals[i]:.1f}", ha="center", va="bottom", fontsize=7.6, color=C_BLUE)

    # Hatched hardware-limit zone for 32x64, 64x32, 64x64
    smem_req = [114.7, 114.7, 155.6]
    for idx, req_kb in zip([3, 4, 5], smem_req):
        rect = mpatches.Rectangle((idx - 0.34, 0), 0.68, 32, facecolor="#FDECEC", edgecolor=C_RED,
                                  hatch="///", lw=1.1, alpha=0.85, zorder=2)
        ax2.add_patch(rect)
        ax2.text(idx, 16, f"编译拒绝\n需 {req_kb:.0f} KB\n>101 KB",
                 ha="center", va="center", fontsize=7.4, fontweight="bold", color=C_RED,
                 bbox=dict(boxstyle="round,pad=0.18", facecolor="white", edgecolor=C_RED, alpha=0.94))

    ax2.set_xticks(x)
    ax2.set_xticklabels(tile_labels, fontsize=8.8)
    ax2.set_ylim(0, 44)
    ax2.set_ylabel("实测算力吞吐 (TFLOPS)")
    ax2.set_title("(b) 分块几何 (BLOCK_H × BLOCK_N) 与 101 KB SMEM 硬件墙", loc="left")
    ax2.legend(loc="upper right", frameon=True, facecolor="white")

    fig.tight_layout()
    out = FIG_DIR / "fig3_splitk_occupancy_and_tile_ablation.png"
    fig.savefig(out, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved {out}")


def plot_fig4(sc):
    """Fig 4: Context Scaling 1K->128K (B=1) and 1K->32K (B=8)."""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14.4, 5.4))

    series_spec = [
        ("V0_Unabsorbed_PyTorch", "V0 未吸收 MLA (64K 爆 7.4GB→128K OOM)", C_RED, "x", "--"),
        ("Baseline_GQA8_PyTorchDef", "GQA-8 PyTorch 默认 (MATH 陷阱→OOM)", "#95A5A6", "d", ":"),
        ("Baseline_MHA128_SDPA", "MHA-128 SDPA (128K 占 8GB/层)", "#555555", "s", "-."),
        ("V2_Triton_SinglePass", "V2 Triton 单通 BF16 (SM 饥饿)", "#E74C3C", "v", "--"),
        ("V1_Absorbed_PyTorch", "V1 PyTorch 吸收式 Eager", "#8E44AD", "^", "-."),
        ("V5_Triton_SplitK_INT4", "V5 Triton INT4 G64 (157.5×省显存)", C_PURPLE, "X", "-"),
        ("Baseline_GQA8_cuDNN9", "GQA-8 cuDNN 9 (4×KV 显存强基线)", C_ORANGE, "D", "--"),
        ("V3_Triton_SplitK_BF16", "V3 Triton Split-KV BF16 (56.9×省显存)", C_BLUE, "o", "-"),
        ("V4b_Triton_FP8_NativeTC", "V4b Triton 原生 FP8 TC (101.8×省显存 ★)", C_TEAL, "*", "-"),
    ]

    for ax, dataset, title_str, xticks_k in [
        (ax1, sc["scaling_b1"], "(a) 单请求长上下文延迟扩展 B=1 (1K → 128K)", [1, 2, 4, 8, 16, 32, 64, 128]),
        (ax2, sc["scaling_b8"], "(b) 并发解码延迟扩展 B=8 (1K → 32K)", [1, 2, 4, 8, 16, 32]),
    ]:
        for key, label, col, mk, ls in series_spec:
            xs, ys = [], []
            for row in dataset:
                m = row["methods"].get(key, {})
                if m.get("status") == "ok" and m.get("latency_ms") is not None:
                    xs.append(row["seq_len"] / 1024.0)
                    ys.append(m["latency_ms"])
            if xs:
                lw = 2.6 if key in ("V4b_Triton_FP8_NativeTC", "V3_Triton_SplitK_BF16") else 1.7
                ms = 10.5 if mk == "*" else 5.8
                ax.loglog(xs, ys, label=label, color=col, marker=mk, linestyle=ls, linewidth=lw, markersize=ms, zorder=5 if key.startswith("V4b") else 3)

        ax.set_xticks(xticks_k)
        ax.set_xticklabels([f"{k}K" for k in xticks_k])
        ax.set_xlabel("上下文长度 Sequence Length (Tokens)")
        ax.set_ylabel("单层 Attention Core 延迟 (ms, 对数坐标)")
        ax.set_title(title_str, loc="left")

    # Key callout annotations on Panel (a)
    ax1.annotate("128K 仅 0.847 ms!\n快过 cuDNN9 GQA-8 (1.27ms)\n快过 MHA-128 38.8×!",
                 xy=(128, 0.8466), xytext=(14, 0.045), fontsize=8.3, fontweight="bold", color="#00664B",
                 bbox=dict(boxstyle="round,pad=0.25", facecolor="#EAF7F0", edgecolor=C_TEAL),
                 arrowprops=dict(arrowstyle="->", color=C_TEAL, lw=1.3))
    ax1.annotate("PyTorch 2.11 Windows\nGQA 默认回退 MATH 核\n慢 145× 后直接 OOM!",
                 xy=(64, 93.165), xytext=(4.5, 45), fontsize=8.1, fontweight="bold", color=C_RED,
                 bbox=dict(boxstyle="round,pad=0.22", facecolor="#FCEAEA", edgecolor=C_RED),
                 arrowprops=dict(arrowstyle="->", color=C_RED, lw=1.2))
    ax1.set_ylim(0.032, 220)

    # Key callout annotations on Panel (b)
    ax2.annotate("B=8, 32K:\nV4b 原生 FP8 TC 2.11 ms\n正面击败 cuDNN9 GQA-8 (2.54 ms)\nKV 仅 161 MB vs 1024 MB!",
                 xy=(32, 2.110), xytext=(4.2, 0.072), fontsize=8.1, fontweight="bold", color="#00664B",
                 bbox=dict(boxstyle="round,pad=0.25", facecolor="#EAF7F0", edgecolor=C_TEAL),
                 arrowprops=dict(arrowstyle="->", color=C_TEAL, lw=1.3))
    ax2.set_ylim(0.05, 180)

    # Shared compact legend at bottom
    handles, labels = ax1.get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=3, bbox_to_anchor=(0.5, -0.09), frameon=True, facecolor="white", fontsize=8.6)
    fig.tight_layout()
    out = FIG_DIR / "fig4_context_scaling_1k_to_128k.png"
    fig.savefig(out, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved {out}")


def plot_fig5(pr):
    """Fig 5: 3-Panel SCI Numerical Precision Traps Audit vs float64 Gold Reference."""
    fig, (ax1, ax2, ax3) = plt.subplots(1, 3, figsize=(15.4, 4.7))

    # --- Panel (a): Trap 1 Decoupled RoPE Quantization Collapse ---
    t1 = pr["trap1_rope_quantization"]
    outs = [r["outlier_scale"] for r in t1]
    v4a_top1 = [r["V4a_FP8_G64_BF16_RoPE"]["top1_retrieval_match_pct"] for r in t1]
    v4b_top1 = [r["V4b_FP8_NativeTC_BF16_RoPE"]["top1_retrieval_match_pct"] for r in t1]
    v5_top1 = [r["V5_INT4_cKV_BF16_RoPE"]["top1_retrieval_match_pct"] for r in t1]
    bad_i4_top1 = [r["Naive_INT4_cKV_INT4_RoPE"]["top1_retrieval_match_pct"] for r in t1]
    bad_i4_err = [r["Naive_INT4_cKV_INT4_RoPE"]["rel_l2_pct"] for r in t1]

    ax1.plot(outs, v4a_top1, marker="o", lw=2.2, color=C_TEAL, label="V4a FP8(G64) + BF16 RoPE")
    ax1.plot(outs, v4b_top1, marker="*", markersize=9, lw=2.0, color=C_BLUE, label="V4b FP8 TC(PT) + BF16 RoPE")
    ax1.plot(outs, v5_top1, marker="s", lw=2.1, color=C_PURPLE, label="V5 INT4(G64) + BF16 RoPE")
    ax1.plot(outs, bad_i4_top1, marker="X", markersize=8, lw=2.4, linestyle="--", color=C_RED, label="反例: INT4 c_kv + INT4 RoPE")

    ax1.annotate(f"量化 RoPE 灾难崩塌!\nTop-1 跌至 {bad_i4_top1[-1]:.1f}%\nRel-L2 飙至 {bad_i4_err[-1]:.1f}%",
                 xy=(20, bad_i4_top1[-1]), xytext=(11.2, 74.5), fontsize=8.1, fontweight="bold", color=C_RED,
                 bbox=dict(boxstyle="round,pad=0.22", facecolor="#FCEAEA", edgecolor=C_RED),
                 arrowprops=dict(arrowstyle="->", color=C_RED, lw=1.2))
    ax1.set_xticks(outs)
    ax1.set_xticklabels([f"{int(x)}×" for x in outs])
    ax1.set_ylim(54, 104)
    ax1.set_xlabel("激活通道离群值倍率 (Outlier Magnitude)")
    ax1.set_ylabel("大海捞针 Top-1 注意力命中率 (%)")
    ax1.set_title("(a) 陷阱一：解耦 RoPE 量化崩塌实证", loc="left")
    ax1.legend(loc="lower left", fontsize=7.8, frameon=True, facecolor="white")

    # --- Panel (b): Trap 2 Group-Size Ablation ---
    t2 = pr["trap2_group_size_ablation"]
    gs = [r["group_size"] for r in t2]
    i4_err = [r["int4"]["rel_l2_pct"] for r in t2]
    fp8_err = [r["fp8"]["rel_l2_pct"] for r in t2]
    i4_top1 = [r["int4"]["top1_retrieval_match_pct"] for r in t2]
    i4_bpt = [r["int4_bytes_per_token"] for r in t2]

    ax2.plot(gs, i4_err, marker="s", lw=2.3, color=C_PURPLE, label="INT4 Rel-L2 误差 (%) ↓")
    ax2.plot(gs, fp8_err, marker="o", lw=2.2, color=C_TEAL, label="FP8 Rel-L2 误差 (%) ↓")
    ax2.set_xscale("log", base=2)
    ax2.set_xticks(gs)
    ax2.set_xticklabels([f"G={g}\n({b}B)" for g, b in zip(gs, i4_bpt)], fontsize=8.2)
    ax2.set_xlabel("分组大小 Group Size (括号为 INT4 字节/Token)")
    ax2.set_ylabel("相对 Float64 黄金基准 L2 误差 (%)")
    ax2.set_ylim(0, 15.5)

    ax2_r = ax2.twinx()
    ax2_r.spines["top"].set_visible(False)
    ax2_r.plot(gs, i4_top1, marker="^", lw=1.9, linestyle="--", color=C_ORANGE, label="INT4 Top-1 命中率 (%) ↑")
    ax2_r.set_ylabel("INT4 Top-1 命中率 (%)", color="#B9770E")
    ax2_r.tick_params(axis="y", labelcolor="#B9770E")
    ax2_r.set_ylim(65, 102)

    ax2.axvline(64, color=C_BLUE, linestyle=":", lw=1.5)
    ax2.annotate("G=64 帕累托甜点\n仅增 28B/tok\n误差降 2.47×!",
                 xy=(64, i4_err[1]), xytext=(96, 2.2), fontsize=8.0, fontweight="bold", color=C_NAVY,
                 bbox=dict(boxstyle="round,pad=0.22", facecolor="#EEF5FC", edgecolor=C_BLUE),
                 arrowprops=dict(arrowstyle="->", color=C_BLUE, lw=1.1))
    ax2.set_title("(b) 陷阱二：10× 离群值下分组粒度消融", loc="left")

    l1, lb1 = ax2.get_legend_handles_labels()
    l2, lb2 = ax2_r.get_legend_handles_labels()
    ax2.legend(l1 + l2, lb1 + lb2, loc="upper left", fontsize=7.8, frameon=True, facecolor="white")

    # --- Panel (c): Trap 3 BF16 Absorption & Accumulation Drift ---
    t3 = pr["trap3_bf16_accumulation"]
    ls = [r["seq_len"] for r in t3]
    bad_bf16 = [r["bf16_absorb_bf16_softmax"]["rel_l2_pct"] for r in t3]
    good_fp32 = [r["fp32_absorb_triton_fp32_accum"]["rel_l2_pct"] for r in t3]

    x = np.arange(len(ls))
    w = 0.34
    b1 = ax3.bar(x - w / 2, bad_bf16, width=w, color=C_VERM, edgecolor="#222", lw=0.7, label="纯 BF16 权重吸收 (误差高 3×)")
    b2 = ax3.bar(x + w / 2, good_fp32, width=w, color=C_BLUE, edgecolor="#222", lw=0.7, label="FP32 吸收 + Triton FP32 在线累加")

    for bar in b1:
        ax3.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.025, f"{bar.get_height():.2f}%",
                 ha="center", va="bottom", fontsize=8.0, fontweight="bold", color=C_VERM)
    for bar in b2:
        ax3.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.025, f"{bar.get_height():.2f}%",
                 ha="center", va="bottom", fontsize=8.0, fontweight="bold", color=C_BLUE)

    ax3.set_xticks(x)
    ax3.set_xticklabels([f"{l // 1024}K" for l in ls])
    ax3.set_ylim(0, 1.12)
    ax3.set_xlabel("上下文长度 Sequence Length")
    ax3.set_ylabel("相对 Float64 黄金基准 L2 误差 (%)")
    ax3.set_title("(c) 陷阱三：BF16 吸收与累加精度漂移", loc="left")
    ax3.legend(loc="upper right", fontsize=8.0, frameon=True, facecolor="white")

    fig.tight_layout()
    out = FIG_DIR / "fig5_precision_traps_audit.png"
    fig.savefig(out, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved {out}")


def main():
    hw, sc, pr = load_data()
    plot_fig1(sc)
    plot_fig2(hw, sc)
    plot_fig3(sc)
    plot_fig4(sc)
    plot_fig5(pr)
    print("\nALL 5 PUBLICATION-GRADE 300 DPI FIGURES GENERATED!")


if __name__ == "__main__":
    main()
