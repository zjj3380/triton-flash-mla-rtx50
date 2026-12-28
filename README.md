# Triton Absorbed Flash-MLA on Blackwell (RTX 5060 Ti `sm_120`)

从零手写 **DeepSeek-V3/R1 架构标准（`H=128, d_c=512, d_rope=64`）** 的多头潜在注意力（MLA）完整推理算子栈，在消费级 **NVIDIA GeForce RTX 5060 Ti 16 GB（Blackwell `sm_120` / 36 SMs / GDDR7）** 上完成 **Roofline 硬件屋顶实测、1K → 128K 端到端扩展性基准、Blackwell 原生 FP8 Tensor Core 融合解码、半拆分位打包 INT4 KV-Cache 在线反量化**，以及相对 `float64` 黄金基准的**三大数值精度陷阱审计**。

![MLA Architecture and KV Compression](figures/fig1_mla_architecture_and_kv_compression.png)

---

## 核心实测结论（RTX 5060 Ti 16 GB，PyTorch 2.11+cu128，Triton 3.9.0）

| 实现方案 | 单 Token KV 显存 | 61 层 128K 显存 (`B=1`) | 压缩比 (vs MHA) | `128K B=1` 延迟 | `128K B=1` 吞吐 | `32K B=8` 延迟 | 10× 离群值 Top-1 命中率 |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `Baseline_MHA128_SDPA` | `65,536 B` | `488.00 GB` | `1.0×` | `32.868 ms` | `0.26 TFLOPS` | OOM (`16 GB/层`) | `100.0%` |
| `Baseline_GQA8_PyTorchDef` | `4,096 B` | `30.50 GB` | `16.0×` | OOM (`64K: 93.2ms`) | `0.05 TFLOPS` | OOM | `100.0%` |
| `Baseline_GQA8_cuDNN9` | `4,096 B` | `30.50 GB` | `16.0×` | `1.269 ms` | `6.77 TFLOPS` | `2.543 ms` | `100.0%` |
| `V0_Unabsorbed_PyTorch` | `1,152 B` | `8.58 GB` | `56.9×` | OOM (`64K: 88.0ms`) | `25.04 TFLOPS` | OOM | `100.0%` |
| `V1_Absorbed_PyTorch` | `1,152 B` | `8.58 GB` | `56.9×` | `2.446 ms` | `14.93 TFLOPS` | `6.233 ms` | `100.0%` |
| `V2_Triton_SinglePass` | `1,152 B` | `8.58 GB` | `56.9×` | `10.175 ms` | `3.59 TFLOPS` | `2.553 ms` | `100.0%` |
| **`V3_Triton_SplitK_BF16`** | `1,152 B` | **`8.58 GB`** | **`56.9×`** | **`1.120 ms`** | **`32.60 TFLOPS`** | **`2.486 ms`** | **`100.0%`** |
| `V4a_Triton_FP8_G64_Dequant` | `656 B` | `4.89 GB` | `99.9×` | `1.401 ms` | `26.06 TFLOPS` | `3.510 ms` | **`100.0%`** |
| **`V4b_Triton_FP8_NativeTC`** | **`644 B`** | **`4.79 GB`** | **`101.8×`** | **`0.847 ms`** | **`43.12 TFLOPS`** | **`2.110 ms`** | **`98.4%`** |
| **`V5_Triton_SplitK_INT4`** | **`416 B`** | **`3.10 GB`** | **`157.5×`** | `1.463 ms` | `24.95 TFLOPS` | `4.082 ms` | `93.0%` |

---

## 五项关键系统级发现

1. **Roofline 机制翻转（Memory-Bound → Compute-Bound）**：实测 RTX 5060 Ti 持续 GDDR7 带宽 `385.83 GB/s`、BF16 稠密峰值 `48.97 TFLOPS`（脊点 `126.92 F/B`）、原生 FP8 峰值 `99.15 TFLOPS`（脊点 `256.98 F/B`）。矩阵吸收将单层解码计算访存比从 MHA 的 `1.0 F/B`、GQA-8 的 `16.0 F/B` 一举推高至 `241.78 F/B`，**直接越过 BF16 屋脊点进入算力受限区**。因此常规“在线反量化到 BF16”（`V4a`, `1.401 ms`）反而比 BF16（`V3`, `1.120 ms`）慢；只有通过 **Scale 外提 + 动态 $P_{\text{fp8}}$ 缩放**调用 Blackwell 原生 FP8 Tensor Core（`V4b`），才能冲上 **`43.12 TFLOPS / 0.847 ms`**，正面击败 cuDNN 9 GQA-8（`1.269 ms`）。
2. **36-SM 波量化与 101 KB 共享内存墙**：`B=1` 单通核仅发射 `4` 个 CTA（88.9% SM 闲置），Split-KV 在 `S=18`（`72 CTAs = 2×36 SMs` 双满波）取得全系峰值，且 `BLOCK_H=32, BLOCK_N=32` 精准卡在 `101,376 B` 共享内存上限之内。
3. **PyTorch 2.11 Windows GQA 静默回退陷阱**：默认调用 `F.scaled_dot_product_attention(..., enable_gqa=True)` 在 Windows 上因 `cuDNN attention has been runtime disabled` 回退至 `MATH` 核，导致 `16K` 耗时从 `0.169 ms` 暴涨至 `17.67 ms`（慢 **104×**），`128K` 直接 OOM。
4. **半拆分位打包 + 紧凑广播优化 INT4 核**：将低/高半区（`0..255` / `256..511`）打包进同一字节高低 4 位，并将逐元素索引加载缩放因子改为 `[BLOCK_N, 4]` 紧凑加载 + 原生 BF16 FMA 广播，128K INT4 吞吐从 `7.96 TFLOPS` 飙升至 **`24.95 TFLOPS`（3.13× 提速）**。
5. **三大数值精度陷阱实证**：在 `16K` 大海捞针 + `20×` 通道离群值下，若顺手量化共享解耦 `k_rope` 至 INT4，Top-1 命中率暴跌至 **`60.9%`**（Rel-L2 飙至 `21.0%`）；严格保持 `k_rope` 为 BF16 则可稳住 `90.6%–100.0%`；`G=64` 为每 Token 仅增 `28 B` 换取 `2.47×` 误差下降的帕累托甜点；FP32 权重吸收与在线 Softmax 累加可将误差稳定压低 **`3×`**（`0.84% → 0.27%`）。
6. **Prefill 与 Decode 矩阵吸收临界拐点实测**：理论解析拐点 $q^*(L) = \frac{512L}{512 + 3L} \to 170.7$；RTX 5060 Ti 在 `L=4096` 实测 `q_len=1`（`18.52×`）与 `q_len=4`（MTP-4，`18.94×`）吸收式绝对占优，在 **`q_len=128`** 处发生硬件反转（`7.531 ms` vs `9.053 ms`），到 `q_len=1024` 时未吸收反超 **`2.75×`**。

![Roofline Analysis](figures/fig2_rtx5060ti_roofline_analysis.png)

---

## 目录结构

```text
triton_flash_mla_rtx50/
├── flash_mla/
│   ├── __init__.py
│   ├── hardware.py          # CUDA Event 持续带宽 + BF16/FP16/FP8 屋顶实测
│   ├── reference.py         # float64 黄金基准、V0 未吸收、V1 吸收式、MHA/GQA 基线
│   ├── quantize.py          # Per-Token FP8、Group-64 FP8、半拆分位打包 INT4 量化器
│   └── triton_kernels.py    # V2 单通、V3 Split-KV BF16、V4a FP8 反量化、V4b Blackwell 原生 FP8 TC、V5 INT4
├── tests/
│   └── test_flash_mla_correctness.py  # 代数恒等式 (7.92e-16) + 边界/空分区/全核对齐单测
├── benchmarks/
│   ├── bench_hardware_roofline.py     # 实验 1：GPU Roofline 实测标定
│   ├── bench_mla_scaling.py           # 实验 2：分块/Split-KV 消融 + 1K~128K (B=1/B=8) 压测
│   ├── bench_prefill_crossover.py     # 实验 3：Prefill vs Decode 矩阵吸收临界拐点实测
│   ├── bench_precision_traps.py       # 实验 4：三大数值精度陷阱量化审计
│   └── plot_figures.py                # 300 DPI 顶刊级五组多子图生成器
├── results/                           # 全部原始实测 JSON 日志
└── figures/                           # 全部 5 张 300 DPI 实测图
```

---

## 一键复现

```bash
pip install -r requirements.txt

# 1. 运行 float64 代数等价与全算子正确性单测（含空分区与非2次幂长度边界）
python tests/test_flash_mla_correctness.py

# 2. 实测当前 GPU 的 GDDR/HBM 带宽与 BF16/FP8 Roofline 屋顶
python benchmarks/bench_hardware_roofline.py

# 3. 跑完分块/Split-KV 消融、1K->128K 全系列性能基准与 Prefill 临界拐点
python benchmarks/bench_mla_scaling.py
python benchmarks/bench_prefill_crossover.py

# 4. 跑完三大数值精度陷阱审计（RoPE 量化崩塌 / 分组粒度 / BF16 吸收漂移）
python benchmarks/bench_precision_traps.py

# 5. 一键复绘全部 5 张 300 DPI 图表
python benchmarks/plot_figures.py
```

---

## 全部 5 张实测图表

| 图表 | 说明 |
| :--- | :--- |
| ![Fig 3](figures/fig3_splitk_occupancy_and_tile_ablation.png) | **Fig 3**: 36-SM 波量化锯齿效应（`S=18` 双满波最优）与 `101 KB` SMEM 硬件上限 |
| ![Fig 4](figures/fig4_context_scaling_1k_to_128k.png) | **Fig 4**: `B=1 (1K→128K)` 与 `B=8 (1K→32K)` 延迟扩展曲线与 PyTorch Windows GQA 陷阱 |
| ![Fig 5](figures/fig5_precision_traps_audit.png) | **Fig 5**: 相对 `float64` 黄金基准的三大数值精度陷阱实证 |
