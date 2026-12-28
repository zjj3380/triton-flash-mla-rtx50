"""Empirical GPU hardware Roofline calibrator (GDDR bandwidth & dense GEMM TFLOPS).

Measures actual sustained copy bandwidth and dense BF16/FP16/FP8 GEMM throughput
using CUDA events rather than relying solely on marketing datasheet peaks.
"""

from __future__ import annotations

from dataclasses import dataclass, asdict
import platform
import torch


@dataclass
class HardwareSpec:
    gpu_name: str
    compute_capability: str
    sm_count: int
    vram_total_gb: float
    pytorch_version: str
    cuda_version: str
    triton_version: str
    os_platform: str
    empirical_bw_gb_s: float
    empirical_bf16_tflops: float
    empirical_fp16_tflops: float
    empirical_fp8_tflops: float
    ridge_bf16_flops_per_byte: float
    ridge_fp8_flops_per_byte: float

    def to_dict(self) -> dict:
        return asdict(self)


def _time_cuda_op(fn, warmup: int = 15, iters: int = 50) -> float:
    """Return median elapsed time in milliseconds using CUDA events."""
    for _ in range(warmup):
        fn()
    torch.cuda.synchronize()

    starts = [torch.cuda.Event(enable_timing=True) for _ in range(iters)]
    ends = [torch.cuda.Event(enable_timing=True) for _ in range(iters)]
    for i in range(iters):
        starts[i].record()
        fn()
        ends[i].record()
    torch.cuda.synchronize()
    times_ms = sorted(s.elapsed_time(e) for s, e in zip(starts, ends))
    return times_ms[len(times_ms) // 2]


def measure_stream_bandwidth_gb_s(size_mb: int = 512) -> float:
    """Measure sustained device-to-device memory bandwidth (read + write) in GB/s."""
    numel = (size_mb * 1024 * 1024) // 4
    src = torch.empty(numel, dtype=torch.float32, device="cuda")
    dst = torch.empty_like(src)
    src.fill_(1.25)

    ms = _time_cuda_op(lambda: dst.copy_(src), warmup=10, iters=40)
    # 2x tensor bytes: full read of src + full write of dst (decimal GB/s = 1e9)
    total_bytes = 2.0 * src.numel() * src.element_size()
    gb_s = (total_bytes / (ms * 1e-3)) / 1e9
    del src, dst
    torch.cuda.empty_cache()
    return round(gb_s, 2)


def measure_gemm_tflops(dtype: torch.dtype, m: int = 4096, n: int = 4096, k: int = 4096) -> float:
    """Measure sustained dense cuBLAS GEMM throughput in TFLOPS."""
    a = torch.randn((m, k), dtype=dtype, device="cuda")
    b = torch.randn((k, n), dtype=dtype, device="cuda")
    ms = _time_cuda_op(lambda: torch.matmul(a, b), warmup=15, iters=50)
    flops = 2.0 * m * n * k
    tflops = (flops / (ms * 1e-3)) / 1e12
    del a, b
    torch.cuda.empty_cache()
    return round(tflops, 2)


def measure_fp8_gemm_tflops(m: int = 4096, n: int = 4096, k: int = 4096) -> float:
    """Measure sustained FP8 tensorwise GEMM via torch._scaled_mm (Blackwell/Hopper/Ada)."""
    if not hasattr(torch, "float8_e4m3fn") or not hasattr(torch, "_scaled_mm"):
        return 0.0
    try:
        a = torch.randn((m, k), dtype=torch.bfloat16, device="cuda").to(torch.float8_e4m3fn)
        # _scaled_mm requires column-major RHS: (n, k).t() -> (k, n) with stride (1, k)
        b_col = torch.randn((n, k), dtype=torch.bfloat16, device="cuda").to(torch.float8_e4m3fn).t()
        scale_a = torch.ones((1,), dtype=torch.float32, device="cuda")
        scale_b = torch.ones((1,), dtype=torch.float32, device="cuda")

        def run():
            return torch._scaled_mm(
                a, b_col, scale_a=scale_a, scale_b=scale_b, out_dtype=torch.bfloat16
            )

        ms = _time_cuda_op(run, warmup=15, iters=50)
        flops = 2.0 * m * n * k
        tflops = (flops / (ms * 1e-3)) / 1e12
        del a, b_col, scale_a, scale_b
        torch.cuda.empty_cache()
        return round(tflops, 2)
    except Exception:
        return 0.0


def calibrate_gpu_roofline() -> HardwareSpec:
    """Collect full hardware telemetry and empirical Roofline ceilings."""
    import triton

    prop = torch.cuda.get_device_properties(0)
    bw = measure_stream_bandwidth_gb_s(size_mb=512)
    bf16_tf = measure_gemm_tflops(torch.bfloat16)
    fp16_tf = measure_gemm_tflops(torch.float16)
    fp8_tf = measure_fp8_gemm_tflops()

    ridge_bf16 = round((bf16_tf * 1e12) / (bw * 1e9), 2) if bw > 0 else 0.0
    ridge_fp8 = round((fp8_tf * 1e12) / (bw * 1e9), 2) if (bw > 0 and fp8_tf > 0) else 0.0

    return HardwareSpec(
        gpu_name=prop.name,
        compute_capability=f"{prop.major}.{prop.minor}",
        sm_count=int(prop.multi_processor_count),
        vram_total_gb=round(prop.total_memory / (1024**3), 2),
        pytorch_version=torch.__version__,
        cuda_version=str(torch.version.cuda),
        triton_version=triton.__version__,
        os_platform=f"{platform.system()} {platform.release()}",
        empirical_bw_gb_s=bw,
        empirical_bf16_tflops=bf16_tf,
        empirical_fp16_tflops=fp16_tf,
        empirical_fp8_tflops=fp8_tf,
        ridge_bf16_flops_per_byte=ridge_bf16,
        ridge_fp8_flops_per_byte=ridge_fp8,
    )
