"""Triton Absorbed Flash-MLA with Split-KV & Online FP8/INT4 KV-Cache Dequantization.

Designed and empirically profiled on NVIDIA RTX 5060 Ti (Blackwell sm_120).
"""

from .hardware import HardwareSpec, calibrate_gpu_roofline
from .reference import (
    MLAConfig,
    apply_rope,
    build_rope_cache,
    mla_gold_float64,
    mla_unabsorbed_pytorch,
    mla_absorbed_pytorch,
    gqa_decode_pytorch,
    mha_decode_pytorch,
)
from .quantize import (
    quantize_kv_fp8_pertoken,
    quantize_kv_fp8,
    dequantize_kv_fp8,
    quantize_kv_int4_packed,
    dequantize_kv_int4_packed,
)
from .triton_kernels import (
    flash_mla_single_pass,
    flash_mla_splitk,
    flash_mla_splitk_fp8,
    flash_mla_splitk_fp8_tc,
    flash_mla_splitk_int4,
)

__all__ = [
    "HardwareSpec",
    "calibrate_gpu_roofline",
    "MLAConfig",
    "apply_rope",
    "build_rope_cache",
    "mla_gold_float64",
    "mla_unabsorbed_pytorch",
    "mla_absorbed_pytorch",
    "gqa_decode_pytorch",
    "mha_decode_pytorch",
    "quantize_kv_fp8",
    "dequantize_kv_fp8",
    "quantize_kv_int4_packed",
    "dequantize_kv_int4_packed",
    "flash_mla_single_pass",
    "flash_mla_splitk",
    "flash_mla_splitk_fp8",
    "flash_mla_splitk_int4",
]
