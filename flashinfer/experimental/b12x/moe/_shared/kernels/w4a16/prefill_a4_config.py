"""Pure-Python configuration and validation helpers for W4A16 A4 prefill.

Kept free of ``cutlass`` and ``cuda.bindings`` imports so CPU-only tuning and
contract tests can query A4 prefill geometry without GPU compiler dependencies.
"""

from __future__ import annotations

import math
import os

BLOCK_M = 128


def a4_prefill_block_m(tokens: int, topk: int, num_experts: int) -> int:
    """Choose M-tile height: 64 (targeting 2 CTAs/SM when SMEM fits) when avg rows/expert <= 64, else 128."""
    return 64 if int(tokens) * int(topk) <= 64 * max(int(num_experts), 1) else 128


def a4_prefill_enabled() -> bool:
    """Whether calibrated weights prepare explicit A4-prefill capability."""
    value = os.environ.get("B12X_W4A16_A4_PREFILL", "0")
    if value not in ("0", "1"):
        raise ValueError("B12X_W4A16_A4_PREFILL must be 0 or 1")
    return value == "1"


def a4_prefill_terms() -> int:
    """Activation planes of the A4 prefill path: 1 = NVFP4, 2 = NVFP4 value +
    NVFP4 residual; ``B12X_W4A16_A4_PREFILL_TERMS``.
    """
    value = int(os.environ.get("B12X_W4A16_A4_PREFILL_TERMS", "1") or 1)
    if value not in (1, 2):
        raise ValueError("B12X_W4A16_A4_PREFILL_TERMS must be 1 or 2")
    return value


def a4_prefill_warps() -> int:
    """GEMM CTA size of the A4 prefill path (``B12X_W4A16_A4_PREFILL_WARPS``): 8
    warps with 64-row warp tiles (the default) or 16 warps with 32-row tiles.
    """
    value = int(os.environ.get("B12X_W4A16_A4_PREFILL_WARPS", "8") or 8)
    if value not in (8, 16):
        raise ValueError("B12X_W4A16_A4_PREFILL_WARPS must be 8 or 16")
    return value


def a4_prefill_supported(
    *,
    prepared_layout: str,
    scale_format: str,
    activation: str,
    is_gated: bool,
    swiglu_limit: float | None,
    dtype,
    hidden_size: int,
    intermediate_size: int,
) -> bool:
    dtype_name = str(dtype).removeprefix("torch.")
    return (
        prepared_layout == "packed"
        and scale_format == "e4m3_k16"
        and activation == "silu"
        and bool(is_gated)
        and dtype_name == "bfloat16"
        and (
            swiglu_limit is None
            or (
                isinstance(swiglu_limit, (int, float))
                and math.isfinite(swiglu_limit)
                and swiglu_limit > 0
            )
        )
        and int(hidden_size) % 256 == 0
        and int(intermediate_size) % 64 == 0
    )


def _tensor_byte_span(tensor) -> tuple[int, int, int] | None:
    if tensor.numel() == 0:
        return None
    storage_ptr = int(tensor.untyped_storage().data_ptr())
    start = int(tensor.data_ptr())
    if tensor.is_contiguous():
        end = start + tensor.numel() * tensor.element_size()
    else:
        max_offset = sum(
            (size - 1) * stride
            for size, stride in zip(tensor.shape, tensor.stride())
            if size > 0
        )
        end = start + (max_offset + 1) * tensor.element_size()
    return storage_ptr, start, end


def tensors_overlap(a, b) -> bool:
    """Return True if two tensors share overlapping byte ranges in the same storage."""
    span_a = _tensor_byte_span(a)
    span_b = _tensor_byte_span(b)
    if span_a is None or span_b is None:
        return False
    return span_a[0] == span_b[0] and span_a[1] < span_b[2] and span_b[1] < span_a[2]


def validate_prequant_a4_inputs(
    *,
    tokens: int,
    hidden_size: int,
    device,
    terms: int,
    prequant_x_q,
    prequant_x_sf,
    forbidden_buffers: tuple = (),
) -> bool:
    """Validate optional pre-quantized A4 activation buffers fail-closed.

    Returns True when pre-quantized inputs are active, False when both are None.
    """
    use_prequant = prequant_x_q is not None or prequant_x_sf is not None
    if not use_prequant:
        return False
    if prequant_x_q is None or prequant_x_sf is None:
        raise ValueError("prequant_x_q and prequant_x_sf must both be provided")
    if int(terms) != 1:
        raise ValueError("prequantized A4 prefill requires terms == 1")

    import torch

    tokens = int(tokens)
    hidden_size = int(hidden_size)
    exp_q = (tokens, hidden_size // 8)
    exp_sf = (tokens, hidden_size // 64)
    if (
        not prequant_x_q.is_cuda
        or prequant_x_q.shape != exp_q
        or prequant_x_q.dtype != torch.int32
        or not prequant_x_q.is_contiguous()
        or prequant_x_q.device != device
    ):
        raise ValueError(
            f"prequant_x_q must be contiguous CUDA int32 {exp_q} on {device}"
        )
    if (
        not prequant_x_sf.is_cuda
        or prequant_x_sf.shape != exp_sf
        or prequant_x_sf.dtype != torch.int32
        or not prequant_x_sf.is_contiguous()
        or prequant_x_sf.device != device
    ):
        raise ValueError(
            f"prequant_x_sf must be contiguous CUDA int32 {exp_sf} on {device}"
        )
    if tokens > 0:
        if prequant_x_q.data_ptr() % 16 != 0:
            raise ValueError("prequant_x_q must be 16-byte aligned")
        if tensors_overlap(prequant_x_q, prequant_x_sf):
            raise ValueError("prequant_x_q and prequant_x_sf must not overlap")
        for buf in forbidden_buffers:
            if buf is None:
                continue
            if tensors_overlap(prequant_x_q, buf) or tensors_overlap(
                prequant_x_sf, buf
            ):
                raise ValueError(
                    "prequantized A4 inputs must not overlap output or scratch buffers"
                )
    return True


__all__ = [
    "BLOCK_M",
    "a4_prefill_block_m",
    "a4_prefill_enabled",
    "a4_prefill_supported",
    "a4_prefill_terms",
    "a4_prefill_warps",
    "tensors_overlap",
    "validate_prequant_a4_inputs",
]
