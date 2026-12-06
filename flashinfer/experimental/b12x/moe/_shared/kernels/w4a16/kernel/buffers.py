"""Reusable W4A16 MoE buffers."""

from __future__ import annotations

import torch


_ROT_SCALES_DUMMY_CONSTANT = "w4a16.rot_scales_dummy"


def _rot_scales_dummy(device: torch.device) -> torch.Tensor:
    """Tiny fp16 placeholder for the rot_scales kernel slot when the
    intermediate-rotation epilogue is disabled (never dereferenced by the
    const_expr-gated kernel; keeps one compiled signature across all layouts)."""
    from b12x._lib.device_constants import get_device_constant

    return get_device_constant(
        _ROT_SCALES_DUMMY_CONSTANT,
        device,
        lambda dev, alloc: alloc((1,), dtype=torch.float16, device=dev).zero_(),
    )


def _get_c_tmp(
    elements: int,
    *,
    device: torch.device,
    scratch: torch.Tensor | None = None,
) -> torch.Tensor:
    if scratch is not None:
        if scratch.dtype != torch.float32:
            raise TypeError("W4A16 c_tmp scratch buffers must be torch.float32")
        if scratch.device != device:
            raise ValueError(f"W4A16 c_tmp scratch buffers must be on {device}")
        if not scratch.is_contiguous():
            raise ValueError("W4A16 c_tmp scratch buffers must be contiguous")
        if int(scratch.numel()) >= int(elements):
            return scratch[: int(elements)]
    if torch.cuda.is_current_stream_capturing():
        raise RuntimeError(
            "W4A16 GEMM scratch is not initialized for CUDA graph capture; "
            "provide a preallocated fc*_c_tmp workspace with sufficient capacity"
        )
    return torch.empty((elements,), dtype=torch.float32, device=device)
