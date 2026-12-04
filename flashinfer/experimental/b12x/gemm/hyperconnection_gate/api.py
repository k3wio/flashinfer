"""Prepared projection and stream-gating API with caller-owned storage."""

import torch

from b12x.preparation import Plan
from b12x.preparation.types import plan_from_handle, require_prepared
from ._preparation import plan
from ._tuning import Config, Query


@torch.library.custom_op(
    "b12x::hyperconnection_projection_gate", mutates_args=("out", "workspace")
)
def _run(
    source: torch.Tensor,
    weight: torch.Tensor,
    normalized: torch.Tensor,
    out: torch.Tensor,
    workspace: torch.Tensor,
    handle: int,
) -> None:
    state = require_prepared(
        plan_from_handle(handle), "gemm.hyperconnection_gate", source.device
    )
    state.run(source, weight, normalized, out, workspace)


@_run.register_fake
def _fake(source, weight, normalized, out, workspace, handle):
    pass


@torch.library.custom_op(
    "b12x::hyperconnection_projection_gate_mxfp8",
    mutates_args=("out", "a_values", "a_scales", "workspace"),
)
def _run_mxfp8(
    source: torch.Tensor,
    weight: torch.Tensor,
    normalized: torch.Tensor,
    out: torch.Tensor,
    a_values: torch.Tensor,
    a_scales: torch.Tensor,
    workspace: torch.Tensor,
    handle: int,
) -> None:
    state = require_prepared(
        plan_from_handle(handle), "gemm.hyperconnection_gate", source.device
    )
    state.run_mxfp8(source, weight, normalized, out, a_values, a_scales, workspace)


@_run_mxfp8.register_fake
def _fake_mxfp8(source, weight, normalized, out, a_values, a_scales, workspace, handle):
    pass


def run(source, weight, normalized, *, out, workspace, plan: Plan):
    """Project and gate BF16 streams into caller-owned ``out[T,H]``.

    ``workspace`` is contiguous BF16 ``[capacity,S*H]`` for separate projection
    candidates. Neither output may alias an input or the other output. The
    selected fused implementation leaves workspace contents unspecified.
    """
    _run(source, weight, normalized, out, workspace, plan.handle)
    return out


def run_mxfp8(
    source: torch.Tensor,
    weight: torch.Tensor,
    normalized: torch.Tensor,
    *,
    out: torch.Tensor,
    a_values: torch.Tensor,
    a_scales: torch.Tensor,
    workspace: torch.Tensor,
    plan: Plan,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Project, gate, and emit BF16 ``out[T,H]`` plus block-32 MXFP8 ``(a_values, a_scales)``."""
    _run_mxfp8(
        source, weight, normalized, out, a_values, a_scales, workspace, plan.handle
    )
    return out, a_values, a_scales


def reference(source, weight, normalized, *, streams):
    from ...norm.hyperconnection.reference import gate_mean

    return gate_mean(
        normalized, torch.nn.functional.linear(source, weight), streams=streams
    )


def reference_mxfp8(
    source: torch.Tensor,
    weight: torch.Tensor,
    normalized: torch.Tensor,
    *,
    streams: int,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """PyTorch oracle returning BF16 ``out`` and bit-exact MXFP8 ``(a_values, a_scales)``."""
    out = reference(source, weight, normalized, streams=streams)
    rows, hidden = out.shape
    if hidden % 32 != 0:
        raise ValueError("reference_mxfp8 requires hidden % 32 == 0")
    vals = out.float().reshape(rows, hidden // 32, 32)
    max_abs = vals.abs().amax(dim=-1)
    raw_scale = max_abs * torch.tensor(
        1.0 / 448.0, dtype=torch.float32, device=out.device
    )
    bits = raw_scale.view(torch.int32) & 0x7FFFFFFF
    mant = bits & 0x007FFFFF
    rounded_bits = torch.where(
        bits >= 0x7F800000,
        torch.full_like(bits, 0x7F800000),
        torch.where(mant != 0, (bits + 0x00800000) & 0x7F800000, bits),
    )
    ue8m0_i32 = torch.where(max_abs == 0.0, 127, (rounded_bits >> 23) & 0xFF).clamp(
        1, 254
    )
    ue8m0 = ue8m0_i32.to(torch.uint8)
    inv_scale = torch.pow(2.0, (127 - ue8m0_i32).float())
    q_vals = (vals * inv_scale.unsqueeze(-1)).clamp(-448.0, 448.0).reshape(rows, hidden)
    return out, q_vals.to(torch.float8_e4m3fn), ue8m0


def is_supported(device=None):
    from ..._lib.gating import default_is_supported
    from . import META

    return default_is_supported(device, requires=META.requires)


__all__ = [
    "Query",
    "Config",
    "plan",
    "run",
    "run_mxfp8",
    "reference",
    "reference_mxfp8",
    "is_supported",
]
