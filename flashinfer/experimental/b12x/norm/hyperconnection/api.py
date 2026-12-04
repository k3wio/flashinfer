"""HyperConnection declarations and prepared-only mathematical entry points."""

from __future__ import annotations

from typing import TYPE_CHECKING

import torch

from b12x.preparation import Plan
from b12x.preparation.types import require_prepared
from ..._lib.gating import has_cutlass_dsl, has_triton
from . import reference
from . import _kernels
from ._allreduce_support import (
    GR_ALLREDUCE_CLUSTER_SIZES,
    GR_ALLREDUCE_MAX_TOKENS,
    GR_ALLREDUCE_STREAMS,
    GR_ALLREDUCE_WORLD_SIZES,
    supports_fused_allreduce_combine_norm,
)
from ._impl import HyperConnectionBinding as Binding
from ._impl import HyperConnectionCaps as Caps
from ._preparation import plan_hyperconnection as plan
from ._tuning import HyperConnectionConfig, HyperConnectionQuery

if TYPE_CHECKING:
    from ._allreduce_combine_norm import ClusterGrAllReduceCombineNorm


def compile_fused_allreduce_combine_norm(
    ordinal: int,
    hidden: int,
    world_size: int,
    rank: int,
    norm_eps: float,
    norm_dtype: torch.dtype,
    *,
    streams: int = GR_ALLREDUCE_STREAMS,
    zero_centered: bool = False,
    emit_norm: bool = True,
    has_addend: bool = False,
    has_steering: bool = False,
    cluster_size: int | None = None,
    device_slot_selection: bool = True,
    slot_bias: int = 0,
    release_dependents: bool = False,
    transport: str = "auto",
):
    from ._allreduce_combine_norm import (
        compile_fused_allreduce_combine_norm as _compile_impl,
    )

    return _compile_impl(
        ordinal,
        hidden,
        world_size,
        rank,
        norm_eps,
        norm_dtype,
        streams=streams,
        zero_centered=zero_centered,
        emit_norm=emit_norm,
        has_addend=has_addend,
        has_steering=has_steering,
        cluster_size=cluster_size,
        device_slot_selection=device_slot_selection,
        slot_bias=slot_bias,
        release_dependents=release_dependents,
        transport=transport,
    )


def oneshot_channel_sentinel_params(channel, *, capturing: bool = False):
    from ._allreduce_combine_norm import (
        oneshot_channel_sentinel_params as _sentinel_impl,
    )

    return _sentinel_impl(channel, capturing=capturing)


def __getattr__(name: str):
    if name == "ClusterGrAllReduceCombineNorm":
        from ._allreduce_combine_norm import ClusterGrAllReduceCombineNorm

        return ClusterGrAllReduceCombineNorm
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


def bind(plan: Plan, **kwargs) -> Binding:
    state = require_prepared(plan, "norm.hyperconnection")
    return state.bind(plan=plan, **kwargs)


def _bound_plan_handle(binding):
    if binding.plan is None:
        raise TypeError("binding has not been installed from a prepared Plan")
    return binding.plan.handle


def run_grouped_rmsnorm(state, weight, *, eps, binding: Binding, zero_centered=True):
    """Normalize each stream into caller-owned contiguous output.

    Ordinary affine normalization (``zero_centered=False``) accepts disjoint
    rows with unit column stride, including column slices of packed projections.
    Zero-centered normalization requires contiguous input.
    """
    if state.shape[0] != binding.tokens:
        raise ValueError("state rows differ from bound live rows")
    torch.ops.b12x.hyperconnection_grouped_rmsnorm(
        state,
        weight,
        binding.normalized_capacity,
        float(eps),
        _bound_plan_handle(binding),
        bool(zero_centered),
    )
    return binding.normalized


def run_indexed_rmsnorm(state, weight, indices, *, eps, out, plan: Plan):
    """Normalize selected rows into caller-owned output.

    Indices are contiguous int32/int64 values in [0, state.shape[0]); duplicates
    and arbitrary ordering are supported. Values are supplied by the caller.
    """
    torch.ops.b12x.hyperconnection_indexed_rmsnorm(
        state, weight, indices, out, float(eps), plan.handle
    )
    return out


def run_scaled_silu(projected_down, *, binding: Binding):
    if projected_down.shape[0] != binding.tokens:
        raise ValueError("projection rows differ from bound live rows")
    torch.ops.b12x.hyperconnection_scaled_silu(
        projected_down,
        binding.bottleneck_capacity,
        _bound_plan_handle(binding),
    )
    return binding.bottleneck


def run_gate_mean(normalized, gate_logits, *, binding: Binding):
    if normalized.shape[0] != binding.tokens:
        raise ValueError("normalized rows differ from bound live rows")
    torch.ops.b12x.hyperconnection_gate_mean(
        normalized,
        gate_logits,
        binding.block_input_capacity,
        _bound_plan_handle(binding),
    )
    return binding.block_input


def run_combine(state, block_output, injection_logits, *, plan: Plan, out=None):
    """Inject into BF16 output; provided output may alias state exactly."""
    if out is not None:
        torch.ops.b12x.hyperconnection_combine_out(
            state, block_output, injection_logits, out, plan.handle
        )
        return out
    return torch.ops.b12x.hyperconnection_combine(
        state, block_output, injection_logits, plan.handle
    )


def run_combine_norm(
    state,
    block_output,
    injection_logits,
    next_norm_weight,
    *,
    eps,
    plan: Plan,
    zero_centered=True,
    out=None,
):
    """Inject a block and normalize its BF16 residual across four 2560-wide streams.

    ``zero_centered=False`` accepts direct BF16 or FP32 gains. A plan declared
    with ``output_mode="provided"`` requires ``out=(combined, normalized)``;
    ``combined`` may alias ``state`` exactly. All other output aliases are rejected.
    """
    if out is not None:
        if not isinstance(out, tuple) or len(out) != 2:
            raise ValueError("out must be a (combined, normalized) tensor pair")
        torch.ops.b12x.hyperconnection_combine_norm_out(
            state,
            block_output,
            injection_logits,
            next_norm_weight,
            *out,
            float(eps),
            plan.handle,
            bool(zero_centered),
        )
        return out
    return torch.ops.b12x.hyperconnection_combine_norm(
        state,
        block_output,
        injection_logits,
        next_norm_weight,
        float(eps),
        plan.handle,
        bool(zero_centered),
    )


def run_engram_mix(
    state, projected_kv, norm_weights, *, eps, plan: Plan, out, token_mask=None
):
    torch.ops.b12x.hyperconnection_engram_mix(
        state,
        projected_kv,
        norm_weights,
        token_mask,
        out,
        float(eps),
        plan.handle,
    )
    return out


def run_swiglu(gate_up, *, limit, out, plan: Plan, round_silu=False):
    torch.ops.b12x.hyperconnection_swiglu(
        gate_up, out, float(limit), bool(round_silu), plan.handle
    )
    return out


def run_relu2(source, *, out, plan: Plan):
    """Square positive BF16 values into disjoint caller-owned BF16 output."""
    torch.ops.b12x.hyperconnection_relu2(source, out, plan.handle)
    return out


def run_add(left, right, *, out, plan: Plan):
    torch.ops.b12x.hyperconnection_add(left, right, out, plan.handle)
    return out


def run_sigmoid(source, *, out, plan: Plan):
    torch.ops.b12x.hyperconnection_sigmoid(source, out, plan.handle)
    return out


def is_supported(device=None):
    del device
    return has_cutlass_dsl() and has_triton()


__all__ = [
    "Caps",
    "Plan",
    "Binding",
    "HyperConnectionConfig",
    "HyperConnectionQuery",
    "plan",
    "bind",
    "run_grouped_rmsnorm",
    "run_indexed_rmsnorm",
    "run_scaled_silu",
    "run_gate_mean",
    "run_combine",
    "run_combine_norm",
    "run_engram_mix",
    "run_swiglu",
    "run_relu2",
    "run_add",
    "run_sigmoid",
    "GR_ALLREDUCE_CLUSTER_SIZES",
    "GR_ALLREDUCE_MAX_TOKENS",
    "GR_ALLREDUCE_STREAMS",
    "GR_ALLREDUCE_WORLD_SIZES",
    "ClusterGrAllReduceCombineNorm",
    "compile_fused_allreduce_combine_norm",
    "oneshot_channel_sentinel_params",
    "supports_fused_allreduce_combine_norm",
    "reference",
    "is_supported",
]
