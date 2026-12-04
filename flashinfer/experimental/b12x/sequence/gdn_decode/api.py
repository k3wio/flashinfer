"""Public surface for :mod:`b12x.sequence.gdn_decode`."""

from __future__ import annotations

import torch

from ..._lib.gating import has_cutlass_dsl, has_triton
from b12x.preparation import Plan
from b12x.preparation.types import plan_from_handle, require_prepared

from . import reference
from ._impl import (
    Binding,
    Caps,
    KdaBinding,
    bind,
    bind_kda,
    run,
    run_kda,
)
from ._preparation import plan, invocation_from_tensors
from ._tuning import (
    GdnConfig,
    GdnQuery,
    QwenFusedVerifyQuery,
    is_qwen_fused_verify_supported,
)
from ._commit import KdaCommitBinding, bind_kda_commit, run_kda_commit
from ._fused_verify import KdaFusedVerifyQuery, plan_kda_fused_verify
from ._kernels import _gdn_decode_op as gdn_decode_out


def is_supported(device=None) -> bool:
    """True when mandatory Qwen CuTe and its Triton auxiliaries are usable."""
    del device
    return has_cutlass_dsl() and has_triton()


def plan_qwen_fused_verify(
    *,
    device: torch.device,
    key_heads: int,
    value_heads: int,
    window: int,
    max_speculative_tokens: int,
    conv_state: torch.Tensor,
    conv_weight: torch.Tensor,
    norm_weight: torch.Tensor,
    a_log: torch.Tensor,
    dt_bias: torch.Tensor,
    state_indices: torch.Tensor,
    conv_slots: torch.Tensor,
    in_place: bool = False,
    gate_activation: str = "sigmoid",
    null_state_index: int | None = 0,
    block_v: int | None = None,
    dependencies: tuple[str, ...] = (),
) -> Plan:
    """Declare a first-class PreparationSession Plan for fused Qwen GDN verify/decode."""
    from ._qwen_fused_verify import plan_qwen_fused_verify as plan_fused

    return plan_fused(
        device=device,
        key_heads=key_heads,
        value_heads=value_heads,
        window=window,
        max_speculative_tokens=max_speculative_tokens,
        conv_state=conv_state,
        conv_weight=conv_weight,
        norm_weight=norm_weight,
        a_log=a_log,
        dt_bias=dt_bias,
        state_indices=state_indices,
        conv_slots=conv_slots,
        in_place=in_place,
        gate_activation=gate_activation,
        null_state_index=null_state_index,
        block_v=block_v,
        dependencies=dependencies,
    )


@torch.library.custom_op(
    "b12x::qwen_gdn_fused_verify_records",
    mutates_args=("conv_state", "output", "delta", "keys", "decay"),
)
def _qwen_gdn_fused_verify_records_op(
    x: torch.Tensor,
    conv_weight: torch.Tensor,
    conv_slots: torch.Tensor,
    fresh: torch.Tensor,
    accepted: torch.Tensor,
    conv_state: torch.Tensor,
    a: torch.Tensor,
    b: torch.Tensor,
    a_log: torch.Tensor,
    dt_bias: torch.Tensor,
    recurrent_state: torch.Tensor,
    query_start_loc: torch.Tensor,
    state_indices: torch.Tensor,
    num_seqs: torch.Tensor,
    num_tokens: torch.Tensor,
    output: torch.Tensor,
    z: torch.Tensor,
    norm_weight: torch.Tensor,
    delta: torch.Tensor,
    keys: torch.Tensor,
    decay: torch.Tensor,
    eps: float,
    scale: float,
    plan_handle: int,
) -> None:
    state = require_prepared(
        plan_from_handle(plan_handle), "sequence.qwen_fused_verify", x.device
    )
    if state.query.in_place:
        raise ValueError(
            "qwen_gdn_fused_verify_records requires a recorded-mode plan (in_place=False)"
        )
    state.run_tensors(
        x,
        conv_weight,
        conv_slots,
        fresh,
        accepted,
        conv_state,
        a,
        b,
        a_log,
        dt_bias,
        recurrent_state,
        query_start_loc,
        state_indices,
        num_seqs,
        num_tokens,
        output,
        z,
        norm_weight,
        delta,
        keys,
        decay,
        eps=eps,
        scale=scale,
    )


@_qwen_gdn_fused_verify_records_op.register_fake
def _qwen_gdn_fused_verify_records_fake(
    x: torch.Tensor,
    conv_weight: torch.Tensor,
    conv_slots: torch.Tensor,
    fresh: torch.Tensor,
    accepted: torch.Tensor,
    conv_state: torch.Tensor,
    a: torch.Tensor,
    b: torch.Tensor,
    a_log: torch.Tensor,
    dt_bias: torch.Tensor,
    recurrent_state: torch.Tensor,
    query_start_loc: torch.Tensor,
    state_indices: torch.Tensor,
    num_seqs: torch.Tensor,
    num_tokens: torch.Tensor,
    output: torch.Tensor,
    z: torch.Tensor,
    norm_weight: torch.Tensor,
    delta: torch.Tensor,
    keys: torch.Tensor,
    decay: torch.Tensor,
    eps: float,
    scale: float,
    plan_handle: int,
) -> None:
    del x, conv_weight, conv_slots, fresh, accepted, conv_state, a, b, a_log, dt_bias
    del recurrent_state, query_start_loc, state_indices, num_seqs, num_tokens
    del output, z, norm_weight, delta, keys, decay, eps, scale, plan_handle


@torch.library.custom_op(
    "b12x::qwen_gdn_fused_decode_inplace",
    mutates_args=("conv_state", "recurrent_state", "output"),
)
def _qwen_gdn_fused_decode_inplace_op(
    x: torch.Tensor,
    conv_weight: torch.Tensor,
    conv_slots: torch.Tensor,
    fresh: torch.Tensor,
    accepted: torch.Tensor,
    conv_state: torch.Tensor,
    a: torch.Tensor,
    b: torch.Tensor,
    a_log: torch.Tensor,
    dt_bias: torch.Tensor,
    recurrent_state: torch.Tensor,
    query_start_loc: torch.Tensor,
    state_indices: torch.Tensor,
    num_seqs: torch.Tensor,
    num_tokens: torch.Tensor,
    output: torch.Tensor,
    z: torch.Tensor,
    norm_weight: torch.Tensor,
    eps: float,
    scale: float,
    plan_handle: int,
) -> None:
    state = require_prepared(
        plan_from_handle(plan_handle), "sequence.qwen_fused_verify", x.device
    )
    if not state.query.in_place:
        raise ValueError(
            "qwen_gdn_fused_decode_inplace requires an in-place plan (in_place=True)"
        )
    state.run_tensors(
        x,
        conv_weight,
        conv_slots,
        fresh,
        accepted,
        conv_state,
        a,
        b,
        a_log,
        dt_bias,
        recurrent_state,
        query_start_loc,
        state_indices,
        num_seqs,
        num_tokens,
        output,
        z,
        norm_weight,
        None,
        None,
        None,
        eps=eps,
        scale=scale,
    )


@_qwen_gdn_fused_decode_inplace_op.register_fake
def _qwen_gdn_fused_decode_inplace_fake(
    x: torch.Tensor,
    conv_weight: torch.Tensor,
    conv_slots: torch.Tensor,
    fresh: torch.Tensor,
    accepted: torch.Tensor,
    conv_state: torch.Tensor,
    a: torch.Tensor,
    b: torch.Tensor,
    a_log: torch.Tensor,
    dt_bias: torch.Tensor,
    recurrent_state: torch.Tensor,
    query_start_loc: torch.Tensor,
    state_indices: torch.Tensor,
    num_seqs: torch.Tensor,
    num_tokens: torch.Tensor,
    output: torch.Tensor,
    z: torch.Tensor,
    norm_weight: torch.Tensor,
    eps: float,
    scale: float,
    plan_handle: int,
) -> None:
    del x, conv_weight, conv_slots, fresh, accepted, conv_state, a, b, a_log, dt_bias
    del recurrent_state, query_start_loc, state_indices, num_seqs, num_tokens
    del output, z, norm_weight, eps, scale, plan_handle


def qwen_gdn_fused_verify_out(
    x: torch.Tensor,
    conv_weight: torch.Tensor,
    conv_slots: torch.Tensor,
    fresh: torch.Tensor,
    accepted: torch.Tensor,
    conv_state: torch.Tensor,
    a: torch.Tensor,
    b: torch.Tensor,
    a_log: torch.Tensor,
    dt_bias: torch.Tensor,
    recurrent_state: torch.Tensor,
    query_start_loc: torch.Tensor,
    state_indices: torch.Tensor,
    num_seqs: torch.Tensor,
    num_tokens: torch.Tensor,
    output: torch.Tensor,
    z: torch.Tensor,
    norm_weight: torch.Tensor,
    eps: float,
    scale: float,
    plan_handle: int,
    *,
    delta: torch.Tensor | None = None,
    keys: torch.Tensor | None = None,
    decay: torch.Tensor | None = None,
) -> None:
    """Invoke the prepared one-launch Qwen GDN fused verify/decode custom op."""
    if delta is None and keys is None and decay is None:
        torch.ops.b12x.qwen_gdn_fused_decode_inplace(
            x,
            conv_weight,
            conv_slots,
            fresh,
            accepted,
            conv_state,
            a,
            b,
            a_log,
            dt_bias,
            recurrent_state,
            query_start_loc,
            state_indices,
            num_seqs,
            num_tokens,
            output,
            z,
            norm_weight,
            float(eps),
            float(scale),
            plan_handle,
        )
    else:
        if delta is None or keys is None or decay is None:
            raise ValueError(
                "recorded Qwen fused verify requires all of delta, keys, and decay"
            )
        torch.ops.b12x.qwen_gdn_fused_verify_records(
            x,
            conv_weight,
            conv_slots,
            fresh,
            accepted,
            conv_state,
            a,
            b,
            a_log,
            dt_bias,
            recurrent_state,
            query_start_loc,
            state_indices,
            num_seqs,
            num_tokens,
            output,
            z,
            norm_weight,
            delta,
            keys,
            decay,
            float(eps),
            float(scale),
            plan_handle,
        )


def prepare_kda_fused_verify(
    binding,
    conv,
    *,
    retain_examples=True,
    plan=None,
    decay_mode="kda",
    round_normalized=False,
):
    """Explicitly opt into experimental fused KDA or scalar-GDN verification before capture.

    Requires recovery-mode KDA with equal heads (or ``decay_mode='scalar_gdn'``
    with divisible key/value heads), a four-tap dilation-one convolution without
    bias, BF16 rounding, recurrent tiles of 16 or 32, and at most eight
    verification positions. Sequence metadata must be shared. The fused kernel
    does not materialize the intermediate convolved output.

    Pass a session-prepared ``plan`` from ``plan_kda_fused_verify`` to reuse its
    compiled launcher without compiling outside ``PreparationSession``.

    With ``retain_examples=False``, later calls must supply ``binding``
    and ``conv`` operands with the prepared metadata and alias contract.
    """
    from ._fused_verify import prepare_kda_fused_verify as prepare_fused

    return prepare_fused(
        binding,
        conv,
        retain_examples=retain_examples,
        plan=plan,
        decay_mode=decay_mode,
        round_normalized=round_normalized,
    )


def run_kda_fused_verify(
    fused, *, binding=None, conv=None, lower_bound=-5.0, eps=1e-6, scale=None
):
    """Run the explicitly selected experimental fused verification on its operand device.

    The preparation restrictions in ``prepare_kda_fused_verify`` apply. Omit
    both operands to use retained examples, or provide both for dynamic
    execution. Planless operands inherit the prepared null-state and convolution
    semantics. Attached plans must agree without changing prepared capacities.
    Dynamic calls reject convolution bias. Mutable storage must not overlap
    live reads or other outputs;
    shapes, dtypes and compiled strides must match preparation. Scale and
    epsilon must be finite and positive; the gate lower bound finite and
    negative. Returns the supplied or retained output tensor.
    """
    from ._fused_verify import run_kda_fused_verify as run_fused

    return run_fused(
        fused, binding=binding, conv=conv, lower_bound=lower_bound, eps=eps, scale=scale
    )


__all__ = [
    "Binding",
    "Caps",
    "GdnConfig",
    "GdnQuery",
    "KdaBinding",
    "KdaCommitBinding",
    "KdaFusedVerifyQuery",
    "Plan",
    "QwenFusedVerifyQuery",
    "bind",
    "bind_kda",
    "bind_kda_commit",
    "gdn_decode_out",
    "is_qwen_fused_verify_supported",
    "is_supported",
    "plan",
    "plan_kda_fused_verify",
    "plan_qwen_fused_verify",
    "qwen_gdn_fused_verify_out",
    "invocation_from_tensors",
    "reference",
    "run",
    "run_kda",
    "run_kda_commit",
    "prepare_kda_fused_verify",
    "run_kda_fused_verify",
]
