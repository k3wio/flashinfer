"""PyTorch correctness oracles for learned low-rank HyperConnection math."""

from __future__ import annotations

import torch
import torch.nn.functional as F


def _logical_state(state: torch.Tensor, streams: int) -> torch.Tensor:
    if state.ndim != 2:
        raise ValueError(
            "state must have shape [tokens, streams * hidden_size], "
            f"got {tuple(state.shape)}"
        )
    width = int(state.shape[1])
    if streams <= 0 or width % streams != 0:
        raise ValueError(f"state width {width} must be divisible by streams={streams}")
    return state.unflatten(-1, (streams, width // streams))


def grouped_rmsnorm(
    state: torch.Tensor,
    weight: torch.Tensor,
    *,
    streams: int,
    eps: float,
    zero_centered: bool = True,
) -> torch.Tensor:
    """RMSNorm each stream with optional Gemma zero-centered affine weights."""
    logical = _logical_state(state, streams)
    if tuple(weight.shape) != (int(state.shape[1]),):
        raise ValueError(
            f"weight must have shape {(int(state.shape[1]),)}, "
            f"got {tuple(weight.shape)}"
        )
    normalized = logical.float() * torch.rsqrt(
        logical.float().square().mean(dim=-1, keepdim=True) + float(eps)
    )
    offset = 1.0 if zero_centered else 0.0
    return (normalized.flatten(-2) * (offset + weight.float())).to(state.dtype)


def scaled_silu(projected_down: torch.Tensor, *, streams: int) -> torch.Tensor:
    """Apply the bottleneck activation ``SiLU(projected_down / streams)``."""
    return F.silu(projected_down / int(streams))


def gate_mean(
    normalized: torch.Tensor,
    gate_logits: torch.Tensor,
    *,
    streams: int,
) -> torch.Tensor:
    """Sigmoid-gate normalized streams and return their hidden-wise mean."""
    logical = _logical_state(normalized, streams)
    if gate_logits.shape != normalized.shape:
        raise ValueError(
            "gate_logits must match normalized shape, got "
            f"{tuple(gate_logits.shape)} and {tuple(normalized.shape)}"
        )
    gate = torch.sigmoid(gate_logits).view_as(logical)
    return (gate * logical).mean(dim=1).to(normalized.dtype)


def combine(
    state: torch.Tensor,
    block_output: torch.Tensor,
    injection_logits: torch.Tensor,
    *,
    streams: int,
) -> torch.Tensor:
    """Inject one block output into every stream and round to state dtype."""
    logical = _logical_state(state, streams)
    tokens, _, hidden_size = map(int, logical.shape)
    if tuple(block_output.shape) != (tokens, hidden_size):
        raise ValueError(
            f"block_output must have shape {(tokens, hidden_size)}, "
            f"got {tuple(block_output.shape)}"
        )
    if tuple(injection_logits.shape) != (tokens, streams):
        raise ValueError(
            f"injection_logits must have shape {(tokens, streams)}, "
            f"got {tuple(injection_logits.shape)}"
        )
    scale = 2.0 * torch.sigmoid(injection_logits.float() / streams)
    combined = logical.float() + block_output.float().unsqueeze(1) * scale.unsqueeze(-1)
    return combined.flatten(-2).to(state.dtype)


def combine_norm(
    state: torch.Tensor,
    block_output: torch.Tensor,
    injection_logits: torch.Tensor,
    next_norm_weight: torch.Tensor,
    *,
    streams: int,
    eps: float,
    zero_centered: bool = True,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Combine, round, then normalize using the rounded multi-stream state."""
    combined = combine(
        state,
        block_output,
        injection_logits,
        streams=streams,
    ).to(state.dtype)
    normalized = grouped_rmsnorm(
        combined,
        next_norm_weight,
        streams=streams,
        eps=eps,
        zero_centered=zero_centered,
    )
    return combined, normalized


def fused_allreduce_combine_norm(
    rank_partials: list[torch.Tensor] | tuple[torch.Tensor, ...],
    state: torch.Tensor,
    injection_logits: torch.Tensor,
    next_norm_weight: torch.Tensor | None = None,
    *,
    streams: int = 4,
    eps: float = 1e-6,
    zero_centered: bool = True,
    emit_norm: bool = True,
    rank_addends: list[torch.Tensor] | tuple[torch.Tensor, ...] | None = None,
    steering_basis: torch.Tensor | None = None,
    steering_token_scale: torch.Tensor | None = None,
    steering_strength: float = 0.0,
) -> tuple[torch.Tensor, torch.Tensor | None]:
    """PyTorch oracle for fused rank-order AllReduce + optional steering + GR Combine/Norm."""
    if not rank_partials:
        raise ValueError("rank_partials must be non-empty")
    if rank_addends is not None and len(rank_addends) != len(rank_partials):
        raise ValueError("rank_addends length must match rank_partials")
    acc = None
    for idx, partial in enumerate(rank_partials):
        value = partial.to(torch.bfloat16)
        if rank_addends is not None:
            value = (value + rank_addends[idx].to(torch.bfloat16)).to(torch.bfloat16)
        acc = value.float() if acc is None else (acc + value.float())
    reduced = acc.to(torch.bfloat16)

    if (
        steering_basis is not None
        and steering_token_scale is not None
        and float(steering_strength) != 0.0
    ):
        if steering_basis.shape != (2, reduced.shape[1]):
            raise ValueError(
                f"steering_basis must have shape (2, {reduced.shape[1]}), got {tuple(steering_basis.shape)}"
            )
        eff_scale = steering_token_scale.reshape(-1).float() * float(steering_strength)
        active = eff_scale != 0.0
        if bool(active.any().item()):
            basis_f = steering_basis.float()
            y_f = reduced.float()
            dot0 = (y_f * basis_f[0]).sum(dim=-1, keepdim=True)
            dot1 = (y_f * basis_f[1]).sum(dim=-1, keepdim=True)
            steered = (
                y_f
                - (eff_scale[:, None] * dot0) * basis_f[0]
                - (eff_scale[:, None] * dot1) * basis_f[1]
            ).to(torch.bfloat16)
            reduced = torch.where(active[:, None], steered, reduced)

    if not emit_norm:
        return (
            combine(state, reduced, injection_logits, streams=streams),
            None,
        )
    if next_norm_weight is None:
        raise ValueError("emit_norm=True requires next_norm_weight")
    return combine_norm(
        state,
        reduced,
        injection_logits,
        next_norm_weight,
        streams=streams,
        eps=eps,
        zero_centered=zero_centered,
    )


__all__ = [
    "grouped_rmsnorm",
    "scaled_silu",
    "gate_mean",
    "combine",
    "combine_norm",
    "fused_allreduce_combine_norm",
]
