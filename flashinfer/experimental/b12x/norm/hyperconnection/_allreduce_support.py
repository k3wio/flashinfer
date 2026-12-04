# Copyright (c) 2026 by the b12x authors.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#   http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Cutlass-free geometry, SM residency, and support predicates for fused GR AllReduce."""

from __future__ import annotations

import torch

from b12x._lib.gating import has_cutlass_dsl
from b12x._lib.utils.dsmem import get_active_sm_count

GR_ALLREDUCE_MAX_TOKENS = 128
GR_ALLREDUCE_STREAMS = 4
GR_ALLREDUCE_WORLD_SIZES = (2, 3, 4, 6, 8)
GR_ALLREDUCE_CLUSTER_SIZES = (1, 2, 4)
_GR_ALLREDUCE_TRANSPORTS = ("oneshot", "rsag")
_MAX_GR_CLUSTER_SIZE = 4


def _is_legal_gr_cluster_size(packs: int, cluster_size: int) -> bool:
    if isinstance(cluster_size, bool):
        return False
    cs = int(cluster_size)
    if cs not in GR_ALLREDUCE_CLUSTER_SIZES or packs <= 0 or packs % cs != 0:
        return False
    packs_per_cta = packs // cs
    threads = ((packs_per_cta + 31) // 32) * 32
    return 0 < threads <= 1024


def _default_gr_cluster_size(tokens: int, hidden: int) -> int:
    """Prefer single-CTA rows when the hidden dimension fits inside one CTA (<= 1024 packs)."""
    packs = int(hidden) // 8
    if _is_legal_gr_cluster_size(packs, 1):
        return 1
    cs = _MAX_GR_CLUSTER_SIZE if int(tokens) <= 4 else 1
    while cs < _MAX_GR_CLUSTER_SIZE and not _is_legal_gr_cluster_size(packs, cs):
        cs *= 2
    return cs


def _safe_gr_cluster_size(
    tokens: int,
    requested_cs: int,
    sm_count: int | None,
    *,
    hidden: int,
) -> int:
    """Resolve a rank-uniform cluster size and validate full-grid Lamport SM co-residency.

    Cluster selection depends strictly on ``(tokens, hidden, requested_cs)`` and never
    clamps down using local ``sm_count``, so every rank in a collective group chooses
    the identical ``cluster_size`` and RSAG pack ownership even under heterogeneous SM
    budgets, then fails closed if ``tokens * cluster_size > sm_count``.
    """
    if isinstance(requested_cs, bool):
        raise TypeError("cluster_size must be an int, not bool")
    tokens_i = int(tokens)
    cs = int(requested_cs)
    packs = int(hidden) // 8
    if not _is_legal_gr_cluster_size(packs, cs):
        raise ValueError(
            f"cluster_size={cs} is not legal for hidden={hidden} (packs={packs}); "
            f"expected one of {GR_ALLREDUCE_CLUSTER_SIZES}"
        )
    if tokens_i > 0 and sm_count is not None:
        sm_count_i = int(sm_count)
        if tokens_i * cs > sm_count_i:
            raise ValueError(
                f"ClusterGrAllReduceCombineNorm requires tokens * cluster_size <= available SMs "
                f"for deadlock-free co-residency, got {tokens_i} * {cs} > {sm_count_i}"
            )
    return cs


def _sm120_or_newer(device: torch.device | int | None) -> bool:
    if device is None or isinstance(device, bool):
        return False
    if isinstance(device, torch.device) and device.type != "cuda":
        return False
    try:
        major, _ = torch.cuda.get_device_capability(device)
    except Exception:
        return False
    return major >= 12


def _available_gr_sm_count(
    device_or_ordinal: torch.device | int | None,
    *,
    stream: object | None = None,
    available_sms: int | None = None,
) -> int | None:
    """Return active SM count, preferring explicit bound, then green context, then device."""
    if available_sms is not None:
        if isinstance(available_sms, bool):
            raise TypeError("available_sms must be an int or None, not bool")
        return int(available_sms)
    count = get_active_sm_count(device_or_ordinal, stream=stream)
    return count if count > 0 else None


def supports_fused_allreduce_combine_norm(
    device: torch.device,
    max_tokens: int,
    hidden_size: int,
    norm_dtype: torch.dtype,
    world_size: int,
    *,
    streams: int = GR_ALLREDUCE_STREAMS,
    cluster_size: int | None = None,
    available_sms: int | None = None,
    stream=None,
) -> bool:
    """Return True when SM120 fused Lamport-sentinel AllReduce + GR CombineNorm is supported.

    Verifies CuTeDSL availability, SM120+ architecture, 4-stream BF16 geometry, world size,
    and full-grid SM residency (respecting Green Context SM partitions or explicit
    ``available_sms``) so peer-spinning Lamport CTAs cannot deadlock from partial grid
    scheduling.
    """
    if not has_cutlass_dsl():
        return False
    if (
        any(isinstance(v, bool) for v in (max_tokens, hidden_size, world_size, streams))
        or isinstance(cluster_size, bool)
        or isinstance(available_sms, bool)
    ):
        return False
    max_tokens_i = int(max_tokens)
    hidden_i = int(hidden_size)
    if not (
        _sm120_or_newer(device)
        and int(streams) == GR_ALLREDUCE_STREAMS
        and 1 <= max_tokens_i <= GR_ALLREDUCE_MAX_TOKENS
        and hidden_i > 0
        and hidden_i % 8 == 0
        and norm_dtype in (torch.bfloat16, torch.float32)
        and int(world_size) in GR_ALLREDUCE_WORLD_SIZES
    ):
        return False
    packs = hidden_i // 8
    eff_cs = (
        _default_gr_cluster_size(max_tokens_i, hidden_i)
        if cluster_size is None
        else int(cluster_size)
    )
    if not _is_legal_gr_cluster_size(packs, eff_cs):
        return False
    sm_count = _available_gr_sm_count(
        device, stream=stream, available_sms=available_sms
    )
    if sm_count is None or sm_count <= 0:
        return False
    return sm_count >= max_tokens_i * eff_cs


__all__ = [
    "GR_ALLREDUCE_CLUSTER_SIZES",
    "GR_ALLREDUCE_MAX_TOKENS",
    "GR_ALLREDUCE_STREAMS",
    "GR_ALLREDUCE_WORLD_SIZES",
    "_GR_ALLREDUCE_TRANSPORTS",
    "_MAX_GR_CLUSTER_SIZE",
    "_available_gr_sm_count",
    "_default_gr_cluster_size",
    "_is_legal_gr_cluster_size",
    "_safe_gr_cluster_size",
    "_sm120_or_newer",
    "supports_fused_allreduce_combine_norm",
]
