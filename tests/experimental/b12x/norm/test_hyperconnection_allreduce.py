"""Tests for SM120 fused Lamport-sentinel PCIe AllReduce + 4-stream GR CombineNorm."""

from __future__ import annotations

import pytest
import torch

from b12x.norm import hyperconnection as hc
from b12x.norm.hyperconnection._allreduce_support import (
    GR_ALLREDUCE_CLUSTER_SIZES,
    GR_ALLREDUCE_MAX_TOKENS,
    _default_gr_cluster_size,
    _is_legal_gr_cluster_size,
    _safe_gr_cluster_size,
    supports_fused_allreduce_combine_norm,
)


def _orthonormal_rank2(hidden: int, *, seed: int = 0) -> torch.Tensor:
    gen = torch.Generator().manual_seed(seed)
    mat = torch.randn((hidden, 2), generator=gen, dtype=torch.float32)
    q, _ = torch.linalg.qr(mat)
    return q.T.contiguous()


def test_gr_cluster_size_legality_and_coresidency():
    # Qwen3.8 hidden=2560 -> packs=320, divisible by 1, 2, 4 (8 is rejected, never silently clamped)
    assert GR_ALLREDUCE_CLUSTER_SIZES == (1, 2, 4)
    assert _is_legal_gr_cluster_size(320, 1)
    assert _is_legal_gr_cluster_size(320, 2)
    assert _is_legal_gr_cluster_size(320, 4)
    assert not _is_legal_gr_cluster_size(320, 8)
    assert not _is_legal_gr_cluster_size(320, 3)
    assert not _is_legal_gr_cluster_size(320, 0)
    assert not _is_legal_gr_cluster_size(320, True)

    # Default selector keeps single-CTA rows (cs=1) when hidden fits in one CTA (<= 1024 packs)
    for m in (1, 2, 4, 8, 16, 64):
        assert _default_gr_cluster_size(m, 2560) == 1
    # Hidden > 8192 (packs=1280 > 1024) selects smallest legal cluster_size (2) even for M=8
    assert _default_gr_cluster_size(8, 10240) == 2
    assert _is_legal_gr_cluster_size(10240 // 8, _default_gr_cluster_size(8, 10240))

    # Deterministic rank-uniform selection when SM budget covers tokens * cs
    assert _safe_gr_cluster_size(1, 4, 110, hidden=2560) == 4
    assert _safe_gr_cluster_size(4, 4, 110, hidden=2560) == 4
    assert _safe_gr_cluster_size(8, 1, 110, hidden=2560) == 1
    assert _safe_gr_cluster_size(64, 1, 110, hidden=2560) == 1

    # Fail closed on illegal cluster_size=8 or insufficient SM budget (never silently clamp across ranks)
    with pytest.raises(ValueError, match="not legal"):
        _safe_gr_cluster_size(1, 8, 110, hidden=2560)
    with pytest.raises(TypeError, match="bool"):
        _safe_gr_cluster_size(1, True, 110, hidden=2560)
    with pytest.raises(ValueError, match="co-residency"):
        _safe_gr_cluster_size(8, 4, 24, hidden=2560)
    with pytest.raises(ValueError, match="co-residency"):
        _safe_gr_cluster_size(8, 2, 10, hidden=16384)


def test_gr_kernel_constructor_validation():
    pytest.importorskip("cutlass")
    from b12x.norm.hyperconnection._allreduce_combine_norm import (
        ClusterGrAllReduceCombineNorm,
    )

    for cs in (1, 2, 4):
        for emit_norm in (False, True):
            for has_addend in (False, True):
                for has_steering in (False, True):
                    kernel = ClusterGrAllReduceCombineNorm(
                        2560,
                        2,
                        0,
                        1e-6,
                        False,
                        cluster_size=cs,
                        emit_norm=emit_norm,
                        has_addend=has_addend,
                        has_steering=has_steering,
                        release_dependents=True,
                    )
                    assert kernel.packs == 320
                    assert kernel.packs_per_cta == 320 // cs
                    assert kernel.threads % 32 == 0
                    assert kernel.early_pdl is (cs == 1)

    rsag_k = ClusterGrAllReduceCombineNorm(
        2560,
        2,
        0,
        1e-6,
        False,
        cluster_size=1,
        release_dependents=True,
        transport="rsag",
    )
    assert rsag_k.early_pdl is False

    no_pdl_k = ClusterGrAllReduceCombineNorm(
        2560, 2, 0, 1e-6, False, cluster_size=1, release_dependents=False
    )
    assert no_pdl_k.early_pdl is False

    with pytest.raises(ValueError, match="streams"):
        ClusterGrAllReduceCombineNorm(2560, 2, 0, 1e-6, False, streams=2)
    with pytest.raises(ValueError, match="multiple of 8"):
        ClusterGrAllReduceCombineNorm(2564, 2, 0, 1e-6, False)
    with pytest.raises(ValueError, match="world_size"):
        ClusterGrAllReduceCombineNorm(2560, 1, 0, 1e-6, False)
    with pytest.raises(ValueError, match="rank"):
        ClusterGrAllReduceCombineNorm(2560, 2, 2, 1e-6, False)
    with pytest.raises(ValueError, match="transport"):
        ClusterGrAllReduceCombineNorm(2560, 2, 0, 1e-6, False, transport="ring")
    with pytest.raises(ValueError, match="cluster_size"):
        ClusterGrAllReduceCombineNorm(2560, 2, 0, 1e-6, False, cluster_size=8)


def test_compile_fused_allreduce_combine_norm_validation(
    monkeypatch: pytest.MonkeyPatch,
):
    pytest.importorskip("cutlass")
    from b12x.norm.hyperconnection import _allreduce_combine_norm as mod

    # Non-SM120 device must fail closed before compilation.
    monkeypatch.setattr(mod, "_sm120_or_newer", lambda _dev: False)
    with pytest.raises(RuntimeError, match="SM120"):
        mod.compile_fused_allreduce_combine_norm(0, 2560, 2, 0, 1e-6, torch.float32)

    # On SM120, invalid norm_dtype, transport, and cluster_size must fail closed.
    monkeypatch.setattr(mod, "_sm120_or_newer", lambda _dev: True)
    with pytest.raises(ValueError, match="norm_dtype"):
        mod.compile_fused_allreduce_combine_norm(0, 2560, 2, 0, 1e-6, torch.float16)
    with pytest.raises(ValueError, match="norm_dtype"):
        mod.compile_fused_allreduce_combine_norm(0, 2560, 2, 0, 1e-6, torch.int32)
    with pytest.raises(ValueError, match="transport"):
        mod.compile_fused_allreduce_combine_norm(
            0, 2560, 2, 0, 1e-6, torch.float32, transport="ring"
        )
    with pytest.raises(ValueError, match="not legal"):
        mod.compile_fused_allreduce_combine_norm(
            0, 2560, 2, 0, 1e-6, torch.float32, cluster_size=8
        )


def test_supports_fused_allreduce_combine_norm_cpu_rejected():
    assert not supports_fused_allreduce_combine_norm(
        torch.device("cpu"), 8, 2560, torch.float32, 2
    )
    assert not supports_fused_allreduce_combine_norm(
        torch.device("cpu"), GR_ALLREDUCE_MAX_TOKENS + 1, 2560, torch.float32, 2
    )
    assert not supports_fused_allreduce_combine_norm(
        torch.device("cpu"), 8, 2560, torch.float16, 2
    )


def test_pcie_preparation_source_dependencies_fingerprint():
    from b12x.comm.pcie import _collective_tuning, _preparation

    assert len(_preparation.__b12x_source_dependencies__) == 5
    fp = _collective_tuning.TUNING.source_fingerprint
    assert isinstance(fp, str) and len(fp) >= 16


def test_reference_fused_allreduce_combine_norm_parity_and_steering():
    torch.manual_seed(7)
    tokens, hidden = 8, 2560
    x0 = torch.randn(tokens, hidden, dtype=torch.bfloat16)
    x1 = torch.randn(tokens, hidden, dtype=torch.bfloat16)
    a0 = torch.randn(tokens, hidden, dtype=torch.bfloat16)
    a1 = torch.randn(tokens, hidden, dtype=torch.bfloat16)
    state = torch.randn(tokens, 4 * hidden, dtype=torch.bfloat16)
    # Non-contiguous column slice matching Qwen3.8 packed_down_injection output (stride=336)
    packed_proj = torch.randn(tokens, 336, dtype=torch.bfloat16)
    logits = packed_proj[:, 320:324]
    assert not logits.is_contiguous() and logits.stride() == (336, 1)
    nw = torch.randn(4 * hidden, dtype=torch.float32)

    # Default zero_centered=True aligns with combine_norm() default
    reduced = (x0.float() + x1.float()).to(torch.bfloat16)
    comb_zc, norm_zc = hc.reference.fused_allreduce_combine_norm(
        (x0, x1), state, logits, nw, eps=1e-6
    )
    comb_zc_ref, norm_zc_ref = hc.reference.combine_norm(
        state, reduced, logits, nw, streams=4, eps=1e-6
    )
    assert torch.equal(comb_zc, comb_zc_ref)
    assert torch.equal(norm_zc, norm_zc_ref)

    # Unsteered parity with explicit rank-order reduction + combine_norm (zero_centered=False)
    comb, norm = hc.reference.fused_allreduce_combine_norm(
        (x0, x1), state, logits, nw, eps=1e-6, zero_centered=False
    )
    comb_ref, norm_ref = hc.reference.combine_norm(
        state, reduced, logits, nw, streams=4, eps=1e-6, zero_centered=False
    )
    assert torch.equal(comb, comb_ref)
    assert torch.equal(norm, norm_ref)

    # emit_norm=False matches combine()
    comb_only, norm_none = hc.reference.fused_allreduce_combine_norm(
        (x0, x1), state, logits, None, emit_norm=False
    )
    assert norm_none is None
    assert torch.equal(comb_only, comb_ref)

    # Per-rank BF16 addend parity (routed + shared fusion)
    comb_add, norm_add = hc.reference.fused_allreduce_combine_norm(
        (x0, x1),
        state,
        logits,
        nw,
        eps=1e-6,
        zero_centered=False,
        rank_addends=(a0, a1),
    )
    r0 = (x0 + a0).to(torch.bfloat16)
    r1 = (x1 + a1).to(torch.bfloat16)
    red_add = (r0.float() + r1.float()).to(torch.bfloat16)
    c_add_ref, n_add_ref = hc.reference.combine_norm(
        state, red_add, logits, nw, streams=4, eps=1e-6, zero_centered=False
    )
    assert torch.equal(comb_add, c_add_ref)
    assert torch.equal(norm_add, n_add_ref)

    # Rank-2 steering: scale=0.0 must be bit-exact with unsteered
    basis = _orthonormal_rank2(hidden, seed=13)
    token_scale_zero = torch.zeros(tokens, 1, dtype=torch.float32)
    comb_z, norm_z = hc.reference.fused_allreduce_combine_norm(
        (x0, x1),
        state,
        logits,
        nw,
        eps=1e-6,
        zero_centered=False,
        steering_basis=basis,
        steering_token_scale=token_scale_zero,
        steering_strength=0.85,
    )
    assert torch.equal(comb_z, comb_ref)
    assert torch.equal(norm_z, norm_ref)

    # steering_strength=0.0 with Inf/NaN token_scale must bypass steering cleanly
    token_scale_inf = torch.tensor(
        [float("inf"), float("nan")] * (tokens // 2), dtype=torch.float32
    ).unsqueeze(1)
    comb_s0, norm_s0 = hc.reference.fused_allreduce_combine_norm(
        (x0, x1),
        state,
        logits,
        nw,
        eps=1e-6,
        zero_centered=False,
        steering_basis=basis,
        steering_token_scale=token_scale_inf,
        steering_strength=0.0,
    )
    assert torch.equal(comb_s0, comb_ref)
    assert torch.equal(norm_s0, norm_ref)

    # Mixed active/inactive token scales: inactive rows remain bit-exact, active rows steer
    token_scale_mixed = torch.tensor(
        [0.0, 1.0, 0.5, 0.0, 1.0, 0.0, 0.25, 0.0], dtype=torch.float32
    ).unsqueeze(1)
    comb_m, norm_m = hc.reference.fused_allreduce_combine_norm(
        (x0, x1),
        state,
        logits,
        nw,
        eps=1e-6,
        zero_centered=False,
        steering_basis=basis,
        steering_token_scale=token_scale_mixed,
        steering_strength=1.0,
    )
    for row in (0, 3, 5, 7):
        assert torch.equal(comb_m[row], comb_ref[row])
        assert torch.equal(norm_m[row], norm_ref[row])
    for row in (1, 2, 4, 6):
        assert not torch.equal(comb_m[row], comb_ref[row])
        # With strength=1.0 and scale=1.0, steered y must be orthogonal to basis
        if row in (1, 4):
            y_f = reduced[row].float()
            d0 = torch.dot(y_f, basis[0])
            d1 = torch.dot(y_f, basis[1])
            steered_row = (y_f - d0 * basis[0] - d1 * basis[1]).to(torch.bfloat16)
            assert abs(torch.dot(steered_row.float(), basis[0]).item()) < 5e-2
            assert abs(torch.dot(steered_row.float(), basis[1]).item()) < 5e-2


def _rel_l2(actual: torch.Tensor, expected: torch.Tensor) -> float:
    return float(
        (actual.float() - expected.float()).norm()
        / expected.float().norm().clamp_min(1e-6)
    )


def _assert_ranks_equal(
    tensor_cpu: torch.Tensor, world_size: int, dist_mod, label: str
) -> None:
    gathered = [torch.empty_like(tensor_cpu) for _ in range(world_size)]
    dist_mod.all_gather(gathered, tensor_cpu)
    for peer in range(1, world_size):
        assert torch.equal(
            gathered[0].view(torch.uint16), gathered[peer].view(torch.uint16)
        ), f"{label}: rank 0 and rank {peer} diverged"


def _tp2_worker(
    rank: int, world_size: int, init_method: str, cases: list[dict], results
):
    import traceback
    from datetime import timedelta

    import torch.distributed as dist

    from b12x.comm.pcie.pcie_oneshot import PCIeOneshotAllReducePool
    from b12x.norm.hyperconnection import (
        compile_fused_allreduce_combine_norm,
        oneshot_channel_sentinel_params,
        supports_fused_allreduce_combine_norm,
    )
    from b12x.preparation import load_programs

    torch.cuda.set_device(rank)
    device = torch.device("cuda", rank)
    dist.init_process_group(
        backend="gloo",
        init_method=init_method,
        rank=rank,
        world_size=world_size,
        timeout=timedelta(seconds=120),
    )
    pool = None
    try:
        max_bytes = max(2 * 1024 * 1024, 128 * 2560 * 2)
        pool = PCIeOneshotAllReducePool.from_process_group(
            process_group=dist.group.WORLD,
            device=device,
            max_input_bytes=max_bytes,
            max_size=max_bytes,
        )
        eager_channel_id = "fused-gr-eager"
        pool.prepare_channels((eager_channel_id,))
        channel = pool.for_stream(channel_id=eager_channel_id)
        for idx, case in enumerate(cases):
            tokens = case["tokens"]
            hidden = 2560
            emit_norm = case["emit_norm"]
            has_addend = case["has_addend"]
            has_steering = case["has_steering"]
            assert supports_fused_allreduce_combine_norm(
                device, tokens, hidden, torch.float32, world_size
            )
            gen = torch.Generator(device="cpu").manual_seed(100 + idx)
            x_all = [
                torch.randn(tokens, hidden, generator=gen, dtype=torch.bfloat16)
                for _ in range(world_size)
            ]
            a_all = [
                torch.randn(tokens, hidden, generator=gen, dtype=torch.bfloat16)
                for _ in range(world_size)
            ]
            state_cpu = torch.randn(
                tokens, 4 * hidden, generator=gen, dtype=torch.bfloat16
            )
            packed_cpu = torch.randn(tokens, 336, generator=gen, dtype=torch.bfloat16)
            logits_cpu = packed_cpu[:, 320:324]
            nw_cpu = torch.randn(4 * hidden, generator=gen, dtype=torch.float32)
            basis_cpu = _orthonormal_rank2(hidden, seed=200 + idx)
            tscale_cpu = torch.tensor(
                [0.0 if i % 2 == 0 else 1.0 for i in range(tokens)],
                dtype=torch.float32,
            ).unsqueeze(1)
            strength = 0.75 if has_steering else 0.0

            x = x_all[rank].to(device)
            addend = a_all[rank].to(device) if has_addend else None
            state = state_cpu.to(device)
            logits = packed_cpu.to(device)[:, 320:324]
            nw = nw_cpu.to(device) if emit_norm else None
            basis = basis_cpu.to(device) if has_steering else None
            tscale = tscale_cpu.to(device) if has_steering else None
            combined = torch.empty_like(state)
            normalized = torch.empty_like(state) if emit_norm else None

            runner = compile_fused_allreduce_combine_norm(
                rank,
                hidden,
                world_size,
                rank,
                1e-6,
                torch.float32,
                zero_centered=False,
                emit_norm=emit_norm,
                has_addend=has_addend,
                has_steering=has_steering,
                device_slot_selection=False,
                slot_bias=0,
                release_dependents=False,
            )
            load_programs(runner)
            (
                peer_addr,
                sig_addr,
                shard_packs,
                ready_packs,
                _,
                _,
            ) = oneshot_channel_sentinel_params(channel, capturing=False)

            # Verify fail-closed co-residency, contract, alignment, and aliasing guards.
            if tokens == 8 and idx == 1:
                cur_stream = torch.cuda.current_stream(device)
                with pytest.raises(ValueError, match="co-residency"):
                    runner(
                        peer_addr,
                        sig_addr,
                        x,
                        state,
                        logits,
                        combined,
                        norm_weight=nw,
                        normalized=normalized,
                        shard_packs=shard_packs,
                        payload_ready_region_packs=ready_packs,
                        input_addend=addend,
                        steering_basis=basis,
                        steering_token_scale=tscale,
                        steering_strength=strength,
                        stream=cur_stream,
                        available_sms=4,
                    )
                with pytest.raises(ValueError, match="norm_weight"):
                    runner(
                        peer_addr,
                        sig_addr,
                        x,
                        state,
                        logits,
                        combined,
                        norm_weight=nw.to(torch.bfloat16),
                        normalized=normalized,
                        shard_packs=shard_packs,
                        payload_ready_region_packs=ready_packs,
                        stream=cur_stream,
                    )
                with pytest.raises(ValueError, match="x must be"):
                    runner(
                        peer_addr,
                        sig_addr,
                        x.float(),
                        state,
                        logits,
                        combined,
                        norm_weight=nw,
                        normalized=normalized,
                        shard_packs=shard_packs,
                        payload_ready_region_packs=ready_packs,
                        stream=cur_stream,
                    )
                with pytest.raises(ValueError, match="has_addend=False"):
                    runner(
                        peer_addr,
                        sig_addr,
                        x,
                        state,
                        logits,
                        combined,
                        norm_weight=nw,
                        normalized=normalized,
                        shard_packs=shard_packs,
                        payload_ready_region_packs=ready_packs,
                        input_addend=x,
                        stream=cur_stream,
                    )
                with pytest.raises(ValueError, match="has_steering=False"):
                    runner(
                        peer_addr,
                        sig_addr,
                        x,
                        state,
                        logits,
                        combined,
                        norm_weight=nw,
                        normalized=normalized,
                        shard_packs=shard_packs,
                        payload_ready_region_packs=ready_packs,
                        steering_basis=basis_cpu.to(device),
                        steering_token_scale=tscale_cpu.to(device),
                        stream=cur_stream,
                    )
                with pytest.raises(ValueError, match="at most"):
                    too_many = GR_ALLREDUCE_MAX_TOKENS + 1
                    runner(
                        peer_addr,
                        sig_addr,
                        torch.zeros(
                            (too_many, hidden), dtype=torch.bfloat16, device=device
                        ),
                        torch.zeros(
                            (too_many, 4 * hidden), dtype=torch.bfloat16, device=device
                        ),
                        torch.zeros((too_many, 4), dtype=torch.bfloat16, device=device),
                        torch.zeros(
                            (too_many, 4 * hidden), dtype=torch.bfloat16, device=device
                        ),
                        norm_weight=nw,
                        normalized=torch.zeros(
                            (too_many, 4 * hidden), dtype=torch.bfloat16, device=device
                        ),
                        shard_packs=too_many * (hidden // 8),
                        payload_ready_region_packs=ready_packs,
                        stream=cur_stream,
                    )
                with pytest.raises(ValueError, match="shard_packs"):
                    runner(
                        peer_addr,
                        sig_addr,
                        x,
                        state,
                        logits,
                        combined,
                        norm_weight=nw,
                        normalized=normalized,
                        shard_packs=1,
                        payload_ready_region_packs=ready_packs,
                        stream=cur_stream,
                    )
                with pytest.raises(ValueError, match="payload_ready_region_packs"):
                    runner(
                        peer_addr,
                        sig_addr,
                        x,
                        state,
                        logits,
                        combined,
                        norm_weight=nw,
                        normalized=normalized,
                        shard_packs=shard_packs,
                        payload_ready_region_packs=-1,
                        stream=cur_stream,
                    )
                # Unaligned tensor check (2-byte misaligned contiguous view)
                unaligned_flat = torch.zeros(
                    tokens * hidden + 1, dtype=torch.bfloat16, device=device
                )
                unaligned_x = unaligned_flat[1:].view(tokens, hidden)
                with pytest.raises(ValueError, match="16-byte aligned"):
                    runner(
                        peer_addr,
                        sig_addr,
                        unaligned_x,
                        state,
                        logits,
                        combined,
                        norm_weight=nw,
                        normalized=normalized,
                        shard_packs=shard_packs,
                        payload_ready_region_packs=ready_packs,
                        stream=cur_stream,
                    )
                # Output/output and output/input overlap checks
                with pytest.raises(ValueError, match="overlap"):
                    runner(
                        peer_addr,
                        sig_addr,
                        x,
                        state,
                        logits,
                        combined,
                        norm_weight=nw,
                        normalized=combined,
                        shard_packs=shard_packs,
                        payload_ready_region_packs=ready_packs,
                        stream=cur_stream,
                    )
                with pytest.raises(ValueError, match="overlap"):
                    runner(
                        peer_addr,
                        sig_addr,
                        x,
                        state,
                        logits,
                        combined,
                        norm_weight=nw,
                        normalized=state,
                        shard_packs=shard_packs,
                        payload_ready_region_packs=ready_packs,
                        stream=cur_stream,
                    )
                big_state = torch.zeros(
                    (tokens + 1, 4 * hidden), dtype=torch.bfloat16, device=device
                )
                with pytest.raises(ValueError, match="partially overlap"):
                    runner(
                        peer_addr,
                        sig_addr,
                        x,
                        big_state[:tokens],
                        logits,
                        big_state[1:],
                        norm_weight=nw,
                        normalized=normalized,
                        shard_packs=shard_packs,
                        payload_ready_region_packs=ready_packs,
                        stream=cur_stream,
                    )

            if has_addend and tokens == 8:
                with pytest.raises(ValueError, match="has_addend=True"):
                    runner(
                        peer_addr,
                        sig_addr,
                        x,
                        state,
                        logits,
                        combined,
                        norm_weight=nw,
                        normalized=normalized,
                        shard_packs=shard_packs,
                        payload_ready_region_packs=ready_packs,
                        input_addend=None,
                        steering_basis=basis,
                        steering_token_scale=tscale,
                        steering_strength=strength,
                        stream=torch.cuda.current_stream(device),
                    )
            if has_steering and tokens == 8:
                with pytest.raises(ValueError, match="has_steering=True"):
                    runner(
                        peer_addr,
                        sig_addr,
                        x,
                        state,
                        logits,
                        combined,
                        norm_weight=nw,
                        normalized=normalized,
                        shard_packs=shard_packs,
                        payload_ready_region_packs=ready_packs,
                        input_addend=addend,
                        steering_basis=None,
                        steering_token_scale=tscale,
                        steering_strength=strength,
                        stream=torch.cuda.current_stream(device),
                    )

            dist.barrier()
            runner(
                peer_addr,
                sig_addr,
                x,
                state,
                logits,
                combined,
                norm_weight=nw,
                normalized=normalized,
                shard_packs=shard_packs,
                payload_ready_region_packs=ready_packs,
                input_addend=addend,
                steering_basis=basis,
                steering_token_scale=tscale,
                steering_strength=strength,
                stream=torch.cuda.current_stream(device),
            )
            torch.cuda.synchronize(device)
            dist.barrier()

            comb_cpu = combined.cpu()
            _assert_ranks_equal(comb_cpu, world_size, dist, f"case{idx}.combined")
            comb_ref, norm_ref = hc.reference.fused_allreduce_combine_norm(
                x_all,
                state_cpu,
                logits_cpu,
                nw_cpu if emit_norm else None,
                streams=4,
                eps=1e-6,
                zero_centered=False,
                emit_norm=emit_norm,
                rank_addends=a_all if has_addend else None,
                steering_basis=basis_cpu if has_steering else None,
                steering_token_scale=tscale_cpu if has_steering else None,
                steering_strength=strength,
            )
            assert _rel_l2(comb_cpu, comb_ref) < 2e-3
            torch.testing.assert_close(comb_cpu, comb_ref, rtol=2e-2, atol=2e-2)
            if emit_norm:
                norm_cpu = normalized.cpu()
                _assert_ranks_equal(norm_cpu, world_size, dist, f"case{idx}.normalized")
                assert _rel_l2(norm_cpu, norm_ref) < 2e-3
                torch.testing.assert_close(norm_cpu, norm_ref, rtol=2e-2, atol=2e-2)

            # Verify has_steering=True with token_scale==0 rows is bit-exact with has_steering=False,
            # and steering_strength==0.0 with Inf token_scale bypasses steering without NaN.
            if has_steering and emit_norm and not has_addend:
                unsteered_runner = compile_fused_allreduce_combine_norm(
                    rank,
                    hidden,
                    world_size,
                    rank,
                    1e-6,
                    torch.float32,
                    zero_centered=False,
                    emit_norm=True,
                    has_addend=False,
                    has_steering=False,
                    device_slot_selection=False,
                    slot_bias=0,
                    release_dependents=False,
                )
                load_programs(unsteered_runner)
                comb_u = torch.empty_like(state)
                norm_u = torch.empty_like(state)
                dist.barrier()
                unsteered_runner(
                    peer_addr,
                    sig_addr,
                    x,
                    state,
                    logits,
                    comb_u,
                    norm_weight=nw,
                    normalized=norm_u,
                    shard_packs=shard_packs,
                    payload_ready_region_packs=ready_packs,
                    stream=torch.cuda.current_stream(device),
                )
                torch.cuda.synchronize(device)
                dist.barrier()
                for row_i in range(0, tokens, 2):
                    assert torch.equal(
                        combined[row_i].view(torch.uint16),
                        comb_u[row_i].view(torch.uint16),
                    )
                    assert torch.equal(
                        normalized[row_i].view(torch.uint16),
                        norm_u[row_i].view(torch.uint16),
                    )
                comb_s0 = torch.empty_like(state)
                norm_s0 = torch.empty_like(state)
                tscale_inf = torch.full_like(tscale, float("inf"))
                dist.barrier()
                runner(
                    peer_addr,
                    sig_addr,
                    x,
                    state,
                    logits,
                    comb_s0,
                    norm_weight=nw,
                    normalized=norm_s0,
                    shard_packs=shard_packs,
                    payload_ready_region_packs=ready_packs,
                    steering_basis=basis,
                    steering_token_scale=tscale_inf,
                    steering_strength=0.0,
                    stream=torch.cuda.current_stream(device),
                )
                torch.cuda.synchronize(device)
                dist.barrier()
                assert torch.equal(
                    comb_s0.view(torch.uint16), comb_u.view(torch.uint16)
                )
                assert torch.equal(
                    norm_s0.view(torch.uint16), norm_u.view(torch.uint16)
                )

        # Verify CUDA graph capture and 4 replays across Lamport double-buffer epochs
        # with Early PDL enabled, poisoned outputs, and zero steady-state allocation.
        channel_id = "fused-gr-graph-8"
        pool.prepare_channels((channel_id,))
        tokens, hidden = 8, 2560
        graph_runner = compile_fused_allreduce_combine_norm(
            rank,
            hidden,
            world_size,
            rank,
            1e-6,
            torch.float32,
            zero_centered=False,
            emit_norm=True,
            has_addend=True,
            has_steering=True,
            device_slot_selection=True,
            slot_bias=0,
            release_dependents=True,
        )
        load_programs(graph_runner)
        x_g = torch.zeros((tokens, hidden), dtype=torch.bfloat16, device=device)
        a_g = torch.zeros((tokens, hidden), dtype=torch.bfloat16, device=device)
        state_g = torch.zeros((tokens, 4 * hidden), dtype=torch.bfloat16, device=device)
        packed_g = torch.zeros((tokens, 336), dtype=torch.bfloat16, device=device)
        logits_g = packed_g[:, 320:324]
        nw_g = torch.ones((4 * hidden,), dtype=torch.float32, device=device)
        basis_g = _orthonormal_rank2(hidden, seed=777).to(device)
        tscale_g = torch.tensor(
            [0.0 if i % 2 == 0 else 1.0 for i in range(tokens)],
            dtype=torch.float32,
            device=device,
        ).unsqueeze(1)
        comb_g = torch.empty_like(state_g)
        norm_g = torch.empty_like(state_g)
        graph = torch.cuda.CUDAGraph()
        try:
            dist.barrier()
            with pool.capture(channel_id=channel_id) as cap_channel:
                with torch.cuda.graph(graph):
                    p_addr, s_addr, sp, rp, dev_sel, bias = (
                        oneshot_channel_sentinel_params(cap_channel, capturing=True)
                    )
                    assert dev_sel is True and bias == 0
                    graph_runner(
                        p_addr,
                        s_addr,
                        x_g,
                        state_g,
                        logits_g,
                        comb_g,
                        norm_weight=nw_g,
                        normalized=norm_g,
                        shard_packs=sp,
                        payload_ready_region_packs=rp,
                        input_addend=a_g,
                        steering_basis=basis_g,
                        steering_token_scale=tscale_g,
                        steering_strength=0.6,
                        stream=torch.cuda.current_stream(device),
                    )
            for step in range(4):
                gen = torch.Generator(device="cpu").manual_seed(900 + step)
                x_all = [
                    torch.randn(tokens, hidden, generator=gen, dtype=torch.bfloat16)
                    for _ in range(world_size)
                ]
                a_all = [
                    torch.randn(tokens, hidden, generator=gen, dtype=torch.bfloat16)
                    for _ in range(world_size)
                ]
                state_cpu = torch.randn(
                    tokens, 4 * hidden, generator=gen, dtype=torch.bfloat16
                )
                packed_cpu = torch.randn(
                    tokens, 336, generator=gen, dtype=torch.bfloat16
                )
                nw_cpu = torch.randn(4 * hidden, generator=gen, dtype=torch.float32)
                x_g.copy_(x_all[rank])
                a_g.copy_(a_all[rank])
                state_g.copy_(state_cpu)
                packed_g.copy_(packed_cpu)
                nw_g.copy_(nw_cpu)
                comb_g.zero_()
                norm_g.zero_()
                torch.cuda.synchronize(device)
                mem_before = torch.cuda.memory_allocated(device)
                dist.barrier()
                graph.replay()
                torch.cuda.synchronize(device)
                assert torch.cuda.memory_allocated(device) == mem_before
                comb_cpu = comb_g.cpu()
                norm_cpu = norm_g.cpu()
                _assert_ranks_equal(
                    comb_cpu, world_size, dist, f"graph.step{step}.combined"
                )
                _assert_ranks_equal(
                    norm_cpu, world_size, dist, f"graph.step{step}.normalized"
                )
                comb_ref, norm_ref = hc.reference.fused_allreduce_combine_norm(
                    x_all,
                    state_cpu,
                    packed_cpu[:, 320:324],
                    nw_cpu,
                    streams=4,
                    eps=1e-6,
                    zero_centered=False,
                    emit_norm=True,
                    rank_addends=a_all,
                    steering_basis=basis_g.cpu(),
                    steering_token_scale=tscale_g.cpu(),
                    steering_strength=0.6,
                )
                assert _rel_l2(comb_cpu, comb_ref) < 2e-3
                assert _rel_l2(norm_cpu, norm_ref) < 2e-3
                torch.testing.assert_close(comb_cpu, comb_ref, rtol=2e-2, atol=2e-2)
                torch.testing.assert_close(norm_cpu, norm_ref, rtol=2e-2, atol=2e-2)
        finally:
            torch.cuda.synchronize(device)
            graph.reset()

        results.put((rank, None))
    except BaseException:
        results.put((rank, traceback.format_exc()))
    finally:
        if pool is not None:
            pool.close()
        dist.destroy_process_group()


@pytest.mark.node_exclusive
def test_tp2_fused_allreduce_combine_norm_cuda(tmp_path):
    pytest.importorskip("cutlass")
    if not torch.cuda.is_available() or torch.cuda.device_count() < 2:
        pytest.skip("requires >= 2 CUDA GPUs")
    for dev_idx in (0, 1):
        cap = torch.cuda.get_device_capability(dev_idx)
        if cap not in ((12, 0), (12, 1)):
            pytest.skip(
                f"requires 2 SM12x (SM120/SM121) GPUs, gpu {dev_idx} is sm_{cap[0]}{cap[1]}"
            )
    if not (
        torch.cuda.can_device_access_peer(0, 1)
        and torch.cuda.can_device_access_peer(1, 0)
    ):
        pytest.skip("requires bidirectional PCIe P2P between GPU 0 and GPU 1")

    min_sms = min(
        torch.cuda.get_device_properties(0).multi_processor_count,
        torch.cuda.get_device_properties(1).multi_processor_count,
    )
    all_cases = [
        dict(tokens=1, emit_norm=True, has_addend=False, has_steering=False),
        dict(tokens=8, emit_norm=True, has_addend=False, has_steering=False),
        dict(tokens=8, emit_norm=True, has_addend=True, has_steering=False),
        dict(tokens=8, emit_norm=True, has_addend=False, has_steering=True),
        dict(tokens=8, emit_norm=False, has_addend=True, has_steering=False),
        dict(tokens=64, emit_norm=True, has_addend=True, has_steering=True),
    ]
    cases = [c for c in all_cases if c["tokens"] <= min_sms]
    if not cases:
        pytest.skip(f"insufficient SM count ({min_sms}) for fused GR allreduce cases")

    import torch.multiprocessing as mp

    init_method = (tmp_path / "tp2_fused_gr_rendezvous").as_uri()
    ctx = mp.get_context("spawn")
    results = ctx.Queue()
    mp.spawn(_tp2_worker, args=(2, init_method, cases, results), nprocs=2, join=True)
    for _ in range(2):
        rank, err = results.get()
        assert err is None, f"rank {rank} failed: {err}"
