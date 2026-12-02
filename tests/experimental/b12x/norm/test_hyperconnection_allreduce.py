"""Tests for SM120 fused Lamport-sentinel PCIe AllReduce + 4-stream GR CombineNorm."""

from __future__ import annotations

import pytest
import torch

from b12x.norm import hyperconnection as hc
from b12x.norm.hyperconnection._allreduce_combine_norm import (
    GR_ALLREDUCE_MAX_TOKENS,
    ClusterGrAllReduceCombineNorm,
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


def test_gr_cluster_size_legality_and_clamping():
    # Qwen3.8 hidden=2560 -> packs=320, divisible by 1, 2, 4, 8
    assert _is_legal_gr_cluster_size(320, 1)
    assert _is_legal_gr_cluster_size(320, 2)
    assert _is_legal_gr_cluster_size(320, 4)
    assert _is_legal_gr_cluster_size(320, 8)
    assert not _is_legal_gr_cluster_size(320, 3)
    assert not _is_legal_gr_cluster_size(320, 0)

    # Default selector keeps single-CTA rows (cs=1) when hidden fits in one CTA (<= 1024 packs)
    for m in (1, 2, 4, 8, 16, 64):
        assert _default_gr_cluster_size(m, 2560) == 1
    # Clamping against 110 SMs (RTX PRO 5000 Blackwell)
    assert _safe_gr_cluster_size(1, 4, 110, hidden=2560) == 4
    assert _safe_gr_cluster_size(4, 4, 110, hidden=2560) == 4
    assert _safe_gr_cluster_size(8, 1, 110, hidden=2560) == 1
    assert _safe_gr_cluster_size(64, 1, 110, hidden=2560) == 1
    # Clamping when SM budget is tight
    assert _safe_gr_cluster_size(8, 4, 24, hidden=2560) == 2
    assert _safe_gr_cluster_size(8, 4, 10, hidden=2560) == 1


def test_gr_kernel_constructor_validation():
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
                    )
                    assert kernel.packs == 320
                    assert kernel.packs_per_cta == 320 // cs
                    assert kernel.threads % 32 == 0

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


def test_supports_fused_allreduce_combine_norm_cpu_rejected():
    assert not supports_fused_allreduce_combine_norm(
        torch.device("cpu"), 8, 2560, torch.float32, 2
    )
    assert not supports_fused_allreduce_combine_norm(
        torch.device("cpu"), GR_ALLREDUCE_MAX_TOKENS + 1, 2560, torch.float32, 2
    )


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

    # Unsteered parity with explicit rank-order reduction + combine_norm
    comb, norm = hc.reference.fused_allreduce_combine_norm(
        (x0, x1), state, logits, nw, eps=1e-6, zero_centered=False
    )
    reduced = (x0.float() + x1.float()).to(torch.bfloat16)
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


def _tp2_worker(rank: int, world_size: int, port: int, cases: list[dict], results):
    import torch.distributed as dist
    from datetime import timedelta
    import traceback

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
        init_method=f"tcp://127.0.0.1:{port}",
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
            dist.barrier()
            (
                peer_addr,
                sig_addr,
                shard_packs,
                ready_packs,
                _,
                _,
            ) = oneshot_channel_sentinel_params(channel, capturing=False)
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
            torch.testing.assert_close(
                combined.cpu(), comb_ref, rtol=2e-2, atol=2e-2
            )
            if emit_norm:
                torch.testing.assert_close(
                    normalized.cpu(), norm_ref, rtol=2e-2, atol=2e-2
                )

        # Also verify CUDA graph capture and 4 replays across Lamport double-buffer epochs.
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
        dist.barrier()
        with pool.capture(channel_id=channel_id) as cap_channel:
            with torch.cuda.graph(graph):
                p_addr, s_addr, sp, rp, dev_sel, bias = oneshot_channel_sentinel_params(
                    cap_channel, capturing=True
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
            state_cpu = torch.randn(tokens, 4 * hidden, generator=gen, dtype=torch.bfloat16)
            packed_cpu = torch.randn(tokens, 336, generator=gen, dtype=torch.bfloat16)
            nw_cpu = torch.randn(4 * hidden, generator=gen, dtype=torch.float32)
            x_g.copy_(x_all[rank])
            a_g.copy_(a_all[rank])
            state_g.copy_(state_cpu)
            packed_g.copy_(packed_cpu)
            nw_g.copy_(nw_cpu)
            torch.cuda.synchronize(device)
            dist.barrier()
            graph.replay()
            torch.cuda.synchronize(device)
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
            torch.testing.assert_close(comb_g.cpu(), comb_ref, rtol=2e-2, atol=2e-2)
            torch.testing.assert_close(norm_g.cpu(), norm_ref, rtol=2e-2, atol=2e-2)

        results.put((rank, None))
    except BaseException:
        results.put((rank, traceback.format_exc()))
    finally:
        if pool is not None:
            pool.close()
        dist.destroy_process_group()


@pytest.mark.skipif(
    not torch.cuda.is_available()
    or torch.cuda.device_count() < 2
    or torch.cuda.get_device_capability(0)[0] < 12,
    reason="requires >= 2 SM120+ CUDA GPUs",
)
def test_tp2_fused_allreduce_combine_norm_cuda():
    import socket
    import torch.multiprocessing as mp

    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        port = s.getsockname()[1]

    cases = [
        dict(tokens=1, emit_norm=True, has_addend=False, has_steering=False),
        dict(tokens=8, emit_norm=True, has_addend=False, has_steering=False),
        dict(tokens=8, emit_norm=True, has_addend=True, has_steering=False),
        dict(tokens=8, emit_norm=True, has_addend=False, has_steering=True),
        dict(tokens=8, emit_norm=False, has_addend=True, has_steering=False),
        dict(tokens=64, emit_norm=True, has_addend=True, has_steering=True),
    ]
    ctx = mp.get_context("spawn")
    results = ctx.Queue()
    mp.spawn(_tp2_worker, args=(2, port, cases, results), nprocs=2, join=True)
    for _ in range(2):
        rank, err = results.get()
        assert err is None, f"rank {rank} failed: {err}"
