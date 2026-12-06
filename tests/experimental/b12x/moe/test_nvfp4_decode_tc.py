"""Accuracy, chunking, autotune, graph-replay, and direct-pool tests for NVFP4 decode TC MoE."""

from __future__ import annotations

from contextlib import contextmanager

import pytest
import torch

from b12x._lib.compiler import compile_cache_info
from b12x._lib.intrinsics.reference import swizzle_block_scale
from b12x._lib.runtime_control import kernel_resolution_guard
from b12x.moe import fused_moe
from b12x.moe._shared.kernels.nvfp4_decode_tc import (
    compile_nvfp4_decode_tc,
    nvfp4_decode_tc_scratch_nbytes,
    nvfp4_decode_tc_supported,
)
from b12x.moe.fused_moe import MoeDecodeConfig
from b12x.preparation import FrozenMapping, PreparationSession, PreparedCall
from b12x.preparation.types import require_prepared
from b12x.testing.reference.helpers import prepare_tp_moe_fp4_experts
from ..conftest import require_b12x


@contextmanager
def _prepare_nvfp4_binding(
    *,
    a: torch.Tensor,
    experts: object,
    topk_weights: torch.Tensor,
    topk_ids: torch.Tensor,
    output: torch.Tensor,
    decode_config: MoeDecodeConfig | None = None,
    autotune: bool = False,
    fast_math: bool = True,
):
    declaration = fused_moe.plan_execution(
        experts=experts,
        capacity=fused_moe.ExecutionCapacity(
            max_tokens=int(a.shape[0]),
            top_k=int(topk_ids.shape[1]),
        ),
        routing=fused_moe.RoutingSpec(
            apply_router_weight_on_input=False,
            deterministic_output=None,
        ),
        invocation=FrozenMapping({"fast_math": bool(fast_math)}),
    )

    def prepare_call(state):
        scratch = tuple(
            torch.empty(spec.shape, dtype=spec.dtype, device=spec.device)
            for spec in state.scratch.scratch_specs()
        )
        binding = state.bind(
            scratch=scratch,
            a=a,
            experts=experts,
            topk_weights=topk_weights,
            topk_ids=topk_ids,
            output=output,
            fast_math=bool(fast_math),
        )
        return PreparedCall(
            run=lambda: state.run(binding),
            produce=lambda: None,
            owners=scratch,
        )

    request = declaration.request(
        name="nvfp4-tc-test",
        prepare_call=prepare_call,
        benchmark_call=prepare_call if autotune else None,
    )
    selected = None
    if decode_config is not None:
        scalar_plans = getattr(declaration, "children", None) or (declaration,)
        selected = {p: decode_config for p in scalar_plans}
    session = PreparationSession(device=a.device, autotune=autotune, compile_workers=2)
    result = session.prepare((request,), selected_configs=selected)
    prepared_state = require_prepared(request.plan, "moe.decode")
    scratch = tuple(
        torch.empty(spec.shape, dtype=spec.dtype, device=spec.device)
        for spec in prepared_state.scratch.scratch_specs()
    )
    try:
        yield (
            fused_moe.bind(
                request.plan,
                scratch=scratch,
                a=a,
                experts=experts,
                topk_weights=topk_weights,
                topk_ids=topk_ids,
                output=output,
                fast_math=bool(fast_math),
            ),
            prepared_state,
        )
    finally:
        torch.cuda.synchronize(a.device)
        result.close()
        session.close()


def _make_nvfp4_weights(
    num_experts: int,
    hidden_size: int,
    intermediate_size: int,
    device: torch.device,
    *,
    seed: int = 17,
):
    gen = torch.Generator(device=device).manual_seed(seed)
    w1_fp4 = torch.randint(
        0,
        256,
        (num_experts, 2 * intermediate_size, hidden_size // 2),
        dtype=torch.uint8,
        device=device,
        generator=gen,
    )
    w2_fp4 = torch.randint(
        0,
        256,
        (num_experts, hidden_size, intermediate_size // 2),
        dtype=torch.uint8,
        device=device,
        generator=gen,
    )
    w1_s = swizzle_block_scale(
        (
            torch.empty(
                (num_experts, 2 * intermediate_size, hidden_size // 16),
                dtype=torch.float32,
                device=device,
            ).uniform_(0.25, 1.5, generator=gen)
        ).to(torch.float8_e4m3fn)
    )
    w2_s = swizzle_block_scale(
        (
            torch.empty(
                (num_experts, hidden_size, intermediate_size // 16),
                dtype=torch.float32,
                device=device,
            ).uniform_(0.25, 1.5, generator=gen)
        ).to(torch.float8_e4m3fn)
    )
    a1_gs = torch.full((num_experts,), 1.0, dtype=torch.float32, device=device)
    a2_gs = torch.full((num_experts,), 1.0, dtype=torch.float32, device=device)
    w1_alpha = torch.full((num_experts,), 0.125, dtype=torch.float32, device=device)
    w2_alpha = torch.full((num_experts,), 0.125, dtype=torch.float32, device=device)
    return w1_fp4, w1_s, w1_alpha, a1_gs, w2_fp4, w2_s, w2_alpha, a2_gs


def _cos(a: torch.Tensor, b: torch.Tensor) -> float:
    af = a.float().reshape(-1)
    bf = b.float().reshape(-1)
    return float(torch.nn.functional.cosine_similarity(af, bf, dim=0).item())


@pytest.mark.parametrize("m", [1, 2, 6, 12, 24])
@pytest.mark.parametrize("w13_layout", ["w13", "w31"])
def test_fused_moe_nvfp4_decode_tc_parity_and_inactive_rows(
    m: int, w13_layout: str
) -> None:
    require_b12x()
    device = torch.device("cuda:0")
    num_experts, hidden_size, intermediate_size, top_k = 32, 2560, 640, 10
    if not nvfp4_decode_tc_supported(
        k=hidden_size,
        inter=intermediate_size,
        m=m,
        top_k=top_k,
        activation="silu",
        w13_layout=w13_layout,
    ):
        pytest.skip("SM120+ NVFP4 decode TC MoE not supported for this geometry")

    w1_fp4, w1_s, w1_alpha, a1_gs, w2_fp4, w2_s, w2_alpha, a2_gs = _make_nvfp4_weights(
        num_experts, hidden_size, intermediate_size, device, seed=101 + m
    )
    torch.manual_seed(202 + m)
    x = torch.randn((m, hidden_size), dtype=torch.bfloat16, device=device) * 0.25
    experts = prepare_tp_moe_fp4_experts(
        a=x,
        a1_gscale=a1_gs,
        w1_fp4=w1_fp4,
        w1_blockscale=w1_s,
        w1_alphas=w1_alpha,
        a2_gscale=a2_gs,
        w2_fp4=w2_fp4,
        w2_blockscale=w2_s,
        w2_alphas=w2_alpha,
        activation="silu",
        quant_mode="nvfp4",
        w13_layout=w13_layout,
    )

    if m >= 12:
        topk_ids = (
            torch.arange(top_k, dtype=torch.int32, device=device)
            .unsqueeze(0)
            .expand(m, top_k)
            .contiguous()
        )
    else:
        topk_ids = torch.randint(
            0, num_experts, (m, top_k), dtype=torch.int32, device=device
        )
    topk_weights = torch.softmax(
        torch.randn((m, top_k), dtype=torch.float32, device=device), dim=-1
    ).contiguous()
    live_m = m - 1 if m > 1 else m
    if live_m < m:
        topk_ids[live_m:] = -1
        topk_weights[live_m:] = 0.0

    out_ref = torch.full((m, hidden_size), 7.0, dtype=torch.bfloat16, device=device)
    out_tc = torch.full((m, hidden_size), 7.0, dtype=torch.bfloat16, device=device)

    with (
        _prepare_nvfp4_binding(
            a=x,
            experts=experts,
            topk_weights=topk_weights,
            topk_ids=topk_ids,
            output=out_ref,
            decode_config=None,
        ) as (b_ref, ref_state),
        _prepare_nvfp4_binding(
            a=x,
            experts=experts,
            topk_weights=topk_weights,
            topk_ids=topk_ids,
            output=out_tc,
            decode_config=MoeDecodeConfig(
                backend="micro",
                route_planner="internal",
                max_active_clusters=None,
                nvfp4_decode_tc=True,
            ),
        ) as (b_tc, tc_state),
    ):
        assert ref_state.config.nvfp4_decode_tc is False
        assert tc_state.config.nvfp4_decode_tc is True
        fused_moe.run(binding=b_ref)
        fused_moe.run(binding=b_tc)
        torch.cuda.synchronize()

        assert _cos(out_tc[:live_m], out_ref[:live_m]) >= 0.9999
        if live_m < m:
            assert float(out_tc[live_m:].abs().max().item()) == 0.0

        # Verify CUDA graph replay with frozen kernel resolution.
        misses_before = compile_cache_info()["compile_misses"]
        with kernel_resolution_guard("nvfp4_decode_tc graph replay"):
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph):
                captured = fused_moe.run(binding=b_tc)
            for _ in range(3):
                graph.replay()
            torch.cuda.synchronize()
        assert compile_cache_info()["compile_misses"] == misses_before
        assert _cos(captured[:live_m], out_ref[:live_m]) >= 0.9999
        del graph


def test_nvfp4_decode_tc_direct_pool_and_zero_active_experts() -> None:
    require_b12x()
    device = torch.device("cuda:0")
    num_experts, hidden_size, intermediate_size, top_k, m = 24, 2560, 640, 10, 6
    if not nvfp4_decode_tc_supported(
        k=hidden_size,
        inter=intermediate_size,
        m=m,
        top_k=top_k,
        activation="silu",
    ):
        pytest.skip("SM120+ NVFP4 decode TC MoE not supported for this geometry")

    w1_fp4, w1_s, w1_alpha, a1_gs, w2_fp4, w2_s, w2_alpha, a2_gs = _make_nvfp4_weights(
        num_experts, hidden_size, intermediate_size, device, seed=303
    )
    torch.manual_seed(404)
    x = torch.randn((m, hidden_size), dtype=torch.bfloat16, device=device) * 0.25
    experts = prepare_tp_moe_fp4_experts(
        a=x,
        a1_gscale=a1_gs,
        w1_fp4=w1_fp4,
        w1_blockscale=w1_s,
        w1_alphas=w1_alpha,
        a2_gscale=a2_gs,
        w2_fp4=w2_fp4,
        w2_blockscale=w2_s,
        w2_alphas=w2_alpha,
        activation="silu",
        quant_mode="nvfp4",
    )

    b_w1 = w1_fp4[0].nbytes
    b_w2 = w2_fp4[0].nbytes
    b_w1s = w1_s[0].nbytes
    b_w2s = w2_s[0].nbytes
    slab_bytes = ((b_w1 + b_w2 + b_w1s + b_w2s + 4095) // 4096) * 4096
    pool_slots = num_experts + 4
    pool = torch.zeros((pool_slots, slab_bytes), dtype=torch.uint8, device=device)
    perm = torch.randperm(pool_slots, device=device)[:num_experts].to(torch.int32)
    off_w1 = 0
    off_w2 = b_w1
    off_w1s = off_w2 + b_w2
    off_w2s = off_w1s + b_w1s
    for e in range(num_experts):
        s = int(perm[e].item())
        pool[s, off_w1 : off_w1 + b_w1].copy_(w1_fp4[e].contiguous().view(-1))
        pool[s, off_w2 : off_w2 + b_w2].copy_(w2_fp4[e].contiguous().view(-1))
        pool[s, off_w1s : off_w1s + b_w1s].copy_(
            w1_s[e].contiguous().view(torch.uint8).view(-1)
        )
        pool[s, off_w2s : off_w2s + b_w2s].copy_(
            w2_s[e].contiguous().view(torch.uint8).view(-1)
        )

    topk_ids = torch.randint(
        0, num_experts, (m, top_k), dtype=torch.int32, device=device
    )
    topk_weights = torch.softmax(
        torch.randn((m, top_k), dtype=torch.float32, device=device), dim=-1
    ).contiguous()
    out_ref = torch.empty((m, hidden_size), dtype=torch.bfloat16, device=device)

    with _prepare_nvfp4_binding(
        a=x,
        experts=experts,
        topk_weights=topk_weights,
        topk_ids=topk_ids,
        output=out_ref,
        decode_config=MoeDecodeConfig(
            backend="micro",
            route_planner="internal",
            max_active_clusters=None,
            nvfp4_decode_tc=True,
        ),
    ) as (b_ref, _):
        fused_moe.run(binding=b_ref)

    compile_nvfp4_decode_tc(
        m=m,
        k=hidden_size,
        inter=intermediate_size,
        top_k=top_k,
        num_experts=num_experts,
        fast_math=True,
        use_slot_map=True,
        device_ordinal=0,
    )
    scratch_bytes = nvfp4_decode_tc_scratch_nbytes(
        m, hidden_size, intermediate_size, top_k
    )
    scratch = torch.empty((scratch_bytes,), dtype=torch.uint8, device=device)
    out_pool = torch.empty((m, hidden_size), dtype=torch.bfloat16, device=device)
    active_count = torch.tensor([num_experts], dtype=torch.int32, device=device)
    active_global = torch.arange(num_experts, dtype=torch.int32, device=device)
    torch.ops.b12x.nvfp4_decode_tc_direct_pool(
        x,
        topk_ids,
        topk_weights,
        pool,
        active_count,
        active_global,
        perm,
        a1_gs,
        w1_alpha,
        a2_gs,
        w2_alpha,
        scratch,
        out_pool,
        num_experts,
        intermediate_size,
        slab_bytes,
        off_w1,
        off_w2,
        off_w1s,
        off_w2s,
        "w13",
        1.0e38,
        False,
    )
    torch.cuda.synchronize()
    assert _cos(out_pool, out_ref) >= 0.99998

    # Dry-run with active_count == 0 and negative sentinel slots (capture safety).
    out_zero = torch.full((m, hidden_size), 3.0, dtype=torch.bfloat16, device=device)
    zero_count = torch.tensor([0], dtype=torch.int32, device=device)
    bad_slots = torch.full((num_experts,), -999, dtype=torch.int32, device=device)
    torch.ops.b12x.nvfp4_decode_tc_direct_pool(
        x,
        torch.zeros_like(topk_ids),
        torch.zeros_like(topk_weights),
        pool,
        zero_count,
        bad_slots,
        bad_slots,
        a1_gs,
        w1_alpha,
        a2_gs,
        w2_alpha,
        scratch,
        out_zero,
        num_experts,
        intermediate_size,
        slab_bytes,
        off_w1,
        off_w2,
        off_w1s,
        off_w2s,
        "w13",
        1.0e38,
        False,
    )
    torch.cuda.synchronize()
    assert float(out_zero.abs().max().item()) == 0.0


def test_nvfp4_decode_tc_direct_pool_m1_fast_path_and_fast_math_flag() -> None:
    require_b12x()
    device = torch.device("cuda:0")
    num_experts, hidden_size, intermediate_size, top_k, m = 24, 2560, 640, 10, 1
    if not nvfp4_decode_tc_supported(
        k=hidden_size,
        inter=intermediate_size,
        m=m,
        top_k=top_k,
        activation="silu",
    ):
        pytest.skip("SM120+ NVFP4 decode TC MoE not supported for this geometry")

    w1_fp4, w1_s, w1_alpha, a1_gs, w2_fp4, w2_s, w2_alpha, a2_gs = _make_nvfp4_weights(
        num_experts, hidden_size, intermediate_size, device, seed=313
    )
    torch.manual_seed(414)
    x = torch.randn((m, hidden_size), dtype=torch.bfloat16, device=device) * 0.25
    experts = prepare_tp_moe_fp4_experts(
        a=x,
        a1_gscale=a1_gs,
        w1_fp4=w1_fp4,
        w1_blockscale=w1_s,
        w1_alphas=w1_alpha,
        a2_gscale=a2_gs,
        w2_fp4=w2_fp4,
        w2_blockscale=w2_s,
        w2_alphas=w2_alpha,
        activation="silu",
        quant_mode="nvfp4",
    )

    b_w1 = w1_fp4[0].nbytes
    b_w2 = w2_fp4[0].nbytes
    b_w1s = w1_s[0].nbytes
    b_w2s = w2_s[0].nbytes
    slab_bytes = ((b_w1 + b_w2 + b_w1s + b_w2s + 4095) // 4096) * 4096
    pool_slots = num_experts + 4
    pool = torch.zeros((pool_slots, slab_bytes), dtype=torch.uint8, device=device)
    perm = torch.randperm(pool_slots, device=device)[:num_experts].to(torch.int32)
    off_w1, off_w2 = 0, b_w1
    off_w1s = off_w2 + b_w2
    off_w2s = off_w1s + b_w1s
    for e in range(num_experts):
        s = int(perm[e].item())
        pool[s, off_w1 : off_w1 + b_w1].copy_(w1_fp4[e].contiguous().view(-1))
        pool[s, off_w2 : off_w2 + b_w2].copy_(w2_fp4[e].contiguous().view(-1))
        pool[s, off_w1s : off_w1s + b_w1s].copy_(
            w1_s[e].contiguous().view(torch.uint8).view(-1)
        )
        pool[s, off_w2s : off_w2s + b_w2s].copy_(
            w2_s[e].contiguous().view(torch.uint8).view(-1)
        )

    # Distinct experts per slot for m == 1, with two masked trailing routes.
    chosen = torch.randperm(num_experts, device=device)[:top_k].to(torch.int32)
    topk_ids = chosen.unsqueeze(0).clone()
    topk_weights = torch.softmax(
        torch.randn((m, top_k), dtype=torch.float32, device=device), dim=-1
    ).contiguous()
    topk_ids[0, -2:] = -1
    topk_weights[0, -2:] = 0.0

    scratch_bytes = nvfp4_decode_tc_scratch_nbytes(
        m, hidden_size, intermediate_size, top_k
    )
    scratch = torch.empty((scratch_bytes,), dtype=torch.uint8, device=device)
    active_count = torch.tensor([num_experts], dtype=torch.int32, device=device)
    active_global = torch.arange(num_experts, dtype=torch.int32, device=device)

    for fast_math in (True, False):
        out_ref = torch.empty((m, hidden_size), dtype=torch.bfloat16, device=device)
        with _prepare_nvfp4_binding(
            a=x,
            experts=experts,
            topk_weights=topk_weights,
            topk_ids=topk_ids,
            output=out_ref,
            decode_config=MoeDecodeConfig(
                backend="micro",
                route_planner="internal",
                max_active_clusters=None,
                nvfp4_decode_tc=True,
            ),
            fast_math=fast_math,
        ) as (b_ref, _):
            fused_moe.run(binding=b_ref)

        out_pool = torch.empty((m, hidden_size), dtype=torch.bfloat16, device=device)
        torch.ops.b12x.nvfp4_decode_tc_direct_pool(
            x,
            topk_ids,
            topk_weights,
            pool,
            active_count,
            active_global,
            perm,
            a1_gs,
            w1_alpha,
            a2_gs,
            w2_alpha,
            scratch,
            out_pool,
            num_experts,
            intermediate_size,
            slab_bytes,
            off_w1,
            off_w2,
            off_w1s,
            off_w2s,
            "w13",
            1.0e38,
            False,
            fast_math,
        )
        torch.cuda.synchronize()
        assert _cos(out_pool, out_ref) >= 0.99998

    # Dry-run with active_count == 0 and negative sentinel slots on m == 1.
    out_zero = torch.full((m, hidden_size), 3.0, dtype=torch.bfloat16, device=device)
    zero_count = torch.tensor([0], dtype=torch.int32, device=device)
    bad_slots = torch.full((num_experts,), -999, dtype=torch.int32, device=device)
    torch.ops.b12x.nvfp4_decode_tc_direct_pool(
        x,
        torch.zeros_like(topk_ids),
        torch.zeros_like(topk_weights),
        pool,
        zero_count,
        bad_slots,
        bad_slots,
        a1_gs,
        w1_alpha,
        a2_gs,
        w2_alpha,
        scratch,
        out_zero,
        num_experts,
        intermediate_size,
        slab_bytes,
        off_w1,
        off_w2,
        off_w1s,
        off_w2s,
        "w13",
        1.0e38,
        False,
        True,
    )
    torch.cuda.synchronize()
    assert float(out_zero.abs().max().item()) == 0.0


@pytest.mark.parametrize("m", [1, 6])
def test_nvfp4_decode_tc_selected_by_autotune(m: int) -> None:
    require_b12x()
    device = torch.device("cuda:0")
    num_experts, hidden_size, intermediate_size, top_k = 64, 2560, 640, 10
    if not nvfp4_decode_tc_supported(
        k=hidden_size,
        inter=intermediate_size,
        m=m,
        top_k=top_k,
        activation="silu",
    ):
        pytest.skip("SM120+ NVFP4 decode TC MoE not supported for this geometry")

    w1_fp4, w1_s, w1_alpha, a1_gs, w2_fp4, w2_s, w2_alpha, a2_gs = _make_nvfp4_weights(
        num_experts, hidden_size, intermediate_size, device, seed=505 + m
    )
    torch.manual_seed(606 + m)
    x = torch.randn((m, hidden_size), dtype=torch.bfloat16, device=device) * 0.25
    experts = prepare_tp_moe_fp4_experts(
        a=x,
        a1_gscale=a1_gs,
        w1_fp4=w1_fp4,
        w1_blockscale=w1_s,
        w1_alphas=w1_alpha,
        a2_gscale=a2_gs,
        w2_fp4=w2_fp4,
        w2_blockscale=w2_s,
        w2_alphas=w2_alpha,
        activation="silu",
        quant_mode="nvfp4",
    )
    topk_ids = torch.randint(
        0, num_experts, (m, top_k), dtype=torch.int32, device=device
    )
    topk_weights = torch.softmax(
        torch.randn((m, top_k), dtype=torch.float32, device=device), dim=-1
    ).contiguous()
    out = torch.empty((m, hidden_size), dtype=torch.bfloat16, device=device)
    with _prepare_nvfp4_binding(
        a=x,
        experts=experts,
        topk_weights=topk_weights,
        topk_ids=topk_ids,
        output=out,
        autotune=True,
    ) as (binding, state):
        assert state.config.nvfp4_decode_tc is True
        fused_moe.run(binding=binding)
        torch.cuda.synchronize()
        assert int(torch.count_nonzero(out).item()) > 0


def test_nvfp4_decode_tc_csf_inline_scales_gating() -> None:
    from dataclasses import replace

    from b12x.moe.fused_moe._tuning import (
        TUNING,
        _nvfp4_decode_tc_query_supported,
    )
    from tests.experimental.b12x.preparation.test_precision_choices import (
        DEVICE,
        _nvfp4_query,
    )

    base_query = replace(
        _nvfp4_query(),
        num_tokens=4,
        routed_rows=16,
        hidden_size=2560,
        intermediate_size=640,
        csf_inline_scales=False,
    )
    csf_query = replace(base_query, csf_inline_scales=True)

    assert _nvfp4_decode_tc_query_supported(base_query, DEVICE) is True
    assert _nvfp4_decode_tc_query_supported(csf_query, DEVICE) is True

    tc_expanded = MoeDecodeConfig(
        backend="micro",
        route_planner="internal",
        max_active_clusters=None,
        nvfp4_decode_tc=True,
        csf_inline_scales=False,
    )
    tc_inline = replace(tc_expanded, csf_inline_scales=True)

    # Expanded scales remain eligible when compressed CSF planes are available to race.
    assert (
        TUNING.configure(csf_query, device=DEVICE, override=tc_expanded).pinned
        == tc_expanded
    )
    # Combining nvfp4_decode_tc with inline CSF decoding is rejected.
    with pytest.raises(ValueError, match="nvfp4_decode_tc"):
        TUNING.configure(csf_query, device=DEVICE, override=tc_inline)
    assert not any(
        cfg.nvfp4_decode_tc and cfg.csf_inline_scales
        for _, cfg in TUNING.eligible_plan(csf_query, DEVICE).candidates
    )


def test_nvfp4_decode_tc_direct_pool_plan_contract_registers_jobs_and_scratch() -> None:
    from b12x.preparation import CompileJob, Plan, plan_compile_jobs

    invocation = fused_moe.Nvfp4DecodeTcDirectPoolInvocation(
        max_tokens=8,
        hidden_size=2560,
        intermediate_size=640,
        top_k=10,
        num_experts=32,
        ids_dtype=torch.int32,
        weights_dtype=torch.float32,
        w13_layout="w13",
        fast_math=True,
    )
    plan = fused_moe.plan_nvfp4_decode_tc_direct_pool(
        invocation, device=torch.device("cpu")
    )
    assert isinstance(plan, Plan)
    assert plan.component_id == "moe.nvfp4_decode_tc_direct_pool"

    jobs = plan_compile_jobs(plan, {}, None)
    assert len(jobs) == 1
    assert jobs[0].args[-1] == CompileJob.DEVICE_ORDINAL

    specs = plan.scratch_specs()
    assert len(specs) == 1
    assert specs[0].name == "nvfp4_decode_tc_direct_pool"
    assert specs[0].dtype == torch.uint8
    assert specs[0].nbytes == nvfp4_decode_tc_scratch_nbytes(8, 2560, 640, 10)

    limited_plan = fused_moe.plan_nvfp4_decode_tc_direct_pool(
        fused_moe.Nvfp4DecodeTcDirectPoolInvocation(
            max_tokens=8,
            hidden_size=2560,
            intermediate_size=640,
            top_k=10,
            num_experts=32,
            swiglu_limit=7.0,
        ),
        device=torch.device("cpu"),
    )
    assert limited_plan.query.swiglu_limit == 7.0
    with pytest.raises(ValueError, match="swiglu_limit"):
        fused_moe.plan_nvfp4_decode_tc_direct_pool(
            fused_moe.Nvfp4DecodeTcDirectPoolInvocation(
                max_tokens=8,
                hidden_size=2560,
                intermediate_size=640,
                top_k=10,
                num_experts=32,
                swiglu_limit=float("nan"),
            ),
            device=torch.device("cpu"),
        )


def test_nvfp4_decode_tc_validates_rank_bf16_dtype_and_contiguity() -> None:
    from b12x.moe._shared.kernels.nvfp4_decode_tc import (
        _Nvfp4DecodeTcBundle,
        launch_nvfp4_decode_tc,
    )
    from b12x.moe.fused_moe._preparation import _Nvfp4DecodeTcDirectPoolState

    m, k, inter, top_k, num_experts = 2, 256, 128, 4, 8
    a_ok = torch.zeros((m, k), dtype=torch.bfloat16)
    ids_ok = torch.zeros((m, top_k), dtype=torch.int32)
    wts_ok = torch.ones((m, top_k), dtype=torch.float32)
    out_ok = torch.zeros((m, k), dtype=torch.bfloat16)
    dummy = torch.zeros((16,), dtype=torch.uint8)
    gscale = torch.ones((num_experts,), dtype=torch.float32)
    scratch = torch.empty(
        (nvfp4_decode_tc_scratch_nbytes(m, k, inter, top_k),), dtype=torch.uint8
    )
    bundle = _Nvfp4DecodeTcBundle(
        (None, None, None, None), max_m=m, top_k=top_k, k=k, inter=inter
    )

    def _call_launch(*, a=a_ok, ids=ids_ok, wts=wts_ok, out=out_ok):
        launch_nvfp4_decode_tc(
            a=a,
            topk_ids=ids,
            topk_weights=wts,
            w1_base=dummy,
            w1s_base=dummy,
            w2_base=dummy,
            w2s_base=dummy,
            w1_alphas=gscale,
            w2_alphas=gscale,
            a1_gscale=gscale,
            a2_gscale=gscale,
            scratch=scratch,
            output=out,
            num_experts=num_experts,
            inter=inter,
            compiled=bundle,
        )

    # 1D inputs raise ValueError (not IndexError), both directly and via direct-pool state.
    with pytest.raises(ValueError, match="2D tensors"):
        _call_launch(a=torch.zeros((k,), dtype=torch.bfloat16))
    with pytest.raises(ValueError, match="2D tensors"):
        _call_launch(ids=torch.zeros((top_k,), dtype=torch.int32))

    # Non-BF16 a or output raises TypeError instead of writing OOB / corrupting bytes.
    for bad_dtype in (torch.float16, torch.float32, torch.uint8):
        with pytest.raises(TypeError, match="bfloat16"):
            _call_launch(a=torch.zeros((m, k), dtype=bad_dtype))
        with pytest.raises(TypeError, match="bfloat16"):
            _call_launch(out=torch.zeros((m, k), dtype=bad_dtype))

    # Non-contiguous inputs/outputs raise ValueError.
    with pytest.raises(ValueError, match="contiguous"):
        _call_launch(a=torch.zeros((k, m), dtype=torch.bfloat16).t())
    with pytest.raises(ValueError, match="contiguous"):
        _call_launch(ids=torch.zeros((top_k, m), dtype=torch.int32).t())
    with pytest.raises(ValueError, match="contiguous"):
        _call_launch(wts=torch.ones((top_k, m), dtype=torch.float32).t())
    with pytest.raises(ValueError, match="contiguous"):
        _call_launch(out=torch.zeros((k, m), dtype=torch.bfloat16).t())

    # Direct-pool state forwards 1D/dtype/contiguity validation without pre-ndim IndexError.
    query = fused_moe.Nvfp4DecodeTcDirectPoolInvocation(
        max_tokens=m,
        hidden_size=k,
        intermediate_size=inter,
        top_k=top_k,
        num_experts=num_experts,
        ids_dtype=torch.int32,
        weights_dtype=torch.float32,
    ).query()
    state = _Nvfp4DecodeTcDirectPoolState(
        query=query, compiled=bundle, device=torch.device("cpu")
    )
    with pytest.raises(ValueError, match="2D tensors"):
        state.run(
            a=torch.zeros((k,), dtype=torch.bfloat16),
            local_ids=ids_ok,
            local_weights=wts_ok,
            device_pool=dummy,
            active_count=torch.tensor([num_experts], dtype=torch.int32),
            active_expert_ids=torch.arange(num_experts, dtype=torch.int32),
            gather_src_slots=torch.arange(num_experts, dtype=torch.int32),
            a1_gscale=gscale,
            w1_alphas=gscale,
            a2_gscale=gscale,
            w2_alphas=gscale,
            scratch=scratch,
            output=out_ok,
            slab_bytes=4096,
            off_w1=0,
            off_w2=0,
            off_w1s=0,
            off_w2s=0,
        )
    with pytest.raises(TypeError, match="bfloat16"):
        state.run(
            a=a_ok,
            local_ids=ids_ok,
            local_weights=wts_ok,
            device_pool=dummy,
            active_count=torch.tensor([num_experts], dtype=torch.int32),
            active_expert_ids=torch.arange(num_experts, dtype=torch.int32),
            gather_src_slots=torch.arange(num_experts, dtype=torch.int32),
            a1_gscale=gscale,
            w1_alphas=gscale,
            a2_gscale=gscale,
            w2_alphas=gscale,
            scratch=scratch,
            output=torch.zeros((m, k), dtype=torch.float32),
            slab_bytes=4096,
            off_w1=0,
            off_w2=0,
            off_w1s=0,
            off_w2s=0,
        )


def test_fused_moe_nvfp4_decode_tc_sub_capacity_canary() -> None:
    """Plan at M=8 and execute at m=1..4, 8 without OOB zeroing, OOB reads, or scratch overflow."""
    require_b12x()
    device = torch.device("cuda:0")
    num_experts, hidden_size, intermediate_size, top_k = 32, 2560, 640, 10
    plan_m = 8
    if not nvfp4_decode_tc_supported(
        k=hidden_size,
        inter=intermediate_size,
        m=plan_m,
        top_k=top_k,
        activation="silu",
    ):
        pytest.skip("SM120+ NVFP4 decode TC MoE not supported for this geometry")

    w1_fp4, w1_s, w1_alpha, a1_gs, w2_fp4, w2_s, w2_alpha, a2_gs = _make_nvfp4_weights(
        num_experts, hidden_size, intermediate_size, device, seed=707
    )
    torch.manual_seed(808)
    x_full = (
        torch.randn((plan_m, hidden_size), dtype=torch.bfloat16, device=device) * 0.25
    )
    experts = prepare_tp_moe_fp4_experts(
        a=x_full,
        a1_gscale=a1_gs,
        w1_fp4=w1_fp4,
        w1_blockscale=w1_s,
        w1_alphas=w1_alpha,
        a2_gscale=a2_gs,
        w2_fp4=w2_fp4,
        w2_blockscale=w2_s,
        w2_alphas=w2_alpha,
        activation="silu",
        quant_mode="nvfp4",
    )
    topk_ids_full = torch.randint(
        0, num_experts, (plan_m, top_k), dtype=torch.int32, device=device
    )
    topk_weights_full = torch.softmax(
        torch.randn((plan_m, top_k), dtype=torch.float32, device=device), dim=-1
    ).contiguous()

    runtime_counts = (1, 2, 3, 4, plan_m)
    # Precompute non-TC reference outputs before freezing the TC session.
    sub_inputs: dict[int, tuple[torch.Tensor, torch.Tensor, torch.Tensor]] = {}
    ref_outputs: dict[int, torch.Tensor] = {}
    for runtime_m in runtime_counts:
        x_sub = x_full[:runtime_m].contiguous().clone()
        ids_sub = topk_ids_full[:runtime_m].contiguous().clone()
        wts_sub = topk_weights_full[:runtime_m].contiguous().clone()
        sub_inputs[runtime_m] = (x_sub, ids_sub, wts_sub)
        out_ref = torch.empty(
            (runtime_m, hidden_size), dtype=torch.bfloat16, device=device
        )
        with _prepare_nvfp4_binding(
            a=x_sub,
            experts=experts,
            topk_weights=wts_sub,
            topk_ids=ids_sub,
            output=out_ref,
            decode_config=None,
        ) as (b_ref, ref_state):
            assert ref_state.config.nvfp4_decode_tc is False
            fused_moe.run(binding=b_ref)
            torch.cuda.synchronize(device)
        ref_outputs[runtime_m] = out_ref

    tc_cfg = MoeDecodeConfig(
        backend="micro",
        route_planner="internal",
        max_active_clusters=None,
        nvfp4_decode_tc=True,
    )
    declaration = fused_moe.plan_execution(
        experts=experts,
        capacity=fused_moe.ExecutionCapacity(max_tokens=plan_m, top_k=top_k),
        routing=fused_moe.RoutingSpec(
            apply_router_weight_on_input=False,
            deterministic_output=None,
        ),
        invocation=FrozenMapping({"fast_math": True}),
    )
    out_prime = torch.empty((plan_m, hidden_size), dtype=torch.bfloat16, device=device)

    def prepare_call(state):
        scratch = tuple(
            torch.empty(spec.shape, dtype=spec.dtype, device=spec.device)
            for spec in state.scratch.scratch_specs()
        )
        binding = state.bind(
            scratch=scratch,
            a=x_full,
            experts=experts,
            topk_weights=topk_weights_full,
            topk_ids=topk_ids_full,
            output=out_prime,
            fast_math=True,
        )
        return PreparedCall(
            run=lambda: state.run(binding),
            produce=lambda: None,
            owners=scratch,
        )

    request = declaration.request(name="nvfp4-tc-subcap", prepare_call=prepare_call)
    scalar_plans = getattr(declaration, "children", None) or (declaration,)
    session = PreparationSession(device=device, autotune=False, compile_workers=2)
    result = session.prepare(
        (request,), selected_configs={p: tc_cfg for p in scalar_plans}
    )
    try:
        prepared_state = require_prepared(request.plan, "moe.decode")
        assert prepared_state.config.nvfp4_decode_tc is True
        scratch = tuple(
            torch.empty(spec.shape, dtype=spec.dtype, device=spec.device)
            for spec in prepared_state.scratch.scratch_specs()
        )
        session.freeze()

        for runtime_m in runtime_counts:
            x_sub, ids_sub, wts_sub = sub_inputs[runtime_m]
            out_ref = ref_outputs[runtime_m]

            # 1) Sentinel-tail buffer proves zero writes beyond runtime_m rows.
            guard_out = torch.full(
                (plan_m + 4, hidden_size), 42.0, dtype=torch.bfloat16, device=device
            )
            binding_guard = fused_moe.bind(
                request.plan,
                scratch=scratch,
                a=x_sub,
                experts=experts,
                topk_weights=wts_sub,
                topk_ids=ids_sub,
                output=guard_out[:runtime_m],
                fast_math=True,
            )
            # 2) Exact-size output buffer so memcheck catches any OOB write past runtime_m.
            tight_out = torch.full(
                (runtime_m, hidden_size), 42.0, dtype=torch.bfloat16, device=device
            )
            binding_tight = fused_moe.bind(
                request.plan,
                scratch=scratch,
                a=x_sub,
                experts=experts,
                topk_weights=wts_sub,
                topk_ids=ids_sub,
                output=tight_out,
                fast_math=True,
            )
            with kernel_resolution_guard("nvfp4_decode_tc sub-capacity"):
                fused_moe.run(binding=binding_guard)
                fused_moe.run(binding=binding_tight)
            torch.cuda.synchronize(device)

            assert torch.equal(
                guard_out[runtime_m:],
                torch.full_like(guard_out[runtime_m:], 42.0),
            ), f"OOB write detected past runtime_m={runtime_m} (plan_m={plan_m})"
            assert _cos(guard_out[:runtime_m], out_ref) >= 0.9999
            assert _cos(tight_out, out_ref) >= 0.9999
    finally:
        torch.cuda.synchronize(device)
        result.close()
        session.close()


def test_nvfp4_decode_tc_direct_pool_plan_session_sub_capacity_and_graph_replay() -> (
    None
):
    require_b12x()
    device = torch.device("cuda:0")
    num_experts, hidden_size, intermediate_size, top_k, plan_m = 24, 2560, 640, 10, 8
    if not nvfp4_decode_tc_supported(
        k=hidden_size,
        inter=intermediate_size,
        m=plan_m,
        top_k=top_k,
        activation="silu",
    ):
        pytest.skip("SM120+ NVFP4 decode TC MoE not supported for this geometry")

    w1_fp4, w1_s, w1_alpha, a1_gs, w2_fp4, w2_s, w2_alpha, a2_gs = _make_nvfp4_weights(
        num_experts, hidden_size, intermediate_size, device, seed=909
    )
    torch.manual_seed(1010)
    x_full = (
        torch.randn((plan_m, hidden_size), dtype=torch.bfloat16, device=device) * 0.25
    )
    experts = prepare_tp_moe_fp4_experts(
        a=x_full,
        a1_gscale=a1_gs,
        w1_fp4=w1_fp4,
        w1_blockscale=w1_s,
        w1_alphas=w1_alpha,
        a2_gscale=a2_gs,
        w2_fp4=w2_fp4,
        w2_blockscale=w2_s,
        w2_alphas=w2_alpha,
        activation="silu",
        quant_mode="nvfp4",
    )

    b_w1 = w1_fp4[0].nbytes
    b_w2 = w2_fp4[0].nbytes
    b_w1s = w1_s[0].nbytes
    b_w2s = w2_s[0].nbytes
    slab_bytes = ((b_w1 + b_w2 + b_w1s + b_w2s + 4095) // 4096) * 4096
    pool_slots = num_experts + 4
    pool = torch.zeros((pool_slots, slab_bytes), dtype=torch.uint8, device=device)
    perm = torch.randperm(pool_slots, device=device)[:num_experts].to(torch.int32)
    off_w1, off_w2 = 0, b_w1
    off_w1s = off_w2 + b_w2
    off_w2s = off_w1s + b_w1s
    for e in range(num_experts):
        s = int(perm[e].item())
        pool[s, off_w1 : off_w1 + b_w1].copy_(w1_fp4[e].contiguous().view(-1))
        pool[s, off_w2 : off_w2 + b_w2].copy_(w2_fp4[e].contiguous().view(-1))
        pool[s, off_w1s : off_w1s + b_w1s].copy_(
            w1_s[e].contiguous().view(torch.uint8).view(-1)
        )
        pool[s, off_w2s : off_w2s + b_w2s].copy_(
            w2_s[e].contiguous().view(torch.uint8).view(-1)
        )

    topk_ids_full = torch.randint(
        0, num_experts, (plan_m, top_k), dtype=torch.int32, device=device
    )
    topk_weights_full = torch.softmax(
        torch.randn((plan_m, top_k), dtype=torch.float32, device=device), dim=-1
    ).contiguous()
    active_count = torch.tensor([num_experts], dtype=torch.int32, device=device)
    active_global = torch.arange(num_experts, dtype=torch.int32, device=device)

    runtime_counts = (1, 3, plan_m)
    sub_inputs: dict[int, tuple[torch.Tensor, torch.Tensor, torch.Tensor]] = {}
    ref_outputs: dict[int, torch.Tensor] = {}
    for runtime_m in runtime_counts:
        x_sub = x_full[:runtime_m].contiguous().clone()
        ids_sub = topk_ids_full[:runtime_m].contiguous().clone()
        wts_sub = topk_weights_full[:runtime_m].contiguous().clone()
        sub_inputs[runtime_m] = (x_sub, ids_sub, wts_sub)
        out_ref = torch.empty(
            (runtime_m, hidden_size), dtype=torch.bfloat16, device=device
        )
        with _prepare_nvfp4_binding(
            a=x_sub,
            experts=experts,
            topk_weights=wts_sub,
            topk_ids=ids_sub,
            output=out_ref,
            decode_config=None,
        ) as (b_ref, _):
            fused_moe.run(binding=b_ref)
            torch.cuda.synchronize(device)
        ref_outputs[runtime_m] = out_ref

    invocation = fused_moe.Nvfp4DecodeTcDirectPoolInvocation(
        max_tokens=plan_m,
        hidden_size=hidden_size,
        intermediate_size=intermediate_size,
        top_k=top_k,
        num_experts=num_experts,
        ids_dtype=torch.int32,
        weights_dtype=torch.float32,
        w13_layout="w13",
        fast_math=True,
    )
    dp_plan = fused_moe.plan_nvfp4_decode_tc_direct_pool(invocation, device=device)

    out_prime = torch.empty((plan_m, hidden_size), dtype=torch.bfloat16, device=device)

    def prepare_call(state):
        (spec,) = dp_plan.scratch_specs()
        scratch = torch.empty(spec.shape, dtype=spec.dtype, device=spec.device)
        return PreparedCall(
            run=lambda: state.run(
                a=x_full,
                local_ids=topk_ids_full,
                local_weights=topk_weights_full,
                device_pool=pool,
                active_count=active_count,
                active_expert_ids=active_global,
                gather_src_slots=perm,
                a1_gscale=a1_gs,
                w1_alphas=w1_alpha,
                a2_gscale=a2_gs,
                w2_alphas=w2_alpha,
                scratch=scratch,
                output=out_prime,
                slab_bytes=slab_bytes,
                off_w1=off_w1,
                off_w2=off_w2,
                off_w1s=off_w1s,
                off_w2s=off_w2s,
            ),
            owners=(scratch,),
        )

    session = PreparationSession(device=device, autotune=False, compile_workers=2)
    result = session.prepare(
        (dp_plan.request(name="nvfp4-direct-pool", prepare_call=prepare_call),)
    )
    try:
        (spec,) = dp_plan.scratch_specs()
        scratch = torch.empty(spec.shape, dtype=spec.dtype, device=spec.device)
        session.freeze()

        misses_before = compile_cache_info()["compile_misses"]
        for runtime_m in runtime_counts:
            x_sub, ids_sub, wts_sub = sub_inputs[runtime_m]
            out_ref = ref_outputs[runtime_m]

            guard_out = torch.full(
                (plan_m + 2, hidden_size), 42.0, dtype=torch.bfloat16, device=device
            )
            with kernel_resolution_guard("nvfp4_decode_tc direct_pool prepared"):
                fused_moe.run_nvfp4_decode_tc_direct_pool(
                    dp_plan,
                    a=x_sub,
                    local_ids=ids_sub,
                    local_weights=wts_sub,
                    device_pool=pool,
                    active_count=active_count,
                    active_expert_ids=active_global,
                    gather_src_slots=perm,
                    a1_gscale=a1_gs,
                    w1_alphas=w1_alpha,
                    a2_gscale=a2_gs,
                    w2_alphas=w2_alpha,
                    scratch=scratch,
                    output=guard_out[:runtime_m],
                    slab_bytes=slab_bytes,
                    off_w1=off_w1,
                    off_w2=off_w2,
                    off_w1s=off_w1s,
                    off_w2s=off_w2s,
                )
            torch.cuda.synchronize(device)
            assert torch.equal(
                guard_out[runtime_m:],
                torch.full_like(guard_out[runtime_m:], 42.0),
            )
            assert _cos(guard_out[:runtime_m], out_ref) >= 0.9999

        # Reject runtime tokens exceeding planned capacity.
        with pytest.raises(ValueError, match="exceeds planned capacity"):
            fused_moe.run_nvfp4_decode_tc_direct_pool(
                dp_plan,
                a=torch.zeros(
                    (plan_m + 1, hidden_size), dtype=torch.bfloat16, device=device
                ),
                local_ids=torch.zeros(
                    (plan_m + 1, top_k), dtype=torch.int32, device=device
                ),
                local_weights=torch.zeros(
                    (plan_m + 1, top_k), dtype=torch.float32, device=device
                ),
                device_pool=pool,
                active_count=active_count,
                active_expert_ids=active_global,
                gather_src_slots=perm,
                a1_gscale=a1_gs,
                w1_alphas=w1_alpha,
                a2_gscale=a2_gs,
                w2_alphas=w2_alpha,
                scratch=scratch,
                output=torch.empty(
                    (plan_m + 1, hidden_size), dtype=torch.bfloat16, device=device
                ),
                slab_bytes=slab_bytes,
                off_w1=off_w1,
                off_w2=off_w2,
                off_w1s=off_w1s,
                off_w2s=off_w2s,
            )

        # Capture and replay custom op at sub-capacity m=3 with frozen kernel resolution.
        m_cap = 3
        x_cap, ids_cap, wts_cap = sub_inputs[m_cap]
        out_cap = torch.full(
            (m_cap, hidden_size), 42.0, dtype=torch.bfloat16, device=device
        )
        out_cap_ref = ref_outputs[m_cap]

        with kernel_resolution_guard("nvfp4_decode_tc direct_pool graph replay"):
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph):
                torch.ops.b12x.prepared_nvfp4_decode_tc_direct_pool(
                    x_cap,
                    ids_cap,
                    wts_cap,
                    pool,
                    active_count,
                    active_global,
                    perm,
                    a1_gs,
                    w1_alpha,
                    a2_gs,
                    w2_alpha,
                    scratch,
                    out_cap,
                    slab_bytes,
                    off_w1,
                    off_w2,
                    off_w1s,
                    off_w2s,
                    dp_plan.handle,
                )
            for _ in range(3):
                graph.replay()
            torch.cuda.synchronize(device)
        assert compile_cache_info()["compile_misses"] == misses_before
        assert _cos(out_cap, out_cap_ref) >= 0.9999
        del graph
    finally:
        torch.cuda.synchronize(device)
        result.close()
        session.close()
