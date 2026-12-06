"""Host policy and SM120 CUDA tests for decode MoE PDL, route planning, W4A16 occupancy, and inline CSF."""

from __future__ import annotations

from dataclasses import replace

import numpy as np
import pytest
import torch

from b12x._lib.compile_plan import load_programs, program_keys
from b12x._lib.program_cache import PreparationProgramCache
from b12x._lib.runtime_control import kernel_resolution_guard
from b12x.moe import fused_moe
from b12x.moe._shared.kernels.dynamic import kernel as dynamic_kernel_module
from b12x.moe._shared.kernels.reference import moe_reference_nvfp4
from b12x.moe._shared.kernels.w4a16 import route_pack as route_pack_module
from b12x.moe._shared.kernels.w4a16.host import route_pack_capacity
from b12x.moe.fused_moe import _impl, _preparation, _tuning
from b12x.preparation import (
    DeviceIdentity,
    FrozenMapping,
    PreparationSession,
    PreparedCall,
)

from .test_cute_migration_moe_standard_corpus import (
    _assert_oracle,
    _make_inputs,
    _make_nvfp4_weights,
)
from .test_w4a16_csf_tp6 import _logical_scales, _planes, _swizzled
from .test_w4a16_route_pack import _expected_route_pack
from ..conftest import require_b12x

_BASE_QWEN_QUERY = _tuning.MoeDecodeQuery(
    quant_mode="nvfp4",
    quant_modes=("nvfp4",),
    source_format="modelopt_nvfp4",
    activation="silu",
    num_experts=512,
    hidden_size=2560,
    intermediate_size=320,
    top_k=10,
    num_tokens=1,
    routed_rows=10,
    io_dtype="bfloat16",
    output_layout="token",
    deterministic_output=False,
    shared_input_scales=True,
    csf_inline_scales=False,
    weight_layouts=("modelopt",),
    controls=FrozenMapping(),
    route_num_experts=0,
    route_logits_dtype=None,
    apply_router_weight_on_input=False,
    collect_activation_amax=False,
    swiglu_limit=None,
    swiglu_alpha=None,
    swiglu_beta=None,
    w13_layout="w13",
    w4a16_weight_layout=None,
    w4a16_scale_format=None,
    w4a16_block_size_m=None,
    fast_math=False,
    numerical_recipe=None,
)


def _qwen_nvfp4_query(
    *,
    num_tokens: int,
    num_experts: int = 512,
    top_k: int = 10,
    intermediate_size: int = 320,
    deterministic_output: bool = False,
    csf_inline_scales: bool = False,
) -> _tuning.MoeDecodeQuery:
    return replace(
        _BASE_QWEN_QUERY,
        num_experts=num_experts,
        intermediate_size=intermediate_size,
        top_k=top_k,
        num_tokens=num_tokens,
        routed_rows=num_tokens * top_k,
        deterministic_output=deterministic_output,
        csf_inline_scales=csf_inline_scales,
    )


def _qwen_w4a16_csf_query(
    *,
    num_tokens: int,
    num_experts: int = 512,
    top_k: int = 10,
    intermediate_size: int = 320,
    controls: FrozenMapping = FrozenMapping(),
) -> _tuning.MoeDecodeQuery:
    return replace(
        _BASE_QWEN_QUERY,
        quant_mode="w4a16",
        quant_modes=("w4a16",),
        num_experts=num_experts,
        intermediate_size=intermediate_size,
        top_k=top_k,
        num_tokens=num_tokens,
        routed_rows=num_tokens * top_k,
        shared_input_scales=False,
        csf_inline_scales=True,
        weight_layouts=("mma_packed",),
        controls=controls,
        route_num_experts=num_experts,
        swiglu_alpha=1.0,
        swiglu_beta=0.0,
        w4a16_weight_layout="packed",
        w4a16_scale_format="e4m3_k16",
        fast_math=True,
    )


def test_route_pack_single_cta_thresholds_cover_m64_decode() -> None:
    assert route_pack_module._SORTED_PACK_MAX_ROUTES >= 1024
    assert route_pack_module._SMALL_PREFIX_MAX_PACKED_ROUTES >= 8192
    assert route_pack_module._SMALL_PREFIX_MAX_ROUTE_BLOCKS >= 1024

    numel_cap, max_packed, max_blocks = route_pack_capacity(64 * 10, 8, 512, topk=10)
    assert numel_cap == 640
    assert numel_cap <= route_pack_module._SORTED_PACK_MAX_ROUTES
    assert (
        route_pack_module._next_power_of_2(max_packed)
        <= route_pack_module._SMALL_PREFIX_MAX_PACKED_ROUTES
    )
    assert (
        route_pack_module._next_power_of_2(max_blocks)
        <= route_pack_module._SMALL_PREFIX_MAX_ROUTE_BLOCKS
    )


def test_heuristic_sm120_nvfp4_selects_multi_chunk_triton_planner() -> None:
    sm120 = DeviceIdentity(
        vendor="nvidia",
        compute_capability=(12, 0),
        sm_count=110,
        product_name="RTX PRO 5000",
    )
    for tokens in (1, 4):
        cfg_small = _impl._heuristic_moe_decode_config(
            _qwen_nvfp4_query(num_tokens=tokens), sm120
        )
        assert cfg_small.backend == "micro"
        assert cfg_small.route_planner == "internal"

    for tokens in (6, 8, 16, 32, 64, 128, 256):
        query = _qwen_nvfp4_query(num_tokens=tokens)
        cfg = _impl._heuristic_moe_decode_config(query, sm120)
        assert cfg.backend == "dynamic"
        assert cfg.dynamic_tile_m == 16
        assert cfg.dynamic_route_mode == "grouped"
        assert cfg.route_planner == "triton"
        _tuning.validate_moe_decode_config(query, cfg, sm120)

    # Above 4096 routed rows falls back to internal route planning.
    cfg_m512 = _impl._heuristic_moe_decode_config(
        _qwen_nvfp4_query(num_tokens=512), sm120
    )
    assert cfg_m512.backend == "dynamic"
    assert cfg_m512.route_planner == "internal"

    # Deterministic output never selects the Triton route planner.
    cfg_det = _impl._heuristic_moe_decode_config(
        _qwen_nvfp4_query(num_tokens=8, deterministic_output=True), sm120
    )
    assert cfg_det.route_planner == "internal"

    # Promoting dynamic_tile_m from 16 to 32 under CSF resets route_planner to internal.
    csf_promote_query = _qwen_nvfp4_query(
        num_tokens=512,
        num_experts=288,
        top_k=8,
        intermediate_size=1024,
        csf_inline_scales=True,
    )
    cfg_csf = _tuning.TUNING.configure(csf_promote_query, device=sm120).default
    assert cfg_csf.backend == "dynamic"
    assert cfg_csf.dynamic_tile_m == 32
    assert cfg_csf.route_planner == "internal"
    assert cfg_csf.csf_inline_scales is True


def test_w4a16_inline_csf_defaults_stay_at_m16() -> None:
    sm120 = DeviceIdentity(
        vendor="nvidia",
        compute_capability=(12, 0),
        sm_count=110,
        product_name="RTX PRO 5000",
    )
    for tokens in (1, 4, 8, 12, 15):
        cfg = _tuning.TUNING.configure(
            _qwen_w4a16_csf_query(num_tokens=tokens), device=sm120, search=False
        ).default
        assert cfg.backend == "w4a16"
        assert cfg.csf_inline_scales is False

    for tokens in (16, 32, 64):
        cfg = _tuning.TUNING.configure(
            _qwen_w4a16_csf_query(num_tokens=tokens), device=sm120, search=False
        ).default
        assert cfg.backend == "w4a16"
        assert cfg.csf_inline_scales is True


def test_plan_execution_w4a16_small_m_occupancy_override_validation(
    monkeypatch,
) -> None:
    from types import SimpleNamespace

    weight_plan = fused_moe.plan_weights(
        source=fused_moe.PackedSource(format="modelopt_nvfp4", w13_layout="w13"),
        activation=fused_moe.ActivationSpec(
            mode="a16", nonlinearity="silu", io_dtype=torch.bfloat16
        ),
        geometry=fused_moe.MoEGeometry(
            num_experts=16, hidden_size=256, intermediate_size=128
        ),
    )
    w1 = torch.empty((16, 256, 128), dtype=torch.uint8)
    w2 = torch.empty((16, 256, 64), dtype=torch.uint8)
    s1 = torch.empty((16, 256, 16), dtype=torch.uint8)
    s2 = torch.empty((16, 256, 8), dtype=torch.uint8)
    fake_experts = fused_moe.PreparedExperts(
        plan=weight_plan,
        _impl=_impl.B12XFP4ExpertWeights(
            plan=weight_plan._impl,
            w1_fp4=w1,
            w2_fp4=w2,
            w1_blockscale=s1,
            w2_blockscale=s2,
            w1_alphas=torch.ones(16),
            w2_alphas=torch.ones(16),
            a1_gscale=torch.ones(16),
            a2_gscale=torch.ones(16),
            representation=_impl._PreparedWeightRepresentation(
                quant_mode="w4a16",
                layout=weight_plan._impl.required_weight_layout("w4a16"),
                value=SimpleNamespace(w13=w1, w2=w2, w13_scale=s1, w2_scale=s2),
            ),
        ),
    )
    monkeypatch.delenv("B12X_W4A16_SMALL_M_OCCUPANCY", raising=False)
    plan_default = fused_moe.plan_execution(
        experts=fake_experts,
        capacity=fused_moe.ExecutionCapacity(max_tokens=8, top_k=4),
    )
    assert plan_default.query.controls["w4a16_small_m_occupancy"] == 1

    plan_occ2 = fused_moe.plan_execution(
        experts=fake_experts,
        capacity=fused_moe.ExecutionCapacity(max_tokens=8, top_k=4),
        invocation={"w4a16_small_m_occupancy": 2},
    )
    assert plan_occ2.query.controls["w4a16_small_m_occupancy"] == 2
    assert _tuning.TUNING.encode_query(
        plan_default.query
    ) != _tuning.TUNING.encode_query(plan_occ2.query)

    monkeypatch.setenv("B12X_W4A16_SMALL_M_OCCUPANCY", "2")
    plan_occ1 = fused_moe.plan_execution(
        experts=fake_experts,
        capacity=fused_moe.ExecutionCapacity(max_tokens=8, top_k=4),
        invocation={"w4a16_small_m_occupancy": 1},
    )
    assert plan_occ1.query.controls["w4a16_small_m_occupancy"] == 1

    for bad_type in (True, False, 2.0, "2"):
        with pytest.raises(TypeError, match="w4a16_small_m_occupancy"):
            fused_moe.plan_execution(
                experts=fake_experts,
                capacity=fused_moe.ExecutionCapacity(max_tokens=8, top_k=4),
                invocation={"w4a16_small_m_occupancy": bad_type},
            )
    for bad_val in (0, 3, -1):
        with pytest.raises(ValueError, match="w4a16_small_m_occupancy"):
            fused_moe.plan_execution(
                experts=fake_experts,
                capacity=fused_moe.ExecutionCapacity(max_tokens=8, top_k=4),
                invocation={"w4a16_small_m_occupancy": bad_val},
            )


def test_dynamic_workspace_packs_launch_control_words_contiguously() -> None:
    plan = _impl._plan_core_workspace(
        implementation="dynamic",
        quant_mode="nvfp4",
        state_E=64,
        weight_E=64,
        routed_rows=640,
        max_rows=640,
        k=512,
        n=320,
        num_topk=10,
        device=torch.device("cpu"),
        dtype=torch.bfloat16,
    )
    names = [spec.name for spec in plan.tensor_specs[:5]]
    assert names == [
        "row_counts",
        "barrier_count",
        "barrier_epoch",
        "producers_done_count",
        "task_head",
    ]
    for spec in plan.tensor_specs[1:5]:
        assert spec.shape == (1,)


def test_dynamic_kernel_pdl_contract() -> None:
    # AST wait-ordering contract for dynamic/kernel.py lives in
    # test_sm120_decode_pdl.py::test_pdl_ast_contract_all_decode_kernels.
    with pytest.raises(ValueError, match="external_route_plan"):
        dynamic_kernel_module.MoEDynamicKernelBackend(
            sf_vec_size=16,
            mma_tiler_mn=(16, 128),
            external_route_plan=False,
            use_pdl=True,
        )


def test_dynamic_pdl_kill_switch_and_compile_cache_keys(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from contextlib import nullcontext
    from types import SimpleNamespace

    monkeypatch.delenv("B12X_SM120_CONSUMER_PDL", raising=False)
    monkeypatch.delenv("B12X_W4A8_COMPACT_PDL", raising=False)
    assert (
        _impl._dynamic_pdl_enabled(
            torch.device("cpu"),
            external_route_plan=True,
            quant_mode="nvfp4",
            activation="silu",
        )
        is False
    )

    monkeypatch.setattr("b12x._lib.utils.pdl.get_sm_version", lambda _dev: 90)
    monkeypatch.setenv("B12X_SM120_CONSUMER_PDL", "1")
    assert (
        _impl._dynamic_pdl_enabled(
            0, external_route_plan=True, quant_mode="nvfp4", activation="silu"
        )
        is False
    )

    monkeypatch.setattr("b12x._lib.utils.pdl.get_sm_version", lambda _dev: 120)
    monkeypatch.delenv("B12X_SM120_CONSUMER_PDL", raising=False)
    assert (
        _impl._dynamic_pdl_enabled(
            0, external_route_plan=True, quant_mode="nvfp4", activation="silu"
        )
        is True
    )
    assert (
        _impl._dynamic_pdl_enabled(
            0, external_route_plan=False, quant_mode="nvfp4", activation="silu"
        )
        is False
    )
    assert (
        _impl._dynamic_pdl_enabled(
            0, external_route_plan=True, quant_mode="w4a8_mx", activation="silu"
        )
        is False
    )
    assert (
        _impl._dynamic_pdl_enabled(
            0, external_route_plan=True, quant_mode="nvfp4", activation="relu2"
        )
        is False
    )

    for off_val in ("0", "false", "off"):
        monkeypatch.setenv("B12X_SM120_CONSUMER_PDL", off_val)
        assert (
            _impl._dynamic_pdl_enabled(
                0, external_route_plan=True, quant_mode="nvfp4", activation="silu"
            )
            is False
        )
        assert _preparation._fused_moe_pdl_key(None, None, None, None, 0) == (
            False,
            False,
        )

    monkeypatch.delenv("B12X_SM120_CONSUMER_PDL", raising=False)
    assert _preparation._fused_moe_pdl_key(None, None, None, None, 0) == (False, True)
    monkeypatch.setenv("B12X_SM120_CONSUMER_PDL", "1")
    assert _preparation._fused_moe_pdl_key(None, None, None, None, 0) == (True, True)

    warmup_kwargs: list[dict[str, object]] = []

    def _fake_warmup(*_args, **kwargs):
        warmup_kwargs.append(kwargs)
        return (kwargs["USE_PDL"], kwargs["launch_pdl"])

    monkeypatch.setattr(torch.cuda, "device", lambda _ordinal: nullcontext())
    monkeypatch.setattr(
        _impl, "_dynamic_route_plan_kernel", SimpleNamespace(warmup=_fake_warmup)
    )
    payload = {
        "num_experts": 64,
        "tile_m": 16,
        "ids_dtype": "int32",
        "use_pdl": True,
    }
    with PreparationProgramCache().activate():
        monkeypatch.delenv("B12X_SM120_CONSUMER_PDL", raising=False)
        entry_default = _preparation.compile_dynamic_route_plan(payload, 0)
        assert entry_default == (True, True)
        monkeypatch.setenv("B12X_SM120_CONSUMER_PDL", "1")
        assert _preparation.compile_dynamic_route_plan(payload, 0) is entry_default

        monkeypatch.setenv("B12X_SM120_CONSUMER_PDL", "0")
        entry_off = _preparation.compile_dynamic_route_plan(payload, 0)
        assert entry_off == (False, False)
        assert entry_off is not entry_default
        assert _preparation.compile_dynamic_route_plan(payload, 0) is entry_off
        assert len(warmup_kwargs) == 2

        # Ineligible payloads stay USE_PDL=False regardless of B12X_SM120_CONSUMER_PDL.
        monkeypatch.setenv("B12X_SM120_CONSUMER_PDL", "1")
        assert _preparation.compile_dynamic_route_plan(
            {**payload, "use_pdl": False}, 0
        ) == (False, False)


@pytest.mark.parametrize("live_routes", [0, 1, 7, 255, 256, 257, 640, 2560, 4096])
@pytest.mark.parametrize("ids_dtype", [torch.int32, torch.int64])
@pytest.mark.parametrize("use_pdl", [False, True])
def test_dynamic_route_plan_kernel_multi_chunk_exact(
    live_routes: int, ids_dtype: torch.dtype, use_pdl: bool
) -> None:
    device = require_b12x()
    if use_pdl and torch.cuda.get_device_capability(device)[0] < 12:
        pytest.skip("SM120+ required for PDL")
    num_experts = 512
    tile_m = 16
    block_e = 512
    gen = torch.Generator(device="cpu").manual_seed(7700 + live_routes)
    if live_routes > 0:
        ids_cpu = torch.randint(-4, num_experts + 4, (live_routes,), generator=gen)
        if ids_dtype == torch.int64 and live_routes >= 4:
            ids_cpu[0] = (1 << 32) + 3
            ids_cpu[1] = -(1 << 32) + 5
            ids_cpu[2] = (1 << 63) - 1
            ids_cpu[3] = -(1 << 63)
        topk_ids = ids_cpu.to(dtype=ids_dtype, device=device)
    else:
        ids_cpu = torch.empty((0,), dtype=torch.int64)
        topk_ids = torch.empty((1,), dtype=ids_dtype, device=device)

    row_counts = torch.full((num_experts,), 99, dtype=torch.int32, device=device)
    expert_tile_base = torch.full(
        (num_experts + 1,), -7, dtype=torch.int32, device=device
    )
    barrier_count = torch.tensor([55], dtype=torch.int32, device=device)
    barrier_epoch = torch.tensor([44], dtype=torch.int32, device=device)
    task_head = torch.tensor([33], dtype=torch.int32, device=device)
    p2_task_head = torch.tensor([22], dtype=torch.int32, device=device)

    _impl._dynamic_route_plan_kernel[(1,)](
        topk_ids,
        row_counts,
        expert_tile_base,
        barrier_count,
        barrier_epoch,
        task_head,
        p2_task_head,
        live_routes,
        NUM_EXPERTS=num_experts,
        TILE_M=tile_m,
        BLOCK_E=block_e,
        BLOCK_ROUTES=_impl._DYNAMIC_EXTERNAL_ROUTE_PLAN_BLOCK_ROUTES,
        USE_PDL=use_pdl,
        num_warps=8,
        launch_pdl=use_pdl,
    )
    torch.cuda.synchronize(device)

    assert barrier_count.item() == 0
    assert barrier_epoch.item() == 0
    assert task_head.item() == 0
    assert p2_task_head.item() == 0

    valid_ids = ids_cpu[(ids_cpu >= 0) & (ids_cpu < num_experts)]
    expected_counts = torch.bincount(valid_ids, minlength=num_experts).to(torch.int32)
    expected_tiles = (expected_counts + tile_m - 1) // tile_m
    expected_base = torch.zeros((num_experts + 1,), dtype=torch.int32)
    expected_base[1:] = expected_tiles.cumsum(0)
    assert torch.equal(row_counts.cpu(), expected_counts)
    assert torch.equal(expert_tile_base.cpu(), expected_base)


def test_zero_launch_control_adjacent_and_nonadjacent_cuda_graph() -> None:
    device = require_b12x()
    plan = _impl._plan_core_workspace(
        implementation="dynamic",
        quant_mode="nvfp4",
        state_E=64,
        weight_E=64,
        routed_rows=640,
        max_rows=640,
        k=512,
        n=320,
        num_topk=10,
        device=device,
        dtype=torch.bfloat16,
    )
    arena = torch.empty(
        _impl._core_workspace_nbytes(plan), dtype=torch.uint8, device=device
    )
    views = _impl._map_core_workspace_views(plan, arena, do_init=False)
    controls = (
        views["barrier_count"],
        views["barrier_epoch"],
        views["producers_done_count"],
        views["task_head"],
    )
    sentinel_before = views["row_counts"]
    sentinel_after = views["token_map"]

    # Adjacent arena path captures into CUDA graph and leaves neighboring tensors intact.
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        _impl._zero_launch_control(*controls)

    for _ in range(2):
        sentinel_before.fill_(1234)
        sentinel_after.fill_(5678)
        for t in controls:
            t.fill_(99)
        before = torch.cuda.memory_stats(device)["allocation.all.allocated"]
        graph.replay()
        torch.cuda.synchronize(device)
        assert torch.cuda.memory_stats(device)["allocation.all.allocated"] == before
        assert all(t.item() == 0 for t in controls)
        assert bool((sentinel_before == 1234).all().item())
        assert bool((sentinel_after == 5678).all().item())
    graph.reset()

    # Non-adjacent fallback path.
    separate = tuple(
        torch.tensor([77], dtype=torch.int32, device=device) for _ in range(4)
    )
    _impl._zero_launch_control(*separate)
    torch.cuda.synchronize(device)
    assert all(t.item() == 0 for t in separate)


@pytest.mark.parametrize(
    "tokens,topk,num_experts",
    [
        (64, 10, 512),
        (64, 16, 1024),
    ],
)
@pytest.mark.parametrize("ids_dtype", [torch.int32, torch.int64])
@pytest.mark.parametrize("mapped", [False, True])
def test_w4a16_route_pack_single_cta_at_640_and_1024_routes_poison_replay(
    tokens: int, topk: int, num_experts: int, ids_dtype: torch.dtype, mapped: bool
) -> None:
    device = require_b12x()
    block_size = 8
    launches = route_pack_module.compile_w4a16_route_pack_launches(
        tokens=tokens,
        topk=topk,
        block_size=block_size,
        num_experts=num_experts,
        ordinal=int(device.index or 0),
    )
    assert launches.use_small_prefix is True
    assert launches.numel_capacity <= route_pack_module._SORTED_PACK_MAX_ROUTES

    buffers = dict(
        packed_route_indices=torch.empty(
            launches.max_packed_routes, dtype=torch.int32, device=device
        ),
        block_expert_ids=torch.empty(
            launches.max_route_blocks, dtype=torch.int32, device=device
        ),
        packed_route_count=torch.empty(1, dtype=torch.int32, device=device),
        expert_offsets=torch.empty(num_experts + 1, dtype=torch.int32, device=device),
        expert_counts=torch.empty(num_experts, dtype=torch.int32, device=device),
    )
    expert_map = None
    if mapped:
        expert_map = torch.arange(
            num_experts - 1, -1, -1, dtype=torch.int32, device=device
        )
        expert_map[::5] = -1
    ids = torch.empty((tokens, topk), dtype=ids_dtype, device=device)
    load_programs(launches.carriers())

    def run():
        return route_pack_module.pack_topk_routes_by_expert(
            ids,
            block_size,
            num_experts,
            expert_map=expert_map,
            launches=launches,
            **buffers,
        )

    ids.copy_(
        torch.arange(tokens * topk, dtype=ids_dtype, device=device)
        .remainder_(num_experts)
        .reshape(tokens, topk)
    )
    run()
    torch.cuda.synchronize(device)

    graph = torch.cuda.CUDAGraph()
    with kernel_resolution_guard("single-CTA W4A16 route pack"):
        with torch.cuda.graph(graph):
            out_routes, out_blocks, out_count = run()
        for pattern in range(3):
            for t in buffers.values():
                t.fill_(-999)
            if pattern == 0:
                ids.copy_(
                    (torch.arange(tokens * topk, device=device) * 7 + 3)
                    .remainder_(num_experts)
                    .to(ids_dtype)
                    .reshape(tokens, topk)
                )
            elif pattern == 1:
                ids.fill_(-1)
            else:
                gen = torch.Generator(device="cpu").manual_seed(9001 + tokens + topk)
                raw = torch.randint(-2, num_experts + 2, (tokens, topk), generator=gen)
                if ids_dtype == torch.int64:
                    raw[0, 0] = (1 << 32) + 7
                    raw[0, 1] = -(1 << 32) + 7
                ids.copy_(raw.to(dtype=ids_dtype, device=device))
            before = torch.cuda.memory_stats(device)["allocation.all.allocated"]
            graph.replay()
            torch.cuda.synchronize(device)
            assert torch.cuda.memory_stats(device)["allocation.all.allocated"] == before
            expected_ids, valid, expected_count, expected_blocks = _expected_route_pack(
                ids, block_size, num_experts, expert_map
            )
            assert torch.equal(out_count.cpu(), expected_count)
            valid_blocks = int(expected_blocks.numel())
            assert torch.equal(out_blocks[:valid_blocks].cpu(), expected_blocks)
            assert bool((out_blocks[valid_blocks:] == -1).all().item())
            assert bool(
                (out_routes[int(expected_count.item()) :] == tokens * topk).all().item()
            )
            host_routes = out_routes.cpu().to(torch.int64)
            payload = host_routes[host_routes < tokens * topk]
            expected_payload = torch.nonzero(valid).flatten()
            assert torch.equal(payload.sort().values, expected_payload)
            for blk, exp in enumerate(expected_blocks.tolist()):
                blk_routes = host_routes[blk * block_size : (blk + 1) * block_size]
                blk_payload = blk_routes[blk_routes < tokens * topk]
                assert bool((expected_ids[blk_payload] == exp).all().item())
    graph.reset()


def _make_w4a16_csf_experts(
    device: torch.device,
    *,
    num_experts: int,
    hidden_size: int,
    intermediate_size: int,
    seed: int = 2026,
):
    from b12x.loader._csf_blocks import export_csf_blocks

    rng = np.random.default_rng(seed)
    gen = torch.Generator(device="cpu").manual_seed(seed)
    w13 = torch.randint(
        0,
        256,
        (num_experts, 2 * intermediate_size, hidden_size // 2),
        generator=gen,
        dtype=torch.uint8,
    ).to(device)
    w2 = torch.randint(
        0,
        256,
        (num_experts, hidden_size, intermediate_size // 2),
        generator=gen,
        dtype=torch.uint8,
    ).to(device)
    l13 = _logical_scales(
        rng, num_experts, 2 * intermediate_size, hidden_size // 16, 0.03
    )
    l2 = _logical_scales(rng, num_experts, hidden_size, intermediate_size // 16, 0.03)
    one = torch.ones(num_experts, dtype=torch.float32, device=device)

    weight_plan = fused_moe.plan_weights(
        source=fused_moe.PackedSource(format="modelopt_nvfp4", w13_layout="w13"),
        activation=fused_moe.ActivationSpec(
            mode="a16", nonlinearity="silu", io_dtype=torch.bfloat16
        ),
        geometry=fused_moe.MoEGeometry(
            num_experts=num_experts,
            hidden_size=hidden_size,
            intermediate_size=intermediate_size,
        ),
    )

    def _to_csf(logical):
        fixed, exceptions = _planes(logical)
        rows, cols = logical.shape[1:]
        return fused_moe.CsfBlockPlanes(
            tuple(
                export_csf_blocks(f, x, rows=rows, columns=cols, quantization="nvfp4")
                for f, x in zip(fixed, exceptions, strict=True)
            )
        )

    packed = fused_moe.PackedWeights(
        w13=w13,
        w2=w2,
        w13_block_scales=_swizzled(l13, device),
        w2_block_scales=_swizzled(l2, device),
        w13_global_scales=one,
        w2_global_scales=one,
        input_scale=one,
        intermediate_scale=one,
        immutable_input_scales=True,
    )
    return fused_moe.prepare_weights(
        plan=weight_plan,
        weights=fused_moe.Nvfp4CsfWeights(
            packed=packed,
            w13_scales=_to_csf(l13),
            w2_scales=_to_csf(l2),
        ),
    )


@pytest.mark.parametrize("tokens", [1, 4, 8, 12, 16, 32, 64])
def test_w4a16_decode_inline_csf_occupancy_and_fp32_sum_parity(
    tokens: int, monkeypatch: pytest.MonkeyPatch
) -> None:
    device = require_b12x()
    monkeypatch.delenv("B12X_W4A16_SMALL_M_OCCUPANCY", raising=False)
    monkeypatch.setenv("B12X_W4A16_PREFILL_FUSED_SUM", "0")

    num_experts, hidden, intermediate, topk = 128, 2560, 320, 10
    experts = _make_w4a16_csf_experts(
        device,
        num_experts=num_experts,
        hidden_size=hidden,
        intermediate_size=intermediate,
        seed=4000 + tokens,
    )
    gen = torch.Generator(device="cpu").manual_seed(4100 + tokens)
    x = (torch.randn((tokens, hidden), generator=gen) * 0.25).to(
        device=device, dtype=torch.bfloat16
    )
    ids = torch.stack(
        [torch.randperm(num_experts, generator=gen)[:topk] for _ in range(tokens)]
    ).to(device=device, dtype=torch.int32)
    weights = torch.softmax(torch.randn((tokens, topk), generator=gen), dim=-1).to(
        device=device, dtype=torch.float32
    )

    capacity = fused_moe.ExecutionCapacity(max_tokens=tokens, top_k=topk)
    plan_occ1_default = fused_moe.plan_execution(
        experts=experts,
        capacity=capacity,
        invocation={"fast_math": True, "w4a16_small_m_occupancy": 1},
    )
    plan_occ2_default = fused_moe.plan_execution(
        experts=experts,
        capacity=capacity,
        invocation={"fast_math": True, "w4a16_small_m_occupancy": 2},
    )
    # Build explicit opposite inline-CSF mode at occ=1 to verify bit-exact parity
    # (expanded default vs inline override at M=8,12; inline default vs expanded at M>=16 on SM120).
    live_cc = torch.cuda.get_device_capability(device)
    live_dev = DeviceIdentity(
        vendor="nvidia",
        compute_capability=live_cc,
        sm_count=int(torch.cuda.get_device_properties(device).multi_processor_count),
        product_name="cuda",
    )
    default_cfg = _tuning.TUNING.configure(
        plan_occ1_default.query, device=live_dev, search=False
    ).default
    assert default_cfg.csf_inline_scales is (live_cc == (12, 0) and tokens >= 16)
    sm120_dev = DeviceIdentity(
        vendor="nvidia",
        compute_capability=(12, 0),
        sm_count=110,
        product_name="SM120",
    )
    sm120_default_cfg = _tuning.TUNING.configure(
        plan_occ1_default.query, device=sm120_dev, search=False
    ).default
    assert sm120_default_cfg.csf_inline_scales is (tokens >= 16)
    plan_occ1_alt_csf = fused_moe.plan_execution(
        experts=experts,
        capacity=capacity,
        invocation={"fast_math": True, "w4a16_small_m_occupancy": 1},
        override=replace(
            default_cfg, csf_inline_scales=not default_cfg.csf_inline_scales
        ),
    )

    def _make_prep(p):
        def _prep(state):
            sc = tuple(
                torch.empty(spec.shape, dtype=spec.dtype, device=device)
                for spec in state.scratch.scratch_specs()
            )
            out = torch.empty_like(x)
            bd = state.bind(
                a=x,
                topk_ids=ids,
                topk_weights=weights,
                output=out,
                scratch=sc,
                input_scales_static=True,
            )
            return PreparedCall(run=lambda: state.run(bd), output=out, owners=(sc, bd))

        return _prep

    with PreparationSession(
        device=device, autotune=False, compile_workers=0
    ) as session:
        session.prepare(
            (
                plan_occ1_default.request(
                    name="occ1-default", prepare_call=_make_prep(plan_occ1_default)
                ),
                plan_occ2_default.request(
                    name="occ2-default", prepare_call=_make_prep(plan_occ2_default)
                ),
                plan_occ1_alt_csf.request(
                    name="occ1-alt-csf", prepare_call=_make_prep(plan_occ1_alt_csf)
                ),
            )
        )

        def _bind_and_run(p):
            sc = tuple(
                torch.empty(spec.shape, dtype=spec.dtype, device=device)
                for spec in p.scratch_specs()
            )
            out = torch.full_like(x, float("nan"))
            bd = fused_moe.bind(
                p,
                a=x,
                topk_ids=ids,
                topk_weights=weights,
                output=out,
                scratch=sc,
                input_scales_static=True,
            )
            # Strictly preserve deterministic FP32 W4A16TopKSumKernel (no BF16 atomic scatter-add).
            assert bd.fused_launch is not None
            assert not bool(getattr(bd.fused_launch, "tc_decode_fused_sum", False))
            assert bd.topk_sum_launch is not None
            fused_moe.run(binding=bd)
            return out, bd

        out_occ1, bd_occ1 = _bind_and_run(plan_occ1_default)
        out_occ2, bd_occ2 = _bind_and_run(plan_occ2_default)
        out_alt_csf, bd_alt_csf = _bind_and_run(plan_occ1_alt_csf)
        torch.cuda.synchronize(device)

        assert bd_occ1.fused_launch.blocks_per_sm == 1
        if tokens >= 4:
            assert bd_occ2.fused_launch.blocks_per_sm == 2
        if tokens == 64:
            assert bd_occ2.route_pack_launches is not None
            assert bd_occ2.route_pack_launches.use_small_prefix is True

        for out in (out_occ1, out_occ2, out_alt_csf):
            assert torch.isfinite(out).all() and torch.count_nonzero(out)

        # Inline CSF vs expanded scales at identical occupancy (occ=1):
        # both schedules use ordered split-K turns and deterministic FP32 top-k
        # reduction with identical E4M3 scales -> bit-exact parity.
        if tokens >= 8:
            assert torch.equal(out_occ1, out_alt_csf), (
                f"M={tokens}: inline CSF diverged from expanded scales "
                f"(max_abs={(out_occ1.float() - out_alt_csf.float()).abs().max().item()})"
            )

        # occ=2 vs occ=1 parity: bit-exact when both share blocks_per_sm==1 (M=1);
        # when occ=2 doubles grid_x (110 -> 220), tail split-K partitioning changes
        # FP32 K-slice associativity before 7-bit BF16 rounding (<= 1 BF16 ULP).
        out1_f32 = out_occ1.float()
        out2_f32 = out_occ2.float()
        diff = (out2_f32 - out1_f32).abs()
        scale = float(out1_f32.abs().max().item())
        if bd_occ2.fused_launch.blocks_per_sm == bd_occ1.fused_launch.blocks_per_sm:
            assert torch.equal(out_occ2, out_occ1), (
                f"M={tokens}: occ=2 diverged from occ=1 at identical grid "
                f"(max_abs={diff.max().item()})"
            )
        else:
            differ = out_occ2 != out_occ1
            differ_frac = float(differ.sum().item()) / float(out_occ1.numel())
            rel_l2 = float(diff.norm().item()) / max(
                float(out1_f32.norm().item()), 1e-12
            )
            cos = float(
                torch.nn.functional.cosine_similarity(
                    out1_f32.reshape(1, -1), out2_f32.reshape(1, -1)
                ).item()
            )
            assert differ_frac <= 0.01, f"M={tokens}: differ_frac={differ_frac:.4f}"
            assert rel_l2 <= 1e-3, f"M={tokens}: rel_l2={rel_l2:.3e}"
            assert cos >= 0.99999, f"M={tokens}: cos={cos:.8f}"
            if bool(differ.any().item()):
                assert float(diff[differ].max().item()) <= 2.0**-8 * scale, (
                    f"M={tokens}: max_abs/scale={float(diff[differ].max().item()) / scale:.3e}"
                )

        # Verify torch.compile(fullgraph=True) + CUDA graph poison-replay for occ=2.
        out_compiled = torch.empty_like(x)
        sc_compiled = tuple(
            torch.empty(spec.shape, dtype=spec.dtype, device=device)
            for spec in plan_occ2_default.scratch_specs()
        )
        bd_compiled = fused_moe.bind(
            plan_occ2_default,
            a=x,
            topk_ids=ids,
            topk_weights=weights,
            output=out_compiled,
            scratch=sc_compiled,
            input_scales_static=True,
        )
        torch.compiler.reset()
        compiled_step = torch.compile(
            lambda: fused_moe.run(binding=bd_compiled),
            fullgraph=True,
            dynamic=False,
        )
        compiled_step()
        torch.cuda.synchronize(device)

        graph = torch.cuda.CUDAGraph()
        with session.capture(), torch.cuda.graph(graph):
            compiled_step()
        session.freeze()

        x.neg_()
        ids.add_(3).remainder_(num_experts)
        eager_ref = torch.empty_like(x)
        bd_ref = fused_moe.bind(
            plan_occ2_default,
            a=x,
            topk_ids=ids,
            topk_weights=weights,
            output=eager_ref,
            scratch=sc_compiled,
            input_scales_static=True,
        )
        fused_moe.run(binding=bd_ref)
        torch.cuda.synchronize(device)

        for _ in range(2):
            out_compiled.fill_(float("nan"))
            before = torch.cuda.memory_stats(device)["allocation.all.allocated"]
            graph.replay()
            torch.cuda.synchronize(device)
            assert torch.cuda.memory_stats(device)["allocation.all.allocated"] == before
            assert torch.isfinite(out_compiled).all()
            assert torch.equal(out_compiled, eager_ref), (
                f"M={tokens}: CUDA graph replay diverged from eager at occ=2 "
                f"(max_abs={(out_compiled.float() - eager_ref.float()).abs().max().item()})"
            )
        graph.reset()


def _make_nvfp4_pdl_fixture(
    device: torch.device,
    *,
    tokens: int,
    topk: int,
    num_experts: int,
    hidden: int = 512,
    intermediate: int = 320,
    seed: int = 921,
):
    weights = _make_nvfp4_weights(
        device,
        seed=seed,
        num_experts=num_experts,
        hidden_size=hidden,
        intermediate_size=intermediate,
    )
    a1_scale = torch.full((num_experts,), 64.0, device=device)
    a2_scale = torch.linspace(256.0, 512.0, num_experts, device=device)
    weights = replace(
        weights,
        a1_scale=a1_scale,
        a2_scale=a2_scale,
        w1_alpha=weights.w1_alpha / a1_scale,
        w2_alpha=weights.w2_alpha / a2_scale,
    )
    inputs = _make_inputs(
        device,
        m=tokens,
        seed=seed + 1 + tokens,
        route_shift=0,
        num_experts=num_experts,
        hidden_size=hidden,
        topk=topk,
    )
    gen = torch.Generator(device="cpu").manual_seed(seed + 2 + tokens)
    router_logits = torch.randn((tokens, num_experts), generator=gen).to(
        dtype=torch.bfloat16, device=device
    )
    weight_plan = fused_moe.plan_weights(
        source=fused_moe.PackedSource(format="modelopt_nvfp4", w13_layout="w13"),
        activation=fused_moe.ActivationSpec(
            mode="a4", nonlinearity="silu", io_dtype=torch.bfloat16
        ),
        geometry=fused_moe.MoEGeometry(
            num_experts=num_experts,
            hidden_size=hidden,
            intermediate_size=intermediate,
        ),
    )
    experts = fused_moe.prepare_weights(
        plan=weight_plan,
        weights=fused_moe.PackedWeights(
            w13=weights.w1_fp4,
            w2=weights.w2_fp4,
            w13_block_scales=weights.w1_scale,
            w2_block_scales=weights.w2_scale,
            w13_global_scales=weights.w1_alpha * weights.a1_scale,
            w2_global_scales=weights.w2_alpha * weights.a2_scale,
            input_scale=weights.a1_scale,
            intermediate_scale=weights.a2_scale,
            immutable_input_scales=True,
        ),
    )
    return weights, inputs, router_logits, experts


def _nvfp4_route_plan(tokens: int, num_experts: int, topk: int):
    return fused_moe.plan_route_topk(
        fused_moe.RouteTopKInvocation(
            num_tokens=tokens,
            num_experts=num_experts,
            top_k=topk,
            logits_dtype="bfloat16",
            score_func="softmax",
            renormalize=True,
            routed_scaling_factor=1.0,
            logits_row_stride=num_experts,
            topk_row_stride=topk,
            ids_row_stride=topk,
            weights_row_stride=topk,
        )
    )


@pytest.mark.parametrize(
    "tokens,topk,tile_m,planner",
    [
        (1, 10, None, "internal"),
        (4, 10, None, "internal"),
        (6, 10, 16, "triton"),
        (8, 10, 16, "triton"),
        (16, 10, 16, "triton"),
        (32, 10, 16, "triton"),
        (64, 10, 16, "triton"),
        (256, 10, 16, "triton"),
    ],
)
def test_nvfp4_pdl_route_plan_compile_and_poison_replay_parity(
    tokens: int, topk: int, tile_m: int | None, planner: str
) -> None:
    device = require_b12x()
    hidden, intermediate = 512, 320
    num_experts = 64 if tokens == 256 else 32
    weights, inputs, router_logits, experts = _make_nvfp4_pdl_fixture(
        device,
        tokens=tokens,
        topk=topk,
        num_experts=num_experts,
        hidden=hidden,
        intermediate=intermediate,
        seed=921,
    )
    selected_logits = torch.empty((tokens, topk), dtype=torch.float32, device=device)
    topk_ids = torch.empty((tokens, topk), dtype=torch.int32, device=device)
    topk_weights = torch.empty((tokens, topk), dtype=torch.float32, device=device)
    route_plan = _nvfp4_route_plan(tokens, num_experts, topk)
    if tile_m is None:
        config = fused_moe.MoeDecodeConfig(
            backend="micro",
            route_planner="internal",
            max_active_clusters=None,
        )
    else:
        config = fused_moe.MoeDecodeConfig(
            backend="dynamic",
            route_planner=planner,
            max_active_clusters=None,
            dynamic_tile_m=tile_m,
            dynamic_route_mode="grouped",
            nvfp4_share_input=True,
        )
    plan = fused_moe.plan_execution(
        experts=experts,
        capacity=fused_moe.ExecutionCapacity(max_tokens=tokens, top_k=topk),
        invocation={"fast_math": False},
        override=config,
    )

    def prepare_moe(state):
        sc = tuple(
            torch.empty(spec.shape, dtype=spec.dtype, device=device)
            for spec in state.scratch.scratch_specs()
        )
        out = torch.empty_like(inputs.a)
        bd = state.bind(
            a=inputs.a,
            topk_ids=topk_ids,
            topk_weights=topk_weights,
            scratch=sc,
            output=out,
            input_scales_static=True,
        )
        return PreparedCall(run=bd.run, output=out, owners=(bd, sc))

    with PreparationSession(
        device=device, autotune=False, compile_workers=0
    ) as session:
        session.prepare(
            (
                route_plan.request(
                    name="route",
                    prepare_call=lambda st: PreparedCall(
                        run=lambda: st.run(
                            router_logits, selected_logits, topk_ids, topk_weights
                        )
                    ),
                ),
                plan.request(name="moe", prepare_call=prepare_moe),
            )
        )
        scratch = tuple(
            torch.empty(spec.shape, dtype=spec.dtype, device=device)
            for spec in plan.scratch_specs()
        )
        output = torch.empty_like(inputs.a)
        binding = fused_moe.bind(
            plan,
            a=inputs.a,
            topk_ids=topk_ids,
            topk_weights=topk_weights,
            scratch=scratch,
            output=output,
            input_scales_static=True,
        )

        def step():
            fused_moe.route_topk(
                route_plan, router_logits, selected_logits, topk_ids, topk_weights
            )
            fused_moe.run(binding=binding)

        torch.compiler.reset()
        compiled_step = torch.compile(step, fullgraph=True, dynamic=False)
        compiled_step()
        torch.cuda.synchronize(device)

        graph = torch.cuda.CUDAGraph()
        with session.capture(), torch.cuda.graph(graph):
            compiled_step()
        session.freeze()

        inputs.a.neg_()
        router_logits.neg_()
        for _ in range(3):
            output.fill_(float("nan"))
            allocated = torch.cuda.memory_stats(device)["allocation.all.allocated"]
            graph.replay()
            torch.cuda.synchronize(device)
            assert (
                torch.cuda.memory_stats(device)["allocation.all.allocated"] == allocated
            )
            assert torch.isfinite(output).all()
            reference = moe_reference_nvfp4(
                inputs.a,
                weights.w1_fp4,
                weights.w1_scale,
                weights.w1_alpha,
                weights.w2_fp4,
                weights.w2_scale,
                weights.w2_alpha,
                weights.a1_scale,
                weights.a2_scale,
                topk_ids,
                topk_weights,
                num_experts,
                hidden,
                intermediate,
                quant_scale_math="reciprocal_multiply"
                if tile_m is None
                else "dynamic_precise",
            )
            _assert_oracle(
                output,
                reference,
                context=f"tokens={tokens}-tile_m={tile_m}-{planner}",
                min_cos=0.999 if tile_m is None else 0.9999,
                max_normalized_rmse=0.03 if tile_m is None else 0.015,
            )
        graph.reset()


def test_nvfp4_dynamic_pdl_kill_switch_parity_and_cache_isolation(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """B12X_SM120_CONSUMER_PDL=0 disables consumer PDL, isolates caches, and preserves parity."""
    device = require_b12x()
    if torch.cuda.get_device_capability(device)[0] < 12:
        pytest.skip("SM120+ required for PDL")
    ordinal = int(device.index or 0)
    tokens, topk, num_experts, hidden, intermediate = 8, 10, 32, 512, 320

    payload = {
        "num_experts": num_experts,
        "tile_m": 16,
        "ids_dtype": "int32",
        "use_pdl": True,
    }
    with PreparationProgramCache().activate():
        monkeypatch.setenv("B12X_SM120_CONSUMER_PDL", "1")
        route_prog_on = _preparation.compile_dynamic_route_plan(payload, ordinal)
        monkeypatch.setenv("B12X_SM120_CONSUMER_PDL", "0")
        route_prog_off = _preparation.compile_dynamic_route_plan(payload, ordinal)
    assert route_prog_on is not route_prog_off
    assert program_keys(route_prog_on) != program_keys(route_prog_off)

    weights, inputs, router_logits, experts = _make_nvfp4_pdl_fixture(
        device,
        tokens=tokens,
        topk=topk,
        num_experts=num_experts,
        hidden=hidden,
        intermediate=intermediate,
        seed=951,
    )
    config = fused_moe.MoeDecodeConfig(
        backend="dynamic",
        route_planner="triton",
        max_active_clusters=None,
        dynamic_tile_m=16,
        dynamic_route_mode="grouped",
        nvfp4_share_input=True,
    )
    orig_get_dynamic = _impl._get_dynamic_kernel
    orig_launch_triton = _impl.launch_triton

    def _run_mode(pdl_env: str):
        expected = pdl_env == "1"
        dyn_calls: list[tuple[bool, object]] = []
        route_calls: list[tuple[bool, bool]] = []

        def _spy_get_dynamic(*args, **kwargs):
            result = orig_get_dynamic(*args, **kwargs)
            dyn_calls.append((bool(kwargs.get("use_pdl", False)), result[0]))
            return result

        def _spy_launch_triton(kernel, grid, *args, **kwargs):
            if kernel is _impl._dynamic_route_plan_kernel:
                route_calls.append(
                    (
                        bool(kwargs.get("USE_PDL", False)),
                        bool(kwargs.get("launch_pdl", False)),
                    )
                )
            return orig_launch_triton(kernel, grid, *args, **kwargs)

        with monkeypatch.context() as mp:
            mp.setenv("B12X_SM120_CONSUMER_PDL", pdl_env)
            mp.setattr(_impl, "_get_dynamic_kernel", _spy_get_dynamic)
            mp.setattr(_impl, "launch_triton", _spy_launch_triton)
            selected_logits = torch.empty(
                (tokens, topk), dtype=torch.float32, device=device
            )
            topk_ids = torch.empty((tokens, topk), dtype=torch.int32, device=device)
            topk_weights = torch.empty(
                (tokens, topk), dtype=torch.float32, device=device
            )
            route_plan = _nvfp4_route_plan(tokens, num_experts, topk)
            plan = fused_moe.plan_execution(
                experts=experts,
                capacity=fused_moe.ExecutionCapacity(max_tokens=tokens, top_k=topk),
                invocation={"fast_math": False},
                override=config,
            )

            def _prepare_moe(state):
                sc = tuple(
                    torch.empty(spec.shape, dtype=spec.dtype, device=device)
                    for spec in state.scratch.scratch_specs()
                )
                out = torch.empty_like(inputs.a)
                bd = state.bind(
                    a=inputs.a,
                    topk_ids=topk_ids,
                    topk_weights=topk_weights,
                    scratch=sc,
                    output=out,
                    input_scales_static=True,
                )
                return PreparedCall(run=bd.run, output=out, owners=(bd, sc))

            with PreparationSession(
                device=device, autotune=False, compile_workers=0
            ) as session:
                session.prepare(
                    (
                        route_plan.request(
                            name="route",
                            prepare_call=lambda st: PreparedCall(
                                run=lambda: st.run(
                                    router_logits,
                                    selected_logits,
                                    topk_ids,
                                    topk_weights,
                                )
                            ),
                        ),
                        plan.request(name="moe", prepare_call=_prepare_moe),
                    )
                )
                scratch = tuple(
                    torch.empty(spec.shape, dtype=spec.dtype, device=device)
                    for spec in plan.scratch_specs()
                )
                output = torch.empty_like(inputs.a)
                binding = fused_moe.bind(
                    plan,
                    a=inputs.a,
                    topk_ids=topk_ids,
                    topk_weights=topk_weights,
                    scratch=scratch,
                    output=output,
                    input_scales_static=True,
                )

                def step():
                    fused_moe.route_topk(
                        route_plan,
                        router_logits,
                        selected_logits,
                        topk_ids,
                        topk_weights,
                    )
                    fused_moe.run(binding=binding)

                step()
                torch.cuda.synchronize(device)
                assert dyn_calls and all(flag is expected for flag, _ in dyn_calls)
                assert route_calls and all(
                    pair == (expected, expected) for pair in route_calls
                )
                compiled_kernel = dyn_calls[-1][1]

                graph = torch.cuda.CUDAGraph()
                with session.capture(), torch.cuda.graph(graph):
                    step()
                session.freeze()

                for _ in range(2):
                    output.fill_(float("nan"))
                    before = torch.cuda.memory_stats(device)["allocation.all.allocated"]
                    graph.replay()
                    torch.cuda.synchronize(device)
                    assert (
                        torch.cuda.memory_stats(device)["allocation.all.allocated"]
                        == before
                    )
                    assert torch.isfinite(output).all()
                graph.reset()
                return (
                    output.clone(),
                    topk_ids.clone(),
                    topk_weights.clone(),
                    compiled_kernel,
                )

    out_on, ids_on, weights_on, compiled_on = _run_mode("1")
    out_off, ids_off, weights_off, compiled_off = _run_mode("0")
    assert compiled_on is not compiled_off
    assert program_keys(compiled_on) != program_keys(compiled_off)
    assert torch.equal(ids_off, ids_on)
    assert torch.equal(weights_off, weights_on)

    reference = moe_reference_nvfp4(
        inputs.a,
        weights.w1_fp4,
        weights.w1_scale,
        weights.w1_alpha,
        weights.w2_fp4,
        weights.w2_scale,
        weights.w2_alpha,
        weights.a1_scale,
        weights.a2_scale,
        ids_on,
        weights_on,
        num_experts,
        hidden,
        intermediate,
        quant_scale_math="dynamic_precise",
    )
    for label, out in (("pdl=1", out_on), ("pdl=0", out_off)):
        _assert_oracle(
            out,
            reference,
            context=f"kill-switch-{label}",
            min_cos=0.9999,
            max_normalized_rmse=0.015,
        )
    _assert_oracle(
        out_off,
        out_on.float(),
        context="kill-switch-pdl0-vs-pdl1",
        min_cos=0.9999,
        max_normalized_rmse=0.01,
    )
