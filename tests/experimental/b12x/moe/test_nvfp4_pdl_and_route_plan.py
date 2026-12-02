"""Host policy and SM120 CUDA tests for NVFP4 PDL, multi-chunk Triton route planning, and M64 N320 tiling."""

from dataclasses import replace

import pytest
import torch

from b12x.moe import fused_moe
from b12x.moe._shared.kernels.reference import moe_reference_nvfp4
from b12x.moe.fused_moe import _impl, _tuning
from b12x.preparation import DeviceIdentity, FrozenMapping, PreparationSession, PreparedCall

from .test_cute_migration_moe_standard_corpus import (
    _assert_oracle,
    _make_inputs,
    _make_nvfp4_weights,
)
from ..conftest import require_b12x


def _qwen_decode_query(
    *,
    num_tokens: int,
    num_experts: int = 512,
    top_k: int = 10,
    intermediate_size: int = 320,
    deterministic_output: bool = False,
    csf_inline_scales: bool = False,
) -> _tuning.MoeDecodeQuery:
    return _tuning.MoeDecodeQuery(
        quant_mode="nvfp4",
        quant_modes=("nvfp4",),
        source_format="modelopt_nvfp4",
        activation="silu",
        num_experts=num_experts,
        hidden_size=2560,
        intermediate_size=intermediate_size,
        top_k=top_k,
        num_tokens=num_tokens,
        routed_rows=num_tokens * top_k,
        io_dtype="bfloat16",
        output_layout="token",
        deterministic_output=deterministic_output,
        shared_input_scales=True,
        csf_inline_scales=csf_inline_scales,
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


def test_select_dynamic_tile_mn_nvfp4_m64_boundary_and_separate_halves():
    # Below 36 rows/expert stays at M32.
    assert _impl._select_dynamic_tile_mn(
        35 * 512, 320, "nvfp4", num_experts=512, activation="silu", separate_w13_halves=True
    ) == (32, 128)
    # At >= 36 rows/expert, separate w13 halves run M64 natively for N=320.
    assert _impl._select_dynamic_tile_mn(
        36 * 512, 320, "nvfp4", num_experts=512, activation="silu", separate_w13_halves=True
    ) == (64, 128)
    assert _impl._select_dynamic_tile_mn(
        2048 * 10, 320, "nvfp4", num_experts=512, activation="silu", separate_w13_halves=True
    ) == (64, 128)
    # Legacy combined w13 halves (swap_ab) keep the M32 guard for N % 128 != 0.
    assert _impl._select_dynamic_tile_mn(
        2048 * 10, 320, "nvfp4", num_experts=512, activation="silu", separate_w13_halves=False
    ) == (32, 128)


def test_heuristic_sm120_nvfp4_selects_triton_planner_and_m64_prefill():
    sm120 = DeviceIdentity(
        vendor="nvidia",
        compute_capability=(12, 0),
        sm_count=110,
        product_name="RTX PRO 5000",
    )
    cfg_m1 = _impl._heuristic_moe_decode_config(_qwen_decode_query(num_tokens=1), sm120)
    assert cfg_m1.backend == "micro"
    assert cfg_m1.route_planner == "internal"

    for tokens in (4, 8, 16, 32, 64, 128, 256):
        cfg = _impl._heuristic_moe_decode_config(
            _qwen_decode_query(num_tokens=tokens), sm120
        )
        assert cfg.backend == "dynamic"
        assert cfg.dynamic_tile_m == 16
        assert cfg.dynamic_route_mode == "grouped"
        assert cfg.route_planner == "triton"
        _tuning.validate_moe_decode_config(
            _qwen_decode_query(num_tokens=tokens), cfg, sm120
        )

    # Above 4096 routed rows falls back to internal route planning.
    cfg_m512 = _impl._heuristic_moe_decode_config(
        _qwen_decode_query(num_tokens=512), sm120
    )
    assert cfg_m512.backend == "dynamic"
    assert cfg_m512.route_planner == "internal"

    # Deterministic output never selects the Triton route planner.
    cfg_det = _impl._heuristic_moe_decode_config(
        _qwen_decode_query(num_tokens=8, deterministic_output=True), sm120
    )
    assert cfg_det.route_planner == "internal"

    # Prefill half-chunk (2048 tokens -> 40 rows/expert) picks tile M64 for N=320.
    cfg_m2048 = _impl._heuristic_moe_decode_config(
        _qwen_decode_query(num_tokens=2048), sm120
    )
    assert cfg_m2048.backend == "dynamic"
    assert cfg_m2048.dynamic_tile_m == 64
    assert cfg_m2048.route_planner == "internal"


def test_dynamic_workspace_packs_launch_control_words_contiguously():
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


def test_unplanned_nvfp4_n320_workspace_and_plan_agree_on_separate_w13_halves():
    # Unplanned dynamic decode_config (dynamic_tile_m=None) on N=320, E=512,
    # M=2048 (40 routed rows/expert, in the [36, 96) M64 band):
    # - standard modelopt weights (csf_inline_scales=False) use separate w13 halves -> tile_m=64
    # - csf_inline_scales=True keeps combined halves -> tile_m=32
    unplanned = _tuning.MoeDecodeConfig(
        backend="dynamic",
        route_planner="internal",
        max_active_clusters=0,
        dynamic_tile_m=None,
        dynamic_route_mode="grouped",
    )
    for csf_inline, expected_tile_m in ((False, 64), (True, 32)):
        weight_plan = _impl.plan_b12x_fp4_moe_weights(
            quant_modes="nvfp4",
            source_format="modelopt_nvfp4",
            activation="silu",
            params_dtype=torch.bfloat16,
            num_experts=512,
            hidden_size=2560,
            intermediate_size=320,
            csf_inline_scales=csf_inline,
        )
        tp_plan = _impl.plan_tp_moe_execution(
            num_tokens=2048,
            num_topk=10,
            device=torch.device("cpu"),
            weight_plan=weight_plan,
            quant_mode="nvfp4",
            decode_config=unplanned,
        )
        assert tp_plan.execution.tile_m == expected_tile_m
        assert tp_plan.max_rows == _impl.align_up(20480, expected_tile_m)

        sep = _impl._nvfp4_uses_separate_w13_halves(
            "nvfp4", "silu", 320, csf_inline_scales=csf_inline
        )
        ws_plan = _impl._plan_core_workspace(
            implementation="dynamic",
            quant_mode="nvfp4",
            state_E=512,
            weight_E=512,
            routed_rows=20480,
            max_rows=tp_plan.max_rows,
            k=2560,
            n=320,
            num_topk=10,
            device=torch.device("cpu"),
            dtype=torch.bfloat16,
            separate_w13_halves=sep,
        )
        assert ws_plan.dynamic_tile_m == expected_tile_m
        assert ws_plan.dynamic_physical_tiles == tp_plan.dynamic_physical_tiles
        assert ws_plan.dynamic_task_capacity == tp_plan.dynamic_task_capacity


@pytest.mark.parametrize(
    "tokens,topk,tile_m,planner",
    [
        (1, 10, None, "internal"),
        (4, 10, 16, "triton"),
        (8, 10, 16, "triton"),
        (32, 10, 16, "triton"),
        (64, 10, 16, "triton"),
        (48, 8, 64, "internal"),
    ],
)
def test_nvfp4_pdl_route_plan_and_m64_n320_cuda_graph_parity(
    tokens, topk, tile_m, planner
):
    device = require_b12x()
    hidden, intermediate = 512, 320
    num_experts = 16 if tile_m == 64 else 32
    weights = _make_nvfp4_weights(
        device,
        seed=911,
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
        seed=912 + tokens,
        route_shift=0,
        num_experts=num_experts,
        hidden_size=hidden,
        topk=topk,
    )
    router_logits = torch.randn((tokens, num_experts), dtype=torch.bfloat16, device=device)
    selected_logits = torch.empty((tokens, topk), dtype=torch.float32, device=device)
    topk_ids = torch.empty((tokens, topk), dtype=torch.int32, device=device)
    topk_weights = torch.empty((tokens, topk), dtype=torch.float32, device=device)
    route_plan = fused_moe.plan_route_topk(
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
        session.freeze()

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
            binding.run()

        step()
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            step()

        # Mutate inputs between capture and replay, poison output, verify zero allocs.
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
