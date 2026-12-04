"""Concurrent multi-stream CUDA-graph stress tests for all four TC-GEMV families.

Verifies that identical-shape split-K TC-GEMV launches running concurrently on
separate CUDA streams (matching ConcurrentProjectionChain / GLM-5.3 KDA
g_b_proj + f_b_proj overlap) never alias completion flags or scratch partials
and remain exact when caller workspaces are poisoned with 0xFF before each run.
"""

from __future__ import annotations

import pytest
import torch

from b12x.gemm import bf16_gemv, blockscaled, wo_projection as wo
from b12x.gemm._shared.wo_mxfp8 import quantize_wo_projection_weights_mxfp8_torch
from b12x.gemm.bf16_gemv._tuning import GemvConfig
from b12x.gemm.blockscaled._mxfp8_tc_gemv import (
    compile_mxfp8_tc_gemv_rope,
    mxfp8_tc_gemv_workspace_bytes,
)
from b12x.gemm.blockscaled._tuning import BlockscaledConfig
from b12x.gemm.wo_projection._tuning import WoProjectionConfig
from b12x.preparation import PreparationSession, PreparedCall
from b12x.testing.reference.helpers import require_b12x

from .test_blockscaled_a16 import make_weight


def _prepare_bf16_plan(
    x: torch.Tensor,
    weight: torch.Tensor,
    *,
    out: torch.Tensor,
    split_k: int,
):
    query = bf16_gemv.query_from_call(x, weight, out=out)
    decl = bf16_gemv.plan(query, override=GemvConfig(backend="tc", split_k=split_k))
    sess = PreparationSession(device=x.device, autotune=False)

    def _prep(state):
        return PreparedCall(
            run=lambda: state.run(x, weight, out=out),
            output=out,
            owners=(x, weight, out),
        )

    res = sess.prepare((decl.request(name=f"bf16-sk{split_k}", prepare_call=_prep),))
    return decl, res, sess


@pytest.mark.parametrize("split_k", [2, 4])
@pytest.mark.parametrize("pass_workspace", [True, False])
def test_bf16_tc_gemv_dual_stream_cuda_graph_glm53_kda_shape(
    split_k: int, pass_workspace: bool, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Reproduce GLM-5.3 KDA concurrent [16, 2048] x [128, 2048]^T overlap."""
    dev = require_b12x()
    monkeypatch.setenv("B12X_TC_GEMV_DSMEM_SPLIT", "0")
    torch.manual_seed(20261129 + split_k * 17 + int(pass_workspace))
    m, k, n = 16, 2048, 128
    x = torch.randn((m, k), dtype=torch.bfloat16, device=dev) * 0.25
    w_a = torch.randn((n, k), dtype=torch.bfloat16, device=dev) * 0.25
    w_b = torch.randn((n, k), dtype=torch.bfloat16, device=dev) * 0.25
    out_a = torch.empty((m, n), dtype=torch.bfloat16, device=dev)
    out_b = torch.empty((m, n), dtype=torch.bfloat16, device=dev)

    plan_a, res_a, sess_a = _prepare_bf16_plan(x, w_a, out=out_a, split_k=split_k)
    plan_b, res_b, sess_b = _prepare_bf16_plan(x, w_b, out=out_b, split_k=split_k)
    try:
        mem_a = plan_a.memory_requirements()
        assert mem_a.persistent == ()
        assert mem_a.scratch_nbytes > 0
        ws_a = (
            torch.full((mem_a.scratch_nbytes,), 0xFF, dtype=torch.uint8, device=dev)
            if pass_workspace
            else None
        )
        ws_b = (
            torch.full((mem_a.scratch_nbytes,), 0xFF, dtype=torch.uint8, device=dev)
            if pass_workspace
            else None
        )

        ref_a = torch.mm(x, w_a.T)
        ref_b = torch.mm(x, w_b.T)

        main_stream = torch.cuda.Stream(device=dev)
        aux_stream = torch.cuda.Stream(device=dev)
        ev_fork = torch.cuda.Event()
        ev_join = torch.cuda.Event()

        def _body() -> None:
            if ws_a is not None and ws_b is not None:
                ws_a.fill_(0xFF)
                ws_b.fill_(0xFF)
            ev_fork.record(main_stream)
            aux_stream.wait_event(ev_fork)
            bf16_gemv.mm(x, w_a, plan=plan_a, out=out_a, workspace=ws_a)
            with torch.cuda.stream(aux_stream):
                bf16_gemv.mm(x, w_b, plan=plan_b, out=out_b, workspace=ws_b)
                ev_join.record(aux_stream)
            main_stream.wait_event(ev_join)

        with torch.cuda.stream(main_stream):
            _body()
        torch.cuda.synchronize(dev)
        torch.testing.assert_close(out_a, ref_a, atol=2e-2, rtol=2e-2)
        torch.testing.assert_close(out_b, ref_b, atol=2e-2, rtol=2e-2)

        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph, stream=main_stream):
            _body()
        torch.cuda.synchronize(dev)

        for _ in range(100):
            out_a.fill_(float("nan"))
            out_b.fill_(float("nan"))
            graph.replay()
            torch.cuda.synchronize(dev)
            assert torch.isfinite(out_a).all()
            assert torch.isfinite(out_b).all()
            torch.testing.assert_close(out_a, ref_a, atol=2e-2, rtol=2e-2)
            torch.testing.assert_close(out_b, ref_b, atol=2e-2, rtol=2e-2)
    finally:
        for obj in (res_b, sess_b, res_a, sess_a):
            obj.close()


@pytest.mark.parametrize("recipe", ["mxfp8", "nvfp4"])
def test_blockscaled_tc_gemv_dual_stream_cuda_graph_poisoned_workspace(
    recipe: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Identical-shape MXFP8/NVFP4 split-K TC-GEMVs on concurrent streams."""
    dev = require_b12x()
    monkeypatch.setenv("B12X_TC_GEMV_DSMEM_SPLIT", "0")
    torch.manual_seed(3100 + (0 if recipe == "mxfp8" else 1))
    m, k, n, split_k = 16, 1024, 256, 4
    w_a, dec_a, _ = make_weight(recipe, n, k)
    w_b, dec_b, _ = make_weight(recipe, n, k)
    x = torch.randn((m, k), dtype=torch.bfloat16, device=dev) * 0.25
    out_a = torch.empty((m, n), dtype=torch.bfloat16, device=dev)
    out_b = torch.empty((m, n), dtype=torch.bfloat16, device=dev)

    # Probe exact workspace size with a generously sized scratch first.
    probe_ws = torch.empty((1 << 20,), dtype=torch.uint8, device=dev)
    override = BlockscaledConfig(
        mode="a16",
        tile_m=16,
        tile_n=16,
        tile_k=64,
        split_k=split_k,
        mma_warps=4,
        a16_backend="tc_gemv",
    )
    q_a = blockscaled.query_from_call(
        x, w_a, activation_mode="a16", out=out_a, workspace=probe_ws
    )
    plan_a = blockscaled.plan(q_a, override=override)
    plan_b = blockscaled.plan(q_a, override=override)
    sess = PreparationSession(device=dev, autotune=False)

    def _prep_a(state):
        return PreparedCall(
            run=lambda: blockscaled.mm(
                x, w_a, plan=plan_a, out=out_a, workspace=probe_ws
            ),
            output=out_a,
            owners=(x, w_a, out_a, probe_ws),
        )

    res = sess.prepare((plan_a.request(name=f"{recipe}-a", prepare_call=_prep_a),))
    try:
        mem = plan_a.memory_requirements()
        assert not any(
            "flag" in str(item.key) or "tc_gemv" in str(item.key)
            for item in mem.persistent
        ), f"unexpected TC-GEMV persistent state: {mem.persistent}"
        assert mem.scratch_nbytes > 0
        ws_a = torch.full((mem.scratch_nbytes,), 0xFF, dtype=torch.uint8, device=dev)
        ws_b = torch.full((mem.scratch_nbytes,), 0xFF, dtype=torch.uint8, device=dev)

        # Ensure plan_b is prepared too (shared=True hits the same materialized state).
        plan_b = plan_a
        ref_a = (x.float() @ dec_a.T).to(torch.bfloat16)
        ref_b = (x.float() @ dec_b.T).to(torch.bfloat16)

        main_stream = torch.cuda.Stream(device=dev)
        aux_stream = torch.cuda.Stream(device=dev)
        ev_fork = torch.cuda.Event()
        ev_join = torch.cuda.Event()

        def _body() -> None:
            ws_a.fill_(0xFF)
            ws_b.fill_(0xFF)
            ev_fork.record(main_stream)
            aux_stream.wait_event(ev_fork)
            blockscaled.mm(x, w_a, plan=plan_a, out=out_a, workspace=ws_a)
            with torch.cuda.stream(aux_stream):
                blockscaled.mm(x, w_b, plan=plan_b, out=out_b, workspace=ws_b)
                ev_join.record(aux_stream)
            main_stream.wait_event(ev_join)

        with torch.cuda.stream(main_stream):
            _body()
        torch.cuda.synchronize(dev)
        torch.testing.assert_close(out_a, ref_a, atol=4e-2, rtol=3e-2)
        torch.testing.assert_close(out_b, ref_b, atol=4e-2, rtol=3e-2)

        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph, stream=main_stream):
            _body()
        torch.cuda.synchronize(dev)

        for _ in range(100):
            out_a.fill_(float("nan"))
            out_b.fill_(float("nan"))
            graph.replay()
            torch.cuda.synchronize(dev)
            assert torch.isfinite(out_a).all()
            assert torch.isfinite(out_b).all()
            torch.testing.assert_close(out_a, ref_a, atol=4e-2, rtol=3e-2)
            torch.testing.assert_close(out_b, ref_b, atol=4e-2, rtol=3e-2)
    finally:
        res.close()
        sess.close()


def test_mxfp8_tc_gemv_rope_flags_none_dual_stream_compatibility(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify projection_overlap.py contract: compile_mxfp8_tc_gemv_rope(..., flags=None)."""
    dev = require_b12x()
    monkeypatch.setenv("B12X_TC_GEMV_DSMEM_SPLIT", "0")
    torch.manual_seed(3201)
    m, k, n, split_k = 8, 1024, 512, 4
    head_dim, rope_dim = 512, 64
    w_a, _, _ = make_weight("mxfp8", n, k)
    w_b, _, _ = make_weight("mxfp8", n, k)
    x = torch.randn((m, k), dtype=torch.bfloat16, device=dev) * 0.25
    cos_sin = torch.zeros((m, rope_dim), dtype=torch.float32, device=dev)
    cos_sin[:, : rope_dim // 2] = 1.0  # identity RoPE (cos=1, sin=0)
    out_a = torch.empty((m, n), dtype=torch.bfloat16, device=dev)
    out_b = torch.empty((m, n), dtype=torch.bfloat16, device=dev)
    ref_a = torch.empty((m, n), dtype=torch.bfloat16, device=dev)
    ref_b = torch.empty((m, n), dtype=torch.bfloat16, device=dev)

    runner = compile_mxfp8_tc_gemv_rope(
        dev.index or 0,
        n,
        k,
        w_a.padded_in_features,
        m,
        split_k,
        4,
        16,
        head_dim=head_dim,
        rope_dim=rope_dim,
    )
    ws_bytes = mxfp8_tc_gemv_workspace_bytes(m, n, split_k, 16)
    ws_a = torch.full((ws_bytes,), 0xFF, dtype=torch.uint8, device=dev)
    ws_b = torch.full((ws_bytes,), 0xFF, dtype=torch.uint8, device=dev)

    w_a_vals = w_a.weight.values.view(torch.uint8)
    w_a_scales = w_a.weight.scale_mma.view(torch.uint8)
    w_b_vals = w_b.weight.values.view(torch.uint8)
    w_b_scales = w_b.weight.scale_mma.view(torch.uint8)

    # Serial reference on default stream.
    runner(x, w_a_vals, w_a_scales, ref_a, cos_sin, ws_a, None, None)
    runner(x, w_b_vals, w_b_scales, ref_b, cos_sin, ws_b, None, None)
    torch.cuda.synchronize(dev)

    main_stream = torch.cuda.Stream(device=dev)
    aux_stream = torch.cuda.Stream(device=dev)
    ev_fork = torch.cuda.Event()
    ev_join = torch.cuda.Event()

    def _body() -> None:
        ws_a.fill_(0xFF)
        ws_b.fill_(0xFF)
        ev_fork.record(main_stream)
        aux_stream.wait_event(ev_fork)
        runner(
            x,
            w_a_vals,
            w_a_scales,
            out_a,
            cos_sin,
            ws_a,
            None,
            main_stream.cuda_stream,
        )
        with torch.cuda.stream(aux_stream):
            runner(
                x,
                w_b_vals,
                w_b_scales,
                out_b,
                cos_sin,
                ws_b,
                None,
                aux_stream.cuda_stream,
            )
            ev_join.record(aux_stream)
        main_stream.wait_event(ev_join)

    with torch.cuda.stream(main_stream):
        _body()
    torch.cuda.synchronize(dev)

    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph, stream=main_stream):
        _body()
    for _ in range(50):
        out_a.fill_(float("nan"))
        out_b.fill_(float("nan"))
        graph.replay()
        torch.cuda.synchronize(dev)
        torch.testing.assert_close(out_a, ref_a, atol=0, rtol=0)
        torch.testing.assert_close(out_b, ref_b, atol=0, rtol=0)


def test_wo_a16_tc_gemv_dual_stream_cuda_graph_poisoned_scratch() -> None:
    """Identical-shape WO-A16 split-K projections on concurrent streams."""
    dev = require_b12x()
    torch.manual_seed(3301)
    tokens, groups, group_width, rank, hidden = 8, 2, 1024, 128, 256
    src_a = (
        torch.randn((tokens, groups, group_width), dtype=torch.bfloat16, device=dev)
        * 0.25
    )
    src_b = (
        torch.randn((tokens, groups, group_width), dtype=torch.bfloat16, device=dev)
        * 0.25
    )
    wa_a = (
        torch.randn((groups, rank, group_width), dtype=torch.bfloat16, device=dev)
        * 0.25
    )
    wb_a = torch.randn((hidden, groups * rank), dtype=torch.bfloat16, device=dev) * 0.25
    wa_b = (
        torch.randn((groups, rank, group_width), dtype=torch.bfloat16, device=dev)
        * 0.25
    )
    wb_b = torch.randn((hidden, groups * rank), dtype=torch.bfloat16, device=dev) * 0.25
    weights_a = quantize_wo_projection_weights_mxfp8_torch(wa_a, wb_a)
    weights_b = quantize_wo_projection_weights_mxfp8_torch(wa_b, wb_b)

    caps = wo.Caps(
        device=dev,
        max_tokens=tokens,
        groups=groups,
        group_width=group_width,
        rank=rank,
        hidden=hidden,
    )
    cfg = WoProjectionConfig(
        backend="a16_tc_gemv",
        decode_tile_n=16,
        wo_a_split_k=2,
        wo_a_warps=4,
        wo_b_warps=4,
    )
    decl = wo.plan(caps, override=cfg)
    out_a = torch.empty((tokens, hidden), dtype=torch.bfloat16, device=dev)
    out_b = torch.empty((tokens, hidden), dtype=torch.bfloat16, device=dev)
    ref_a = torch.empty((tokens, hidden), dtype=torch.bfloat16, device=dev)
    ref_b = torch.empty((tokens, hidden), dtype=torch.bfloat16, device=dev)

    sess = PreparationSession(device=dev, autotune=False)

    def _prep(state):
        (spec,) = state._scratch_state.scratch_specs()
        sc = torch.full(spec.shape, 0xFF, dtype=spec.dtype, device=spec.device)
        b = state.bind(scratch=sc, source_tgd=src_a, weights=weights_a, out=ref_a)
        return PreparedCall(run=lambda: state.run(b), output=ref_a, owners=(sc, b))

    res = sess.prepare((decl.request(name="wo-a16-sk2", prepare_call=_prep),))
    try:
        mem = decl.memory_requirements()
        assert mem.persistent == ()
        (spec,) = mem.scratch
        sc_a = torch.full(spec.shape, 0xFF, dtype=spec.dtype, device=spec.device)
        sc_b = torch.full(spec.shape, 0xFF, dtype=spec.dtype, device=spec.device)
        bind_ref_a = wo.bind(
            decl, scratch=sc_a, source_tgd=src_a, weights=weights_a, out=ref_a
        )
        bind_ref_b = wo.bind(
            decl, scratch=sc_b, source_tgd=src_b, weights=weights_b, out=ref_b
        )
        wo.run(binding=bind_ref_a, plan=decl)
        wo.run(binding=bind_ref_b, plan=decl)
        torch.cuda.synchronize(dev)

        bind_a = wo.bind(
            decl, scratch=sc_a, source_tgd=src_a, weights=weights_a, out=out_a
        )
        bind_b = wo.bind(
            decl, scratch=sc_b, source_tgd=src_b, weights=weights_b, out=out_b
        )

        main_stream = torch.cuda.Stream(device=dev)
        aux_stream = torch.cuda.Stream(device=dev)
        ev_fork = torch.cuda.Event()
        ev_join = torch.cuda.Event()

        def _body() -> None:
            sc_a.fill_(0xFF)
            sc_b.fill_(0xFF)
            ev_fork.record(main_stream)
            aux_stream.wait_event(ev_fork)
            wo.run(binding=bind_a, plan=decl, stream=main_stream)
            with torch.cuda.stream(aux_stream):
                wo.run(binding=bind_b, plan=decl, stream=aux_stream)
                ev_join.record(aux_stream)
            main_stream.wait_event(ev_join)

        with torch.cuda.stream(main_stream):
            _body()
        torch.cuda.synchronize(dev)

        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph, stream=main_stream):
            _body()
        for _ in range(100):
            out_a.fill_(float("nan"))
            out_b.fill_(float("nan"))
            graph.replay()
            torch.cuda.synchronize(dev)
            assert torch.isfinite(out_a).all()
            assert torch.isfinite(out_b).all()
            torch.testing.assert_close(out_a, ref_a, atol=0, rtol=0)
            torch.testing.assert_close(out_b, ref_b, atol=0, rtol=0)
    finally:
        res.close()
        sess.close()


@pytest.mark.parametrize("split_k", [2, 4])
def test_bf16_tc_gemv_consumer_pdl_dual_stream_single_session(
    split_k: int, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Identical-shape consumer_pdl=True split-K plans in one PreparationSession must not share flags."""
    dev = require_b12x()
    monkeypatch.setenv("B12X_TC_GEMV_DSMEM_SPLIT", "0")
    torch.manual_seed(20261204 + split_k)
    m, k, n = 16, 2048, 128
    x = torch.randn((m, k), dtype=torch.bfloat16, device=dev) * 0.25
    w_a = torch.randn((n, k), dtype=torch.bfloat16, device=dev) * 0.25
    w_b = torch.randn((n, k), dtype=torch.bfloat16, device=dev) * 0.25
    out_a = torch.empty((m, n), dtype=torch.bfloat16, device=dev)
    out_b = torch.empty((m, n), dtype=torch.bfloat16, device=dev)

    q = bf16_gemv.query_from_call(x, w_a, out=out_a, consumer_pdl=True)
    cfg = GemvConfig(backend="tc", split_k=split_k)
    plan_a = bf16_gemv.plan(q, override=cfg)
    plan_b = bf16_gemv.plan(q, override=cfg)
    assert plan_a.shared is False
    assert plan_b.shared is False

    sess = PreparationSession(device=dev, autotune=False)
    res = sess.prepare(
        (
            plan_a.request(
                name=f"bf16-pdl-a-sk{split_k}",
                prepare_call=lambda st: PreparedCall(
                    run=lambda: st.run(x, w_a, out=out_a),
                    output=out_a,
                    owners=(x, w_a, out_a),
                ),
            ),
            plan_b.request(
                name=f"bf16-pdl-b-sk{split_k}",
                prepare_call=lambda st: PreparedCall(
                    run=lambda: st.run(x, w_b, out=out_b),
                    output=out_b,
                    owners=(x, w_b, out_b),
                ),
            ),
        )
    )
    try:
        state_a = plan_a._prepared.state
        state_b = plan_b._prepared.state
        assert state_a is not state_b
        assert state_a.flags is not None and state_b.flags is not None
        assert state_a.flags.data_ptr() != state_b.flags.data_ptr()

        mem_a = plan_a.memory_requirements()
        assert mem_a.scratch_nbytes > 0
        ws_a = torch.full((mem_a.scratch_nbytes,), 0xFF, dtype=torch.uint8, device=dev)
        ws_b = torch.full((mem_a.scratch_nbytes,), 0xFF, dtype=torch.uint8, device=dev)

        ref_a = torch.mm(x, w_a.T)
        ref_b = torch.mm(x, w_b.T)

        main_stream = torch.cuda.Stream(device=dev)
        aux_stream = torch.cuda.Stream(device=dev)
        ev_fork = torch.cuda.Event()
        ev_join = torch.cuda.Event()

        def _body() -> None:
            ws_a.fill_(0xFF)
            ws_b.fill_(0xFF)
            ev_fork.record(main_stream)
            aux_stream.wait_event(ev_fork)
            bf16_gemv.mm(x, w_a, plan=plan_a, out=out_a, workspace=ws_a)
            with torch.cuda.stream(aux_stream):
                bf16_gemv.mm(x, w_b, plan=plan_b, out=out_b, workspace=ws_b)
                ev_join.record(aux_stream)
            main_stream.wait_event(ev_join)

        with torch.cuda.stream(main_stream):
            _body()
        torch.cuda.synchronize(dev)
        torch.testing.assert_close(out_a, ref_a, atol=2e-2, rtol=2e-2)
        torch.testing.assert_close(out_b, ref_b, atol=2e-2, rtol=2e-2)

        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph, stream=main_stream):
            _body()
        torch.cuda.synchronize(dev)

        for _ in range(100):
            out_a.fill_(float("nan"))
            out_b.fill_(float("nan"))
            graph.replay()
            torch.cuda.synchronize(dev)
            assert torch.isfinite(out_a).all()
            assert torch.isfinite(out_b).all()
            assert torch.all(state_a.flags == 0)
            assert torch.all(state_b.flags == 0)
            torch.testing.assert_close(out_a, ref_a, atol=2e-2, rtol=2e-2)
            torch.testing.assert_close(out_b, ref_b, atol=2e-2, rtol=2e-2)
    finally:
        res.close()
        sess.close()
