"""Tests for b12x.gemm.hyperconnection_gate fused MXFP8 pre-quantization."""

from __future__ import annotations

import pytest
import torch

from b12x.gemm import hyperconnection_gate as gate
from b12x.gemm.hyperconnection_gate._preparation import _mxfp8_fused_tiles
from b12x.preparation import FrozenMapping
from b12x.testing.reference.helpers import require_b12x


def test_mxfp8_plan_invocation_and_tile_invariants():
    query = gate.Query(max_rows=8, hidden_size=2560, streams=4, rank=320)
    plain = gate.plan(query)
    mxfp8_plan = gate.plan(query, invocation=FrozenMapping({"emit_mxfp8": True}))
    assert plain.invocation == FrozenMapping()
    assert mxfp8_plan.invocation == FrozenMapping({"emit_mxfp8": True})
    assert plain.shared is True
    assert mxfp8_plan.shared is True

    # hidden_size < rank allocates mutable activated_buf on non-fused paths -> must stay unshared
    narrow = gate.Query(max_rows=8, hidden_size=128, streams=4, rank=320)
    assert gate.plan(narrow).shared is False

    with pytest.raises(ValueError, match="unsupported hyperconnection gate invocation"):
        gate.plan(query, invocation=FrozenMapping({"bogus": True}))

    with pytest.raises(TypeError, match="emit_mxfp8 must be a bool"):
        gate.plan(query, invocation=FrozenMapping({"emit_mxfp8": "false"}))
    with pytest.raises(TypeError, match="emit_mxfp8 must be a bool"):
        gate.plan(query, invocation=FrozenMapping({"emit_mxfp8": 1}))

    bad_hidden = gate.Query(max_rows=8, hidden_size=2576, streams=4, rank=320)
    with pytest.raises(ValueError, match="hidden_size % 32 == 0"):
        gate.plan(bad_hidden, invocation=FrozenMapping({"emit_mxfp8": True}))

    for streams in (1, 2, 4, 8):
        q = gate.Query(max_rows=8, hidden_size=2560, streams=streams, rank=320)
        for tm in (16, 32, 64):
            for th in (16, 32, 64):
                bm, bh = _mxfp8_fused_tiles(q, gate.Config(tile_m=tm, tile_h=th))
                assert bh % 32 == 0
                assert bm in (16, 32, 64)
                assert bm * bh * streams <= 16384


def test_reference_mxfp8_scale_and_value_semantics():
    torch.manual_seed(11)
    rows, rank, hidden, streams = 8, 320, 2560, 4
    source = torch.randn(rows, rank, dtype=torch.bfloat16) * 0.25
    weight = torch.randn(streams * hidden, rank, dtype=torch.bfloat16) * 0.05
    normalized = torch.randn(rows, streams * hidden, dtype=torch.bfloat16)

    out, a_values, a_scales = gate.reference_mxfp8(
        source, weight, normalized, streams=streams
    )
    out_plain = gate.reference(source, weight, normalized, streams=streams)
    assert torch.equal(out, out_plain)
    assert a_values.shape == (rows, hidden)
    assert a_values.dtype == torch.float8_e4m3fn
    assert a_scales.shape == (rows, hidden // 32)
    assert a_scales.dtype == torch.uint8

    # Dequantize and confirm E4M3 quantization accuracy
    scale_f32 = torch.pow(2.0, (a_scales.to(torch.int32) - 127).float())
    recon = (
        a_values.float().reshape(rows, hidden // 32, 32) * scale_f32.unsqueeze(-1)
    ).reshape(rows, hidden)
    cos = torch.nn.functional.cosine_similarity(
        out.float().flatten(), recon.flatten(), dim=0
    )
    assert cos.item() > 0.998

    # Zero normalized streams must produce exact zeros and neutral UE8M0 = 127
    _, av_zero, as_zero = gate.reference_mxfp8(
        source, weight, torch.zeros_like(normalized), streams=streams
    )
    assert torch.all(as_zero == 127)
    assert torch.all(av_zero.float() == 0.0)

    # Non-finite Inf / NaN blocks must saturate UE8M0 at 254 (never wrap to 1 or zero inv_scale)
    norm_inf = torch.ones((2, streams * 64), dtype=torch.bfloat16)
    norm_inf[0, 0] = float("inf")
    norm_inf[1, 0] = float("nan")
    src_small = torch.zeros((2, 32), dtype=torch.bfloat16)
    w_small = torch.zeros((streams * 64, 32), dtype=torch.bfloat16)
    _, av_nf, as_nf = gate.reference_mxfp8(
        src_small, w_small, norm_inf, streams=streams
    )
    assert int(as_nf[0, 0].item()) == 254
    assert float(av_nf[0, 0].float().item()) == 448.0
    assert int(as_nf[1, 0].item()) == 254


@pytest.mark.parametrize("implementation", ("fused", "torch"))
@pytest.mark.parametrize("rows", (1, 3, 7, 8, 64))
def test_gate_mxfp8_cuda_matches_reference(implementation: str, rows: int):
    device = require_b12x()
    from b12x.preparation import PreparationSession, PreparedCall
    from b12x.quantization.mxfp8 import quantize_mxfp8_rows_torch

    hidden, streams, rank = 2560, 4, 320
    torch.manual_seed(3)
    source = torch.randn(rows, rank, device=device, dtype=torch.bfloat16) * 0.25
    weight = (
        torch.randn(streams * hidden, rank, device=device, dtype=torch.bfloat16) * 0.05
    )
    normalized = torch.randn(
        rows, streams * hidden, device=device, dtype=torch.bfloat16
    )
    out = torch.empty(rows, hidden, device=device, dtype=torch.bfloat16)
    a_values = torch.empty(rows, hidden, device=device, dtype=torch.float8_e4m3fn)
    a_scales = torch.empty(rows, hidden // 32, device=device, dtype=torch.uint8)
    workspace = torch.empty(rows, streams * hidden, device=device, dtype=torch.bfloat16)

    query = gate.Query(max_rows=rows, hidden_size=hidden, streams=streams, rank=rank)
    config = gate.Config(implementation=implementation)
    with PreparationSession(
        device=device, autotune=False, compile_workers=0
    ) as session:
        plan = gate.plan(
            query,
            invocation=FrozenMapping({"emit_mxfp8": True}),
            override=config,
        )
        session.prepare(
            (
                plan.request(
                    name=f"gate_mxfp8_{implementation}_{rows}",
                    prepare_call=lambda state: PreparedCall(
                        run=lambda: state.run_mxfp8(
                            source,
                            weight,
                            normalized,
                            out,
                            a_values,
                            a_scales,
                            workspace,
                        )
                    ),
                ),
            )
        )
        gate.run_mxfp8(
            source,
            weight,
            normalized,
            out=out,
            a_values=a_values,
            a_scales=a_scales,
            workspace=workspace,
            plan=plan,
        )
        torch.cuda.synchronize(device)

        ref_out, _, _ = gate.reference_mxfp8(
            source, weight, normalized, streams=streams
        )
        torch.testing.assert_close(out, ref_out, rtol=0.008, atol=0.002)
        # Verify MXFP8 matches re-quantizing GPU `out` bit-for-bit
        expected = quantize_mxfp8_rows_torch(out)
        assert torch.equal(a_scales, expected.scale_rows.view(torch.uint8).squeeze(0))
        assert torch.equal(
            a_values.view(torch.uint8), expected.values.view(torch.uint8)
        )


@pytest.mark.parametrize("implementation", ("fused", "torch"))
def test_gate_mxfp8_cuda_inf_nan_and_fail_closed_validation(implementation: str):
    """Verify Inf/NaN saturation, rows==0 no-op, and fail-closed run_mxfp8 validation."""
    device = require_b12x()
    from b12x.preparation import PreparationSession, PreparedCall

    rows, hidden, streams, rank = 4, 256, 4, 64
    source = torch.zeros(rows, rank, device=device, dtype=torch.bfloat16)
    weight = torch.zeros(streams * hidden, rank, device=device, dtype=torch.bfloat16)
    normalized = torch.ones(rows, streams * hidden, device=device, dtype=torch.bfloat16)
    normalized[0, 0] = float("inf")
    normalized[1, 0] = float("nan")

    out = torch.empty(rows, hidden, device=device, dtype=torch.bfloat16)
    a_values = torch.empty(rows, hidden, device=device, dtype=torch.float8_e4m3fn)
    a_scales = torch.empty(rows, hidden // 32, device=device, dtype=torch.uint8)
    workspace = torch.empty(rows, streams * hidden, device=device, dtype=torch.bfloat16)

    query = gate.Query(max_rows=rows, hidden_size=hidden, streams=streams, rank=rank)
    config = gate.Config(implementation=implementation)
    with PreparationSession(
        device=device, autotune=False, compile_workers=0
    ) as session:
        plan_mx = gate.plan(
            query,
            invocation=FrozenMapping({"emit_mxfp8": True}),
            override=config,
        )
        plan_plain = gate.plan(query, override=config)
        session.prepare(
            (
                plan_mx.request(
                    name=f"gate_mx_val_{implementation}",
                    prepare_call=lambda st: PreparedCall(
                        run=lambda: st.run_mxfp8(
                            source,
                            weight,
                            normalized,
                            out,
                            a_values,
                            a_scales,
                            workspace,
                        )
                    ),
                ),
                plan_plain.request(
                    name=f"gate_plain_val_{implementation}",
                    prepare_call=lambda st: PreparedCall(
                        run=lambda: st.run(source, weight, normalized, out, workspace)
                    ),
                ),
            )
        )

        # 1. Inf/NaN saturation matches reference_mxfp8 (ue8m0 == 254, Inf -> +448.0, never NaN)
        gate.run_mxfp8(
            source,
            weight,
            normalized,
            out=out,
            a_values=a_values,
            a_scales=a_scales,
            workspace=workspace,
            plan=plan_mx,
        )
        torch.cuda.synchronize(device)
        assert int(a_scales[0, 0].item()) == 254
        assert float(a_values[0, 0].float().item()) == 448.0
        assert int(a_scales[1, 0].item()) == 254

        # 2. rows == 0 no-op succeeds cleanly
        gate.run_mxfp8(
            source[:0],
            weight,
            normalized[:0],
            out=out[:0],
            a_values=a_values[:0],
            a_scales=a_scales[:0],
            workspace=workspace,
            plan=plan_mx,
        )
        torch.cuda.synchronize(device)

        # 3. Calling run_mxfp8 on a plan prepared without emit_mxfp8=True fails closed
        with pytest.raises(ValueError, match="emit_mxfp8"):
            gate.run_mxfp8(
                source,
                weight,
                normalized,
                out=out,
                a_values=a_values,
                a_scales=a_scales,
                workspace=workspace,
                plan=plan_plain,
            )

        # 4. Bad a_values / a_scales dtype, shape, alignment, and overlapping outputs fail closed
        with pytest.raises(ValueError, match="a_values"):
            gate.run_mxfp8(
                source,
                weight,
                normalized,
                out=out,
                a_values=torch.empty(rows, hidden, device=device, dtype=torch.bfloat16),
                a_scales=a_scales,
                workspace=workspace,
                plan=plan_mx,
            )
        with pytest.raises(ValueError, match="a_scales"):
            gate.run_mxfp8(
                source,
                weight,
                normalized,
                out=out,
                a_values=a_values,
                a_scales=torch.empty(
                    rows, hidden // 32, device=device, dtype=torch.int32
                ),
                workspace=workspace,
                plan=plan_mx,
            )
        with pytest.raises(ValueError, match="a_values"):
            gate.run_mxfp8(
                source,
                weight,
                normalized,
                out=out,
                a_values=torch.empty(
                    rows, hidden + 32, device=device, dtype=torch.float8_e4m3fn
                ),
                a_scales=a_scales,
                workspace=workspace,
                plan=plan_mx,
            )
        unaligned_av = (
            torch.empty(rows * hidden + 1, device=device, dtype=torch.uint8)[1:]
            .view(torch.float8_e4m3fn)
            .view(rows, hidden)
        )
        with pytest.raises(ValueError, match="a_values"):
            gate.run_mxfp8(
                source,
                weight,
                normalized,
                out=out,
                a_values=unaligned_av,
                a_scales=a_scales,
                workspace=workspace,
                plan=plan_mx,
            )
        # Overlap a_values directly with out storage
        overlap_av = (
            out.view(torch.uint8)
            .reshape(-1)[: rows * hidden]
            .view(torch.float8_e4m3fn)
            .view(rows, hidden)
        )
        with pytest.raises(ValueError, match="overlap"):
            gate.run_mxfp8(
                source,
                weight,
                normalized,
                out=out,
                a_values=overlap_av,
                a_scales=a_scales,
                workspace=workspace,
                plan=plan_mx,
            )


def test_gate_mxfp8_cuda_graph_replay():
    device = require_b12x()
    from b12x.preparation import PreparationSession, PreparedCall
    from b12x.quantization.mxfp8 import quantize_mxfp8_rows_torch

    rows, hidden, streams, rank = 8, 2560, 4, 320
    source = torch.zeros(rows, rank, device=device, dtype=torch.bfloat16)
    weight = (
        torch.randn(streams * hidden, rank, device=device, dtype=torch.bfloat16) * 0.05
    )
    normalized = torch.zeros(
        rows, streams * hidden, device=device, dtype=torch.bfloat16
    )
    out = torch.empty(rows, hidden, device=device, dtype=torch.bfloat16)
    a_values = torch.empty(rows, hidden, device=device, dtype=torch.float8_e4m3fn)
    a_scales = torch.empty(rows, hidden // 32, device=device, dtype=torch.uint8)
    workspace = torch.empty(rows, streams * hidden, device=device, dtype=torch.bfloat16)

    query = gate.Query(max_rows=rows, hidden_size=hidden, streams=streams, rank=rank)
    config = gate.Config(implementation="fused")
    with PreparationSession(
        device=device, autotune=False, compile_workers=0
    ) as session:
        plan = gate.plan(
            query,
            invocation=FrozenMapping({"emit_mxfp8": True}),
            override=config,
        )
        session.prepare(
            (
                plan.request(
                    name="gate_mxfp8_graph_8",
                    prepare_call=lambda state: PreparedCall(
                        run=lambda: state.run_mxfp8(
                            source,
                            weight,
                            normalized,
                            out,
                            a_values,
                            a_scales,
                            workspace,
                        )
                    ),
                ),
            )
        )
        stream = torch.cuda.Stream(device=device)
        graph = torch.cuda.CUDAGraph()
        try:
            with torch.cuda.stream(stream):
                gate.run_mxfp8(
                    source,
                    weight,
                    normalized,
                    out=out,
                    a_values=a_values,
                    a_scales=a_scales,
                    workspace=workspace,
                    plan=plan,
                )
            stream.synchronize()
            with torch.cuda.stream(stream):
                with torch.cuda.graph(graph, stream=stream):
                    gate.run_mxfp8(
                        source,
                        weight,
                        normalized,
                        out=out,
                        a_values=a_values,
                        a_scales=a_scales,
                        workspace=workspace,
                        plan=plan,
                    )
            stream.synchronize()

            for step in range(2):
                gen = torch.Generator(device="cpu").manual_seed(400 + step)
                source.copy_(
                    (
                        torch.randn(rows, rank, generator=gen, dtype=torch.bfloat16)
                        * 0.25
                    ).to(device)
                )
                normalized.copy_(
                    torch.randn(
                        rows, streams * hidden, generator=gen, dtype=torch.bfloat16
                    ).to(device)
                )
                out.zero_()
                a_values.view(torch.uint8).zero_()
                a_scales.zero_()
                torch.cuda.synchronize(device)
                mem_before = torch.cuda.memory_allocated(device)
                with torch.cuda.stream(stream):
                    graph.replay()
                stream.synchronize()
                assert torch.cuda.memory_allocated(device) == mem_before
                expected = quantize_mxfp8_rows_torch(out)
                assert torch.equal(
                    a_scales, expected.scale_rows.view(torch.uint8).squeeze(0)
                )
                assert torch.equal(
                    a_values.view(torch.uint8), expected.values.view(torch.uint8)
                )
        finally:
            stream.synchronize()
            graph.reset()
