"""Tests for b12x.gemm.hyperconnection_gate fused MXFP8 pre-quantization."""

from __future__ import annotations

import pytest
import torch

from b12x.gemm import hyperconnection_gate as gate
from b12x.gemm.hyperconnection_gate._preparation import _mxfp8_fused_tiles
from b12x.preparation import FrozenMapping


def test_mxfp8_plan_invocation_and_tile_invariants():
    query = gate.Query(max_rows=8, hidden_size=2560, streams=4, rank=320)
    plain = gate.plan(query)
    mxfp8_plan = gate.plan(query, invocation=FrozenMapping({"emit_mxfp8": True}))
    fused_silu_plan = gate.plan(
        query, invocation=FrozenMapping({"fuse_scaled_silu": True})
    )
    both_plan = gate.plan(
        query,
        invocation=FrozenMapping({"emit_mxfp8": True, "fuse_scaled_silu": True}),
    )
    assert plain.invocation == FrozenMapping()
    assert mxfp8_plan.invocation == FrozenMapping({"emit_mxfp8": True})
    assert fused_silu_plan.invocation == FrozenMapping({"fuse_scaled_silu": True})
    assert both_plan.invocation == FrozenMapping(
        {"emit_mxfp8": True, "fuse_scaled_silu": True}
    )

    with pytest.raises(ValueError, match="unsupported hyperconnection gate invocation"):
        gate.plan(query, invocation=FrozenMapping({"bogus": True}))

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


def test_reference_fuse_scaled_silu_matches_explicit_scaled_silu():
    from b12x.norm.hyperconnection.reference import scaled_silu

    torch.manual_seed(17)
    rows, rank, hidden, streams = 8, 320, 2560, 4
    projected = torch.randn(rows, rank + 16, dtype=torch.bfloat16) * 0.5
    source = projected[:, :rank]
    weight = torch.randn(streams * hidden, rank, dtype=torch.bfloat16) * 0.05
    normalized = torch.randn(rows, streams * hidden, dtype=torch.bfloat16)

    activated = scaled_silu(source, streams=streams)
    out_fused = gate.reference(
        source, weight, normalized, streams=streams, fuse_scaled_silu=True
    )
    out_explicit = gate.reference(activated, weight, normalized, streams=streams)
    assert torch.equal(out_fused, out_explicit)

    mxfp8_fused = gate.reference_mxfp8(
        source, weight, normalized, streams=streams, fuse_scaled_silu=True
    )
    mxfp8_explicit = gate.reference_mxfp8(
        activated, weight, normalized, streams=streams
    )
    for left, right in zip(mxfp8_fused, mxfp8_explicit, strict=True):
        assert torch.equal(left, right)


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
    recon = (a_values.float().reshape(rows, hidden // 32, 32) * scale_f32.unsqueeze(-1)).reshape(
        rows, hidden
    )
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


@pytest.mark.skipif(
    not torch.cuda.is_available() or torch.cuda.get_device_capability(0)[0] < 12,
    reason="requires SM120+ CUDA GPU",
)
@pytest.mark.parametrize("implementation", ("fused", "torch"))
@pytest.mark.parametrize("rows", (1, 8, 64))
def test_gate_mxfp8_cuda_matches_reference(implementation: str, rows: int):
    from b12x.preparation import PreparationSession, PreparedCall

    device = torch.device("cuda")
    hidden, streams, rank = 2560, 4, 320
    torch.manual_seed(3)
    source = torch.randn(rows, rank, device=device, dtype=torch.bfloat16) * 0.25
    weight = torch.randn(streams * hidden, rank, device=device, dtype=torch.bfloat16) * 0.05
    normalized = torch.randn(rows, streams * hidden, device=device, dtype=torch.bfloat16)
    out = torch.empty(rows, hidden, device=device, dtype=torch.bfloat16)
    a_values = torch.empty(rows, hidden, device=device, dtype=torch.float8_e4m3fn)
    a_scales = torch.empty(rows, hidden // 32, device=device, dtype=torch.uint8)
    workspace = torch.empty(rows, streams * hidden, device=device, dtype=torch.bfloat16)

    query = gate.Query(max_rows=rows, hidden_size=hidden, streams=streams, rank=rank)
    config = gate.Config(implementation=implementation)
    with PreparationSession(device=device, autotune=False, compile_workers=0) as session:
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
                            source, weight, normalized, out, a_values, a_scales, workspace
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

        ref_out, ref_vals, ref_scales = gate.reference_mxfp8(
            source, weight, normalized, streams=streams
        )
        torch.testing.assert_close(out, ref_out, rtol=0.008, atol=0.002)
        # Verify MXFP8 matches re-quantizing GPU `out` bit-for-bit
        from b12x.quantization.mxfp8 import quantize_mxfp8_rows_torch

        expected = quantize_mxfp8_rows_torch(out)
        assert torch.equal(a_scales, expected.scale_rows.view(torch.uint8).squeeze(0))
        assert torch.equal(a_values.view(torch.uint8), expected.values.view(torch.uint8))


@pytest.mark.skipif(
    not torch.cuda.is_available() or torch.cuda.get_device_capability(0)[0] < 12,
    reason="requires SM120+ CUDA GPU",
)
@pytest.mark.parametrize("implementation", ("fused", "torch"))
@pytest.mark.parametrize("emit_mxfp8", (False, True))
@pytest.mark.parametrize("rows", (1, 8, 64))
@pytest.mark.parametrize("row_stride", (320, 336))
def test_gate_fuse_scaled_silu_cuda_matches_reference_and_strided_source(
    implementation: str, emit_mxfp8: bool, rows: int, row_stride: int
):
    from b12x._lib.runtime_control import kernel_resolution_guard
    from b12x.preparation import PreparationSession, PreparedCall

    device = torch.device("cuda")
    hidden, streams, rank = 2560, 4, 320
    torch.manual_seed(5)
    backing = torch.randn(rows, row_stride, device=device, dtype=torch.bfloat16) * 0.5
    source = backing[:, :rank]
    weight = torch.randn(streams * hidden, rank, device=device, dtype=torch.bfloat16) * 0.05
    normalized = torch.randn(rows, streams * hidden, device=device, dtype=torch.bfloat16)
    out = torch.empty(rows, hidden, device=device, dtype=torch.bfloat16)
    a_values = torch.empty(rows, hidden, device=device, dtype=torch.float8_e4m3fn)
    a_scales = torch.empty(rows, hidden // 32, device=device, dtype=torch.uint8)
    workspace = torch.empty(rows, streams * hidden, device=device, dtype=torch.bfloat16)

    query = gate.Query(max_rows=rows, hidden_size=hidden, streams=streams, rank=rank)
    config = gate.Config(implementation=implementation)
    inv = {"fuse_scaled_silu": True}
    if emit_mxfp8:
        inv["emit_mxfp8"] = True
    with PreparationSession(device=device, autotune=False, compile_workers=0) as session:
        plan = gate.plan(query, invocation=FrozenMapping(inv), override=config)
        session.prepare(
            (
                plan.request(
                    name=f"gate_fused_silu_{implementation}_{emit_mxfp8}_{rows}_{row_stride}",
                    prepare_call=(
                        (
                            lambda state: PreparedCall(
                                run=lambda: state.run_mxfp8(
                                    source,
                                    weight,
                                    normalized,
                                    out,
                                    a_values,
                                    a_scales,
                                    workspace,
                                )
                            )
                        )
                        if emit_mxfp8
                        else (
                            lambda state: PreparedCall(
                                run=lambda: state.run(
                                    source, weight, normalized, out, workspace
                                )
                            )
                        )
                    ),
                ),
            )
        )
        with kernel_resolution_guard("fused scaled_silu gate"):
            if emit_mxfp8:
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
            else:
                gate.run(
                    source,
                    weight,
                    normalized,
                    out=out,
                    workspace=workspace,
                    plan=plan,
                )
        torch.cuda.synchronize(device)

        ref_out = gate.reference(
            source, weight, normalized, streams=streams, fuse_scaled_silu=True
        )
        torch.testing.assert_close(out, ref_out, rtol=0.008, atol=0.002)
        if emit_mxfp8:
            from b12x.quantization.mxfp8 import quantize_mxfp8_rows_torch

            expected = quantize_mxfp8_rows_torch(out)
            assert torch.equal(
                a_scales, expected.scale_rows.view(torch.uint8).squeeze(0)
            )
            assert torch.equal(
                a_values.view(torch.uint8), expected.values.view(torch.uint8)
            )
