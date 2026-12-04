"""CPU contract and SM120 CUDA tests for bf16_gemv Early PDL, epilogue ScaledSilu, strided TC, and auto-DSMEM."""

from __future__ import annotations

from dataclasses import replace
from types import SimpleNamespace

import pytest
import torch

from b12x._lib.runtime_control import kernel_resolution_guard
from b12x.gemm import bf16_gemv
from b12x.gemm import hyperconnection_gate as gate
from b12x.gemm.bf16_gemv._kernel import compile_projection
from b12x.gemm.bf16_gemv._preparation import _GemvExecutionState, _tensors_overlap
from b12x.gemm.bf16_gemv._tensor_core import (
    compile_tc_projection,
    tc_gemv_auto_dsmem,
    tc_splitk_flags_bytes,
    tc_splitk_partials_bytes,
    tc_splitk_workspace_bytes,
)
from b12x.gemm.bf16_gemv._tuning import TUNING, GemvConfig, GemvQuery
from b12x.preparation import (
    DetectedDevice,
    DeviceIdentity,
    FrozenMapping,
    PreparationSession,
    PreparedCall,
)
from b12x.preparation.types import _plan_scope
from b12x.testing.reference.helpers import require_b12x


def _require_sm120() -> torch.device:
    require_b12x()
    return torch.device("cuda", torch.cuda.current_device())


def _scaled_silu_kernel_reference(
    projected: torch.Tensor, *, cols: int, streams: int = 4
) -> torch.Tensor:
    from b12x.norm.hyperconnection._kernels import _scaled_silu_launch

    src = projected[:, :cols].contiguous()
    out = torch.empty_like(src)
    _scaled_silu_launch(src, out, streams=streams, block=256)
    return out


def test_bf16_gemv_default_config_membership_matrix_on_cpu():
    devices = (
        None,
        DeviceIdentity("nvidia", (12, 1), 48, "NVIDIA GB10"),
        DeviceIdentity("nvidia", (12, 0), 80, "SM120-80"),
        DeviceIdentity("nvidia", (12, 0), 96, "SM120-96"),
        DeviceIdentity("nvidia", (12, 0), 110, "RTX PRO 5000 Blackwell"),
        DeviceIdentity("nvidia", (12, 0), 188, "RTX PRO 6000 Blackwell"),
        DeviceIdentity("nvidia", (9, 0), 132, "H100"),
    )
    shapes = (
        (336, 10240, True, False, 0),
        (336, 10240, True, True, 320),
        (320, 10240, False, True, 320),
        (512, 2560, True, False, 0),
        (384, 5120, True, False, 0),
        (1024, 512, True, False, 0),
        (2048, 2560, True, True, 0),
    )
    for dev in devices:
        for n, k, out_contig, pdl, silu_cols in shapes:
            for rows in (1, 4, 8, 12, 16, 24, 32):
                q = GemvQuery(
                    source_dtype="bfloat16",
                    weight_dtype="bfloat16",
                    max_rows=rows,
                    in_features=k,
                    out_features=n,
                    source_contiguous=True,
                    source_aligned=True,
                    weight_contiguous=True,
                    weight_aligned=True,
                    output_dtype="bfloat16",
                    output_contiguous=out_contig,
                    output_aligned=True,
                    consumer_pdl=pdl,
                    epilogue_scaled_silu_cols=silu_cols,
                    epilogue_scaled_silu_scale=0.25,
                    autotune_effort="default",
                )
                default = TUNING.default_config(q, dev)
                selected = {cfg for _, cfg in TUNING.choices(q, dev)}
                assert default in selected, (dev, n, k, rows, pdl, silu_cols, default)
                off_selected = {
                    cfg
                    for _, cfg in TUNING.choices(replace(q, autotune_effort="off"), dev)
                }
                assert off_selected == {default}
                if 9 <= rows <= 16 and n <= 4096:
                    # Align with pr-211: torch is unconditionally pruned for TC-eligible
                    # M <= 16, N <= 4096 even on <96-SM GPUs (GB10) and device=None.
                    assert all(cfg.backend != "torch" for cfg in selected)
                    assert default.backend == "tc"


def test_bf16_gemv_memory_contract_tracks_dsmem_fallback_and_persistent_flags(
    monkeypatch: pytest.MonkeyPatch,
):
    from b12x.gemm.bf16_gemv import _tensor_core as tc_mod

    q = GemvQuery(
        source_dtype="bfloat16",
        weight_dtype="bfloat16",
        max_rows=8,
        in_features=10240,
        out_features=336,
        source_contiguous=True,
        source_aligned=True,
        weight_contiguous=True,
        weight_aligned=True,
        consumer_pdl=True,
        epilogue_scaled_silu_cols=320,
    )
    cfg = GemvConfig(backend="tc", split_k=4)
    dev = DetectedDevice(0, DeviceIdentity("nvidia", (12, 0), 110, "RTX PRO 5000"))
    decl = bf16_gemv.plan(q, override=cfg)

    partials_bytes = tc_splitk_partials_bytes(8, 336, 4)
    flags_bytes = tc_splitk_flags_bytes(336, 4)

    # Pre-materialize non-DSMEM consumer_pdl: scratch == partials, persistent flags resident=0.
    monkeypatch.setattr(tc_mod, "tc_gemv_auto_dsmem", lambda *_a, **_k: False)
    with _plan_scope(decl):
        pre = decl._memory_requirements(cfg, dev)
    assert pre.scratch_nbytes == partials_bytes
    assert len(pre.persistent) == 1
    assert pre.persistent[0].required_nbytes == flags_bytes
    assert pre.persistent[0].resident_nbytes == 0

    # Post-materialize DSMEM fallback: even if auto_dsmem heuristic says True, memory()
    # consults current_prepared_state() so scratch/persistent stay exact.
    monkeypatch.setattr(tc_mod, "tc_gemv_auto_dsmem", lambda *_a, **_k: True)
    fake_state = _GemvExecutionState(
        query=q,
        device=torch.device("cuda", 0),
        launcher=object(),
        tc_split_k=4,
        required_workspace=partials_bytes,
        config=cfg,
        flags=None,
        flags_nbytes=flags_bytes,
    )
    object.__setattr__(
        decl, "_prepared", SimpleNamespace(closed=False, state=fake_state)
    )
    try:
        with _plan_scope(decl):
            post = decl._memory_requirements(cfg, dev)
    finally:
        object.__setattr__(decl, "_prepared", None)
    assert post.scratch_nbytes == partials_bytes
    assert len(post.persistent) == 1
    assert post.persistent[0].required_nbytes == flags_bytes
    assert post.persistent[0].resident_nbytes == flags_bytes


def test_blockscaled_memory_contract_tracks_dsmem_fallback(
    monkeypatch: pytest.MonkeyPatch,
):
    from b12x.gemm.blockscaled import _mxfp8_tc_gemv as mxfp8_tc_mod
    from b12x.gemm.blockscaled._preparation import _plan_bf16
    from b12x.gemm.blockscaled._tuning import BlockscaledConfig, BlockscaledQuery

    dev = DetectedDevice(0, DeviceIdentity("nvidia", (12, 0), 110, "RTX PRO 5000"))
    cfg = BlockscaledConfig(
        mode="a16",
        tile_m=16,
        tile_n=16,
        tile_k=64,
        split_k=4,
        mma_warps=4,
        a16_backend="tc_gemv",
    )
    monkeypatch.setattr(
        mxfp8_tc_mod, "_mxfp8_tc_gemv_auto_dsmem", lambda *_a, **_k: True
    )

    for ws_form, expected_scratch, expected_owned in (
        ("provided", 65536, 0),
        ("owned", 0, 65536),
    ):
        q = BlockscaledQuery(
            recipe="mxfp8",
            num_tokens=8,
            in_features=2560,
            padded_in_features=2560,
            out_features=512,
            activation_mode="a16",
            workspace_form=ws_form,
        )
        decl = _plan_bf16(q, override=cfg)
        fake_state = SimpleNamespace(
            config=cfg,
            required_workspace=65536,
            owned_nbytes=expected_owned,
        )
        object.__setattr__(
            decl, "_prepared", SimpleNamespace(closed=False, state=fake_state)
        )
        try:
            with _plan_scope(decl):
                mem = decl._memory_requirements(cfg, dev)
        finally:
            object.__setattr__(decl, "_prepared", None)
        assert mem.scratch_nbytes == expected_scratch
        owned_entries = [
            entry for entry in mem.persistent if entry.key[0] == "blockscaled.owned"
        ]
        if expected_owned:
            assert len(owned_entries) == 1
            assert owned_entries[0].required_nbytes == expected_owned
            assert owned_entries[0].resident_nbytes == expected_owned
        else:
            assert owned_entries == []


def test_bf16_gemv_strided_overlap_detection_on_cpu():
    backing = torch.zeros((8, 336), dtype=torch.bfloat16)
    strided_out = backing[:, :320]
    # Tail byte region beyond strided_out.numel() * 2 but inside strided_out's byte span.
    flat_u8 = backing.view(-1).view(torch.uint8)
    tail_slice = flat_u8[strided_out.numel() * 2 + 16 : strided_out.numel() * 2 + 128]
    assert _tensors_overlap(tail_slice, strided_out)
    disjoint = torch.zeros((128,), dtype=torch.uint8)
    assert not _tensors_overlap(disjoint, strided_out)


def test_direct_compiler_entries_fail_closed_on_invalid_epilogue_scaled_silu():
    with pytest.raises(ValueError, match="epilogue_scaled_silu_cols"):
        compile_tc_projection(
            0, 8, 1, 336, 1024, "bfloat16", epilogue_scaled_silu_cols=-1
        )
    with pytest.raises(ValueError, match="epilogue_scaled_silu_cols"):
        compile_tc_projection(
            0, 8, 1, 336, 1024, "bfloat16", epilogue_scaled_silu_cols=337
        )
    with pytest.raises(ValueError, match="epilogue_scaled_silu_scale"):
        compile_tc_projection(
            0,
            8,
            1,
            336,
            1024,
            "bfloat16",
            epilogue_scaled_silu_cols=320,
            epilogue_scaled_silu_scale=0.0,
        )
    with pytest.raises(TypeError, match="epilogue_scaled_silu_cols"):
        compile_tc_projection(
            0, 8, 1, 336, 1024, "bfloat16", epilogue_scaled_silu_cols=True
        )
    with pytest.raises(TypeError, match="epilogue_scaled_silu_scale"):
        compile_tc_projection(
            0,
            8,
            1,
            336,
            1024,
            "bfloat16",
            epilogue_scaled_silu_cols=320,
            epilogue_scaled_silu_scale=True,
        )
    with pytest.raises(TypeError, match="epilogue_scaled_silu_cols"):
        TUNING.validate_query(
            GemvQuery(
                source_dtype="bfloat16",
                weight_dtype="bfloat16",
                max_rows=8,
                in_features=1024,
                out_features=336,
                source_contiguous=True,
                source_aligned=True,
                weight_contiguous=True,
                weight_aligned=True,
                epilogue_scaled_silu_cols=True,
            ),
            None,
        )
    with pytest.raises(TypeError, match="epilogue_scaled_silu_scale"):
        TUNING.validate_query(
            GemvQuery(
                source_dtype="bfloat16",
                weight_dtype="bfloat16",
                max_rows=8,
                in_features=1024,
                out_features=336,
                source_contiguous=True,
                source_aligned=True,
                weight_contiguous=True,
                weight_aligned=True,
                epilogue_scaled_silu_cols=320,
                epilogue_scaled_silu_scale=None,
            ),
            None,
        )
    with pytest.raises(ValueError, match="bfloat16 output"):
        compile_tc_projection(
            0, 8, 1, 336, 1024, "float32", epilogue_scaled_silu_cols=320
        )
    with pytest.raises(ValueError, match="bfloat16 output"):
        compile_projection(
            0,
            "simt",
            8,
            336,
            1024,
            "bfloat16",
            "bfloat16",
            "float32",
            None,
            128,
            epilogue_scaled_silu_cols=320,
        )
    with pytest.raises(ValueError, match="does not support bias"):
        compile_projection(
            0,
            "simt",
            8,
            336,
            1024,
            "bfloat16",
            "bfloat16",
            "bfloat16",
            "bfloat16",
            128,
            epilogue_scaled_silu_cols=320,
        )
    with pytest.raises(ValueError, match="epilogue_scaled_silu_scale"):
        compile_projection(
            0,
            "simt",
            8,
            336,
            1024,
            "bfloat16",
            "bfloat16",
            "bfloat16",
            None,
            128,
            epilogue_scaled_silu_cols=320,
            epilogue_scaled_silu_scale=float("nan"),
        )


@pytest.mark.parametrize(
    "backend,split_k",
    [("tc", 1), ("tc", 4), ("tc", 5), ("simt", 1), ("torch", 1)],
)
@pytest.mark.parametrize("rows", [1, 3, 8, 16, 32])
def test_bf16_gemv_epilogue_scaled_silu_bit_exact_all_backends(
    backend: str, split_k: int, rows: int
):
    device = _require_sm120()
    torch.manual_seed(4200 + rows * 7 + split_k)
    n, k, silu_cols, scale = 336, 10240, 320, 0.25
    x = torch.randn((rows, k), dtype=torch.bfloat16, device=device) * 0.05
    weight = torch.randn((n, k), dtype=torch.bfloat16, device=device) * 0.05
    out_raw = torch.empty((rows, n), dtype=torch.bfloat16, device=device)
    out_fused = torch.empty((rows, n), dtype=torch.bfloat16, device=device)

    cfg = GemvConfig(backend=backend, split_k=split_k)
    q_raw = bf16_gemv.query_from_call(x, weight, out=out_raw)
    q_fused = bf16_gemv.query_from_call(
        x,
        weight,
        out=out_fused,
        epilogue_scaled_silu_cols=silu_cols,
        epilogue_scaled_silu_scale=scale,
    )
    plan_raw = bf16_gemv.plan(q_raw, override=cfg)
    plan_fused = bf16_gemv.plan(q_fused, override=cfg)

    with PreparationSession(device=device, autotune=False, compile_workers=0) as sess:
        sess.prepare(
            (
                plan_raw.request(
                    name="raw",
                    prepare_call=lambda st: PreparedCall(
                        run=lambda: st.run(x, weight, out=out_raw)
                    ),
                ),
                plan_fused.request(
                    name="fused",
                    prepare_call=lambda st: PreparedCall(
                        run=lambda: st.run(x, weight, out=out_fused)
                    ),
                ),
            )
        )
        bf16_gemv.mm(x, weight, plan=plan_raw, out=out_raw)
        bf16_gemv.mm(x, weight, plan=plan_fused, out=out_fused)
        torch.cuda.synchronize(device)

    expected_silu = _scaled_silu_kernel_reference(out_raw, cols=silu_cols, streams=4)
    torch.cuda.synchronize(device)
    assert torch.equal(
        out_fused[:, :silu_cols].view(torch.uint16),
        expected_silu.view(torch.uint16),
    )
    assert torch.equal(
        out_fused[:, silu_cols:].view(torch.uint16),
        out_raw[:, silu_cols:].view(torch.uint16),
    )


@pytest.mark.parametrize("split_k", [4, 5])
@pytest.mark.parametrize("rows", [1, 8, 16])
def test_bf16_gemv_strided_output_tc_and_non32b_weight_alignment(
    split_k: int, rows: int
):
    device = _require_sm120()
    ordinal = int(device.index or 0)
    torch.manual_seed(5100 + rows * 11 + split_k)

    # 1. Strided unit-col-stride output (320x10240 into [rows, 336][:, :320]) with ScaledSilu.
    n, k = 320, 10240
    x = torch.randn((rows, k), dtype=torch.bfloat16, device=device) * 0.05
    weight = torch.randn((n, k), dtype=torch.bfloat16, device=device) * 0.05
    backing = torch.full((rows, 336), 123.5, dtype=torch.bfloat16, device=device)
    out_strided = backing[:, :n]
    out_contig = torch.empty((rows, n), dtype=torch.bfloat16, device=device)

    cfg = GemvConfig(backend="tc", split_k=split_k)
    q_strided = bf16_gemv.query_from_call(
        x,
        weight,
        out=out_strided,
        consumer_pdl=True,
        epilogue_scaled_silu_cols=n,
        epilogue_scaled_silu_scale=0.25,
    )
    q_contig = bf16_gemv.query_from_call(
        x,
        weight,
        out=out_contig,
        consumer_pdl=False,
        epilogue_scaled_silu_cols=n,
        epilogue_scaled_silu_scale=0.25,
    )
    if rows > 1:
        assert not q_strided.output_contiguous
    plan_strided = bf16_gemv.plan(q_strided, override=cfg)
    plan_contig = bf16_gemv.plan(q_contig, override=cfg)

    with PreparationSession(device=device, autotune=False, compile_workers=0) as sess:
        sess.prepare(
            (
                plan_strided.request(
                    name="strided",
                    prepare_call=lambda st: PreparedCall(
                        run=lambda: st.run(x, weight, out=out_strided)
                    ),
                ),
                plan_contig.request(
                    name="contig",
                    prepare_call=lambda st: PreparedCall(
                        run=lambda: st.run(x, weight, out=out_contig)
                    ),
                ),
            )
        )
        ws = (
            torch.full(
                (plan_strided.memory_requirements().scratch_nbytes,),
                0xFF,
                dtype=torch.uint8,
                device=device,
            )
            if plan_strided.memory_requirements().scratch_nbytes
            else None
        )
        bf16_gemv.mm(x, weight, plan=plan_strided, out=out_strided, workspace=ws)
        bf16_gemv.mm(x, weight, plan=plan_contig, out=out_contig)
        torch.cuda.synchronize(device)

    assert torch.equal(
        out_strided.contiguous().view(torch.uint16), out_contig.view(torch.uint16)
    )
    assert torch.all(backing[:, n:] == 123.5)

    # 2. Non-32B-aligned (16B-aligned) weight base pointer exercises v4 fallback for chunk_k=64 and chunk_k=32.
    for k_align, sk_align in ((1024, 2), (96, 1)):
        n_align = 64
        x_a = torch.randn((rows, k_align), dtype=torch.bfloat16, device=device) * 0.1
        w_32 = (
            torch.randn((n_align, k_align), dtype=torch.bfloat16, device=device) * 0.1
        )
        w_raw = torch.empty(
            (n_align * k_align + 8,), dtype=torch.bfloat16, device=device
        )
        w_16 = w_raw[8:].view(n_align, k_align)
        w_16.copy_(w_32)
        assert w_32.data_ptr() % 32 == 0
        assert w_16.data_ptr() % 16 == 0 and w_16.data_ptr() % 32 == 16
        out_32 = torch.empty((rows, n_align), dtype=torch.bfloat16, device=device)
        out_16 = torch.empty((rows, n_align), dtype=torch.bfloat16, device=device)
        fn = compile_tc_projection(
            ordinal,
            rows,
            sk_align,
            n_align,
            k_align,
            "bfloat16",
            use_pdl=True,
            use_dsmem=False,
        )
        ws_a = (
            torch.empty(
                tc_splitk_workspace_bytes(rows, n_align, sk_align),
                dtype=torch.uint8,
                device=device,
            )
            if sk_align > 1
            else None
        )
        fn(x_a, w_32, out_32, scratch=ws_a)
        fn(x_a, w_16, out_16, scratch=ws_a)
        torch.cuda.synchronize(device)
        assert torch.equal(out_16.view(torch.uint16), out_32.view(torch.uint16))


@pytest.mark.parametrize("rows", [1, 8, 32])
def test_bf16_gemv_persistent_flags_cuda_graph_replay_and_zero_memset(rows: int):
    device = _require_sm120()
    torch.manual_seed(6100 + rows)
    n, k, split_k = 336, 10240, 5
    x = torch.randn((rows, k), dtype=torch.bfloat16, device=device) * 0.05
    weight = torch.randn((n, k), dtype=torch.bfloat16, device=device) * 0.05
    out_pdl = torch.empty((rows, n), dtype=torch.bfloat16, device=device)
    out_ref = torch.empty((rows, n), dtype=torch.bfloat16, device=device)

    cfg = GemvConfig(backend="tc", split_k=split_k)
    q_pdl = bf16_gemv.query_from_call(
        x,
        weight,
        out=out_pdl,
        consumer_pdl=True,
        epilogue_scaled_silu_cols=320,
        epilogue_scaled_silu_scale=0.25,
    )
    q_ref = bf16_gemv.query_from_call(
        x,
        weight,
        out=out_ref,
        consumer_pdl=False,
        epilogue_scaled_silu_cols=320,
        epilogue_scaled_silu_scale=0.25,
    )
    plan_pdl = bf16_gemv.plan(q_pdl, override=cfg)
    plan_ref = bf16_gemv.plan(q_ref, override=cfg)

    with PreparationSession(device=device, autotune=False, compile_workers=0) as sess:
        sess.prepare(
            (
                plan_pdl.request(
                    name="pdl-sk5",
                    prepare_call=lambda st: PreparedCall(
                        run=lambda: st.run(x, weight, out=out_pdl)
                    ),
                ),
                plan_ref.request(
                    name="ref-sk5",
                    prepare_call=lambda st: PreparedCall(
                        run=lambda: st.run(x, weight, out=out_ref)
                    ),
                ),
            )
        )
        state = plan_pdl._prepared.state
        expected_partials = tc_splitk_partials_bytes(rows, n, split_k)
        expected_flags = tc_splitk_flags_bytes(n, split_k)
        assert state.flags is not None
        assert state.flags_nbytes == expected_flags
        assert state.required_workspace == expected_partials

        mem = plan_pdl.memory_requirements()
        assert mem.scratch_nbytes == expected_partials
        assert len(mem.persistent) == 1
        assert mem.persistent[0].required_nbytes == expected_flags
        assert mem.persistent[0].resident_nbytes == expected_flags

        workspace = torch.full(
            (expected_partials,), 0xFF, dtype=torch.uint8, device=device
        )

        # Confirm zero cuMemsetD32Async / memset events when consumer_pdl owns persistent flags.
        bf16_gemv.mm(x, weight, plan=plan_pdl, out=out_pdl, workspace=workspace)
        torch.cuda.synchronize(device)
        with torch.profiler.profile(
            activities=[torch.profiler.ProfilerActivity.CUDA]
        ) as prof:
            bf16_gemv.mm(x, weight, plan=plan_pdl, out=out_pdl, workspace=workspace)
            torch.cuda.synchronize(device)
        memset_events = [
            e.name
            for e in prof.events()
            if e.device_type == torch.autograd.DeviceType.CUDA
            and "memset" in e.name.lower()
        ]
        assert memset_events == [], (
            f"unexpected memset with persistent flags: {memset_events}"
        )

        # Capture into CUDA graph and replay 4x with poisoned outputs/workspace and varying inputs.
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            bf16_gemv.mm(x, weight, plan=plan_pdl, out=out_pdl, workspace=workspace)
        torch.cuda.synchronize(device)

        for step in range(4):
            x.normal_(std=0.05 * (step + 1))
            out_pdl.fill_(float("nan"))
            workspace.fill_(0xA5)
            before_alloc = torch.cuda.memory_allocated(device)
            graph.replay()
            torch.cuda.synchronize(device)
            assert torch.cuda.memory_allocated(device) == before_alloc
            assert torch.all(state.flags == 0)
            bf16_gemv.mm(x, weight, plan=plan_ref, out=out_ref)
            torch.cuda.synchronize(device)
            assert torch.equal(out_pdl.view(torch.uint16), out_ref.view(torch.uint16))


@pytest.mark.parametrize("rows", [1, 8, 16])
def test_bf16_gemv_auto_dsmem_sm120_default_bit_exact(
    rows: int, monkeypatch: pytest.MonkeyPatch
):
    device = _require_sm120()
    if torch.cuda.get_device_capability(device) != (12, 0):
        pytest.skip("SM120 single-wave auto-DSMEM default test runs on SM120")

    monkeypatch.delenv("B12X_TC_GEMV_DSMEM_SPLIT", raising=False)
    monkeypatch.delenv("B12X_SM120_DSMEM_SPLIT", raising=False)

    torch.manual_seed(7100 + rows)
    n, k, split_k = 336, 10240, 4
    x = torch.randn((rows, k), dtype=torch.bfloat16, device=device) * 0.05
    weight = torch.randn((n, k), dtype=torch.bfloat16, device=device) * 0.05
    out_dsmem = torch.empty((rows, n), dtype=torch.bfloat16, device=device)
    out_l2 = torch.empty((rows, n), dtype=torch.bfloat16, device=device)

    q = bf16_gemv.query_from_call(
        x,
        weight,
        out=out_dsmem,
        consumer_pdl=True,
        epilogue_scaled_silu_cols=320,
        epilogue_scaled_silu_scale=0.25,
    )
    cfg = GemvConfig(backend="tc", split_k=split_k)
    decl = bf16_gemv.plan(q, override=cfg)

    with PreparationSession(device=device, autotune=False, compile_workers=0) as sess:
        sess.prepare(
            (
                decl.request(
                    name="auto-dsmem",
                    prepare_call=lambda st: PreparedCall(
                        run=lambda: st.run(x, weight, out=out_dsmem)
                    ),
                ),
            )
        )
        expect_dsmem = tc_gemv_auto_dsmem(int(device.index), rows, split_k, n, k)
        assert (
            getattr(decl._prepared.state.launcher, "use_dsmem", False) is expect_dsmem
        )
        mem = decl.memory_requirements()
        if expect_dsmem:
            assert mem.scratch_nbytes == 0
            assert mem.persistent == ()
            ws = None
        else:
            expected_partials = tc_splitk_partials_bytes(rows, n, split_k)
            expected_flags = tc_splitk_flags_bytes(n, split_k)
            assert decl._prepared.state.flags is not None
            assert mem.scratch_nbytes == expected_partials
            assert len(mem.persistent) == 1
            assert mem.persistent[0].required_nbytes == expected_flags
            assert mem.persistent[0].resident_nbytes == expected_flags
            ws = torch.empty((expected_partials,), dtype=torch.uint8, device=device)
        bf16_gemv.mm(x, weight, plan=decl, out=out_dsmem, workspace=ws)

    fn_l2 = compile_tc_projection(
        int(device.index or 0),
        rows,
        split_k,
        n,
        k,
        "bfloat16",
        use_pdl=False,
        use_dsmem=False,
        epilogue_scaled_silu_cols=320,
        epilogue_scaled_silu_scale=0.25,
    )
    ws_l2 = torch.empty(
        tc_splitk_workspace_bytes(rows, n, split_k), dtype=torch.uint8, device=device
    )
    fn_l2(x, weight, out_l2, scratch=ws_l2)
    torch.cuda.synchronize(device)
    assert torch.equal(out_dsmem.view(torch.uint16), out_l2.view(torch.uint16))


@pytest.mark.parametrize("implementation", ["fused", "simt", "torch"])
@pytest.mark.parametrize("rows", [1, 8])
def test_down_proj_epilogue_scaled_silu_to_strided_hc_gate_bf16_and_mxfp8(
    implementation: str, rows: int
):
    device = _require_sm120()
    torch.manual_seed(8100 + rows * 13)
    hidden, streams, rank, n_down = 2560, 4, 320, 336
    normalized = (
        torch.randn((rows, streams * hidden), dtype=torch.bfloat16, device=device) * 0.2
    )
    w_down = (
        torch.randn((n_down, streams * hidden), dtype=torch.bfloat16, device=device)
        * 0.05
    )
    w_up = (
        torch.randn((streams * hidden, rank), dtype=torch.bfloat16, device=device)
        * 0.05
    )

    projected = torch.empty((rows, n_down), dtype=torch.bfloat16, device=device)
    out_bf16 = torch.empty((rows, hidden), dtype=torch.bfloat16, device=device)
    out_mx = torch.empty((rows, hidden), dtype=torch.bfloat16, device=device)
    a_values = torch.empty((rows, hidden), dtype=torch.float8_e4m3fn, device=device)
    a_scales = torch.empty((rows, hidden // 32), dtype=torch.uint8, device=device)
    workspace = torch.empty(
        (rows, streams * hidden), dtype=torch.bfloat16, device=device
    )

    down_q = bf16_gemv.query_from_call(
        normalized,
        w_down,
        out=projected,
        epilogue_scaled_silu_cols=rank,
        epilogue_scaled_silu_scale=0.25,
    )
    down_plan = bf16_gemv.plan(down_q, override=GemvConfig(backend="tc", split_k=4))
    gate_q = gate.Query(max_rows=rows, hidden_size=hidden, streams=streams, rank=rank)
    gate_cfg = gate.Config(implementation=implementation)
    gate_plan = gate.plan(gate_q, override=gate_cfg)
    gate_mx_plan = gate.plan(
        gate_q,
        invocation=FrozenMapping({"emit_mxfp8": True}),
        override=gate_cfg,
    )

    with PreparationSession(device=device, autotune=False, compile_workers=0) as sess:
        sess.prepare(
            (
                down_plan.request(
                    name="down",
                    prepare_call=lambda st: PreparedCall(
                        run=lambda: st.run(normalized, w_down, out=projected)
                    ),
                ),
                gate_plan.request(
                    name="gate",
                    prepare_call=lambda st: PreparedCall(
                        run=lambda: st.run(
                            projected[:, :rank], w_up, normalized, out_bf16, workspace
                        )
                    ),
                ),
                gate_mx_plan.request(
                    name="gate-mx",
                    prepare_call=lambda st: PreparedCall(
                        run=lambda: st.run_mxfp8(
                            projected[:, :rank],
                            w_up,
                            normalized,
                            out_mx,
                            a_values,
                            a_scales,
                            workspace,
                        )
                    ),
                ),
            )
        )
        bf16_gemv.mm(normalized, w_down, plan=down_plan, out=projected)
        strided_src = projected[:, :rank]
        if rows > 1:
            assert not strided_src.is_contiguous() and strided_src.stride() == (
                n_down,
                1,
            )
        with kernel_resolution_guard("strided hc gate"):
            gate.run(
                strided_src,
                w_up,
                normalized,
                out=out_bf16,
                workspace=workspace,
                plan=gate_plan,
            )
            gate.run_mxfp8(
                strided_src,
                w_up,
                normalized,
                out=out_mx,
                a_values=a_values,
                a_scales=a_scales,
                workspace=workspace,
                plan=gate_mx_plan,
            )
        torch.cuda.synchronize(device)

    # Compare strided execution directly against contiguous copy of projected[:, :rank].
    contig_src = projected[:, :rank].contiguous()
    out_contig_gate = torch.empty_like(out_bf16)
    with PreparationSession(device=device, autotune=False, compile_workers=0) as sess:
        gate_contig_plan = gate.plan(gate_q, override=gate_cfg)
        sess.prepare(
            (
                gate_contig_plan.request(
                    name="gate-contig",
                    prepare_call=lambda st: PreparedCall(
                        run=lambda: st.run(
                            contig_src, w_up, normalized, out_contig_gate, workspace
                        )
                    ),
                ),
            )
        )
        gate.run(
            contig_src,
            w_up,
            normalized,
            out=out_contig_gate,
            workspace=workspace,
            plan=gate_contig_plan,
        )
        torch.cuda.synchronize(device)

    assert torch.equal(out_bf16.view(torch.uint16), out_contig_gate.view(torch.uint16))
    ref_out, _, _ = gate.reference_mxfp8(contig_src, w_up, normalized, streams=streams)
    torch.testing.assert_close(out_bf16, ref_out, rtol=0.008, atol=0.002)
    assert torch.equal(out_bf16.view(torch.uint16), out_mx.view(torch.uint16))
    from b12x.quantization.mxfp8 import quantize_mxfp8_rows_torch

    expected_mxfp8 = quantize_mxfp8_rows_torch(out_mx)
    assert torch.equal(
        a_values.view(torch.uint8), expected_mxfp8.values.view(torch.uint8)
    )
    assert torch.equal(a_scales, expected_mxfp8.scale_rows.view(torch.uint8).squeeze(0))


def test_strided_hc_gate_nonfused_hidden_lt_rank_uses_activated_buf():
    device = _require_sm120()
    torch.manual_seed(9100)
    rows, hidden, streams, rank, n_down = 8, 128, 4, 320, 336
    projected = torch.randn((rows, n_down), dtype=torch.bfloat16, device=device) * 0.1
    strided_src = projected[:, :rank]
    weight = (
        torch.randn((streams * hidden, rank), dtype=torch.bfloat16, device=device)
        * 0.05
    )
    normalized = (
        torch.randn((rows, streams * hidden), dtype=torch.bfloat16, device=device) * 0.2
    )
    out = torch.empty((rows, hidden), dtype=torch.bfloat16, device=device)
    workspace = torch.empty(
        (rows, streams * hidden), dtype=torch.bfloat16, device=device
    )

    q = gate.Query(max_rows=rows, hidden_size=hidden, streams=streams, rank=rank)
    decl = gate.plan(q, override=gate.Config(implementation="simt"))
    with PreparationSession(device=device, autotune=False, compile_workers=0) as sess:
        sess.prepare(
            (
                decl.request(
                    name="small-h-simt",
                    prepare_call=lambda st: PreparedCall(
                        run=lambda: st.run(
                            strided_src, weight, normalized, out, workspace
                        )
                    ),
                ),
            )
        )
        mem = decl.memory_requirements()
        assert len(mem.persistent) == 1
        assert mem.persistent[0].required_nbytes == rows * rank * 2
        assert mem.persistent[0].resident_nbytes == rows * rank * 2
        gate.run(
            strided_src, weight, normalized, out=out, workspace=workspace, plan=decl
        )
        torch.cuda.synchronize(device)

    ref = gate.reference(strided_src.contiguous(), weight, normalized, streams=streams)
    torch.testing.assert_close(out, ref, rtol=0.008, atol=0.002)


def test_bf16_gemv_torch_scaled_silu_unaligned_output_under_frozen_resolution():
    """Verify _scaled_silu_cols_inplace does not specialize out_ptr alignment (no Triton JIT miss)."""
    device = _require_sm120()
    torch.manual_seed(9200)
    rows, n, k, cols = 8, 336, 1024, 320
    x = torch.randn((rows, k), dtype=torch.bfloat16, device=device) * 0.1
    weight = torch.randn((n, k), dtype=torch.bfloat16, device=device) * 0.1
    # 2-byte misaligned contiguous output view (output_aligned=False)
    backing = torch.empty(rows * n + 1, dtype=torch.bfloat16, device=device)
    unaligned_out = backing[1:].view(rows, n)
    assert unaligned_out.is_contiguous() and unaligned_out.data_ptr() % 16 != 0

    q = bf16_gemv.query_from_call(
        x,
        weight,
        out=unaligned_out,
        epilogue_scaled_silu_cols=cols,
        epilogue_scaled_silu_scale=0.25,
    )
    assert q.output_aligned is False
    decl = bf16_gemv.plan(q, override=GemvConfig(backend="torch"))
    with PreparationSession(device=device, autotune=False, compile_workers=0) as sess:
        sess.prepare(
            (
                decl.request(
                    name="torch-unaligned-silu",
                    prepare_call=lambda st: PreparedCall(
                        run=lambda: st.run(x, weight, out=unaligned_out)
                    ),
                ),
            )
        )
        with kernel_resolution_guard("unaligned-silu-frozen"):
            bf16_gemv.mm(x, weight, plan=decl, out=unaligned_out)
        torch.cuda.synchronize(device)

    raw_backing = torch.empty(rows * n + 1, dtype=torch.bfloat16, device=device)
    raw_ref = raw_backing[1:].view(rows, n)
    torch.mm(x, weight.T, out=raw_ref)
    expected = raw_ref.clone()
    expected[:, :cols] = _scaled_silu_kernel_reference(raw_ref, cols=cols, streams=4)
    torch.testing.assert_close(unaligned_out, expected, rtol=1e-2, atol=1e-2)


def test_compile_tc_projection_zero_rows_noop():
    """Direct compile_tc_projection launcher must early-return on rows==0 without OOB reads."""
    device = _require_sm120()
    ordinal = int(device.index)
    n, k = 336, 1024
    fn = compile_tc_projection(
        ordinal, 8, 1, n, k, "bfloat16", use_pdl=False, use_dsmem=False
    )
    x_empty = torch.empty((0, k), dtype=torch.bfloat16, device=device)
    weight = torch.randn((n, k), dtype=torch.bfloat16, device=device)
    out_empty = torch.empty((0, n), dtype=torch.bfloat16, device=device)
    fn(x_empty, weight, out_empty)
    torch.cuda.synchronize(device)
