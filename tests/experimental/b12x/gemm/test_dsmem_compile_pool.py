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

"""Regression tests for SM120 auto-DSMEM validation under compile planning and compile_workers > 0."""

from __future__ import annotations

from types import SimpleNamespace

import pytest
import torch

from b12x._lib.compile_plan import DeferredCuTeKernel, ProgramKey, plan_compilations
from b12x._lib.compile_pool import describe_compilation
from b12x._lib.utils import dsmem
from b12x._lib.utils.dsmem import (
    query_cluster_occupancy,
    validate_launcher_dsmem_cluster,
)
from b12x.testing.reference.helpers import require_b12x


def _enable_dsmem_env(monkeypatch: pytest.MonkeyPatch) -> None:
    # SM121 enables auto-DSMEM by default for cluster sizes (2, 4), while SM120
    # defaults off; explicitly enable the existing test override on both.
    monkeypatch.setenv("B12X_TC_GEMV_DSMEM_SPLIT", "1")
    monkeypatch.delenv("B12X_SM120_DSMEM_SPLIT", raising=False)


def test_validate_launcher_dsmem_cluster_skips_planning_and_fails_closed_uncompiled_deferred(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Planning bypasses driver queries; outside planning, uncompiled deferred kernels fail closed."""
    monkeypatch.setattr(torch.cuda, "is_initialized", lambda: True)
    monkeypatch.setattr(dsmem, "_CLUSTER_OCCUPANCY_CACHE", {})

    def _forbid_query(*_a, **_kw):
        raise AssertionError("query_cluster_occupancy must not run during planning")

    deferred = DeferredCuTeKernel(
        ProgramKey("cute", "abc123", "auto_dsmem"), ("mem", 1)
    )
    deferred_launcher = SimpleNamespace(__b12x_dependencies__=(deferred,))

    # 1. During plan_compilations() (describe_compilation on main GPU process), validator must return True
    # without resolving DeferredCuTeKernel._load() or calling CUDA driver occupancy APIs.
    with monkeypatch.context() as mp:
        mp.setattr(dsmem, "query_cluster_occupancy", _forbid_query)
        with plan_compilations():
            assert (
                validate_launcher_dsmem_cluster(
                    deferred_launcher,
                    grid_x=21,
                    cluster_size=4,
                    threads_per_block=128,
                    dynamic_smem_bytes=2064,
                    require_single_wave=True,
                    ordinal=0,
                )
                is True
            )
    assert deferred._resolved is None

    # 2. Direct query_cluster_occupancy inside plan_compilations() returns (0, 0) without _load().
    with plan_compilations():
        assert query_cluster_occupancy(
            deferred,
            grid_x=21,
            cluster_size=4,
            threads_per_block=128,
            dynamic_smem_bytes=2064,
            ordinal=0,
        ) == (0, 0)
    assert deferred._resolved is None

    # 3. Outside plan_compilations(), an uncompiled DeferredCuTeKernel MUST fail closed (False / (0, 0)),
    # never bypassing occupancy validation.
    assert query_cluster_occupancy(
        deferred,
        grid_x=21,
        cluster_size=4,
        threads_per_block=128,
        dynamic_smem_bytes=2064,
        ordinal=0,
    ) == (0, 0)
    assert (
        validate_launcher_dsmem_cluster(
            deferred_launcher,
            grid_x=21,
            cluster_size=4,
            threads_per_block=128,
            dynamic_smem_bytes=2064,
            require_single_wave=True,
            ordinal=0,
        )
        is False
    )
    assert deferred._resolved is None


def test_sm120_dsmem_context_key_separates_planning_from_live_cache(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Planning entries in PreparationProgramCache must not satisfy post-planning lookups."""
    from b12x._lib.program_cache import PreparationProgramCache
    from b12x.gemm.bf16_gemv._preparation import compile_gemv
    from b12x.gemm.blockscaled._preparation import compile_packed

    _enable_dsmem_env(monkeypatch)
    monkeypatch.setattr("b12x._lib.utils.pdl.get_sm_version", lambda _dev: 120)
    monkeypatch.setattr(dsmem, "get_sm_version", lambda _dev: 120)
    monkeypatch.setattr(dsmem, "device_cluster_launch_supported", lambda _dev: True)
    monkeypatch.setattr(
        dsmem, "_stream_green_ctx_sm_count", lambda _ord, stream=None: None
    )
    monkeypatch.setattr(
        dsmem.torch.cuda,
        "get_device_properties",
        lambda _ord: SimpleNamespace(multi_processor_count=110),
    )

    assert dsmem.sm120_dsmem_context_key(0) == (True, 110)
    with plan_compilations():
        assert dsmem.sm120_dsmem_context_key(0) == (True, 110, True)
    with monkeypatch.context() as mp:
        mp.setenv("B12X_TC_GEMV_DSMEM_SPLIT", "0")
        assert dsmem.sm120_dsmem_context_key(0) == (False, 0)
        with plan_compilations():
            assert dsmem.sm120_dsmem_context_key(0) == (False, 0)

    for factory, args in (
        (compile_gemv, ({"q": 1}, {"c": 1}, 0)),
        (compile_packed, ({"q": 1}, {"c": 1}, None, None, 0, 110, (12, 0))),
    ):
        calls: list[object] = []

        def _stub(*_args, _calls=calls):
            tok = object()
            _calls.append(tok)
            return tok

        with monkeypatch.context() as mp:
            mp.setattr(factory, "_function", _stub)
            with PreparationProgramCache().activate():
                with plan_compilations():
                    planned = factory(*args)
                    assert factory(*args) is planned
                live = factory(*args)
                assert live is not planned
                assert factory(*args) is live
        assert len(calls) == 2


def test_describe_compilation_auto_dsmem_preserves_programs(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """describe_compilation on initialized GPU must not discard auto-DSMEM ProgramKeys."""
    require_b12x()
    _enable_dsmem_env(monkeypatch)

    from b12x.gemm import bf16_gemv, blockscaled
    from b12x.gemm.bf16_gemv import _tensor_core as bf16_tc
    from b12x.gemm.bf16_gemv._tuning import GemvConfig
    from b12x.gemm.blockscaled import _mxfp8_tc_gemv as mxfp8_tc
    from b12x.gemm.blockscaled._tuning import BlockscaledConfig
    from b12x.preparation import detect_device

    ordinal = torch.cuda.current_device()
    device = torch.device("cuda", ordinal)
    _ = torch.zeros(1, device=device)
    assert torch.cuda.is_initialized()
    detected = detect_device(device)

    # Clear cached launchers so describe_compilation constructs fresh DeferredCuTeKernels.
    bf16_tc.compile_tc_projection.cache_clear()
    mxfp8_tc.compile_mxfp8_tc_gemv.cache_clear()

    # 1. bf16_gemv auto-DSMEM (Qwen3.8 HC down shape: M=8, N=336, K=2560, split_k=4)
    x_bf16 = torch.zeros((8, 2560), dtype=torch.bfloat16, device=device)
    w_bf16 = torch.zeros((336, 2560), dtype=torch.bfloat16, device=device)
    out_bf16 = torch.zeros((8, 336), dtype=torch.bfloat16, device=device)
    q_bf16 = bf16_gemv.query_from_call(
        x_bf16,
        w_bf16,
        out=out_bf16,
    )
    cfg_bf16 = GemvConfig(backend="tc", split_k=4)
    decl_bf16 = bf16_gemv.plan(q_bf16, override=cfg_bf16)
    jobs_bf16 = decl_bf16._compile_jobs(cfg_bf16, detected)
    assert jobs_bf16
    for job in jobs_bf16:
        comp_plan = describe_compilation(job)
        assert comp_plan.programs

    # 2. blockscaled MXFP8 TC-GEMV auto-DSMEM (M=8, N=512, K=2560, split_k=4)
    values = torch.zeros((512, 2560), dtype=torch.float8_e4m3fn, device=device)
    exponents = torch.full((512, 2560 // 32), 127, dtype=torch.uint8, device=device)
    w_mx = blockscaled.pack_weight(values, exponents)
    out_mx = torch.zeros((8, 512), dtype=torch.bfloat16, device=device)
    q_mx = blockscaled.query_from_call(x_bf16, w_mx, out=out_mx, activation_mode="a16")
    cfg_mx = BlockscaledConfig(
        mode="a16",
        tile_m=16,
        tile_n=16,
        tile_k=64,
        split_k=4,
        mma_warps=4,
        a16_backend="tc_gemv",
    )
    decl_mx = blockscaled.plan(q_mx, override=cfg_mx)
    jobs_mx = decl_mx._compile_jobs(cfg_mx, detected)
    assert jobs_mx
    for job in jobs_mx:
        comp_plan = describe_compilation(job)
        assert comp_plan.programs


def test_preparation_session_compile_workers_auto_dsmem(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """PreparationSession(compile_workers=1) compiles, validates live occupancy in _materialize(), and runs."""
    require_b12x()
    _enable_dsmem_env(monkeypatch)
    monkeypatch.delenv("B12X_AUTOTUNE_EFFORT", raising=False)

    from b12x.gemm import bf16_gemv, blockscaled
    from b12x.gemm.bf16_gemv import _tensor_core as bf16_tc
    from b12x.gemm.bf16_gemv._tuning import GemvConfig
    from b12x.gemm.blockscaled import _a16, _mxfp8_tc_gemv as mxfp8_tc
    from b12x.gemm.blockscaled._tuning import BlockscaledConfig
    from b12x.preparation import (
        PreparationSession,
        PreparedCall,
        session as session_module,
    )

    ordinal = torch.cuda.current_device()
    device = torch.device("cuda", ordinal)
    gen = torch.Generator(device="cpu").manual_seed(2026)

    m, k = 8, 2560
    x = (torch.randn((m, k), generator=gen, dtype=torch.bfloat16) * 0.25).to(device)

    # 1. bf16_gemv operand & plan
    n_bf16 = 336
    w_bf16 = (torch.randn((n_bf16, k), generator=gen, dtype=torch.bfloat16) * 0.125).to(
        device
    )
    out_bf16 = torch.empty((m, n_bf16), dtype=torch.bfloat16, device=device)
    q_bf16 = bf16_gemv.query_from_call(
        x,
        w_bf16,
        out=out_bf16,
    )
    cfg_bf16 = GemvConfig(backend="tc", split_k=4)
    plan_bf16 = bf16_gemv.plan(q_bf16, override=cfg_bf16)

    # 2. blockscaled MXFP8 TC-GEMV operand & plan
    n_mx = 512
    mx_vals = (torch.randn((n_mx, k), generator=gen) * 1.5).to(
        device=device, dtype=torch.float8_e4m3fn
    )
    mx_exp = torch.randint(
        122, 130, (n_mx, k // 32), generator=gen, dtype=torch.uint8
    ).to(device)
    w_mx = blockscaled.pack_weight(mx_vals, mx_exp)
    w_mx_f32 = (
        (
            mx_vals.float()
            * torch.exp2(mx_exp.float() - 127.0).repeat_interleave(32, dim=1)
        )
        .to(torch.bfloat16)
        .float()
    )
    out_mx = torch.empty((m, n_mx), dtype=torch.bfloat16, device=device)
    q_mx = blockscaled.query_from_call(x, w_mx, out=out_mx, activation_mode="a16")
    cfg_mx = BlockscaledConfig(
        mode="a16",
        tile_m=16,
        tile_n=16,
        tile_k=64,
        split_k=4,
        mma_warps=4,
        a16_backend="tc_gemv",
    )
    plan_mx = blockscaled.plan(q_mx, override=cfg_mx)
    packed_values, packed_scales, global_scale, _ = _a16._weight_parts(w_mx)

    expect_bf16_dsmem = bf16_tc.tc_gemv_auto_dsmem(ordinal, m, 4, n_bf16, k)
    expect_mx_dsmem = mxfp8_tc._mxfp8_tc_gemv_auto_dsmem(
        ordinal, n_mx, 4, 16, max_rows=m, warps=4, in_features=k, padded_k=k
    )
    if not (expect_bf16_dsmem or expect_mx_dsmem):
        pytest.skip("auto-DSMEM not selected on this SKU for test shapes")

    bf16_tc.compile_tc_projection.cache_clear()
    mxfp8_tc.compile_mxfp8_tc_gemv.cache_clear()
    monkeypatch.setattr(dsmem, "_CLUSTER_OCCUPANCY_CACHE", {})

    real_describe = session_module.describe_compilation
    described_jobs: list[str] = []

    def _spy_describe(job):
        described_jobs.append(job.factory)
        return real_describe(job)

    monkeypatch.setattr(session_module, "describe_compilation", _spy_describe)

    real_query = dsmem.query_cluster_occupancy
    observed_queries: list[tuple[int, int, bool]] = []

    def _spy_query(*args, **kwargs):
        assert not dsmem.planning()
        res = real_query(*args, **kwargs)
        observed_queries.append((res[0], res[1], dsmem._is_no_compile_phase()))
        return res

    monkeypatch.setattr(dsmem, "query_cluster_occupancy", _spy_query)

    with PreparationSession(device=device, autotune=True, compile_workers=1) as session:
        assert session.autotune is True
        session.prepare(
            (
                plan_bf16.request(
                    name="bf16_auto_dsmem",
                    prepare_call=lambda state: PreparedCall(
                        run=lambda: state.run(x, w_bf16, out=out_bf16)
                    ),
                ),
                plan_mx.request(
                    name="mxfp8_auto_dsmem",
                    prepare_call=lambda state: PreparedCall(
                        run=lambda: state.run(
                            x,
                            packed_values,
                            packed_scales,
                            global_scale,
                            out=out_mx,
                        )
                    ),
                ),
            )
        )
        # Live occupancy validation MUST have executed during _materialize() under no_compilation(),
        # after parent-process describe_compilation() and BEFORE first launch.
        assert len(described_jobs) >= 2
        expected_live_queries = int(expect_bf16_dsmem) + int(expect_mx_dsmem)
        assert len(observed_queries) >= expected_live_queries
        for pot, act, in_no_compile in observed_queries:
            assert in_no_compile is True
            assert pot >= 4 and act >= 1

        bf16_gemv.mm(x, w_bf16, out=out_bf16, plan=plan_bf16)
        blockscaled.mm(x, w_mx, out=out_mx, plan=plan_mx)
        torch.cuda.synchronize(device)

        # Numerical parity against FP32 references
        ref_bf16 = (x.float() @ w_bf16.float().T).to(torch.bfloat16)
        torch.testing.assert_close(out_bf16, ref_bf16, rtol=2e-2, atol=2e-2)
        ref_mx = (x.float() @ w_mx_f32.T).to(torch.bfloat16)
        torch.testing.assert_close(out_mx, ref_mx, rtol=2e-2, atol=2e-2)

        # Verify live CUfunction occupancy validation stays strictly enforced when NOT planning.
        mx_launcher = mxfp8_tc.compile_mxfp8_tc_gemv(ordinal, n_mx, k, k, m, 4, 4, 16)
        assert getattr(mx_launcher, "use_dsmem", False) is expect_mx_dsmem
        if expect_mx_dsmem:
            assert (
                validate_launcher_dsmem_cluster(
                    mx_launcher,
                    grid_x=n_mx // 16,
                    cluster_size=4,
                    threads_per_block=4 * 32,
                    dynamic_smem_bytes=dsmem.dsmem_partials_smem_bytes(4, m, 1),
                    require_single_wave=False,
                    ordinal=ordinal,
                )
                is True
            )
            assert (
                validate_launcher_dsmem_cluster(
                    mx_launcher,
                    grid_x=n_mx // 16,
                    cluster_size=4,
                    threads_per_block=4 * 32,
                    dynamic_smem_bytes=256 * 1024,
                    require_single_wave=False,
                    ordinal=ordinal,
                )
                is False
            )


def test_preparation_session_compile_workers_rejects_infeasible_dsmem_in_materialize(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Infeasible cluster occupancy MUST fail closed during _materialize() before first kernel launch."""
    require_b12x()
    _enable_dsmem_env(monkeypatch)
    monkeypatch.delenv("B12X_AUTOTUNE_EFFORT", raising=False)

    from b12x.gemm import bf16_gemv
    from b12x.gemm.bf16_gemv import _tensor_core as bf16_tc
    from b12x.gemm.bf16_gemv._tuning import GemvConfig
    from b12x.preparation import (
        PreparationSession,
        PreparedCall,
        session as session_module,
    )

    ordinal = torch.cuda.current_device()
    device = torch.device("cuda", ordinal)
    m, n, k = 8, 336, 2560
    if not bf16_tc.tc_gemv_auto_dsmem(ordinal, m, 4, n, k):
        pytest.skip(
            "auto-DSMEM not selected on this SKU for M=8, N=336, K=2560, split_k=4"
        )

    x = torch.zeros((m, k), dtype=torch.bfloat16, device=device)
    w = torch.zeros((n, k), dtype=torch.bfloat16, device=device)
    out = torch.zeros((m, n), dtype=torch.bfloat16, device=device)
    q = bf16_gemv.query_from_call(
        x,
        w,
        out=out,
    )
    cfg = GemvConfig(backend="tc", split_k=4)
    plan_obj = bf16_gemv.plan(q, override=cfg)

    bf16_tc.compile_tc_projection.cache_clear()
    monkeypatch.setattr(dsmem, "_CLUSTER_OCCUPANCY_CACHE", {})

    real_describe = session_module.describe_compilation
    described_jobs: list[str] = []

    def _spy_describe(job):
        described_jobs.append(job.factory)
        return real_describe(job)

    monkeypatch.setattr(session_module, "describe_compilation", _spy_describe)

    # Simulate an unlaunchable cluster (potential=2 < cluster_size=4) in parent materialize().
    reject_calls: list[bool] = []

    def _reject_query(*_a, **_kw):
        assert not dsmem.planning()
        reject_calls.append(dsmem._is_no_compile_phase())
        return (2, 0)

    monkeypatch.setattr(dsmem, "query_cluster_occupancy", _reject_query)

    with PreparationSession(device=device, autotune=True, compile_workers=1) as session:
        assert session.autotune is True
        with pytest.raises(
            RuntimeError, match="no-compilation phase|undeclared programs"
        ):
            session.prepare(
                (
                    plan_obj.request(
                        name="bf16_infeasible_dsmem",
                        prepare_call=lambda state: PreparedCall(
                            run=lambda: state.run(x, w, out=out)
                        ),
                    ),
                )
            )
    assert len(described_jobs) >= 1
    assert reject_calls and all(reject_calls)
    assert plan_obj.prepared is None
