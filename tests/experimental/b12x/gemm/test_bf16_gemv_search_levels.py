"""Host-only effort and backend legality contracts for BF16 projection search."""

from dataclasses import replace
from types import SimpleNamespace

import pytest

from b12x.gemm.bf16_gemv._tensor_core import TC_MAX_ROWS
from b12x.gemm.bf16_gemv._tuning import (
    _PREFILL_TK128_TILES,
    GemvConfig,
    GemvQuery,
    TUNING,
    _tc_split_k_candidates,
)
from b12x.preparation import DetectedDevice, DeviceIdentity


def query(**changes):
    return GemvQuery(
        source_dtype="bfloat16",
        weight_dtype="bfloat16",
        max_rows=256,
        in_features=5120,
        out_features=32,
        source_contiguous=True,
        source_aligned=True,
        weight_contiguous=True,
        weight_aligned=True,
        **changes,
    )


def choices(q):
    return {config for _, config in TUNING.choices(q, None)}


def test_effort_capture_and_selection_identity(monkeypatch):
    monkeypatch.setenv("B12X_AUTOTUNE_EFFORT", "default")
    low = query()
    monkeypatch.setenv("B12X_AUTOTUNE_EFFORT", "audit")
    high = query()
    assert low.autotune_effort == "default"
    assert high.autotune_effort == "audit"
    assert TUNING.encode_query(low) != TUNING.encode_query(high)
    assert TUNING.parameter_space(low, None).autotune_effort == "default"
    monkeypatch.setenv("B12X_AUTOTUNE_EFFORT", "invalid")
    with pytest.raises(ValueError):
        query()


@pytest.mark.parametrize("backend", ["simt", "mma", "prefill"])
def test_effort_does_not_change_compile_jobs(backend):
    from b12x.gemm.bf16_gemv._preparation import plan

    low = query(autotune_effort="off")
    maximum = replace(low, autotune_effort="audit")
    low_plan, maximum_plan = plan(low), plan(maximum)
    config = GemvConfig(backend=backend)
    device = SimpleNamespace(ordinal=0)
    assert TUNING.encode_query(low) != TUNING.encode_query(maximum)
    jobs = low_plan._compile_jobs(config, device)
    assert jobs == maximum_plan._compile_jobs(config, device)
    assert jobs[0].args[0]["autotune_effort"] == "default"


@pytest.mark.parametrize(
    "n,k", [(32, 5120), (384, 5120), (512, 5120), (1024, 5120), (17, 8)]
)
@pytest.mark.parametrize("rows", [1, 8, 256])
def test_nested_tiers_and_natural_heuristic_membership(n, k, rows):
    q = replace(query(), out_features=n, in_features=k, max_rows=rows)
    default = TUNING.default_config(q, None)
    previous = {default}
    for effort in ("off", "default", "audit"):
        active = replace(q, autotune_effort=effort)
        space = TUNING.parameter_space(active, None)
        assignment = TUNING.config_payload(default)
        space.validate(assignment)
        assert assignment in list(space.configurations())
        selected = choices(active)
        assert previous <= selected
        if effort == "off":
            assert selected == {default}
        previous = selected


def test_audit_restores_small_projection_backends_and_preserves_pins():
    q = query()
    for backend in ("mma", "prefill"):
        config = GemvConfig(backend=backend)
        TUNING.validate_config(q, config, None)
        assert config not in choices(q)
        pinned = TUNING.configure(q, device=None, override=config)
        assert pinned.default == pinned.pinned == config
        assert config in choices(replace(q, autotune_effort="audit"))


@pytest.mark.parametrize(
    "backend,changes",
    [
        ("mma", {"source_dtype": "float32"}),
        ("mma", {"weight_dtype": "float32"}),
        ("prefill", {"in_features": 513}),
        ("prefill", {"source_dtype": "float32"}),
        ("prefill", {"bias_dtype": "bfloat16"}),
        *[
            ("prefill", {name: False})
            for name in (
                "source_contiguous",
                "source_aligned",
                "weight_contiguous",
                "weight_aligned",
                "output_contiguous",
                "output_aligned",
            )
        ],
        ("tc", {"max_rows": TC_MAX_ROWS + 1}),
        ("tc", {"max_rows": 8, "in_features": 65}),
        ("tc", {"max_rows": 8, "source_dtype": "float32"}),
        ("tc", {"max_rows": 8, "weight_dtype": "float32"}),
        ("tc", {"max_rows": 8, "bias_dtype": "bfloat16"}),
        ("tc", {"max_rows": 8, "bias_dtype": "float32"}),
        *[
            ("tc", {"max_rows": 8, name: False})
            for name in (
                "source_contiguous",
                "source_aligned",
                "weight_contiguous",
                "weight_aligned",
            )
        ],
    ],
)
@pytest.mark.parametrize("output_dtype", ["bfloat16", "float32"])
def test_audit_keeps_backend_support_mandatory(backend, changes, output_dtype):
    q = replace(query(), autotune_effort="audit", output_dtype=output_dtype, **changes)
    config = GemvConfig(backend=backend)
    with pytest.raises(ValueError, match="ineligible"):
        TUNING.validate_config(q, config, None)
    assert config not in choices(q)


def test_tc_accepts_strided_unit_col_output():
    q = replace(
        query(),
        max_rows=8,
        out_features=320,
        in_features=10240,
        output_contiguous=False,
    )
    cfg = GemvConfig(backend="tc", split_k=4)
    TUNING.validate_config(q, cfg, None)
    assert cfg in choices(q)


@pytest.mark.parametrize("n", [240, 304, 368, 432, 496])
@pytest.mark.parametrize("rows", [1, 8])
def test_tensor_core_fp32_joins_existing_projection_candidates(n, rows):
    import torch

    q = replace(query(), max_rows=rows, in_features=4096, out_features=n)
    expected = {
        GemvConfig(backend="simt", rows_per_tile=tile, block_threads=threads)
        for tile in (1, 2, 4, 8)
        for threads in (128, 256)
    }
    for sk in _tc_split_k_candidates(q):
        expected.add(GemvConfig(backend="tc", split_k=sk))
    if n >= 256:
        expected.add(GemvConfig(backend="mma"))
    for output_dtype in ("bfloat16", "float32"):
        active = replace(q, output_dtype=output_dtype, autotune_effort="default")
        TUNING.validate_config(active, GemvConfig(backend="tc"), None)
        assert choices(active) == expected
        audit_expected = set(expected) | {
            GemvConfig(backend="mma"),
            GemvConfig(backend="prefill"),
        }
        if output_dtype == "bfloat16" or hasattr(torch.ops.aten.mm, "dtype_out"):
            audit_expected.add(GemvConfig(backend="torch"))
        assert choices(replace(active, autotune_effort="audit")) == audit_expected
        assert TUNING.default_config(active, None).backend == "simt"


def test_default_preserves_projection_defaults():
    q = query()
    assert TUNING.default_config(q, None).backend == "torch"
    # The prefill GEMM lost every race on the shapes it used to be chosen for.
    assert TUNING.default_config(replace(q, out_features=384), None).backend == "torch"
    assert TUNING.default_config(replace(q, max_rows=1), None) == GemvConfig(
        backend="simt", rows_per_tile=2
    )


@pytest.mark.parametrize("output_dtype", ["bfloat16", "float32"])
def test_tensor_core_projection_needs_no_workspace(output_dtype):
    from b12x.gemm.bf16_gemv._preparation import plan

    q = replace(query(output_dtype=output_dtype), max_rows=8)
    requirements = plan(q)._memory_requirements(
        GemvConfig(backend="tc"), SimpleNamespace(ordinal=0)
    )
    assert requirements.scratch_nbytes == 0
    assert not requirements.persistent


def test_sm121_wide_n_decode_defaults_to_256_simt_threads():
    gb10 = DeviceIdentity("nvidia", (12, 1), 48, "NVIDIA GB10")
    rtx = DeviceIdentity("nvidia", (12, 0), 188, "RTX PRO 6000 Blackwell")
    wide = replace(
        query(),
        max_rows=8,
        in_features=5120,
        out_features=32320,
        output_dtype="float32",
    )
    assert TUNING.default_config(wide, gb10) == GemvConfig(
        backend="simt", rows_per_tile=8, block_threads=256
    )
    assert TUNING.default_config(wide, rtx) == GemvConfig(
        backend="simt", rows_per_tile=8, block_threads=128
    )
    narrow = replace(wide, out_features=384)
    assert TUNING.default_config(narrow, gb10) == GemvConfig(
        backend="simt", rows_per_tile=4, block_threads=128
    )


def test_large_n_prefill_exposes_tk128_tiles_and_validates_prefill_tile():
    gb10 = DeviceIdentity("nvidia", (12, 1), 48, "NVIDIA GB10")
    q_prefill = replace(
        query(),
        max_rows=256,
        in_features=5120,
        out_features=32320,
        output_dtype="float32",
        autotune_effort="default",
    )
    prefill_choices = {
        cfg
        for cfg in {c for _, c in TUNING.choices(q_prefill, gb10)}
        if cfg.backend == "prefill"
    }
    assert prefill_choices == {
        GemvConfig(backend="prefill", prefill_tile=tile)
        for tile in _PREFILL_TK128_TILES
    }
    assert any(cfg.backend == "torch" for _, cfg in TUNING.choices(q_prefill, gb10))

    q_small_m = replace(q_prefill, max_rows=16)
    assert not any(
        cfg.backend == "prefill" for _, cfg in TUNING.choices(q_small_m, gb10)
    )

    for bad_backend in ("simt", "tc", "mma", "torch"):
        with pytest.raises(ValueError, match="prefill_tile"):
            TUNING.validate_config(
                q_prefill,
                GemvConfig(backend=bad_backend, prefill_tile=_PREFILL_TK128_TILES[0]),
                gb10,
            )
    with pytest.raises(ValueError, match="prefill_tile"):
        TUNING.validate_config(
            replace(q_prefill, in_features=5120 - 64),
            GemvConfig(backend="prefill", prefill_tile=_PREFILL_TK128_TILES[0]),
            gb10,
        )


def test_sm120_110sm_dram_bound_decode_split_k_floor_exempts_sk1_and_keeps_simt():
    pro5000 = DeviceIdentity("nvidia", (12, 0), 110, "RTX PRO 5000 Blackwell")
    pro6000 = DeviceIdentity("nvidia", (12, 0), 188, "RTX PRO 6000 Blackwell")
    gb10 = DeviceIdentity("nvidia", (12, 1), 48, "NVIDIA GB10")

    for n, k, expect_sk1 in ((336, 10240, False), (512, 2560, True), (1024, 512, True)):
        n_blocks = (n + 15) // 16
        for rows in (1, 3, 6, 8, 12, 16, 32):
            q = replace(
                query(),
                max_rows=rows,
                in_features=k,
                out_features=n,
                autotune_effort="default",
            )
            default = TUNING.default_config(q, pro5000)
            selected = {cfg for _, cfg in TUNING.choices(q, pro5000)}
            assert default in selected
            assert {
                cfg
                for _, cfg in TUNING.choices(replace(q, autotune_effort="off"), pro5000)
            } == {default}
            tc_selected = {cfg for cfg in selected if cfg.backend == "tc"}
            assert tc_selected
            assert any(cfg.split_k == 1 for cfg in tc_selected) is expect_sk1
            # All split_k > 1 TC candidates on 110-SM DRAM-bound shapes satisfy the 96-CTA floor
            # (or SM120 DSMEM-eligible sk in (2, 4) with >= 64 CTAs); split_k == 1 is exempt.
            assert all(
                cfg.split_k == 1
                or n_blocks * cfg.split_k >= 96
                or (cfg.split_k in (2, 4) and n_blocks * cfg.split_k >= 64)
                for cfg in tc_selected
            )
            # SIMT stays unpruned (beats split-K TC on shapes like 384x5120 M=6,8).
            assert any(cfg.backend == "simt" for cfg in selected)
            audit_selected = {
                cfg
                for _, cfg in TUNING.choices(
                    replace(q, autotune_effort="audit"), pro5000
                )
            }
            assert selected <= audit_selected
            gb10_selected = {cfg for _, cfg in TUNING.choices(q, gb10)}
            assert any(cfg.backend == "simt" for cfg in gb10_selected)

    # DetectedDevice and partial stubs without .sm_count work cleanly.
    detected = DetectedDevice(0, pro6000)
    stub = SimpleNamespace(compute_capability=(12, 0))
    q_det = replace(query(), max_rows=8, in_features=10240, out_features=336)
    assert TUNING.default_config(q_det, detected) == TUNING.default_config(
        q_det, pro6000
    )
    assert TUNING.default_config(q_det, stub) in {
        cfg for _, cfg in TUNING.choices(q_det, stub)
    }

    # High-SM wide-N default stays in choices for 9 <= max_rows <= 16.
    for n in (1536, 2048, 4096):
        q_wide = replace(query(), max_rows=12, in_features=2560, out_features=n)
        default = TUNING.default_config(q_wide, pro6000)
        assert default == GemvConfig(backend="tc", split_k=1)
        assert default in {cfg for _, cfg in TUNING.choices(q_wide, pro6000)}


def test_sm120_high_sm_dram_default_always_in_choices_on_edge_cases(monkeypatch):
    from b12x.gemm.bf16_gemv import _tuning as gemv_tuning

    pro5000 = DeviceIdentity("nvidia", (12, 0), 110, "RTX PRO 5000 Blackwell")
    pro6000 = DeviceIdentity("nvidia", (12, 0), 188, "RTX PRO 6000 Blackwell")

    # 1. Non-TC-eligible DRAM-bound shape (bias_dtype='bfloat16', K=5120, N=384/512, M=1..8)
    for dev in (pro5000, pro6000):
        for n in (384, 512):
            for rows in (1, 4, 5, 8):
                q = replace(
                    query(),
                    max_rows=rows,
                    in_features=5120,
                    out_features=n,
                    bias_dtype="bfloat16",
                    autotune_effort="default",
                )
                default = TUNING.default_config(q, dev)
                selected = {cfg for _, cfg in TUNING.choices(q, dev)}
                assert default in selected

    # 2. TC-eligible M=17..32 when torch backend is unavailable
    monkeypatch.setattr(gemv_tuning, "_torch_eligible", lambda _q: False)
    for dev in (pro5000, pro6000):
        for rows in (17, 24, 32):
            q = replace(
                query(),
                max_rows=rows,
                in_features=10240,
                out_features=336,
                output_dtype="float32",
                autotune_effort="default",
            )
            default = TUNING.default_config(q, dev)
            selected = {cfg for _, cfg in TUNING.choices(q, dev)}
            assert default.backend == "tc"
            assert default in selected


def test_consumer_pdl_and_epilogue_scaled_silu_validation_and_gating():
    pro5000 = DeviceIdentity("nvidia", (12, 0), 110, "RTX PRO 5000 Blackwell")
    q = replace(
        query(),
        max_rows=8,
        in_features=10240,
        out_features=336,
        consumer_pdl=True,
        epilogue_scaled_silu_cols=320,
        epilogue_scaled_silu_scale=0.25,
    )
    TUNING.validate_query(q, pro5000)
    backends = {
        cfg.backend
        for _, cfg in TUNING.choices(replace(q, autotune_effort="audit"), pro5000)
    }
    assert "tc" in backends
    assert "simt" in backends
    assert "torch" in backends
    assert "mma" not in backends
    assert "prefill" not in backends
    # DSMEM-eligible sk=4 (84 CTAs on 110 SMs) must be present in default choices.
    default_tc_sks = {
        cfg.split_k for _, cfg in TUNING.choices(q, pro5000) if cfg.backend == "tc"
    }
    assert 4 in default_tc_sks

    with pytest.raises(TypeError, match="consumer_pdl"):
        TUNING.validate_query(replace(q, consumer_pdl=1), pro5000)
    with pytest.raises(ValueError, match="epilogue_scaled_silu_cols"):
        TUNING.validate_query(replace(q, epilogue_scaled_silu_cols=-1), pro5000)
    with pytest.raises(ValueError, match="epilogue_scaled_silu_cols"):
        TUNING.validate_query(replace(q, epilogue_scaled_silu_cols=337), pro5000)
    with pytest.raises(ValueError, match="epilogue_scaled_silu_scale"):
        TUNING.validate_query(replace(q, epilogue_scaled_silu_scale=0.0), pro5000)
    with pytest.raises(TypeError, match="epilogue_scaled_silu_scale"):
        TUNING.validate_query(replace(q, epilogue_scaled_silu_scale=True), pro5000)
    with pytest.raises(ValueError, match="bfloat16 output"):
        TUNING.validate_query(replace(q, output_dtype="float32"), pro5000)
    with pytest.raises(ValueError, match="does not support bias"):
        TUNING.validate_query(replace(q, bias_dtype="bfloat16"), pro5000)

    # mixed_vector is excluded when epilogue_scaled_silu_cols > 0.
    q_mixed = replace(q, weight_dtype="float32")
    mixed_backends = {
        cfg.backend
        for _, cfg in TUNING.choices(replace(q_mixed, autotune_effort="audit"), pro5000)
    }
    assert "mixed_vector" not in mixed_backends
    with pytest.raises(ValueError, match="mixed vector"):
        TUNING.validate_config(q_mixed, GemvConfig(backend="mixed_vector"), pro5000)


def test_bf16_gemv_pdl_context_key_respects_query_default_and_env_override(monkeypatch):
    from b12x._lib.utils import pdl as pdl_utils
    from b12x.gemm.bf16_gemv import _preparation as gemv_prep

    monkeypatch.setattr(pdl_utils, "get_sm_version", lambda _dev: 120)
    monkeypatch.setattr(gemv_prep, "sm120_dsmem_context_key", lambda *_a, **_k: True)
    monkeypatch.delenv("B12X_BF16_GEMV_PDL", raising=False)
    monkeypatch.delenv("B12X_SM120_CONSUMER_PDL", raising=False)

    assert gemv_prep._bf16_gemv_pdl_key({"consumer_pdl": False}, {}, 0)[0] is False
    assert gemv_prep._bf16_gemv_pdl_key({"consumer_pdl": True}, {}, 0)[0] is True
    monkeypatch.setenv("B12X_BF16_GEMV_PDL", "0")
    assert gemv_prep._bf16_gemv_pdl_key({"consumer_pdl": True}, {}, 0)[0] is False
    monkeypatch.setenv("B12X_BF16_GEMV_PDL", "1")
    assert gemv_prep._bf16_gemv_pdl_key({"consumer_pdl": False}, {}, 0)[0] is True
