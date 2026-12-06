# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Host-side contracts for prepared KDA convolution and recovery launches."""

import gc
from contextlib import nullcontext
from dataclasses import replace
from types import SimpleNamespace
import weakref

import pytest
import torch

from b12x.sequence.gdn_decode import _fused_verify as fused
from b12x.sequence.gdn_decode._preparation import _kda_strides
from b12x.sequence.gdn_decode._tuning import GdnQuery
from b12x.sequence.short_conv._tuning import ShortConvQuery


class _PlanToken:
    """Weak-referenceable identity for prepared metadata in host-only tests."""


@pytest.fixture
def prepared_states(monkeypatch):
    from b12x.preparation import types

    states = {}

    def require_prepared(plan, operation, *args):
        expected_operation, state = states[id(plan)]
        assert operation == expected_operation
        return state

    monkeypatch.setattr(types, "require_prepared", require_prepared)
    return states


def _attach_plan(target, prepared_states, *, query=None):
    operation, state = prepared_states[id(target.plan)]
    replacement = SimpleNamespace(**vars(state))
    replacement.query = replace(state.query) if query is None else query
    target.plan = _PlanToken()
    prepared_states[id(target.plan)] = operation, replacement


@pytest.fixture
def invocation(monkeypatch, prepared_states):
    # Compilation and pointer conversion are the CUDA boundary; validation runs
    # against real tensor metadata without launching a device program.
    tokens, heads, slots, window = 4, 1, 3, 4
    bf16 = lambda *shape: torch.empty(shape, dtype=torch.bfloat16)
    binding = SimpleNamespace(
        plan=_PlanToken(),
        mixed_qkv=bf16(tokens, 384),
        raw_g=bf16(tokens, heads, 128),
        raw_beta=bf16(tokens, heads),
        z=bf16(tokens, heads, 128),
        A_log=torch.zeros(heads),
        dt_bias=torch.zeros(heads, 128),
        norm_weight=bf16(128),
        recurrent_state=torch.zeros(slots, heads, 128, 128),
        query_start_loc=torch.tensor([0, tokens], dtype=torch.int32),
        num_accepted_tokens=torch.ones(1, dtype=torch.int32),
        state_indices=torch.ones((1, window), dtype=torch.int32),
        num_seqs=torch.ones(1, dtype=torch.int32),
        num_tokens=torch.tensor([tokens], dtype=torch.int32),
        output=bf16(tokens, heads, 128),
        correction_cache=torch.empty(slots, heads, window, 128),
        kg_cache=bf16(slots, heads, window, 256),
    )
    conv = SimpleNamespace(
        plan=_PlanToken(),
        x=bf16(tokens, 384),
        conv_weight=bf16(384, 4),
        query_start_loc=binding.query_start_loc,
        state_slot_ids=torch.ones(1, dtype=torch.int64),
        state_is_fresh=torch.zeros(1, dtype=torch.bool),
        num_accepted_tokens=binding.num_accepted_tokens,
        num_seqs=binding.num_seqs,
        num_tokens=binding.num_tokens,
        conv_state=bf16(slots, 384, 6),
        out=binding.mixed_qkv,
        conv_bias=None,
    )
    query = GdnQuery(
        gate_activation="sigmoid",
        qk_l2norm=True,
        state_dtype="float32",
        key_heads=heads,
        value_heads=heads,
        max_seqs=1,
        max_tokens=tokens,
        max_state_slots=slots,
        state_index_columns=window,
        null_state_index=0,
        recover_speculative_state=True,
        kda_strides=_kda_strides(
            binding.mixed_qkv,
            binding.raw_g,
            binding.raw_beta,
            binding.dt_bias,
            binding.recurrent_state,
            binding.output,
        ),
    )
    cq = ShortConvQuery(
        mode="decode",
        channels=384,
        kernel_size=4,
        dilation=1,
        max_tokens=tokens,
        max_seqs=1,
        max_state_slots=slots,
        max_speculative_tokens=3,
    )
    state = SimpleNamespace(query=query, layout=SimpleNamespace(recurrent_block_v=32))
    conv_state = SimpleNamespace(query=cq)
    prepared_states[id(binding.plan)] = "attention.gdn", state
    prepared_states[id(conv.plan)] = "sequence.short_conv", conv_state
    launches = []
    monkeypatch.setattr(
        fused,
        "b12x_compile",
        lambda *args, **kwargs: lambda *args: launches.append(args),
    )
    monkeypatch.setattr(fused, "_fake_pointer", lambda dtype: None)
    monkeypatch.setattr(fused, "_pointer", lambda tensor, dtype: tensor.data_ptr())
    monkeypatch.setattr(fused, "current_cuda_stream", lambda: None)
    monkeypatch.setattr(torch.cuda, "device", lambda device: nullcontext())
    return binding, conv, launches


def test_public_run_without_retained_examples_requires_dynamic_operands(invocation):
    binding, conv, launches = invocation
    prepared = fused.prepare_kda_fused_verify(binding, conv, retain_examples=False)
    assert prepared.binding is None and prepared.conv is None
    with pytest.raises(ValueError, match="run_dynamic"):
        fused.run_kda_fused_verify(prepared)
    prepared.run_dynamic(binding, conv, scale=128**-0.5, lower_bound=-5.0, eps=1e-6)
    assert len(launches) == 1


def test_public_dynamic_run_returns_caller_output(invocation):
    binding, conv, launches = invocation
    prepared = fused.prepare_kda_fused_verify(binding, conv, retain_examples=False)
    result = fused.run_kda_fused_verify(prepared, binding=binding, conv=conv)
    assert result is binding.output
    assert len(launches) == 1


@pytest.mark.parametrize("operand", ["binding", "conv"])
def test_public_dynamic_run_requires_both_operands(invocation, operand):
    binding, conv, launches = invocation
    prepared = fused.prepare_kda_fused_verify(binding, conv, retain_examples=False)
    with pytest.raises(ValueError, match="both"):
        fused.run_kda_fused_verify(
            prepared, **{operand: binding if operand == "binding" else conv}
        )
    assert not launches


def test_dynamic_preparation_releases_example_tensors_and_plans(invocation):
    binding, conv, _ = invocation
    references = [weakref.ref(tensor) for tensor in fused._operands(binding, conv)]
    references.extend((weakref.ref(binding.plan), weakref.ref(conv.plan)))
    prepared = fused.prepare_kda_fused_verify(binding, conv, retain_examples=False)
    # Clearing the fixture's namespaces exposes tensor or plan ownership retained
    # by the compiled binding's metadata and closures.
    binding.__dict__.clear()
    conv.__dict__.clear()
    gc.collect()
    assert prepared.binding is None and prepared.conv is None
    assert all(reference() is None for reference in references)


@pytest.mark.parametrize("bias_value", [0.0, 1.0])
def test_dynamic_convolution_rejects_bias(invocation, bias_value):
    binding, conv, launches = invocation
    prepared = fused.prepare_kda_fused_verify(binding, conv, retain_examples=False)
    conv.conv_bias = torch.full((384,), bias_value, dtype=torch.bfloat16)
    with pytest.raises(ValueError, match="bias"):
        fused.run_kda_fused_verify(prepared, binding=binding, conv=conv)
    assert not launches


def test_dynamic_attached_plan_rejects_different_null_state_policy(
    invocation, prepared_states
):
    binding, conv, launches = invocation
    prepared = fused.prepare_kda_fused_verify(binding, conv, retain_examples=False)
    query = prepared_states[id(binding.plan)][1].query
    binding.state_indices.zero_()
    _attach_plan(binding, prepared_states, query=replace(query, null_state_index=None))
    with pytest.raises(ValueError, match="semantics|null_state"):
        fused.run_kda_fused_verify(prepared, binding=binding, conv=conv)
    assert not launches


@pytest.mark.parametrize(
    "change",
    [
        {"kernel_size": 5},
        {"dilation": 2},
        {"round_before_silu": False},
        {"bias_dtype": "bfloat16"},
    ],
    ids=["kernel-size", "dilation", "rounding", "bias-contract"],
)
def test_dynamic_attached_plan_rejects_different_convolution_semantics(
    invocation, prepared_states, change
):
    binding, conv, launches = invocation
    prepared = fused.prepare_kda_fused_verify(binding, conv, retain_examples=False)
    query = prepared_states[id(conv.plan)][1].query
    _attach_plan(
        conv, prepared_states, query=replace(query, state_strides=None, **change)
    )
    with pytest.raises(ValueError, match="semantics|convolution|bias"):
        fused.run_kda_fused_verify(prepared, binding=binding, conv=conv)
    assert not launches


def test_dynamic_attached_plans_allow_equivalent_metadata(invocation, prepared_states):
    binding, conv, launches = invocation
    prepared = fused.prepare_kda_fused_verify(binding, conv, retain_examples=False)
    original_plans = binding.plan, conv.plan
    _attach_plan(binding, prepared_states)
    _attach_plan(conv, prepared_states)
    assert binding.plan is not original_plans[0]
    assert conv.plan is not original_plans[1]
    assert (
        fused.run_kda_fused_verify(prepared, binding=binding, conv=conv)
        is binding.output
    )
    assert len(launches) == 1


def test_dynamic_attached_plans_allow_capacity_and_tile_differences(
    invocation, prepared_states
):
    binding, conv, launches = invocation
    prepared = fused.prepare_kda_fused_verify(binding, conv, retain_examples=False)
    for target in (binding, conv):
        query = prepared_states[id(target.plan)][1].query
        _attach_plan(
            target,
            prepared_states,
            query=replace(query, max_tokens=8, max_seqs=2, max_state_slots=5),
        )
    prepared_states[id(binding.plan)][1].layout = SimpleNamespace(recurrent_block_v=16)
    assert (
        fused.run_kda_fused_verify(prepared, binding=binding, conv=conv)
        is binding.output
    )
    assert len(launches) == 1


@pytest.mark.parametrize("explicit_none", [False, True])
def test_dynamic_operands_allow_planless_namespaces(invocation, explicit_none):
    binding, conv, launches = invocation
    prepared = fused.prepare_kda_fused_verify(binding, conv, retain_examples=False)
    binding = SimpleNamespace(
        **{
            name: value
            for name, value in vars(binding).items()
            if name not in {"plan", "mixed_qkv"}
        }
    )
    conv = SimpleNamespace(
        **{
            name: value
            for name, value in vars(conv).items()
            if name not in {"plan", "conv_bias", "out"}
        }
    )
    if explicit_none:
        binding.plan = conv.plan = None
    assert (
        fused.run_kda_fused_verify(prepared, binding=binding, conv=conv)
        is binding.output
    )
    assert len(launches) == 1


@pytest.mark.parametrize("dynamic", [False, True])
@pytest.mark.parametrize(
    "option,value",
    [
        ("scale", float("inf")),
        ("scale", float("nan")),
        ("scale", 0.0),
        ("eps", float("inf")),
        ("eps", 0.0),
        ("lower_bound", float("-inf")),
        ("lower_bound", 0.0),
    ],
)
def test_launch_rejects_invalid_numerical_options(invocation, dynamic, option, value):
    binding, conv, launches = invocation
    prepared = fused.prepare_kda_fused_verify(
        binding, conv, retain_examples=not dynamic
    )
    options = dict(scale=128**-0.5, lower_bound=-5.0, eps=1e-6)
    options[option] = value
    with pytest.raises(ValueError):
        if dynamic:
            prepared.run_dynamic(binding, conv, **options)
        else:
            fused.run_kda_fused_verify(prepared, **options)
    assert not launches


@pytest.mark.parametrize("operand", ["raw_g", "output", "conv_weight", "x"])
def test_dynamic_operands_preserve_compiled_dtype(invocation, operand):
    binding, conv, launches = invocation
    prepared = fused.prepare_kda_fused_verify(binding, conv, retain_examples=False)
    target = conv if operand in ("conv_weight", "x") else binding
    setattr(target, operand, getattr(target, operand).float())
    with pytest.raises((TypeError, ValueError)):
        prepared.run_dynamic(binding, conv, scale=128**-0.5, lower_bound=-5.0, eps=1e-6)
    assert not launches


@pytest.mark.parametrize("operand", ["raw_g", "output", "x", "conv_state"])
def test_dynamic_operands_preserve_compiled_strides(invocation, operand):
    binding, conv, launches = invocation
    prepared = fused.prepare_kda_fused_verify(binding, conv, retain_examples=False)
    target = conv if operand in ("x", "conv_state") else binding
    tensor = getattr(target, operand)
    storage = torch.empty(
        (*tensor.shape[:-1], tensor.shape[-1] * 2), dtype=tensor.dtype
    )
    setattr(target, operand, storage[..., ::2])
    with pytest.raises((TypeError, ValueError)):
        prepared.run_dynamic(binding, conv, scale=128**-0.5, lower_bound=-5.0, eps=1e-6)
    assert not launches


def test_dynamic_operands_accept_runtime_strides(invocation):
    binding, conv, launches = invocation
    prepared = fused.prepare_kda_fused_verify(binding, conv, retain_examples=False)
    binding.raw_beta = torch.empty((4, 2), dtype=torch.bfloat16)[:, ::2]
    binding.z = torch.empty((4, 2, 128), dtype=torch.bfloat16)[:, :1]
    for target, name in (
        (binding, "recurrent_state"),
        (binding, "correction_cache"),
        (binding, "kg_cache"),
        (binding, "state_indices"),
        (conv, "conv_state"),
    ):
        tensor = getattr(target, name)
        storage = torch.empty(
            (tensor.shape[0] * 2, *tensor.shape[1:]), dtype=tensor.dtype
        )
        setattr(target, name, storage[::2])
    prepared.run_dynamic(binding, conv, scale=128**-0.5, lower_bound=-5.0, eps=1e-6)
    assert len(launches) == 1


def test_dynamic_output_cannot_alias_a_later_padded_convolution_slot(invocation):
    binding, conv, launches = invocation
    prepared = fused.prepare_kda_fused_verify(binding, conv, retain_examples=False)
    storage = torch.empty(3 * 4608, dtype=torch.bfloat16)
    conv.conv_state = storage.as_strided((3, 384, 6), (4608, 6, 1))
    binding.output = storage[9216:9728].view(4, 1, 128)
    with pytest.raises(ValueError, match="overlap"):
        fused.run_kda_fused_verify(prepared, binding=binding, conv=conv)
    assert not launches


@pytest.mark.parametrize("convolution_slots", [3, 5])
def test_disjoint_convolution_and_recurrent_fields_share_paged_storage(
    invocation, convolution_slots
):
    binding, conv, launches = invocation
    row_bytes = 4608 + 65536
    storage = torch.empty((convolution_slots, row_bytes), dtype=torch.uint8)
    conv.conv_state = (
        storage[:, :4608].view(torch.bfloat16).view(convolution_slots, 384, 6)
    )
    binding.recurrent_state = (
        storage[:3, 4608:].view(torch.float32).view(3, 1, 128, 128)
    )
    from b12x.preparation.types import require_prepared

    prepared_conv = require_prepared(conv.plan, "sequence.short_conv")
    prepared_conv.query = replace(
        prepared_conv.query, max_state_slots=convolution_slots
    )
    prepared = fused.prepare_kda_fused_verify(binding, conv, retain_examples=False)
    fused.run_kda_fused_verify(prepared, binding=binding, conv=conv)
    assert len(launches) == 1


@pytest.mark.parametrize("operand", ["conv_state", "correction_cache", "kg_cache"])
def test_dynamic_mutable_state_slots_must_not_overlap(invocation, operand):
    binding, conv, launches = invocation
    prepared = fused.prepare_kda_fused_verify(binding, conv, retain_examples=False)
    target = conv if operand == "conv_state" else binding
    tensor = getattr(target, operand)
    setattr(target, operand, tensor.as_strided(tensor.shape, (0, *tensor.stride()[1:])))
    with pytest.raises(ValueError):
        fused.run_kda_fused_verify(prepared, binding=binding, conv=conv)
    assert not launches


@pytest.mark.parametrize("operand", ["query_start_loc", "num_seqs", "num_tokens"])
def test_prepare_requires_shared_convolution_and_recovery_metadata(invocation, operand):
    binding, conv, launches = invocation
    setattr(conv, operand, getattr(conv, operand).clone())
    with pytest.raises(ValueError):
        fused.prepare_kda_fused_verify(binding, conv)
    assert not launches


@pytest.mark.parametrize("operand", ["raw_g", "output", "x"])
def test_prepare_rejects_strides_differing_from_the_selected_plans(
    invocation, monkeypatch, operand
):
    binding, conv, launches = invocation
    if operand == "x":
        conv.x = torch.empty((4, 768), dtype=torch.bfloat16)[:, :384]
    else:
        setattr(binding, operand, torch.empty((4, 2, 128), dtype=torch.bfloat16)[:, :1])

    def unexpected_compile(*args, **kwargs):
        pytest.fail("invalid preparation operands must be rejected before compilation")

    monkeypatch.setattr(fused, "b12x_compile", unexpected_compile)
    with pytest.raises(ValueError):
        fused.prepare_kda_fused_verify(binding, conv)
    assert not launches


@pytest.mark.parametrize(
    "operand,dtype",
    [
        ("A_log", torch.bfloat16),
        ("dt_bias", torch.bfloat16),
        ("state_indices", torch.int64),
    ],
)
def test_prepare_rejects_dtypes_differing_from_the_compile_key(
    invocation, monkeypatch, operand, dtype
):
    binding, conv, launches = invocation
    setattr(binding, operand, getattr(binding, operand).to(dtype))

    def unexpected_compile(*args, **kwargs):
        pytest.fail("pointer types must match the compile key before compilation")

    monkeypatch.setattr(fused, "b12x_compile", unexpected_compile)
    with pytest.raises((TypeError, ValueError)):
        fused.prepare_kda_fused_verify(binding, conv)
    assert not launches


def test_plan_scalar_gdn_fused_verify_contract():
    from b12x.sequence import short_conv
    from b12x.sequence.gdn_decode._tuning import GdnQuery

    kh, vh, window, tokens, seqs, slots, spec = 4, 12, 8, 8, 2, 4, 7
    channels = (2 * kh + vh) * 128
    conv_caps = short_conv.Caps(
        device=torch.device("cpu"),
        mode="decode",
        channels=channels,
        kernel_size=4,
        max_tokens=tokens,
        max_seqs=seqs,
        max_state_slots=slots,
        max_speculative_tokens=spec,
    )
    conv_state = torch.empty((slots, channels, 3 + spec), dtype=torch.bfloat16)
    conv_weight = torch.empty((channels, 4), dtype=torch.bfloat16)
    norm_weight = torch.empty((128,), dtype=torch.bfloat16)
    conv_plan = short_conv.plan(
        conv_caps,
        invocation=short_conv.invocation_from_tensors(
            x=torch.empty((tokens, channels), dtype=torch.bfloat16),
            conv_weight=conv_weight,
            query_start_loc=torch.zeros((seqs + 1,), dtype=torch.int32),
            state_slot_ids=torch.zeros((seqs,), dtype=torch.int64),
            state_is_fresh=torch.zeros((seqs,), dtype=torch.bool),
            num_accepted_tokens=torch.ones((seqs,), dtype=torch.int32),
            num_seqs=torch.zeros((1,), dtype=torch.int32),
            num_tokens=torch.zeros((1,), dtype=torch.int32),
            conv_state=conv_state,
            out=torch.empty((tokens, channels), dtype=torch.bfloat16),
        ),
    )
    query = GdnQuery(
        gate_activation="silu",
        qk_l2norm=True,
        state_dtype="float32",
        key_heads=kh,
        value_heads=vh,
        max_seqs=seqs,
        max_tokens=tokens,
        state_index_columns=window,
        max_state_slots=slots,
        null_state_index=0,
        a_log_dtype="float32",
        dt_bias_dtype="float32",
        norm_weight_dtype="bfloat16",
        state_indices_dtype="int64",
    )
    plan = fused.plan_kda_fused_verify(
        query,
        conv_plan,
        conv_weight=conv_weight,
        norm_weight=norm_weight,
        conv_state=conv_state,
        decay_mode="scalar_gdn",
        round_normalized=True,
        record_width=window,
    )
    assert plan.query.decay_mode == "scalar_gdn"
    assert plan.query.round_normalized is True
    assert plan.query.record_width == window
    specs = plan.scratch_specs()
    assert len(specs) == 1
    assert specs[0].name == "q_norm_scratch"
    assert specs[0].shape == (seqs, kh, window, 128)
    assert specs[0].dtype == torch.float32
    assert specs[0].device == torch.device("cpu")

    equal_channels = 3 * kh * 128
    equal_conv_state = torch.empty(
        (slots, equal_channels, 3 + spec), dtype=torch.bfloat16
    )
    equal_conv_weight = torch.empty((equal_channels, 4), dtype=torch.bfloat16)
    equal_conv_plan = short_conv.plan(
        short_conv.Caps(
            device=torch.device("cpu"),
            mode="decode",
            channels=equal_channels,
            kernel_size=4,
            max_tokens=tokens,
            max_seqs=seqs,
            max_state_slots=slots,
            max_speculative_tokens=spec,
        ),
        invocation=short_conv.invocation_from_tensors(
            x=torch.empty((tokens, equal_channels), dtype=torch.bfloat16),
            conv_weight=equal_conv_weight,
            query_start_loc=torch.zeros((seqs + 1,), dtype=torch.int32),
            state_slot_ids=torch.zeros((seqs,), dtype=torch.int64),
            state_is_fresh=torch.zeros((seqs,), dtype=torch.bool),
            num_accepted_tokens=torch.ones((seqs,), dtype=torch.int32),
            num_seqs=torch.zeros((1,), dtype=torch.int32),
            num_tokens=torch.zeros((1,), dtype=torch.int32),
            conv_state=equal_conv_state,
            out=torch.empty((tokens, equal_channels), dtype=torch.bfloat16),
        ),
    )
    equal_plan = fused.plan_kda_fused_verify(
        replace(query, value_heads=kh),
        equal_conv_plan,
        conv_weight=equal_conv_weight,
        norm_weight=norm_weight,
        conv_state=equal_conv_state,
        decay_mode="scalar_gdn",
        round_normalized=True,
        record_width=window,
    )
    assert equal_plan.scratch_specs() == ()

    with pytest.raises(ValueError, match="decay_mode"):
        fused.plan_kda_fused_verify(
            query,
            conv_plan,
            conv_weight=conv_weight,
            norm_weight=norm_weight,
            conv_state=conv_state,
            decay_mode="invalid",
        )
    with pytest.raises(ValueError, match="record_width"):
        fused.plan_kda_fused_verify(
            query,
            conv_plan,
            conv_weight=conv_weight,
            norm_weight=norm_weight,
            conv_state=conv_state,
            decay_mode="scalar_gdn",
            record_width=window - 1,
        )
    with pytest.raises(ValueError, match="matching request capacity"):
        fused.plan_kda_fused_verify(
            replace(query, max_seqs=seqs + 1),
            conv_plan,
            conv_weight=conv_weight,
            norm_weight=norm_weight,
            conv_state=conv_state,
            decay_mode="scalar_gdn",
            round_normalized=True,
            record_width=window,
        )


def test_parallel_scalar_gdn_requires_caller_q_norm_scratch_without_fallback(
    monkeypatch,
):
    kh, vh, window, tokens, seqs, slots, spec = 2, 6, 4, 8, 2, 4, 3
    channels = (2 * kh + vh) * 128
    bf16 = lambda *shape: torch.empty(shape, dtype=torch.bfloat16)
    query_start_loc = torch.tensor([0, 4, 8], dtype=torch.int32)
    num_accepted_tokens = torch.ones((seqs,), dtype=torch.int32)
    num_seqs = torch.tensor([seqs], dtype=torch.int32)
    num_tokens = torch.tensor([tokens], dtype=torch.int32)

    query = GdnQuery(
        gate_activation="silu",
        qk_l2norm=True,
        state_dtype="float32",
        key_heads=kh,
        value_heads=vh,
        max_seqs=seqs,
        max_tokens=tokens,
        state_index_columns=window,
        max_state_slots=slots,
        null_state_index=0,
        a_log_dtype="float32",
        dt_bias_dtype="float32",
        norm_weight_dtype="bfloat16",
        state_indices_dtype="int64",
    )
    cq = ShortConvQuery(
        mode="decode",
        channels=channels,
        kernel_size=4,
        dilation=1,
        max_tokens=tokens,
        max_seqs=seqs,
        max_state_slots=slots,
        max_speculative_tokens=spec,
    )
    binding = SimpleNamespace(
        query=query,
        a=bf16(tokens, vh),
        b=bf16(tokens, vh),
        A_log=torch.zeros((vh,), dtype=torch.float32),
        dt_bias=torch.zeros((vh,), dtype=torch.float32),
        recurrent_state=torch.zeros((slots, vh, 128, 128), dtype=torch.float32),
        query_start_loc=query_start_loc,
        num_accepted_tokens=num_accepted_tokens,
        state_indices=torch.ones((seqs, window), dtype=torch.int64),
        num_seqs=num_seqs,
        num_tokens=num_tokens,
        output=bf16(tokens, vh, 128),
        z=bf16(tokens, vh, 128),
        norm_weight=bf16(128),
        delta_cache=torch.empty((slots, vh, window, 128), dtype=torch.float32),
        keys_cache=torch.empty((slots, kh, window, 128), dtype=torch.float32),
        decay_cache=torch.empty((slots, vh, window), dtype=torch.float32),
    )
    conv = SimpleNamespace(
        query=cq,
        x=bf16(tokens, channels),
        conv_weight=bf16(channels, 4),
        state_slot_ids=torch.ones((seqs,), dtype=torch.int64),
        state_is_fresh=torch.zeros((seqs,), dtype=torch.bool),
        num_accepted_tokens=num_accepted_tokens,
        conv_state=bf16(slots, channels, 3 + spec),
        query_start_loc=query_start_loc,
        num_seqs=num_seqs,
        num_tokens=num_tokens,
    )

    qk_calls = []
    v_calls = []
    compiled = [
        lambda *args: qk_calls.append(args),
        lambda *args: v_calls.append(args),
    ]
    compile_iter = iter(compiled)
    monkeypatch.setattr(
        fused, "b12x_compile", lambda *args, **kwargs: next(compile_iter)
    )
    monkeypatch.setattr(fused, "_fake_pointer", lambda dtype: None)
    monkeypatch.setattr(fused, "_pointer", lambda tensor, dtype: tensor.data_ptr())
    monkeypatch.setattr(fused, "current_cuda_stream", lambda: None)
    monkeypatch.setattr(fused, "get_sm_version", lambda _ordinal: 120)
    monkeypatch.setattr(torch.cuda, "device", lambda _device: nullcontext())
    monkeypatch.setattr(torch.cuda, "current_device", lambda: 0)

    def _forbid_empty(*args, **kwargs):
        raise AssertionError(
            "prepare must not allocate a fallback q_norm_scratch tensor"
        )

    monkeypatch.setattr(torch, "empty", _forbid_empty)
    prepared = fused.prepare_kda_fused_verify(
        binding,
        conv,
        retain_examples=False,
        decay_mode="scalar_gdn",
        round_normalized=True,
    )
    monkeypatch.undo()
    assert not hasattr(prepared, "_q_norm_scratch")

    with pytest.raises(ValueError, match="q_norm_scratch"):
        prepared.run_dynamic(binding, conv, scale=128**-0.5, eps=1e-6)
    assert not qk_calls and not v_calls

    q_norm = torch.empty((seqs, kh, window, 128), dtype=torch.float32)
    binding.q_norm_scratch = q_norm
    monkeypatch.setattr(torch.cuda, "device", lambda _device: nullcontext())
    monkeypatch.setattr(fused, "current_cuda_stream", lambda: None)
    monkeypatch.setattr(fused, "_pointer", lambda tensor, dtype: tensor.data_ptr())
    prepared.run_dynamic(binding, conv, scale=128**-0.5, eps=1e-6)
    assert len(qk_calls) == 1 and len(v_calls) == 1
    assert qk_calls[0][9] == q_norm.data_ptr()
    assert v_calls[0][19] == q_norm.data_ptr()

    compile_iter = iter(
        [lambda *args: qk_calls.append(args), lambda *args: v_calls.append(args)]
    )
    monkeypatch.setattr(
        fused, "b12x_compile", lambda *args, **kwargs: next(compile_iter)
    )
    monkeypatch.setattr(fused, "_fake_pointer", lambda dtype: None)
    monkeypatch.setattr(fused, "get_sm_version", lambda _ordinal: 120)
    monkeypatch.setattr(torch.cuda, "current_device", lambda: 0)
    binding.q_norm_scratch = None
    with pytest.raises(ValueError, match="q_norm_scratch"):
        fused.prepare_kda_fused_verify(
            binding,
            conv,
            retain_examples=True,
            decay_mode="scalar_gdn",
            round_normalized=True,
        )
