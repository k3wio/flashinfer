"""Tests for one-launch Qwen GDN fused verification and decode."""

from __future__ import annotations

import math

import pytest
import torch

from b12x._lib.gating import has_cutlass_dsl, has_triton
from b12x.preparation import PreparationSession, PreparedCall
from b12x.sequence import gdn_decode, short_conv
from b12x.sequence.gdn_decode import (
    is_qwen_fused_verify_supported,
    plan_qwen_fused_verify,
    qwen_gdn_fused_verify_out,
)
from b12x.testing.reference.helpers import require_b12x


def _require_qwen_fused_verify_gpu() -> torch.device:
    device = require_b12x()
    if not (has_cutlass_dsl() and has_triton()):
        pytest.skip("requires CuTeDSL and Triton")
    return device


def _reference_unfused(
    *,
    x: torch.Tensor,
    conv_weight: torch.Tensor,
    conv_slots: torch.Tensor,
    fresh: torch.Tensor,
    accepted: torch.Tensor,
    conv_state: torch.Tensor,
    a: torch.Tensor,
    b: torch.Tensor,
    z: torch.Tensor,
    a_log: torch.Tensor,
    dt_bias: torch.Tensor,
    norm_weight: torch.Tensor,
    recurrent_state: torch.Tensor,
    query_start_loc: torch.Tensor,
    state_indices: torch.Tensor,
    num_seqs: torch.Tensor,
    num_tokens: torch.Tensor,
    key_heads: int,
    value_heads: int,
    gate_activation: str,
    eps: float = 1e-6,
):
    device = x.device
    tokens = x.shape[0]
    channels = x.shape[1]
    seqs = query_start_loc.numel() - 1
    columns = state_indices.shape[1]
    spec = conv_state.shape[2] - 3
    ref_tokens = min(tokens, seqs * columns)
    assert int(num_tokens.item()) <= ref_tokens

    conv_state_ref = conv_state.clone()
    rec_state_ref = recurrent_state.clone()
    x_ref = x[:ref_tokens]
    a_ref = a[:ref_tokens]
    b_ref = b[:ref_tokens]
    z_ref = z[:ref_tokens]
    convolved = torch.empty((ref_tokens, channels), dtype=torch.bfloat16, device=device)

    conv_caps = short_conv.Caps(
        device=device,
        mode="decode",
        channels=channels,
        kernel_size=4,
        max_tokens=ref_tokens,
        max_seqs=seqs,
        max_state_slots=conv_state.shape[0],
        max_speculative_tokens=spec,
    )
    conv_args = dict(
        x=x_ref,
        conv_weight=conv_weight,
        query_start_loc=query_start_loc,
        state_slot_ids=conv_slots,
        state_is_fresh=fresh,
        num_accepted_tokens=accepted,
        num_seqs=num_seqs,
        num_tokens=num_tokens,
        conv_state=conv_state_ref,
        out=convolved,
    )
    conv_plan = short_conv.plan(
        conv_caps, invocation=short_conv.invocation_from_tensors(**conv_args)
    )

    conv_orig = conv_state.clone()
    rec_orig = recurrent_state.clone()

    if value_heads == 3 * key_heads:
        output_active = torch.full(
            (ref_tokens, value_heads, 128),
            float("nan"),
            dtype=torch.bfloat16,
            device=device,
        )
        gdn_caps = gdn_decode.Caps(
            device=device,
            max_tokens=ref_tokens,
            max_seqs=seqs,
            max_state_slots=recurrent_state.shape[0],
            key_heads=key_heads,
            value_heads=value_heads,
            state_index_columns=columns,
            state_dtype=torch.float32,
            gate_activation=gate_activation,
            null_state_index=0,
        )
        gdn_args = dict(
            mixed_qkv=convolved,
            a=a_ref,
            b=b_ref,
            z=z_ref,
            A_log=a_log,
            dt_bias=dt_bias,
            norm_weight=norm_weight,
            recurrent_state=rec_state_ref,
            query_start_loc=query_start_loc,
            num_accepted_tokens=torch.ones_like(accepted),
            state_indices=state_indices,
            num_seqs=num_seqs,
            num_tokens=num_tokens,
            output=output_active,
        )
        gdn_plan = gdn_decode.plan(
            gdn_caps,
            invocation=gdn_decode.invocation_from_tensors(gdn_caps, **gdn_args),
        )

        def restore():
            conv_state_ref.copy_(conv_orig)
            rec_state_ref.copy_(rec_orig)
            output_active.fill_(float("nan"))

        def prep_conv(state):
            scratch = tuple(
                torch.empty(spec.shape, dtype=spec.dtype, device=spec.device)
                for spec in conv_plan.scratch_specs()
            )
            bound = state.bind(scratch=scratch, plan=conv_plan, **conv_args)
            return PreparedCall(run=lambda: state.run(bound), restore=restore)

        def prep_gdn(state):
            (spec,) = state.layout.scratch_specs()
            scratch = torch.empty(spec.shape, dtype=spec.dtype, device=spec.device)
            bound = state.bind(scratch=scratch, **gdn_args)
            return PreparedCall(run=lambda: state.run(bound, eps=eps), restore=restore)

        with PreparationSession(
            device=device, autotune=False, compile_workers=0
        ) as session:
            session.prepare(
                (
                    conv_plan.request(name="conv", prepare_call=prep_conv),
                    gdn_plan.request(name="gdn", prepare_call=prep_gdn),
                )
            )
        restore()
        conv_scratch = tuple(
            torch.empty(spec.shape, dtype=spec.dtype, device=spec.device)
            for spec in conv_plan.scratch_specs()
        )
        short_conv.run(short_conv.bind(conv_plan, scratch=conv_scratch, **conv_args))
        (gdn_spec,) = gdn_plan.scratch_specs()
        gdn_scratch = torch.empty(
            gdn_spec.shape, dtype=gdn_spec.dtype, device=gdn_spec.device
        )
        gdn_decode.run(
            gdn_decode.bind(gdn_plan, scratch=gdn_scratch, **gdn_args),
            eps=eps,
        )
    else:

        def restore_conv():
            conv_state_ref.copy_(conv_orig)

        def prep_conv(state):
            scratch = tuple(
                torch.empty(spec.shape, dtype=spec.dtype, device=spec.device)
                for spec in conv_plan.scratch_specs()
            )
            bound = state.bind(scratch=scratch, plan=conv_plan, **conv_args)
            return PreparedCall(run=lambda: state.run(bound), restore=restore_conv)

        with PreparationSession(
            device=device, autotune=False, compile_workers=0
        ) as session:
            session.prepare((conv_plan.request(name="conv", prepare_call=prep_conv),))
        restore_conv()
        conv_scratch = tuple(
            torch.empty(spec.shape, dtype=spec.dtype, device=spec.device)
            for spec in conv_plan.scratch_specs()
        )
        short_conv.run(short_conv.bind(conv_plan, scratch=conv_scratch, **conv_args))
        output_active = gdn_decode.reference.decode(
            convolved,
            a_ref,
            b_ref,
            z_ref,
            a_log,
            dt_bias,
            norm_weight,
            rec_state_ref,
            query_start_loc,
            torch.ones_like(accepted),
            state_indices,
            num_seqs,
            num_tokens,
            key_heads=key_heads,
            value_heads=value_heads,
            gate_activation=gate_activation,
            eps=eps,
            null_state_index=0,
        )

    output_ref = torch.zeros(
        (tokens, value_heads, 128), dtype=torch.bfloat16, device=device
    )
    output_ref[:ref_tokens] = output_active
    return output_ref, conv_state_ref, rec_state_ref


def _replay_records(
    initial_state: torch.Tensor,
    delta: torch.Tensor,
    keys: torch.Tensor,
    decay: torch.Tensor,
    *,
    request: int,
    slot: int,
    accepted_count: int,
    key_heads: int,
    value_heads: int,
) -> torch.Tensor:
    state = initial_state[slot].clone()
    group = value_heads // key_heads
    for pos in range(accepted_count):
        for vh in range(value_heads):
            kh = vh // group
            state[vh] = state[vh] * decay[request, vh, pos]
            state[vh] = state[vh] + (
                delta[request, vh, pos, :, None] * keys[request, kh, pos, None, :]
            )
    return state


def _make_case(
    *,
    lengths: tuple[int, ...],
    window: int,
    max_spec: int,
    key_heads: int,
    value_heads: int,
    norm_dtype: torch.dtype,
    packed_strided: bool = True,
    token_padding: int = 3,
    fresh_flags: tuple[bool, ...] | None = None,
    accepted_prev: tuple[int, ...] | None = None,
    null_requests: tuple[int, ...] = (),
    neg_conv_requests: tuple[int, ...] = (),
    seed: int = 123,
):
    device = torch.device("cuda")
    gen = torch.Generator(device=device).manual_seed(seed)
    seqs = len(lengths)
    live_tokens = sum(lengths)
    token_cap = live_tokens + token_padding
    channels = (2 * key_heads + value_heads) * 128
    v_width = value_heads * 128
    slots = 1 + seqs * window

    if packed_strided:
        # Realistic packed QKV + Z + B/A projection stride.
        full_width = channels + v_width + 2 * value_heads
        packed = (
            torch.randn((token_cap, full_width), generator=gen, device=device) * 0.5
        ).bfloat16()
        x = packed[:, :channels]
        z = packed[:, channels : channels + v_width].view(token_cap, value_heads, 128)
        ba = packed[:, channels + v_width :]
        b, a = ba[:, :value_heads], ba[:, value_heads:]
    else:
        x = (
            torch.randn((token_cap, channels), generator=gen, device=device) * 0.5
        ).bfloat16()
        z = (
            torch.randn((token_cap, value_heads, 128), generator=gen, device=device)
            * 0.5
        ).bfloat16()
        a = (
            torch.randn((token_cap, value_heads), generator=gen, device=device) * 0.5
        ).bfloat16()
        b = (
            torch.randn((token_cap, value_heads), generator=gen, device=device) * 0.5
        ).bfloat16()

    conv_weight = (
        torch.randn((channels, 4), generator=gen, device=device) * 0.25
    ).bfloat16()
    conv_state = (
        torch.randn((slots, channels, 3 + max_spec), generator=gen, device=device) * 0.5
    ).bfloat16()
    a_log = torch.rand(value_heads, generator=gen, device=device) * 0.5
    dt_bias = torch.randn(value_heads, generator=gen, device=device) * 0.1
    norm_weight = (1.0 + 0.2 * torch.randn(128, generator=gen, device=device)).to(
        norm_dtype
    )
    recurrent_state = (
        torch.randn((slots, value_heads, 128, 128), generator=gen, device=device) * 0.05
    )
    recurrent_state[0].zero_()

    starts_list = [0]
    for length in lengths:
        starts_list.append(starts_list[-1] + length)
    query_start_loc = torch.tensor(starts_list, dtype=torch.int32, device=device)
    conv_slots = torch.tensor(
        [-1 if r in neg_conv_requests else (1 + r) for r in range(seqs)],
        dtype=torch.int64,
        device=device,
    )
    fresh = torch.tensor(
        [False] * seqs if fresh_flags is None else list(fresh_flags),
        dtype=torch.bool,
        device=device,
    )
    accepted = torch.tensor(
        [1] * seqs if accepted_prev is None else list(accepted_prev),
        dtype=torch.int32,
        device=device,
    )
    model_slots = torch.tensor(
        [
            0 if (r in null_requests or lengths[r] == 0) else (1 + r * window)
            for r in range(seqs)
        ],
        dtype=torch.int64,
        device=device,
    )
    state_indices = torch.where(
        model_slots[:, None] > 0,
        model_slots[:, None] + torch.arange(window, device=device)[None, :],
        0,
    )
    num_seqs = torch.tensor([seqs], dtype=torch.int32, device=device)
    num_tokens = torch.tensor([live_tokens], dtype=torch.int32, device=device)
    return dict(
        x=x,
        conv_weight=conv_weight,
        conv_slots=conv_slots,
        fresh=fresh,
        accepted=accepted,
        conv_state=conv_state,
        a=a,
        b=b,
        z=z,
        a_log=a_log,
        dt_bias=dt_bias,
        norm_weight=norm_weight,
        recurrent_state=recurrent_state,
        query_start_loc=query_start_loc,
        state_indices=state_indices,
        num_seqs=num_seqs,
        num_tokens=num_tokens,
        model_slots=model_slots,
        lengths=lengths,
        live_tokens=live_tokens,
        token_cap=token_cap,
    )


@pytest.mark.parametrize("block_v", [64, 128])
@pytest.mark.parametrize(
    ("key_heads", "value_heads", "gate_activation", "norm_dtype"),
    [
        (8, 24, "sigmoid", torch.bfloat16),
        (8, 24, "silu", torch.float32),
        (16, 48, "sigmoid", torch.float32),
        (4, 12, "silu", torch.bfloat16),
        (8, 16, "sigmoid", torch.bfloat16),
        (8, 8, "sigmoid", torch.float32),
    ],
)
def test_qwen_fused_verify_recorded_parity(
    block_v, key_heads, value_heads, gate_activation, norm_dtype
):
    _require_qwen_fused_verify_gpu()
    window = 8
    max_spec = 7
    record_width = 16
    lengths = (8, 5, 0, 6)
    case = _make_case(
        lengths=lengths,
        window=window,
        max_spec=max_spec,
        key_heads=key_heads,
        value_heads=value_heads,
        norm_dtype=norm_dtype,
        fresh_flags=(False, True, False, False),
        accepted_prev=(4, 1, 1, 7),
        null_requests=(2,),
        neg_conv_requests=(3,),
        seed=100 + block_v + key_heads + value_heads,
    )
    output_ref, conv_ref, rec_ref = _reference_unfused(
        x=case["x"],
        conv_weight=case["conv_weight"],
        conv_slots=case["conv_slots"],
        fresh=case["fresh"],
        accepted=case["accepted"],
        conv_state=case["conv_state"],
        a=case["a"],
        b=case["b"],
        z=case["z"],
        a_log=case["a_log"],
        dt_bias=case["dt_bias"],
        norm_weight=case["norm_weight"],
        recurrent_state=case["recurrent_state"],
        query_start_loc=case["query_start_loc"],
        state_indices=case["state_indices"],
        num_seqs=case["num_seqs"],
        num_tokens=case["num_tokens"],
        key_heads=key_heads,
        value_heads=value_heads,
        gate_activation=gate_activation,
    )

    device = case["x"].device
    conv_state = case["conv_state"].clone()
    rec_state = case["recurrent_state"].clone()
    output = torch.full_like(output_ref, float("nan"))
    delta = torch.full(
        (len(lengths), value_heads, record_width, 128),
        float("nan"),
        dtype=torch.float32,
        device=device,
    )
    keys = torch.full(
        (len(lengths), key_heads, record_width, 128),
        float("nan"),
        dtype=torch.float32,
        device=device,
    )
    decay = torch.full(
        (len(lengths), value_heads, record_width),
        float("nan"),
        dtype=torch.float32,
        device=device,
    )

    plan = plan_qwen_fused_verify(
        device=device,
        key_heads=key_heads,
        value_heads=value_heads,
        window=window,
        max_speculative_tokens=max_spec,
        conv_state=conv_state,
        conv_weight=case["conv_weight"],
        norm_weight=case["norm_weight"],
        a_log=case["a_log"],
        dt_bias=case["dt_bias"],
        state_indices=case["state_indices"],
        conv_slots=case["conv_slots"],
        in_place=False,
        gate_activation=gate_activation,
        null_state_index=0,
        block_v=block_v,
    )
    with PreparationSession(
        device=device, autotune=False, compile_workers=0
    ) as session:
        session.prepare(
            (
                plan.request(
                    name="qwen_fused",
                    prepare_call=lambda _s: PreparedCall(run=lambda: None),
                ),
            )
        )

    qwen_gdn_fused_verify_out(
        case["x"],
        case["conv_weight"],
        case["conv_slots"],
        case["fresh"],
        case["accepted"],
        conv_state,
        case["a"],
        case["b"],
        case["a_log"],
        case["dt_bias"],
        rec_state,
        case["query_start_loc"],
        case["state_indices"],
        case["num_seqs"],
        case["num_tokens"],
        output,
        case["z"],
        case["norm_weight"],
        1e-6,
        1.0 / math.sqrt(128.0),
        plan.handle,
        delta=delta,
        keys=keys,
        decay=decay,
    )
    torch.cuda.synchronize()

    # Convolution state is bit-exact; committed recurrent state is untouched.
    assert torch.equal(conv_state, conv_ref)
    assert torch.equal(rec_state, case["recurrent_state"])
    # Inactive token tail is zeroed.
    assert torch.equal(
        output[case["live_tokens"] :], torch.zeros_like(output[case["live_tokens"] :])
    )
    # Active token output matches unfused path closely (>99% bit-exact BF16).
    torch.testing.assert_close(
        output[: case["live_tokens"]],
        output_ref[: case["live_tokens"]],
        rtol=2**-6,
        atol=2e-2,
    )
    assert (
        output[: case["live_tokens"]] == output_ref[: case["live_tokens"]]
    ).float().mean() > 0.99

    # Poisoned record tail past each request's length remains untouched.
    for r, length in enumerate(lengths):
        slot = int(case["model_slots"][r])
        if slot == 0:
            assert torch.isnan(delta[r]).all()
            assert torch.isnan(keys[r]).all()
            assert torch.isnan(decay[r]).all()
            continue
        assert torch.isnan(delta[r, :, length:, :]).all()
        assert torch.isnan(keys[r, :, length:, :]).all()
        assert torch.isnan(decay[r, :, length:]).all()
        for acc in range(1, length + 1):
            replayed = _replay_records(
                case["recurrent_state"],
                delta,
                keys,
                decay,
                request=r,
                slot=slot,
                accepted_count=acc,
                key_heads=key_heads,
                value_heads=value_heads,
            )
            torch.testing.assert_close(
                replayed, rec_ref[slot + acc - 1], rtol=1e-5, atol=1e-6
            )


@pytest.mark.parametrize("batch_size", [1, 4, 8])
@pytest.mark.parametrize("window", [1, 4, 8])
def test_qwen_fused_verify_batch_window_matrix(batch_size, window):
    """Auto block_v selection and numerical parity across B in {1, 4, 8} and W in {1, 4, 8}."""
    _require_qwen_fused_verify_gpu()
    key_heads, value_heads = 8, 24
    in_place = window == 1
    max_spec = 0 if window == 1 else 7
    lengths = tuple(
        window if (r % 3 != 2 or window == 1) else max(1, window - 1)
        for r in range(batch_size)
    )
    case = _make_case(
        lengths=lengths,
        window=window,
        max_spec=max_spec,
        key_heads=key_heads,
        value_heads=value_heads,
        norm_dtype=torch.bfloat16,
        token_padding=2,
        seed=500 + batch_size * 31 + window,
    )
    output_ref, conv_ref, rec_ref = _reference_unfused(
        x=case["x"],
        conv_weight=case["conv_weight"],
        conv_slots=case["conv_slots"],
        fresh=case["fresh"],
        accepted=case["accepted"],
        conv_state=case["conv_state"],
        a=case["a"],
        b=case["b"],
        z=case["z"],
        a_log=case["a_log"],
        dt_bias=case["dt_bias"],
        norm_weight=case["norm_weight"],
        recurrent_state=case["recurrent_state"],
        query_start_loc=case["query_start_loc"],
        state_indices=case["state_indices"],
        num_seqs=case["num_seqs"],
        num_tokens=case["num_tokens"],
        key_heads=key_heads,
        value_heads=value_heads,
        gate_activation="sigmoid",
    )

    device = case["x"].device
    conv_state = case["conv_state"].clone()
    rec_state = case["recurrent_state"].clone()
    output = torch.full_like(output_ref, float("nan"))
    delta = (
        None
        if in_place
        else torch.full(
            (batch_size, value_heads, window, 128),
            float("nan"),
            dtype=torch.float32,
            device=device,
        )
    )
    keys = (
        None
        if in_place
        else torch.full(
            (batch_size, key_heads, window, 128),
            float("nan"),
            dtype=torch.float32,
            device=device,
        )
    )
    decay = (
        None
        if in_place
        else torch.full(
            (batch_size, value_heads, window),
            float("nan"),
            dtype=torch.float32,
            device=device,
        )
    )

    plan = plan_qwen_fused_verify(
        device=device,
        key_heads=key_heads,
        value_heads=value_heads,
        window=window,
        max_speculative_tokens=max_spec,
        conv_state=conv_state,
        conv_weight=case["conv_weight"],
        norm_weight=case["norm_weight"],
        a_log=case["a_log"],
        dt_bias=case["dt_bias"],
        state_indices=case["state_indices"],
        conv_slots=case["conv_slots"],
        in_place=in_place,
        gate_activation="sigmoid",
        null_state_index=0,
        block_v=None,
    )
    expected_block_v = 64 if batch_size * value_heads < 96 else 128
    assert plan.query.block_v == expected_block_v
    with PreparationSession(
        device=device, autotune=False, compile_workers=0
    ) as session:
        session.prepare(
            (
                plan.request(
                    name=f"qwen_matrix_b{batch_size}_w{window}",
                    prepare_call=lambda _s: PreparedCall(run=lambda: None),
                ),
            )
        )

    qwen_gdn_fused_verify_out(
        case["x"],
        case["conv_weight"],
        case["conv_slots"],
        case["fresh"],
        case["accepted"],
        conv_state,
        case["a"],
        case["b"],
        case["a_log"],
        case["dt_bias"],
        rec_state,
        case["query_start_loc"],
        case["state_indices"],
        case["num_seqs"],
        case["num_tokens"],
        output,
        case["z"],
        case["norm_weight"],
        1e-6,
        1.0 / math.sqrt(128.0),
        plan.handle,
        delta=delta,
        keys=keys,
        decay=decay,
    )
    torch.cuda.synchronize()
    assert torch.equal(conv_state, conv_ref)
    assert torch.equal(
        output[case["live_tokens"] :], torch.zeros_like(output[case["live_tokens"] :])
    )
    torch.testing.assert_close(
        output[: case["live_tokens"]],
        output_ref[: case["live_tokens"]],
        rtol=2**-6,
        atol=2e-2,
    )
    if in_place:
        for r, length in enumerate(lengths):
            slot = int(case["model_slots"][r])
            torch.testing.assert_close(
                rec_state[slot], rec_ref[slot + length - 1], rtol=1e-5, atol=1e-6
            )
    else:
        assert torch.equal(rec_state, case["recurrent_state"])
        for r, length in enumerate(lengths):
            slot = int(case["model_slots"][r])
            replayed = _replay_records(
                case["recurrent_state"],
                delta,
                keys,
                decay,
                request=r,
                slot=slot,
                accepted_count=length,
                key_heads=key_heads,
                value_heads=value_heads,
            )
            torch.testing.assert_close(
                replayed, rec_ref[slot + length - 1], rtol=1e-5, atol=1e-6
            )


@pytest.mark.parametrize("block_v", [64, 128])
@pytest.mark.parametrize(("window", "max_spec"), [(1, 0), (1, 7), (4, 7)])
def test_qwen_fused_decode_inplace_parity(block_v, window, max_spec):
    _require_qwen_fused_verify_gpu()
    key_heads, value_heads = 8, 24
    lengths = (window, 0, max(1, window - 1), window)
    case = _make_case(
        lengths=lengths,
        window=window,
        max_spec=max_spec,
        key_heads=key_heads,
        value_heads=value_heads,
        norm_dtype=torch.float32,
        token_padding=1 if window == 1 else 3,
        fresh_flags=(False, False, True, False),
        accepted_prev=(1, 1, 1, max(1, max_spec)),
        null_requests=(1,),
        seed=300 + block_v + window * 10 + max_spec,
    )
    output_ref, conv_ref, rec_ref = _reference_unfused(
        x=case["x"],
        conv_weight=case["conv_weight"],
        conv_slots=case["conv_slots"],
        fresh=case["fresh"],
        accepted=case["accepted"],
        conv_state=case["conv_state"],
        a=case["a"],
        b=case["b"],
        z=case["z"],
        a_log=case["a_log"],
        dt_bias=case["dt_bias"],
        norm_weight=case["norm_weight"],
        recurrent_state=case["recurrent_state"],
        query_start_loc=case["query_start_loc"],
        state_indices=case["state_indices"],
        num_seqs=case["num_seqs"],
        num_tokens=case["num_tokens"],
        key_heads=key_heads,
        value_heads=value_heads,
        gate_activation="sigmoid",
    )

    device = case["x"].device
    conv_state = case["conv_state"].clone()
    rec_state = case["recurrent_state"].clone()
    output = torch.full_like(output_ref, float("nan"))
    plan = plan_qwen_fused_verify(
        device=device,
        key_heads=key_heads,
        value_heads=value_heads,
        window=window,
        max_speculative_tokens=max_spec,
        conv_state=conv_state,
        conv_weight=case["conv_weight"],
        norm_weight=case["norm_weight"],
        a_log=case["a_log"],
        dt_bias=case["dt_bias"],
        state_indices=case["state_indices"],
        conv_slots=case["conv_slots"],
        in_place=True,
        gate_activation="sigmoid",
        null_state_index=0,
        block_v=block_v,
    )
    with PreparationSession(
        device=device, autotune=False, compile_workers=0
    ) as session:
        session.prepare(
            (
                plan.request(
                    name="qwen_fused_inplace",
                    prepare_call=lambda _s: PreparedCall(run=lambda: None),
                ),
            )
        )

    qwen_gdn_fused_verify_out(
        case["x"],
        case["conv_weight"],
        case["conv_slots"],
        case["fresh"],
        case["accepted"],
        conv_state,
        case["a"],
        case["b"],
        case["a_log"],
        case["dt_bias"],
        rec_state,
        case["query_start_loc"],
        case["state_indices"],
        case["num_seqs"],
        case["num_tokens"],
        output,
        case["z"],
        case["norm_weight"],
        1e-6,
        1.0 / math.sqrt(128.0),
        plan.handle,
    )
    torch.cuda.synchronize()

    assert torch.equal(conv_state, conv_ref)
    assert torch.equal(
        output[case["live_tokens"] :], torch.zeros_like(output[case["live_tokens"] :])
    )
    torch.testing.assert_close(
        output[: case["live_tokens"]],
        output_ref[: case["live_tokens"]],
        rtol=2**-6,
        atol=2e-2,
    )
    assert (
        output[: case["live_tokens"]] == output_ref[: case["live_tokens"]]
    ).float().mean() > 0.99

    live_slots = {}
    for r, length in enumerate(lengths):
        slot = int(case["model_slots"][r])
        if slot > 0 and length > 0:
            live_slots[slot] = slot + length - 1
    for slot in range(rec_state.shape[0]):
        if slot in live_slots:
            torch.testing.assert_close(
                rec_state[slot], rec_ref[live_slots[slot]], rtol=1e-5, atol=1e-6
            )
        else:
            assert torch.equal(rec_state[slot], case["recurrent_state"][slot])


@pytest.mark.parametrize("in_place", [False, True])
def test_qwen_fused_verify_cuda_graph_capture_and_replay(in_place):
    """Capture CUDA graph, run 2x mutated non-empty replays + empty-batch replay with 0 steady-state allocs."""
    _require_qwen_fused_verify_gpu()
    key_heads, value_heads = 8, 24
    window, max_spec = (1, 0) if in_place else (8, 7)
    lengths = (1, 1, 1, 1) if in_place else (8, 4, 6, 3)
    case = _make_case(
        lengths=lengths,
        window=window,
        max_spec=max_spec,
        key_heads=key_heads,
        value_heads=value_heads,
        norm_dtype=torch.bfloat16,
        packed_strided=False,
        token_padding=2,
        seed=777 + int(in_place),
    )
    device = case["x"].device
    conv_state = case["conv_state"].clone()
    rec_state = case["recurrent_state"].clone()
    output = torch.empty(
        (case["token_cap"], value_heads, 128), dtype=torch.bfloat16, device=device
    )
    delta = (
        None
        if in_place
        else torch.empty(
            (len(lengths), value_heads, window, 128), dtype=torch.float32, device=device
        )
    )
    keys = (
        None
        if in_place
        else torch.empty(
            (len(lengths), key_heads, window, 128), dtype=torch.float32, device=device
        )
    )
    decay = (
        None
        if in_place
        else torch.empty(
            (len(lengths), value_heads, window), dtype=torch.float32, device=device
        )
    )

    plan = plan_qwen_fused_verify(
        device=device,
        key_heads=key_heads,
        value_heads=value_heads,
        window=window,
        max_speculative_tokens=max_spec,
        conv_state=conv_state,
        conv_weight=case["conv_weight"],
        norm_weight=case["norm_weight"],
        a_log=case["a_log"],
        dt_bias=case["dt_bias"],
        state_indices=case["state_indices"],
        conv_slots=case["conv_slots"],
        in_place=in_place,
        gate_activation="sigmoid",
    )
    with PreparationSession(
        device=device, autotune=False, compile_workers=0
    ) as session:
        session.prepare(
            (
                plan.request(
                    name=f"qwen_fused_graph_{int(in_place)}",
                    prepare_call=lambda _s: PreparedCall(run=lambda: None),
                ),
            )
        )

    def launch():
        qwen_gdn_fused_verify_out(
            case["x"],
            case["conv_weight"],
            case["conv_slots"],
            case["fresh"],
            case["accepted"],
            conv_state,
            case["a"],
            case["b"],
            case["a_log"],
            case["dt_bias"],
            rec_state,
            case["query_start_loc"],
            case["state_indices"],
            case["num_seqs"],
            case["num_tokens"],
            output,
            case["z"],
            case["norm_weight"],
            1e-6,
            1.0 / math.sqrt(128.0),
            plan.handle,
            delta=delta,
            keys=keys,
            decay=decay,
        )

    stream = torch.cuda.Stream(device=device)
    with torch.cuda.stream(stream):
        launch()
    stream.synchronize()

    graph = torch.cuda.CUDAGraph()
    try:
        with torch.cuda.stream(stream):
            with torch.cuda.graph(graph, stream=stream):
                launch()
        stream.synchronize()

        # 2x mutated non-empty replays with NaN-poisoned outputs/records and zero steady-state allocations.
        for step in range(2):
            step_case = _make_case(
                lengths=lengths,
                window=window,
                max_spec=max_spec,
                key_heads=key_heads,
                value_heads=value_heads,
                norm_dtype=torch.bfloat16,
                packed_strided=False,
                token_padding=2,
                seed=1900 + step * 73 + int(in_place),
            )
            case["x"].copy_(step_case["x"])
            case["a"].copy_(step_case["a"])
            case["b"].copy_(step_case["b"])
            case["z"].copy_(step_case["z"])
            conv_state.copy_(step_case["conv_state"])
            rec_state.copy_(step_case["recurrent_state"])
            output.fill_(float("nan"))
            if not in_place:
                delta.fill_(float("nan"))
                keys.fill_(float("nan"))
                decay.fill_(float("nan"))
            output_ref, conv_ref, rec_ref = _reference_unfused(
                x=case["x"],
                conv_weight=case["conv_weight"],
                conv_slots=case["conv_slots"],
                fresh=case["fresh"],
                accepted=case["accepted"],
                conv_state=conv_state,
                a=case["a"],
                b=case["b"],
                z=case["z"],
                a_log=case["a_log"],
                dt_bias=case["dt_bias"],
                norm_weight=case["norm_weight"],
                recurrent_state=rec_state,
                query_start_loc=case["query_start_loc"],
                state_indices=case["state_indices"],
                num_seqs=case["num_seqs"],
                num_tokens=case["num_tokens"],
                key_heads=key_heads,
                value_heads=value_heads,
                gate_activation="sigmoid",
            )
            torch.cuda.synchronize(device)
            allocated = torch.cuda.memory_allocated(device)
            with torch.cuda.stream(stream):
                graph.replay()
            stream.synchronize()
            assert torch.cuda.memory_allocated(device) == allocated
            assert torch.equal(conv_state, conv_ref)
            assert torch.equal(
                output[case["live_tokens"] :],
                torch.zeros_like(output[case["live_tokens"] :]),
            )
            torch.testing.assert_close(
                output[: case["live_tokens"]],
                output_ref[: case["live_tokens"]],
                rtol=2**-6,
                atol=2e-2,
            )
            if in_place:
                for r, length in enumerate(lengths):
                    slot = int(case["model_slots"][r])
                    torch.testing.assert_close(
                        rec_state[slot],
                        rec_ref[slot + length - 1],
                        rtol=1e-5,
                        atol=1e-6,
                    )
            else:
                assert torch.equal(rec_state, step_case["recurrent_state"])

        # Empty batch replay: zero output, zero mutations to states/records, zero allocations.
        conv_before = case["conv_state"].clone()
        conv_state.copy_(conv_before)
        rec_state.copy_(case["recurrent_state"])
        output.fill_(float("nan"))
        if not in_place:
            delta.fill_(float("nan"))
        case["num_seqs"].zero_()
        case["num_tokens"].zero_()
        allocated = torch.cuda.memory_allocated(device)
        with torch.cuda.stream(stream):
            graph.replay()
        stream.synchronize()
        assert torch.cuda.memory_allocated(device) == allocated
        assert torch.equal(output, torch.zeros_like(output))
        assert torch.equal(conv_state, conv_before)
        assert torch.equal(rec_state, case["recurrent_state"])
        if not in_place:
            assert torch.isnan(delta).all()
    finally:
        stream.synchronize()
        graph.reset()


@pytest.mark.parametrize("in_place", [False, True])
def test_qwen_fused_verify_handles_4byte_aligned_state_slots(in_place):
    """Recurrent state views with 4-byte (non-16-byte) base/stride alignment use scalar fallback."""
    _require_qwen_fused_verify_gpu()
    key_heads, value_heads, window, max_spec = 8, 24, 1 if in_place else 4, 7
    case = _make_case(
        lengths=(window, window),
        window=window,
        max_spec=max_spec,
        key_heads=key_heads,
        value_heads=value_heads,
        norm_dtype=torch.float32,
        token_padding=0,
        seed=909 + int(in_place),
    )
    device = case["x"].device
    slots = case["recurrent_state"].shape[0]
    region_bytes = case["recurrent_state"][0].numel() * 4
    # Offset 4100 bytes and stride padding 8196 bytes -> 4-byte aligned, NOT 16-byte aligned.
    backing = torch.zeros(
        (slots, region_bytes + 8196), dtype=torch.uint8, device=device
    )
    misaligned_state = (
        backing[:, 4100 : 4100 + region_bytes]
        .view(torch.float32)
        .view_as(case["recurrent_state"])
    )
    assert misaligned_state.data_ptr() % 16 == 4
    assert (misaligned_state.stride(0) * 4) % 16 == 4
    misaligned_state.copy_(case["recurrent_state"])

    output_ref, conv_ref, rec_ref = _reference_unfused(
        x=case["x"],
        conv_weight=case["conv_weight"],
        conv_slots=case["conv_slots"],
        fresh=case["fresh"],
        accepted=case["accepted"],
        conv_state=case["conv_state"],
        a=case["a"],
        b=case["b"],
        z=case["z"],
        a_log=case["a_log"],
        dt_bias=case["dt_bias"],
        norm_weight=case["norm_weight"],
        recurrent_state=case["recurrent_state"],
        query_start_loc=case["query_start_loc"],
        state_indices=case["state_indices"],
        num_seqs=case["num_seqs"],
        num_tokens=case["num_tokens"],
        key_heads=key_heads,
        value_heads=value_heads,
        gate_activation="sigmoid",
    )

    conv_state = case["conv_state"].clone()
    output = torch.full_like(output_ref, float("nan"))
    delta = (
        None
        if in_place
        else torch.empty(
            (2, value_heads, window, 128), dtype=torch.float32, device=device
        )
    )
    keys = (
        None
        if in_place
        else torch.empty(
            (2, key_heads, window, 128), dtype=torch.float32, device=device
        )
    )
    decay = (
        None
        if in_place
        else torch.empty((2, value_heads, window), dtype=torch.float32, device=device)
    )

    plan = plan_qwen_fused_verify(
        device=device,
        key_heads=key_heads,
        value_heads=value_heads,
        window=window,
        max_speculative_tokens=max_spec,
        conv_state=conv_state,
        conv_weight=case["conv_weight"],
        norm_weight=case["norm_weight"],
        a_log=case["a_log"],
        dt_bias=case["dt_bias"],
        state_indices=case["state_indices"],
        conv_slots=case["conv_slots"],
        in_place=in_place,
        gate_activation="sigmoid",
    )
    with PreparationSession(
        device=device, autotune=False, compile_workers=0
    ) as session:
        session.prepare(
            (
                plan.request(
                    name="qwen_fused_misaligned",
                    prepare_call=lambda _s: PreparedCall(run=lambda: None),
                ),
            )
        )

    qwen_gdn_fused_verify_out(
        case["x"],
        case["conv_weight"],
        case["conv_slots"],
        case["fresh"],
        case["accepted"],
        conv_state,
        case["a"],
        case["b"],
        case["a_log"],
        case["dt_bias"],
        misaligned_state,
        case["query_start_loc"],
        case["state_indices"],
        case["num_seqs"],
        case["num_tokens"],
        output,
        case["z"],
        case["norm_weight"],
        1e-6,
        1.0 / math.sqrt(128.0),
        plan.handle,
        delta=delta,
        keys=keys,
        decay=decay,
    )
    torch.cuda.synchronize()
    assert torch.equal(conv_state, conv_ref)
    torch.testing.assert_close(output, output_ref, rtol=2**-6, atol=2e-2)
    if in_place:
        for r in range(2):
            slot = int(case["model_slots"][r])
            torch.testing.assert_close(
                misaligned_state[slot], rec_ref[slot], rtol=1e-5, atol=1e-6
            )
    else:
        assert torch.equal(misaligned_state, case["recurrent_state"])


@pytest.mark.parametrize("in_place", [False, True])
def test_qwen_fused_verify_torch_compile_fullgraph(in_place):
    """qwen_gdn_fused_verify_out traces cleanly under torch.compile(fullgraph=True)."""
    _require_qwen_fused_verify_gpu()
    key_heads, value_heads = 8, 24
    window, max_spec = (1, 0) if in_place else (4, 7)
    lengths = (1, 1) if in_place else (4, 3)
    case = _make_case(
        lengths=lengths,
        window=window,
        max_spec=max_spec,
        key_heads=key_heads,
        value_heads=value_heads,
        norm_dtype=torch.bfloat16,
        token_padding=1,
        seed=1300 + int(in_place),
    )
    device = case["x"].device
    conv_state = case["conv_state"].clone()
    rec_state = case["recurrent_state"].clone()
    output = torch.full(
        (case["token_cap"], value_heads, 128),
        float("nan"),
        dtype=torch.bfloat16,
        device=device,
    )
    delta = (
        None
        if in_place
        else torch.full(
            (len(lengths), value_heads, window, 128),
            float("nan"),
            dtype=torch.float32,
            device=device,
        )
    )
    keys = (
        None
        if in_place
        else torch.full(
            (len(lengths), key_heads, window, 128),
            float("nan"),
            dtype=torch.float32,
            device=device,
        )
    )
    decay = (
        None
        if in_place
        else torch.full(
            (len(lengths), value_heads, window),
            float("nan"),
            dtype=torch.float32,
            device=device,
        )
    )

    plan = plan_qwen_fused_verify(
        device=device,
        key_heads=key_heads,
        value_heads=value_heads,
        window=window,
        max_speculative_tokens=max_spec,
        conv_state=conv_state,
        conv_weight=case["conv_weight"],
        norm_weight=case["norm_weight"],
        a_log=case["a_log"],
        dt_bias=case["dt_bias"],
        state_indices=case["state_indices"],
        conv_slots=case["conv_slots"],
        in_place=in_place,
        gate_activation="sigmoid",
    )
    with PreparationSession(
        device=device, autotune=False, compile_workers=0
    ) as session:
        session.prepare(
            (
                plan.request(
                    name=f"qwen_fused_compile_{int(in_place)}",
                    prepare_call=lambda _s: PreparedCall(run=lambda: None),
                ),
            )
        )

    plan_handle = plan.handle
    scale = 1.0 / math.sqrt(128.0)

    def run_fn(
        x,
        conv_weight,
        conv_slots,
        fresh,
        accepted,
        conv_st,
        a,
        b,
        a_log,
        dt_bias,
        rec_st,
        starts,
        indices,
        num_seqs,
        num_tokens,
        out,
        z,
        norm_weight,
        d_rec,
        k_rec,
        dec_rec,
    ):
        qwen_gdn_fused_verify_out(
            x,
            conv_weight,
            conv_slots,
            fresh,
            accepted,
            conv_st,
            a,
            b,
            a_log,
            dt_bias,
            rec_st,
            starts,
            indices,
            num_seqs,
            num_tokens,
            out,
            z,
            norm_weight,
            1e-6,
            scale,
            plan_handle,
            delta=d_rec,
            keys=k_rec,
            decay=dec_rec,
        )
        return out

    compiled = torch.compile(run_fn, fullgraph=True)

    for step in range(2):
        step_case = _make_case(
            lengths=lengths,
            window=window,
            max_spec=max_spec,
            key_heads=key_heads,
            value_heads=value_heads,
            norm_dtype=torch.bfloat16,
            token_padding=1,
            seed=1400 + step * 53 + int(in_place),
        )
        conv_state.copy_(step_case["conv_state"])
        rec_state.copy_(step_case["recurrent_state"])
        output.fill_(float("nan"))
        if not in_place:
            delta.fill_(float("nan"))
            keys.fill_(float("nan"))
            decay.fill_(float("nan"))
        output_ref, conv_ref, rec_ref = _reference_unfused(
            x=step_case["x"],
            conv_weight=step_case["conv_weight"],
            conv_slots=step_case["conv_slots"],
            fresh=step_case["fresh"],
            accepted=step_case["accepted"],
            conv_state=conv_state,
            a=step_case["a"],
            b=step_case["b"],
            z=step_case["z"],
            a_log=step_case["a_log"],
            dt_bias=step_case["dt_bias"],
            norm_weight=step_case["norm_weight"],
            recurrent_state=rec_state,
            query_start_loc=step_case["query_start_loc"],
            state_indices=step_case["state_indices"],
            num_seqs=step_case["num_seqs"],
            num_tokens=step_case["num_tokens"],
            key_heads=key_heads,
            value_heads=value_heads,
            gate_activation="sigmoid",
        )
        compiled(
            step_case["x"],
            step_case["conv_weight"],
            step_case["conv_slots"],
            step_case["fresh"],
            step_case["accepted"],
            conv_state,
            step_case["a"],
            step_case["b"],
            step_case["a_log"],
            step_case["dt_bias"],
            rec_state,
            step_case["query_start_loc"],
            step_case["state_indices"],
            step_case["num_seqs"],
            step_case["num_tokens"],
            output,
            step_case["z"],
            step_case["norm_weight"],
            delta,
            keys,
            decay,
        )
        torch.cuda.synchronize()
        assert torch.equal(conv_state, conv_ref)
        assert torch.equal(
            output[step_case["live_tokens"] :],
            torch.zeros_like(output[step_case["live_tokens"] :]),
        )
        torch.testing.assert_close(
            output[: step_case["live_tokens"]],
            output_ref[: step_case["live_tokens"]],
            rtol=2**-6,
            atol=2e-2,
        )
        if in_place:
            for r, length in enumerate(lengths):
                slot = int(step_case["model_slots"][r])
                torch.testing.assert_close(
                    rec_state[slot], rec_ref[slot + length - 1], rtol=1e-5, atol=1e-6
                )
        else:
            assert torch.equal(rec_state, step_case["recurrent_state"])
            for r, length in enumerate(lengths):
                slot = int(step_case["model_slots"][r])
                replayed = _replay_records(
                    step_case["recurrent_state"],
                    delta,
                    keys,
                    decay,
                    request=r,
                    slot=slot,
                    accepted_count=length,
                    key_heads=key_heads,
                    value_heads=value_heads,
                )
                torch.testing.assert_close(
                    replayed, rec_ref[slot + length - 1], rtol=1e-5, atol=1e-6
                )


@pytest.mark.parametrize("in_place", [False, True])
def test_qwen_fused_verify_interleaved_paged_state_pool(in_place):
    """Disjoint interleaved conv_state + recurrent_state in one page pool is accepted; overlapping is rejected."""
    _require_qwen_fused_verify_gpu()
    key_heads, value_heads = 8, 24
    window, max_spec = (1, 0) if in_place else (4, 7)
    lengths = (window, window)
    case = _make_case(
        lengths=lengths,
        window=window,
        max_spec=max_spec,
        key_heads=key_heads,
        value_heads=value_heads,
        norm_dtype=torch.bfloat16,
        token_padding=0,
        seed=1555 + int(in_place),
    )
    device = case["x"].device
    slots = case["recurrent_state"].shape[0]
    channels = (2 * key_heads + value_heads) * 128
    depth = 3 + max_spec
    conv_bytes = channels * depth * 2
    rec_offset = (conv_bytes + 255) & ~255
    rec_bytes = value_heads * 128 * 128 * 4
    page_bytes = rec_offset + rec_bytes

    pool = torch.zeros((slots, page_bytes), dtype=torch.uint8, device=device)
    paged_conv = pool[:, :conv_bytes].view(torch.bfloat16).view(slots, channels, depth)
    paged_rec = (
        pool[:, rec_offset : rec_offset + rec_bytes]
        .view(torch.float32)
        .view(slots, value_heads, 128, 128)
    )
    paged_conv.copy_(case["conv_state"])
    paged_rec.copy_(case["recurrent_state"])

    output_ref, conv_ref, rec_ref = _reference_unfused(
        x=case["x"],
        conv_weight=case["conv_weight"],
        conv_slots=case["conv_slots"],
        fresh=case["fresh"],
        accepted=case["accepted"],
        conv_state=case["conv_state"],
        a=case["a"],
        b=case["b"],
        z=case["z"],
        a_log=case["a_log"],
        dt_bias=case["dt_bias"],
        norm_weight=case["norm_weight"],
        recurrent_state=case["recurrent_state"],
        query_start_loc=case["query_start_loc"],
        state_indices=case["state_indices"],
        num_seqs=case["num_seqs"],
        num_tokens=case["num_tokens"],
        key_heads=key_heads,
        value_heads=value_heads,
        gate_activation="sigmoid",
    )
    output = torch.full_like(output_ref, float("nan"))
    delta = (
        None
        if in_place
        else torch.empty(
            (len(lengths), value_heads, window, 128), dtype=torch.float32, device=device
        )
    )
    keys = (
        None
        if in_place
        else torch.empty(
            (len(lengths), key_heads, window, 128), dtype=torch.float32, device=device
        )
    )
    decay = (
        None
        if in_place
        else torch.empty(
            (len(lengths), value_heads, window), dtype=torch.float32, device=device
        )
    )

    plan = plan_qwen_fused_verify(
        device=device,
        key_heads=key_heads,
        value_heads=value_heads,
        window=window,
        max_speculative_tokens=max_spec,
        conv_state=paged_conv,
        conv_weight=case["conv_weight"],
        norm_weight=case["norm_weight"],
        a_log=case["a_log"],
        dt_bias=case["dt_bias"],
        state_indices=case["state_indices"],
        conv_slots=case["conv_slots"],
        in_place=in_place,
        gate_activation="sigmoid",
    )
    with PreparationSession(
        device=device, autotune=False, compile_workers=0
    ) as session:
        session.prepare(
            (
                plan.request(
                    name=f"qwen_fused_paged_{int(in_place)}",
                    prepare_call=lambda _s: PreparedCall(run=lambda: None),
                ),
            )
        )

    qwen_gdn_fused_verify_out(
        case["x"],
        case["conv_weight"],
        case["conv_slots"],
        case["fresh"],
        case["accepted"],
        paged_conv,
        case["a"],
        case["b"],
        case["a_log"],
        case["dt_bias"],
        paged_rec,
        case["query_start_loc"],
        case["state_indices"],
        case["num_seqs"],
        case["num_tokens"],
        output,
        case["z"],
        case["norm_weight"],
        1e-6,
        1.0 / math.sqrt(128.0),
        plan.handle,
        delta=delta,
        keys=keys,
        decay=decay,
    )
    torch.cuda.synchronize()
    assert torch.equal(paged_conv, conv_ref)
    torch.testing.assert_close(output, output_ref, rtol=2**-6, atol=2e-2)
    if in_place:
        for r in range(len(lengths)):
            slot = int(case["model_slots"][r])
            torch.testing.assert_close(
                paged_rec[slot], rec_ref[slot], rtol=1e-5, atol=1e-6
            )
    else:
        assert torch.equal(paged_rec, case["recurrent_state"])

    # Overlapping paged slice inside the same pool must fail closed.
    bad_offset = conv_bytes - 16
    overlapping_rec = (
        pool[:, bad_offset : bad_offset + rec_bytes]
        .view(torch.float32)
        .view(slots, value_heads, 128, 128)
    )
    with pytest.raises(ValueError, match="must not overlap"):
        qwen_gdn_fused_verify_out(
            case["x"],
            case["conv_weight"],
            case["conv_slots"],
            case["fresh"],
            case["accepted"],
            paged_conv,
            case["a"],
            case["b"],
            case["a_log"],
            case["dt_bias"],
            overlapping_rec,
            case["query_start_loc"],
            case["state_indices"],
            case["num_seqs"],
            case["num_tokens"],
            output,
            case["z"],
            case["norm_weight"],
            1e-6,
            1.0 / math.sqrt(128.0),
            plan.handle,
            delta=delta,
            keys=keys,
            decay=decay,
        )


def test_qwen_fused_verify_cpu_capability_and_validation():
    """Ungated CPU test: CPU device is rejected without requiring CUDA or CuTeDSL."""
    assert is_qwen_fused_verify_supported(torch.device("cpu")) is False


def test_qwen_fused_verify_contract_validation(monkeypatch: pytest.MonkeyPatch):
    """Fail-closed validation on capability probe, plan_qwen_fused_verify, and qwen_gdn_fused_verify_out."""
    _require_qwen_fused_verify_gpu()
    from b12x.sequence.gdn_decode import _qwen_fused_verify as qfv_mod

    assert is_qwen_fused_verify_supported(torch.device("cpu")) is False

    key_heads, value_heads = 8, 24
    channels = (2 * key_heads + value_heads) * 128
    case = _make_case(
        lengths=(1,),
        window=1,
        max_spec=0,
        key_heads=key_heads,
        value_heads=value_heads,
        norm_dtype=torch.bfloat16,
        token_padding=0,
        seed=1111,
    )
    device = case["x"].device
    base_kwargs = dict(
        device=device,
        key_heads=key_heads,
        value_heads=value_heads,
        window=1,
        max_speculative_tokens=0,
        conv_state=case["conv_state"],
        conv_weight=case["conv_weight"],
        norm_weight=case["norm_weight"],
        a_log=case["a_log"],
        dt_bias=case["dt_bias"],
        state_indices=case["state_indices"],
        conv_slots=case["conv_slots"],
        in_place=True,
        gate_activation="sigmoid",
    )

    with pytest.raises(ValueError, match="window"):
        plan_qwen_fused_verify(
            **{**base_kwargs, "window": 9, "max_speculative_tokens": 8}
        )
    with pytest.raises(ValueError, match="block_v"):
        plan_qwen_fused_verify(**{**base_kwargs, "block_v": 32})
    with pytest.raises(TypeError, match="null_state_index"):
        plan_qwen_fused_verify(**{**base_kwargs, "null_state_index": True})
    for bad_int_key in (
        "key_heads",
        "value_heads",
        "window",
        "max_speculative_tokens",
        "block_v",
    ):
        with pytest.raises(TypeError, match=bad_int_key):
            plan_qwen_fused_verify(**{**base_kwargs, bad_int_key: True})
    with pytest.raises(TypeError, match="in_place"):
        plan_qwen_fused_verify(**{**base_kwargs, "in_place": "false"})
    with monkeypatch.context() as mp:
        mp.setattr(qfv_mod, "is_qwen_fused_verify_supported", lambda _dev=None: False)
        with pytest.raises(RuntimeError, match="SM90"):
            plan_qwen_fused_verify(**base_kwargs)
    with pytest.raises(ValueError, match="state_indices"):
        plan_qwen_fused_verify(
            **{
                **base_kwargs,
                "state_indices": torch.empty((1, 0), dtype=torch.int64, device=device),
            }
        )
    with pytest.raises(ValueError, match="conv_state"):
        plan_qwen_fused_verify(
            **{
                **base_kwargs,
                "conv_state": case["conv_state"].float(),
            }
        )
    with pytest.raises(ValueError, match="conv_state"):
        plan_qwen_fused_verify(
            **{
                **base_kwargs,
                "conv_state": torch.empty(
                    (0, channels, 3), dtype=torch.bfloat16, device=device
                ),
            }
        )
    overlapping_inner_conv = torch.as_strided(
        torch.empty((2 * channels * 3,), dtype=torch.bfloat16, device=device),
        size=(2, channels, 3),
        stride=(channels * 3, 1, 1),
    )
    with pytest.raises(ValueError, match="inner strides"):
        plan_qwen_fused_verify(**{**base_kwargs, "conv_state": overlapping_inner_conv})
    with pytest.raises(ValueError, match="conv_weight"):
        plan_qwen_fused_verify(
            **{
                **base_kwargs,
                "conv_weight": torch.empty(
                    (channels, 4), dtype=torch.int32, device=device
                ),
            }
        )
    with pytest.raises(ValueError, match="state_indices"):
        plan_qwen_fused_verify(
            **{
                **base_kwargs,
                "state_indices": torch.empty(
                    (1, 1), dtype=torch.float32, device=device
                ),
            }
        )
    with pytest.raises(ValueError, match="cluster size"):
        plan_qwen_fused_verify(
            **{
                **base_kwargs,
                "key_heads": 4,
                "value_heads": 20,
                "block_v": 64,
                "conv_state": torch.empty(
                    (2, 28 * 128, 3), dtype=torch.bfloat16, device=device
                ),
                "conv_weight": torch.empty(
                    (28 * 128, 4), dtype=torch.bfloat16, device=device
                ),
                "a_log": torch.empty((20,), dtype=torch.float32, device=device),
                "dt_bias": torch.empty((20,), dtype=torch.float32, device=device),
            }
        )

    plan_inplace = plan_qwen_fused_verify(**base_kwargs)
    plan_recorded = plan_qwen_fused_verify(**{**base_kwargs, "in_place": False})
    with PreparationSession(
        device=device, autotune=False, compile_workers=0
    ) as session:
        session.prepare(
            (
                plan_inplace.request(
                    name="qwen_fused_contract_inplace",
                    prepare_call=lambda _s: PreparedCall(run=lambda: None),
                ),
                plan_recorded.request(
                    name="qwen_fused_contract_recorded",
                    prepare_call=lambda _s: PreparedCall(run=lambda: None),
                ),
            )
        )

    output = torch.empty((1, value_heads, 128), dtype=torch.bfloat16, device=device)
    delta = torch.empty((1, value_heads, 1, 128), dtype=torch.float32, device=device)
    keys = torch.empty((1, key_heads, 1, 128), dtype=torch.float32, device=device)
    decay = torch.empty((1, value_heads, 1), dtype=torch.float32, device=device)
    scale = 1.0 / math.sqrt(128.0)

    # Partial records rejected by wrapper; mismatched plan mode rejected by custom ops.
    with pytest.raises(ValueError, match="delta, keys, and decay"):
        qwen_gdn_fused_verify_out(
            case["x"],
            case["conv_weight"],
            case["conv_slots"],
            case["fresh"],
            case["accepted"],
            case["conv_state"],
            case["a"],
            case["b"],
            case["a_log"],
            case["dt_bias"],
            case["recurrent_state"],
            case["query_start_loc"],
            case["state_indices"],
            case["num_seqs"],
            case["num_tokens"],
            output,
            case["z"],
            case["norm_weight"],
            1e-6,
            scale,
            plan_inplace.handle,
            delta=delta,
        )
    with pytest.raises(ValueError, match="in_place=False"):
        qwen_gdn_fused_verify_out(
            case["x"],
            case["conv_weight"],
            case["conv_slots"],
            case["fresh"],
            case["accepted"],
            case["conv_state"],
            case["a"],
            case["b"],
            case["a_log"],
            case["dt_bias"],
            case["recurrent_state"],
            case["query_start_loc"],
            case["state_indices"],
            case["num_seqs"],
            case["num_tokens"],
            output,
            case["z"],
            case["norm_weight"],
            1e-6,
            scale,
            plan_inplace.handle,
            delta=delta,
            keys=keys,
            decay=decay,
        )
    with pytest.raises(ValueError, match="in_place=True"):
        qwen_gdn_fused_verify_out(
            case["x"],
            case["conv_weight"],
            case["conv_slots"],
            case["fresh"],
            case["accepted"],
            case["conv_state"],
            case["a"],
            case["b"],
            case["a_log"],
            case["dt_bias"],
            case["recurrent_state"],
            case["query_start_loc"],
            case["state_indices"],
            case["num_seqs"],
            case["num_tokens"],
            output,
            case["z"],
            case["norm_weight"],
            1e-6,
            scale,
            plan_recorded.handle,
        )
    # Non-finite eps rejected.
    with pytest.raises(ValueError, match="finite positive"):
        qwen_gdn_fused_verify_out(
            case["x"],
            case["conv_weight"],
            case["conv_slots"],
            case["fresh"],
            case["accepted"],
            case["conv_state"],
            case["a"],
            case["b"],
            case["a_log"],
            case["dt_bias"],
            case["recurrent_state"],
            case["query_start_loc"],
            case["state_indices"],
            case["num_seqs"],
            case["num_tokens"],
            output,
            case["z"],
            case["norm_weight"],
            float("nan"),
            scale,
            plan_inplace.handle,
        )
    # Wrong dtype rejected before pointer cast.
    with pytest.raises(ValueError, match="dtypes"):
        qwen_gdn_fused_verify_out(
            case["x"],
            case["conv_weight"],
            case["conv_slots"],
            case["fresh"],
            case["accepted"],
            case["conv_state"],
            case["a"],
            case["b"],
            case["a_log"],
            case["dt_bias"],
            case["recurrent_state"],
            case["query_start_loc"],
            case["state_indices"],
            case["num_seqs"],
            case["num_tokens"],
            output,
            case["z"],
            case["norm_weight"].float(),
            1e-6,
            scale,
            plan_inplace.handle,
        )
    # (B, 0) state_indices rejected at runtime.
    with pytest.raises(ValueError, match="state_indices"):
        qwen_gdn_fused_verify_out(
            case["x"],
            case["conv_weight"],
            case["conv_slots"],
            case["fresh"],
            case["accepted"],
            case["conv_state"],
            case["a"],
            case["b"],
            case["a_log"],
            case["dt_bias"],
            case["recurrent_state"],
            case["query_start_loc"],
            torch.empty((1, 0), dtype=torch.int64, device=device),
            case["num_seqs"],
            case["num_tokens"],
            output,
            case["z"],
            case["norm_weight"],
            1e-6,
            scale,
            plan_inplace.handle,
        )
    # Overlapping conv_state slot stride and overlapping output strides rejected.
    overlapping_conv_slots = torch.as_strided(
        case["conv_state"],
        size=case["conv_state"].shape,
        stride=(1, 3, 1),
    )
    with pytest.raises(ValueError, match="non-overlapping strides"):
        qwen_gdn_fused_verify_out(
            case["x"],
            case["conv_weight"],
            case["conv_slots"],
            case["fresh"],
            case["accepted"],
            overlapping_conv_slots,
            case["a"],
            case["b"],
            case["a_log"],
            case["dt_bias"],
            case["recurrent_state"],
            case["query_start_loc"],
            case["state_indices"],
            case["num_seqs"],
            case["num_tokens"],
            output,
            case["z"],
            case["norm_weight"],
            1e-6,
            scale,
            plan_inplace.handle,
        )
    overlapping_output = torch.as_strided(
        output,
        size=output.shape,
        stride=(value_heads * 64, 64, 1),
    )
    with pytest.raises(ValueError, match="non-overlapping strides"):
        qwen_gdn_fused_verify_out(
            case["x"],
            case["conv_weight"],
            case["conv_slots"],
            case["fresh"],
            case["accepted"],
            case["conv_state"],
            case["a"],
            case["b"],
            case["a_log"],
            case["dt_bias"],
            case["recurrent_state"],
            case["query_start_loc"],
            case["state_indices"],
            case["num_seqs"],
            case["num_tokens"],
            overlapping_output,
            case["z"],
            case["norm_weight"],
            1e-6,
            scale,
            plan_inplace.handle,
        )
    # Mutable aliasing rejected (output aliasing z; delta aliasing keys).
    with pytest.raises(ValueError, match="must not overlap"):
        qwen_gdn_fused_verify_out(
            case["x"],
            case["conv_weight"],
            case["conv_slots"],
            case["fresh"],
            case["accepted"],
            case["conv_state"],
            case["a"],
            case["b"],
            case["a_log"],
            case["dt_bias"],
            case["recurrent_state"],
            case["query_start_loc"],
            case["state_indices"],
            case["num_seqs"],
            case["num_tokens"],
            case["z"],
            case["z"],
            case["norm_weight"],
            1e-6,
            scale,
            plan_inplace.handle,
        )
    aliased_keys = delta.view(-1)[: key_heads * 128].view(1, key_heads, 1, 128)
    with pytest.raises(ValueError, match="must not overlap"):
        qwen_gdn_fused_verify_out(
            case["x"],
            case["conv_weight"],
            case["conv_slots"],
            case["fresh"],
            case["accepted"],
            case["conv_state"],
            case["a"],
            case["b"],
            case["a_log"],
            case["dt_bias"],
            case["recurrent_state"],
            case["query_start_loc"],
            case["state_indices"],
            case["num_seqs"],
            case["num_tokens"],
            output,
            case["z"],
            case["norm_weight"],
            1e-6,
            scale,
            plan_recorded.handle,
            delta=delta,
            keys=aliased_keys,
            decay=decay,
        )
