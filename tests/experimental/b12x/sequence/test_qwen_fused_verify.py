"""Tests for one-launch Qwen3.8 GDN fused verification and decode."""

from __future__ import annotations

import math

import pytest
import torch

from b12x.preparation import PreparationSession, PreparedCall
from b12x.sequence import gdn_decode, short_conv
from b12x.sequence.gdn_decode import (
    is_qwen_fused_verify_supported,
    plan_qwen_fused_verify,
    qwen_gdn_fused_verify_out,
)

pytestmark = pytest.mark.skipif(
    not torch.cuda.is_available() or not is_qwen_fused_verify_supported(),
    reason="requires SM90+ CUDA device with CuTeDSL",
)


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

    conv_state_ref = conv_state.clone()
    rec_state_ref = recurrent_state.clone()
    convolved = torch.empty((tokens, channels), dtype=torch.bfloat16, device=device)
    output_ref = torch.full(
        (tokens, value_heads, 128), float("nan"), dtype=torch.bfloat16, device=device
    )

    conv_caps = short_conv.Caps(
        device=device,
        mode="decode",
        channels=channels,
        kernel_size=4,
        max_tokens=tokens,
        max_seqs=seqs,
        max_state_slots=conv_state.shape[0],
        max_speculative_tokens=spec,
    )
    conv_args = dict(
        x=x,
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

    gdn_caps = gdn_decode.Caps(
        device=device,
        max_tokens=tokens,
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
        a=a,
        b=b,
        z=z,
        A_log=a_log,
        dt_bias=dt_bias,
        norm_weight=norm_weight,
        recurrent_state=rec_state_ref,
        query_start_loc=query_start_loc,
        num_accepted_tokens=torch.ones_like(accepted),
        state_indices=state_indices,
        num_seqs=num_seqs,
        num_tokens=num_tokens,
        output=output_ref,
    )
    gdn_plan = gdn_decode.plan(
        gdn_caps, invocation=gdn_decode.invocation_from_tensors(gdn_caps, **gdn_args)
    )

    conv_orig = conv_state.clone()
    rec_orig = recurrent_state.clone()

    def restore():
        conv_state_ref.copy_(conv_orig)
        rec_state_ref.copy_(rec_orig)
        output_ref.fill_(float("nan"))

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

    with PreparationSession(device=device, autotune=False, compile_workers=0) as session:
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
    norm_weight = (
        1.0 + 0.2 * torch.randn(128, generator=gen, device=device)
    ).to(norm_dtype)
    recurrent_state = (
        torch.randn((slots, value_heads, 128, 128), generator=gen, device=device) * 0.05
    )
    recurrent_state[0].zero_()

    starts_list = [0]
    for length in lengths:
        starts_list.append(starts_list[-1] + length)
    query_start_loc = torch.tensor(starts_list, dtype=torch.int32, device=device)
    conv_slots = torch.tensor(
        [
            -1 if r in neg_conv_requests else (1 + r)
            for r in range(seqs)
        ],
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
        [0 if (r in null_requests or lengths[r] == 0) else (1 + r * window) for r in range(seqs)],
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
    ],
)
def test_qwen_fused_verify_recorded_parity(
    block_v, key_heads, value_heads, gate_activation, norm_dtype
):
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
        seed=100 + block_v + key_heads,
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
    with PreparationSession(device=device, autotune=False, compile_workers=0) as session:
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
    # Active token output matches unfused path closely (>99.5% bit-exact BF16).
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


@pytest.mark.parametrize("block_v", [64, 128])
@pytest.mark.parametrize(("window", "max_spec"), [(1, 0), (1, 7), (4, 7)])
def test_qwen_fused_decode_inplace_parity(block_v, window, max_spec):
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
    with PreparationSession(device=device, autotune=False, compile_workers=0) as session:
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


def test_qwen_fused_verify_cuda_graph_capture_and_empty_batch():
    key_heads, value_heads, window, max_spec = 8, 24, 8, 7
    case = _make_case(
        lengths=(8, 4),
        window=window,
        max_spec=max_spec,
        key_heads=key_heads,
        value_heads=value_heads,
        norm_dtype=torch.bfloat16,
        seed=777,
    )
    device = case["x"].device
    conv_state = case["conv_state"].clone()
    rec_state = case["recurrent_state"].clone()
    output = torch.empty((case["token_cap"], value_heads, 128), dtype=torch.bfloat16, device=device)
    delta = torch.empty((2, value_heads, window, 128), dtype=torch.float32, device=device)
    keys = torch.empty((2, key_heads, window, 128), dtype=torch.float32, device=device)
    decay = torch.empty((2, value_heads, window), dtype=torch.float32, device=device)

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
        gate_activation="sigmoid",
    )
    with PreparationSession(device=device, autotune=False, compile_workers=0) as session:
        session.prepare(
            (
                plan.request(
                    name="qwen_fused_graph",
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

    launch()
    torch.cuda.synchronize()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        launch()

    # Empty batch replay: zero output, zero mutations to states/records, zero allocations.
    conv_before = case["conv_state"].clone()
    conv_state.copy_(conv_before)
    rec_state.copy_(case["recurrent_state"])
    output.fill_(float("nan"))
    delta.fill_(float("nan"))
    case["num_seqs"].zero_()
    case["num_tokens"].zero_()
    allocated = torch.cuda.memory_allocated()
    graph.replay()
    torch.cuda.synchronize()
    assert torch.cuda.memory_allocated() == allocated
    assert torch.equal(output, torch.zeros_like(output))
    assert torch.equal(conv_state, conv_before)
    assert torch.equal(rec_state, case["recurrent_state"])
    assert torch.isnan(delta).all()
    graph.reset()


@pytest.mark.parametrize("in_place", [False, True])
def test_qwen_fused_verify_handles_4byte_aligned_state_slots(in_place):
    """Recurrent state views with 4-byte (non-16-byte) base/stride alignment use scalar fallback."""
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
    backing = torch.zeros((slots, region_bytes + 8196), dtype=torch.uint8, device=device)
    misaligned_state = backing[:, 4100 : 4100 + region_bytes].view(torch.float32).view_as(
        case["recurrent_state"]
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
    delta = None if in_place else torch.empty((2, value_heads, window, 128), dtype=torch.float32, device=device)
    keys = None if in_place else torch.empty((2, key_heads, window, 128), dtype=torch.float32, device=device)
    decay = None if in_place else torch.empty((2, value_heads, window), dtype=torch.float32, device=device)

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
    with PreparationSession(device=device, autotune=False, compile_workers=0) as session:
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

