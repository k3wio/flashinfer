"""Tensor-core projection with BF16 gate rounding and stream reduction."""

import triton
import triton.language as tl


@triton.jit(do_not_specialize=["rows", "x_stride"])
def projection_gate(
    source,
    weight,
    normalized,
    out,
    rows,
    x_stride,
    H: tl.constexpr,
    S: tl.constexpr,
    R: tl.constexpr,
    BM: tl.constexpr,
    BH: tl.constexpr,
    BK: tl.constexpr,
):
    m = (tl.program_id(0) * BM + tl.arange(0, BM)).to(tl.int64)
    lanes = tl.arange(0, S * BH)
    h = tl.program_id(1) * BH + lanes % BH
    n = (lanes // BH * H + h).to(tl.int64)
    kk = tl.arange(0, BK)
    acc = tl.full((BM, S * BH), 0, tl.float32)
    for step in range(tl.cdiv(R, BK)):
        k = step * BK + kk
        x = tl.load(
            source + m[:, None] * x_stride + k[None, :],
            (m[:, None] < rows) & (k[None, :] < R),
            0,
        )
        w = tl.load(
            weight + n[None, :] * R + k[:, None], (h[None, :] < H) & (k[:, None] < R), 0
        )
        acc = tl.dot(x, w, acc)
    # Each stream's projection, sigmoid and product rounds before summation.
    logits = acc.to(tl.bfloat16).to(tl.float32)
    gate = tl.sigmoid(logits).to(tl.bfloat16)
    values = tl.load(
        normalized + m[:, None] * (S * H) + n[None, :],
        (m[:, None] < rows) & (h[None, :] < H),
        0,
    )
    products = (gate.to(tl.float32) * values.to(tl.float32)).to(tl.bfloat16)
    grouped = products.to(tl.float32).reshape((BM, S, BH))
    # Preserve the gate-reduction kernel's left-to-right FP32 additions.
    total = tl.full((BM, BH), 0, tl.float32)
    for stream in tl.static_range(S):
        total += tl.sum(
            tl.where(tl.arange(0, S)[None, :, None] == stream, grouped, 0), 1
        )
    output_h = tl.program_id(1) * BH + tl.arange(0, BH)
    tl.store(
        out + m[:, None] * H + output_h[None, :],
        total / S,
        (m[:, None] < rows) & (output_h[None, :] < H),
    )


@triton.jit(do_not_specialize=["rows", "x_stride"])
def projection_gate_mxfp8(
    source,
    weight,
    normalized,
    out,
    a_values,
    a_scales,
    rows,
    x_stride,
    H: tl.constexpr,
    S: tl.constexpr,
    R: tl.constexpr,
    BM: tl.constexpr,
    BH: tl.constexpr,
    BK: tl.constexpr,
):
    m = (tl.program_id(0) * BM + tl.arange(0, BM)).to(tl.int64)
    lanes = tl.arange(0, S * BH)
    h = tl.program_id(1) * BH + lanes % BH
    n = (lanes // BH * H + h).to(tl.int64)
    kk = tl.arange(0, BK)
    acc = tl.full((BM, S * BH), 0, tl.float32)
    for step in range(tl.cdiv(R, BK)):
        k = step * BK + kk
        x = tl.load(
            source + m[:, None] * x_stride + k[None, :],
            (m[:, None] < rows) & (k[None, :] < R),
            0,
        )
        w = tl.load(
            weight + n[None, :] * R + k[:, None], (h[None, :] < H) & (k[:, None] < R), 0
        )
        acc = tl.dot(x, w, acc)
    logits = acc.to(tl.bfloat16).to(tl.float32)
    gate = tl.sigmoid(logits).to(tl.bfloat16)
    values = tl.load(
        normalized + m[:, None] * (S * H) + n[None, :],
        (m[:, None] < rows) & (h[None, :] < H),
        0,
    )
    products = (gate.to(tl.float32) * values.to(tl.float32)).to(tl.bfloat16)
    grouped = products.to(tl.float32).reshape((BM, S, BH))
    total = tl.full((BM, BH), 0, tl.float32)
    for stream in tl.static_range(S):
        total += tl.sum(
            tl.where(tl.arange(0, S)[None, :, None] == stream, grouped, 0), 1
        )
    output_h = tl.program_id(1) * BH + tl.arange(0, BH)
    out_mask = (m[:, None] < rows) & (output_h[None, :] < H)
    bf16_out = (total / S).to(tl.bfloat16)
    tl.store(out + m[:, None] * H + output_h[None, :], bf16_out, out_mask)

    GROUPS: tl.constexpr = BH // 32
    vals_f = tl.where(out_mask, bf16_out.to(tl.float32), 0.0).reshape((BM, GROUPS, 32))
    has_nan = tl.sum((vals_f != vals_f).to(tl.int32), axis=2) > 0
    max_abs = tl.max(tl.abs(vals_f), axis=2)
    raw_scale = max_abs * (1.0 / 448.0)
    bits = raw_scale.to(tl.uint32, bitcast=True) & 0x7FFFFFFF
    mant = bits & 0x007FFFFF
    rounded_bits = tl.where(
        bits >= 0x7F800000,
        0x7F800000,
        tl.where(mant != 0, (bits + 0x00800000) & 0x7F800000, bits),
    )
    ue8m0_i32 = tl.where(
        max_abs == 0.0, 127, ((rounded_bits >> 23) & 0xFF).to(tl.int32)
    )
    ue8m0_i32 = tl.minimum(tl.maximum(ue8m0_i32, 1), 254)
    ue8m0_i32 = tl.where(has_nan, 254, ue8m0_i32)
    inv_bits = tl.where(ue8m0_i32 == 254, 0x00400000, (254 - ue8m0_i32) << 23).to(
        tl.uint32
    )
    inv_scale = inv_bits.to(tl.float32, bitcast=True)
    q_vals = (
        tl.clamp(vals_f * inv_scale[:, :, None], -448.0, 448.0)
        .reshape((BM, BH))
        .to(tl.float8e4nv)
    )
    tl.store(a_values + m[:, None] * H + output_h[None, :], q_vals, out_mask)

    sb = tl.program_id(1) * GROUPS + tl.arange(0, GROUPS)
    sb_mask = (m[:, None] < rows) & (sb[None, :] < (H // 32))
    tl.store(
        a_scales + m[:, None] * (H // 32) + sb[None, :],
        ue8m0_i32.to(tl.uint8),
        sb_mask,
    )
