"""Tensor-core projection with BF16 gate rounding and stream reduction."""

import triton
import triton.language as tl


@triton.jit(do_not_specialize=["rows"])
def scaled_silu_2d(
    source,
    out,
    rows,
    x_stride,
    R: tl.constexpr,
    S: tl.constexpr,
    BLOCK: tl.constexpr,
):
    idx = tl.program_id(0).to(tl.int64) * BLOCK + tl.arange(0, BLOCK).to(tl.int64)
    r = idx // R
    c = idx % R
    mask = r < rows
    values = tl.load(source + r * x_stride + c, mask=mask, other=0.0).to(tl.float32)
    scaled = (values / S).to(tl.bfloat16)
    activated = scaled.to(tl.float32) * tl.sigmoid(scaled.to(tl.float32))
    tl.store(out + idx, activated, mask=mask)


@triton.jit(do_not_specialize=["rows"])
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
    FUSE_SCALED_SILU: tl.constexpr = False,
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
        if FUSE_SCALED_SILU:
            scaled = (x.to(tl.float32) / S).to(tl.bfloat16).to(tl.float32)
            x = (scaled * tl.sigmoid(scaled)).to(tl.bfloat16)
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


@triton.jit(do_not_specialize=["rows"])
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
    FUSE_SCALED_SILU: tl.constexpr = False,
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
        if FUSE_SCALED_SILU:
            scaled = (x.to(tl.float32) / S).to(tl.bfloat16).to(tl.float32)
            x = (scaled * tl.sigmoid(scaled)).to(tl.bfloat16)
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
    max_abs = tl.max(tl.abs(vals_f), axis=2)
    raw_scale = max_abs * (1.0 / 448.0)
    bits = raw_scale.to(tl.uint32, bitcast=True)
    mant = bits & 0x007FFFFF
    rounded_bits = tl.where(mant != 0, (bits + 0x00800000) & 0x7F800000, bits)
    ue8m0_i32 = tl.where(
        max_abs == 0.0, 127, ((rounded_bits >> 23) & 0xFF).to(tl.int32)
    )
    ue8m0_i32 = tl.minimum(tl.maximum(ue8m0_i32, 1), 254)
    inv_scale = tl.exp2((127 - ue8m0_i32).to(tl.float32))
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
