"""One-launch Qwen GDN verification and decode: short conv + recurrence + gated RMSNorm.

The unfused Qwen GDN decode/verify path launches three kernels per layer:
the speculative short convolution (Triton), the recovery verification or
in-place recurrence (Triton/CuTe), and the gated RMSNorm (Triton). This module
executes all three in one launch using one thread-block cluster per
``(request, key_head)`` with ``cluster = (tiles * group_size, 1, 1)``, where
``block_v == 64`` uses ``tiles = 2`` (256 threads/CTA, 2 twin CTAs per value
head) and ``block_v == 128`` uses ``tiles = 1`` (512 threads/CTA, 1 CTA per
value head):

* Zero ``conv_state`` write race under grouped value attention (``group_size =
  value_heads // key_heads``): every Q, K, and V channel is owned and updated
  by exactly one CTA and one thread inside the cluster. Q and K outputs are
  broadcast to all peer CTAs via ``st.shared::cluster``; each value head's V
  outputs stay in local SMEM.
* All ``group_size`` value heads execute their recurrent state loads and
  delta-rule updates completely in parallel across CTAs (zero head
  serialization), using 128-bit vectorized global state loads/stores (with a
  16-byte alignment guard and 4-byte scalar fallback) and ``ld.shared.v4.f32``
  in the inner recurrence loop.
* When ``tiles == 2``, each CTA exchanges its 64 BF16 recurrence outputs with
  only its single twin CTA (1 ``st.shared::cluster`` per value row/token) while
  overlapping global ``z`` loads behind ``cluster_arrive``/``cluster_wait``,
  followed by a single warp pass for ``round_normalized=True`` gated RMSNorm in
  Triton's exact warp-butterfly reduction order. When ``tiles == 1``, the twin
  exchange and final cluster barrier are omitted.

No global scratch workspace is used.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import cuda.bindings.driver as cuda
import cutlass
import cutlass.cute as cute
import torch
from cutlass import BFloat16, Float32, Int32, Int64, Uint8
from cutlass.cutlass_dsl import T, dsl_user_op
from cutlass._mlir.dialects import llvm

from b12x._lib.compiler import KernelCompileSpec
from b12x._lib.compiler import compile as b12x_compile
from b12x._lib.intrinsics.memory import ld_global_v4_f32, st_global_v4_f32
from b12x._lib.intrinsics.reduction import warp_reduce
from b12x._lib.utils.device import current_cuda_stream
from b12x.preparation import Plan

from ._cute_kernels import _add, _fake_pointer, _numeric_type, _pointer
from ._fused_verify import (
    _addrn,
    _div_full,
    _fma,
    _mul,
    _rsqrt_ftz,
    _sigmoid_triton,
    _st_cluster,
)
from ._impl import _overlaps, _paged_overlaps
from ._tuning import QwenFusedVerifyQuery, is_qwen_fused_verify_supported


@dsl_user_op
def _ld_shared_v4_f32(smem_ptr: cute.Pointer, *, loc=None, ip=None):
    addr = smem_ptr.toint(loc=loc, ip=ip).ir_value()
    result = llvm.inline_asm(
        llvm.StructType.get_literal([T.f32(), T.f32(), T.f32(), T.f32()]),
        [addr],
        "ld.shared.v4.f32 {$0, $1, $2, $3}, [$4];",
        "=f,=f,=f,=f,r",
        has_side_effects=True,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )
    return (
        Float32(llvm.extractvalue(T.f32(), result, [0], loc=loc, ip=ip)),
        Float32(llvm.extractvalue(T.f32(), result, [1], loc=loc, ip=ip)),
        Float32(llvm.extractvalue(T.f32(), result, [2], loc=loc, ip=ip)),
        Float32(llvm.extractvalue(T.f32(), result, [3], loc=loc, ip=ip)),
    )


class _QwenFusedVerify:
    def __init__(self, query: QwenFusedVerifyQuery) -> None:
        self.key_heads = int(query.key_heads)
        self.value_heads = int(query.value_heads)
        self.group_size = self.value_heads // self.key_heads
        self.window = int(query.window)
        self.block_v = int(query.block_v)
        self.tiles = 128 // self.block_v
        self.cluster_size = self.tiles * self.group_size
        self.spec = int(query.max_speculative_tokens)
        self.history = 3
        self.capacity_positions = self.history + self.spec
        self.kernel_size = 4
        self.channel_stride = int(query.conv_channel_stride)
        self.position_stride = int(query.conv_position_stride)
        self.null = int(query.null_state_index)
        self.in_place = bool(query.in_place)
        self.sigmoid_gate = bool(query.sigmoid_gate)
        self.norm_type = _numeric_type(getattr(torch, query.norm_weight_dtype))
        if self.block_v in (64, 128):
            self.key_lanes = 4
            self.keys_per_thread = 32
        else:
            raise ValueError(f"unsupported Qwen fused verify block_v {self.block_v}")
        self.threads = self.block_v * self.key_lanes

    @cute.jit
    def __call__(
        self,
        x: cute.Pointer,
        conv_weight: cute.Pointer,
        conv_slots: cute.Pointer,
        fresh: cute.Pointer,
        accepted: cute.Pointer,
        conv_state: cute.Pointer,
        a: cute.Pointer,
        b: cute.Pointer,
        a_log: cute.Pointer,
        dt_bias: cute.Pointer,
        state: cute.Pointer,
        starts: cute.Pointer,
        indices: cute.Pointer,
        live_seqs: cute.Pointer,
        live_tokens: cute.Pointer,
        output: cute.Pointer,
        z: cute.Pointer,
        norm_weight: cute.Pointer,
        delta_rec: cute.Pointer,
        keys_rec: cute.Pointer,
        decay_rec: cute.Pointer,
        x_row_stride: Int64,
        a_row_stride: Int64,
        b_row_stride: Int64,
        conv_slot_stride: Int64,
        index_stride: Int64,
        state_stride: Int64,
        z_row_stride: Int64,
        z_head_stride: Int64,
        out_row_stride: Int64,
        out_head_stride: Int64,
        record_width: Int64,
        capacity: Int32,
        token_capacity: Int32,
        scale: Float32,
        eps: Float32,
        stream: cuda.CUstream,
    ):
        self.kernel(
            x,
            conv_weight,
            conv_slots,
            fresh,
            accepted,
            conv_state,
            a,
            b,
            a_log,
            dt_bias,
            state,
            starts,
            indices,
            live_seqs,
            live_tokens,
            output,
            z,
            norm_weight,
            delta_rec,
            keys_rec,
            decay_rec,
            x_row_stride,
            a_row_stride,
            b_row_stride,
            conv_slot_stride,
            index_stride,
            state_stride,
            z_row_stride,
            z_head_stride,
            out_row_stride,
            out_head_stride,
            record_width,
            capacity,
            token_capacity,
            scale,
            eps,
        ).launch(
            grid=(self.cluster_size, capacity * self.key_heads, 1),
            block=(self.threads, 1, 1),
            cluster=(self.cluster_size, 1, 1),
            stream=stream,
        )

    @cute.kernel
    def kernel(
        self,
        x: cute.Pointer,
        conv_weight: cute.Pointer,
        conv_slots: cute.Pointer,
        fresh: cute.Pointer,
        accepted: cute.Pointer,
        conv_state: cute.Pointer,
        a: cute.Pointer,
        b: cute.Pointer,
        a_log: cute.Pointer,
        dt_bias: cute.Pointer,
        state: cute.Pointer,
        starts: cute.Pointer,
        indices: cute.Pointer,
        live_seqs: cute.Pointer,
        live_tokens: cute.Pointer,
        output: cute.Pointer,
        z: cute.Pointer,
        norm_weight: cute.Pointer,
        delta_rec: cute.Pointer,
        keys_rec: cute.Pointer,
        decay_rec: cute.Pointer,
        x_row_stride: Int64,
        a_row_stride: Int64,
        b_row_stride: Int64,
        conv_slot_stride: Int64,
        index_stride: Int64,
        state_stride: Int64,
        z_row_stride: Int64,
        z_head_stride: Int64,
        out_row_stride: Int64,
        out_head_stride: Int64,
        record_width: Int64,
        capacity: Int32,
        token_capacity: Int32,
        scale: Float32,
        eps: Float32,
    ):
        cta_id, request_key, _ = cute.arch.block_idx()
        tid, _, _ = cute.arch.thread_idx()
        cta_id = Int32(cta_id)
        g = cta_id // self.tiles
        tile = cta_id % self.tiles
        request = Int32(request_key) // self.key_heads
        key_head = Int32(request_key) % self.key_heads
        v_head = key_head * self.group_size + g
        tid = Int32(tid)
        lane = tid % 32
        warp = tid // 32
        threads = self.threads
        warps = threads // 32
        key_lane = tid % self.key_lanes
        local_row = tid // self.key_lanes
        row = tile * self.block_v + local_row

        smem = (
            cutlass.memory.SmemAllocator()
            if hasattr(cutlass, "memory")
            else cutlass.utils.SmemAllocator()
        )
        # Local V convolution outputs for this CTA's single value head and tile: [local_row, pos].
        conv_v = smem.allocate_tensor(
            Float32,
            cute.make_layout((self.block_v, self.window), stride=(self.window, 1)),
            byte_alignment=16,
        )
        # Cluster-broadcast Q (0) and K (1) for this key_head: [2, pos, 128].
        vectors = smem.allocate_tensor(
            Float32,
            cute.make_layout((2, self.window, 128), stride=(self.window * 128, 128, 1)),
            byte_alignment=16,
        )
        # Recurrence outputs for this CTA's single value head: [pos, 128].
        decoded_all = smem.allocate_tensor(
            Float32,
            cute.make_layout((self.window, 128), stride=(128, 1)),
            byte_alignment=16,
        )
        decay_smem = smem.allocate_tensor(
            Float32, cute.make_layout((self.window,)), byte_alignment=16
        )
        beta_smem = smem.allocate_tensor(
            Float32, cute.make_layout((self.window,)), byte_alignment=16
        )
        inverse_rms = smem.allocate_tensor(
            Float32, cute.make_layout((self.window,)), byte_alignment=16
        )

        # Zero inactive token rows past live_tokens once, owned by request 0's clusters.
        bounded_tokens = cutlass.max(
            Int32(0), cutlass.min(Int32(live_tokens[0]), token_capacity)
        )
        if request == 0:
            token = bounded_tokens + tid // self.block_v
            col = tile * self.block_v + tid % self.block_v
            while token < token_capacity:
                off = (
                    Int64(token) * out_row_stride
                    + Int64(v_head) * out_head_stride
                    + Int64(col)
                )
                output[off] = BFloat16(0.0)
                token += threads // self.block_v

        seqs = Int32(live_seqs[0])
        # Cluster-uniform: every CTA in the cluster shares (request, key_head).
        if request < seqs and request < capacity:
            start = Int32(starts[request])
            end = Int32(starts[request + 1])
            count = end - start
            if count > 0:
                source = Int64(indices[request.to(Int64) * index_stride])

                # Barrier 1: wait for all cluster CTAs before peer st.shared::cluster.
                # Overlap scalar decay & beta calculation for this CTA's single value head.
                cute.arch.cluster_arrive_relaxed()
                if source != self.null:
                    if tid < self.window and tid < count:
                        dec_val = Float32(1.0)
                        beta_val = Float32(0.0)
                        if start >= Int32(0) and start + tid < bounded_tokens:
                            tok = Int64(start + tid)
                            a_scale = cute.math.exp(
                                Float32(a_log[v_head]), fastmath=False
                            )
                            dt_b = Float32(dt_bias[v_head])
                            sp_in = (
                                Float32(a[tok * a_row_stride + Int64(v_head)]) + dt_b
                            )
                            sp = sp_in
                            if sp_in <= Float32(20.0):
                                sp = cute.math.log1p(
                                    cute.math.exp(sp_in, fastmath=False),
                                    fastmath=False,
                                )
                            dec_val = cute.math.exp(-a_scale * sp, fastmath=False)
                            b_val = Float32(b[tok * b_row_stride + Int64(v_head)])
                            beta_val = Float32(BFloat16(_sigmoid_triton(b_val)))
                        decay_smem[tid] = dec_val
                        beta_smem[tid] = beta_val
                        if cutlass.const_expr(not self.in_place):
                            if tile == 0:
                                decay_off = (
                                    Int64(request) * Int64(self.value_heads)
                                    + Int64(v_head)
                                ) * record_width + Int64(tid)
                                decay_rec[decay_off] = dec_val
                cute.arch.cluster_wait()

                # ---- 1. Short convolution: V_g on [0..block_v-1]; Q on g==0; K on g==1 (or g==0 if G==1) ----
                # Every channel across (Q, K, V_0..V_{G-1}) is owned by exactly one CTA and thread.
                slot = Int64(conv_slots[request])
                fresh_value = Int32(fresh[request])
                rollback = cutlass.max(
                    Int32(0),
                    cutlass.min(Int32(accepted[request]) - Int32(1), Int32(self.spec)),
                )
                active_conv = False
                part = Int32(2)
                local_c = Int32(0)
                if tid < self.block_v:
                    active_conv = True
                    part = Int32(2)
                    local_c = tid
                elif tid < 2 * self.block_v:
                    if g == 0:
                        active_conv = True
                        part = Int32(0)
                        local_c = tid - self.block_v
                    elif g == 1:
                        active_conv = True
                        part = Int32(1)
                        local_c = tid - self.block_v
                elif cutlass.const_expr(self.group_size == 1):
                    if tid < 3 * self.block_v:
                        active_conv = True
                        part = Int32(1)
                        local_c = tid - 2 * self.block_v

                if active_conv:
                    column = tile * self.block_v + local_c
                    channel = Int32(0)
                    if part == 0:
                        channel = key_head * 128 + column
                    elif part == 1:
                        channel = (self.key_heads + key_head) * 128 + column
                    else:
                        channel = (2 * self.key_heads + v_head) * 128 + column
                    state_base = (
                        slot * conv_slot_stride + Int64(channel) * self.channel_stride
                    )
                    history = cute.make_rmem_tensor((self.history,), Float32)
                    for position in cutlass.range_constexpr(self.history):
                        history[position] = Float32(0.0)
                        source_position = Int32(position) + rollback
                        if (
                            slot >= 0
                            and fresh_value == 0
                            and source_position < self.capacity_positions
                        ):
                            history[position] = Float32(
                                conv_state[
                                    state_base
                                    + Int64(source_position) * self.position_stride
                                ]
                            )
                    query = cute.make_rmem_tensor((self.window,), Float32)
                    for relative in cutlass.range_constexpr(self.window):
                        query[relative] = Float32(0.0)
                        if (
                            relative < count
                            and start >= Int32(0)
                            and start + relative < bounded_tokens
                        ):
                            query[relative] = Float32(
                                x[
                                    Int64(start + relative) * x_row_stride
                                    + Int64(channel)
                                ]
                            )
                    weights = cute.make_rmem_tensor((self.kernel_size,), Float32)
                    for tap in cutlass.range_constexpr(self.kernel_size):
                        weights[tap] = Float32(
                            conv_weight[Int64(channel) * self.kernel_size + tap]
                        )
                    for relative in cutlass.range_constexpr(self.window):
                        if relative < count:
                            accumulator = Float32(0.0)
                            for tap in cutlass.range_constexpr(self.kernel_size):
                                lag = self.kernel_size - 1 - tap
                                if cutlass.const_expr(relative >= lag):
                                    accumulator = _fma(
                                        query[relative - lag],
                                        weights[tap],
                                        accumulator,
                                    )
                                elif cutlass.const_expr(self.history + relative >= lag):
                                    accumulator = _fma(
                                        history[self.history + relative - lag],
                                        weights[tap],
                                        accumulator,
                                    )
                            convolved = Float32(BFloat16(accumulator))
                            activated = Float32(
                                BFloat16(_mul(_sigmoid_triton(convolved), convolved))
                            )
                            if slot < 0:
                                activated = Float32(0.0)
                            if part == 2:
                                conv_v[local_c, relative] = activated
                            else:
                                target = vectors.iterator + (
                                    (part * self.window + relative) * 128 + column
                                )
                                for peer in cutlass.range_constexpr(self.cluster_size):
                                    _st_cluster(target, Int32(peer), activated)
                    if slot >= 0:
                        for position in cutlass.range_constexpr(self.history):
                            val = Float32(0.0)
                            if cutlass.const_expr(position + 1 < self.history):
                                val = history[position + 1]
                            else:
                                val = query[0]
                            conv_state[
                                state_base + Int64(position) * self.position_stride
                            ] = BFloat16(val)
                        for candidate in cutlass.range_constexpr(self.spec):
                            val = Float32(0.0)
                            if cutlass.const_expr(candidate + 1 < self.window):
                                val = query[candidate + 1]
                            conv_state[
                                state_base
                                + Int64(self.history + candidate) * self.position_stride
                            ] = BFloat16(val)

                # Barrier 2: complete Q/K cluster broadcast; overlap this value head's state load.
                cute.arch.cluster_arrive()
                s = cute.make_rmem_tensor((self.keys_per_thread,), Float32)
                s_base = (
                    source * state_stride
                    + Int64(v_head) * Int64(128 * 128)
                    + Int64(row) * Int64(128)
                )
                state_row_addr = state.toint().to(Int64) + s_base * Int64(4)
                state_vec4 = (state_row_addr & Int64(15)) == Int64(0)
                vec_iters = self.keys_per_thread // 4
                vec_stride = self.key_lanes * 4
                if source != self.null:
                    if state_vec4:
                        for j in cutlass.range_constexpr(vec_iters):
                            k_base = key_lane * 4 + j * vec_stride
                            v0, v1, v2, v3 = ld_global_v4_f32(
                                state_row_addr + Int64(k_base) * Int64(4)
                            )
                            s[j * 4 + 0] = v0
                            s[j * 4 + 1] = v1
                            s[j * 4 + 2] = v2
                            s[j * 4 + 3] = v3
                    else:
                        for j in cutlass.range_constexpr(vec_iters):
                            k_base = key_lane * 4 + j * vec_stride
                            for c in cutlass.range_constexpr(4):
                                s[j * 4 + c] = Float32(
                                    state[s_base + Int64(k_base + c)]
                                )
                cute.arch.cluster_wait()

                # ---- 2. Recurrence (and null-slot fast exit) ----
                if source == self.null:
                    for p_step in cutlass.range_constexpr(
                        (self.window + self.key_lanes - 1) // self.key_lanes
                    ):
                        norm_pos = key_lane + p_step * self.key_lanes
                        if (
                            norm_pos < self.window
                            and norm_pos < count
                            and start >= Int32(0)
                            and start + norm_pos < bounded_tokens
                        ):
                            tok = Int64(start + norm_pos)
                            off = (
                                tok * out_row_stride
                                + Int64(v_head) * out_head_stride
                                + Int64(row)
                            )
                            output[off] = BFloat16(0.0)
                else:
                    # Normalize Q (scaled) and K; CTA 0 writes keys_rec.
                    for step in cutlass.range_constexpr(
                        (self.window + warps - 1) // warps
                    ):
                        pos = warp + step * warps
                        if pos < self.window and pos < count:
                            qsum = Float32(0.0)
                            ksum = Float32(0.0)
                            for j in cutlass.range_constexpr(4):
                                k = lane + j * 32
                                qv = Float32(vectors[0, pos, k])
                                kv = Float32(vectors[1, pos, k])
                                qsum += qv * qv
                                ksum += kv * kv
                            qinv = cute.math.rsqrt(
                                warp_reduce(qsum, _add) + Float32(1.0e-6),
                                fastmath=False,
                            )
                            kinv = cute.math.rsqrt(
                                warp_reduce(ksum, _add) + Float32(1.0e-6),
                                fastmath=False,
                            )
                            for j in cutlass.range_constexpr(4):
                                k = lane + j * 32
                                kn = Float32(vectors[1, pos, k]) * kinv
                                vectors[0, pos, k] = (
                                    Float32(vectors[0, pos, k]) * qinv * scale
                                )
                                vectors[1, pos, k] = kn
                                if cutlass.const_expr(not self.in_place):
                                    if cta_id == 0:
                                        keys_off = (
                                            (
                                                Int64(request) * Int64(self.key_heads)
                                                + Int64(key_head)
                                            )
                                            * record_width
                                            + Int64(pos)
                                        ) * Int64(128) + Int64(k)
                                        keys_rec[keys_off] = kn
                    cute.arch.sync_threads()

                    # Delta-rule recurrence using 128-bit vectorized SMEM loads (ld.shared.v4.f32).
                    twin = g * self.tiles + (Int32(1) - tile)
                    pos_limit = cutlass.min(Int32(self.window), count)
                    for pos in cutlass.range(pos_limit, unroll=1):
                        dec_val = Float32(decay_smem[pos])
                        beta_val = Float32(beta_smem[pos])
                        val = Float32(conv_v[local_row, pos])
                        k_smem_base = vectors.iterator + (
                            (self.window + pos) * 128 + key_lane * 4
                        )
                        q_smem_base = vectors.iterator + (pos * 128 + key_lane * 4)
                        dot = Float32(0.0)
                        for j in cutlass.range_constexpr(vec_iters):
                            k0, k1, k2, k3 = _ld_shared_v4_f32(
                                k_smem_base + j * vec_stride
                            )
                            s0 = s[j * 4 + 0] * dec_val
                            s1 = s[j * 4 + 1] * dec_val
                            s2 = s[j * 4 + 2] * dec_val
                            s3 = s[j * 4 + 3] * dec_val
                            s[j * 4 + 0] = s0
                            s[j * 4 + 1] = s1
                            s[j * 4 + 2] = s2
                            s[j * 4 + 3] = s3
                            dot += s0 * k0 + s1 * k1 + s2 * k2 + s3 * k3
                        dot = warp_reduce(dot, _add, self.key_lanes)
                        delta = (val - dot) * beta_val
                        decoded = Float32(0.0)
                        for j in cutlass.range_constexpr(vec_iters):
                            k0, k1, k2, k3 = _ld_shared_v4_f32(
                                k_smem_base + j * vec_stride
                            )
                            q0, q1, q2, q3 = _ld_shared_v4_f32(
                                q_smem_base + j * vec_stride
                            )
                            s0 = s[j * 4 + 0] + delta * k0
                            s1 = s[j * 4 + 1] + delta * k1
                            s2 = s[j * 4 + 2] + delta * k2
                            s3 = s[j * 4 + 3] + delta * k3
                            s[j * 4 + 0] = s0
                            s[j * 4 + 1] = s1
                            s[j * 4 + 2] = s2
                            s[j * 4 + 3] = s3
                            decoded += s0 * q0 + s1 * q1 + s2 * q2 + s3 * q3
                        decoded = warp_reduce(decoded, _add, self.key_lanes)
                        if key_lane == 0:
                            rounded = Float32(BFloat16(decoded))
                            decoded_all[pos, row] = rounded
                            if cutlass.const_expr(self.tiles == 2):
                                _st_cluster(
                                    decoded_all.iterator + (pos * 128 + row),
                                    twin,
                                    rounded,
                                )
                            if cutlass.const_expr(not self.in_place):
                                delta_off = (
                                    (
                                        Int64(request) * Int64(self.value_heads)
                                        + Int64(v_head)
                                    )
                                    * record_width
                                    + Int64(pos)
                                ) * Int64(128) + Int64(row)
                                delta_rec[delta_off] = delta
                    if cutlass.const_expr(self.in_place):
                        if state_vec4:
                            for j in cutlass.range_constexpr(vec_iters):
                                k_base = key_lane * 4 + j * vec_stride
                                st_global_v4_f32(
                                    state_row_addr + Int64(k_base) * Int64(4),
                                    s[j * 4 + 0],
                                    s[j * 4 + 1],
                                    s[j * 4 + 2],
                                    s[j * 4 + 3],
                                )
                        else:
                            for j in cutlass.range_constexpr(vec_iters):
                                k_base = key_lane * 4 + j * vec_stride
                                for c in cutlass.range_constexpr(4):
                                    state[s_base + Int64(k_base + c)] = s[j * 4 + c]

                    # Barrier 3 (only if tiles == 2; tiles == 1 uses local sync_threads only).
                    # Keep z loads overlapping cluster_arrive/cluster_wait so barrier latency stays hidden.
                    norm_value = Float32(norm_weight[row])
                    z_steps = (self.window + self.key_lanes - 1) // self.key_lanes
                    z_vals = cute.make_rmem_tensor((z_steps,), Float32)
                    if cutlass.const_expr(self.tiles == 2):
                        cute.arch.cluster_arrive()
                        for p_step in cutlass.range_constexpr(z_steps):
                            z_vals[p_step] = Float32(0.0)
                            norm_pos = key_lane + p_step * self.key_lanes
                            if (
                                norm_pos < self.window
                                and norm_pos < count
                                and start >= Int32(0)
                                and start + norm_pos < bounded_tokens
                            ):
                                z_vals[p_step] = Float32(
                                    z[
                                        Int64(start + norm_pos) * z_row_stride
                                        + Int64(v_head) * z_head_stride
                                        + Int64(row)
                                    ]
                                )
                        cute.arch.cluster_wait()
                    else:
                        for p_step in cutlass.range_constexpr(z_steps):
                            z_vals[p_step] = Float32(0.0)
                            norm_pos = key_lane + p_step * self.key_lanes
                            if (
                                norm_pos < self.window
                                and norm_pos < count
                                and start >= Int32(0)
                                and start + norm_pos < bounded_tokens
                            ):
                                z_vals[p_step] = Float32(
                                    z[
                                        Int64(start + norm_pos) * z_row_stride
                                        + Int64(v_head) * z_head_stride
                                        + Int64(row)
                                    ]
                                )
                        cute.arch.sync_threads()

                    # ---- 3. Gated RMSNorm (single warp pass, Triton butterfly order) ----
                    if warp < self.window and warp < count:
                        pos = warp
                        sums = cute.make_rmem_tensor((4,), Float32)
                        for w in cutlass.range_constexpr(4):
                            val = Float32(decoded_all[pos, w * 32 + lane])
                            sq = _mul(val, val)
                            for level in cutlass.range_constexpr(5):
                                sq = _addrn(
                                    sq,
                                    cute.arch.shuffle_sync_bfly(sq, offset=16 >> level),
                                )
                            sums[w] = sq
                        total = _addrn(
                            _addrn(sums[0], sums[2]),
                            _addrn(sums[1], sums[3]),
                        )
                        if lane == 0:
                            inverse_rms[pos] = _rsqrt_ftz(
                                _addrn(eps, _div_full(total, Float32(128.0)))
                            )
                    cute.arch.sync_threads()

                    for p_step in cutlass.range_constexpr(z_steps):
                        norm_pos = key_lane + p_step * self.key_lanes
                        if (
                            norm_pos < self.window
                            and norm_pos < count
                            and start >= Int32(0)
                            and start + norm_pos < bounded_tokens
                        ):
                            tok = Int64(start + norm_pos)
                            off = (
                                tok * out_row_stride
                                + Int64(v_head) * out_head_stride
                                + Int64(row)
                            )
                            normalized = _mul(
                                Float32(inverse_rms[norm_pos]),
                                Float32(decoded_all[norm_pos, row]),
                            )
                            norm_bf16 = BFloat16(normalized)
                            if cutlass.const_expr(self.norm_type is BFloat16):
                                weighted = Float32(
                                    BFloat16(_mul(Float32(norm_bf16), norm_value))
                                )
                            else:
                                weighted = _mul(Float32(norm_bf16), norm_value)
                            gate = _sigmoid_triton(z_vals[p_step])
                            if cutlass.const_expr(not self.sigmoid_gate):
                                gate = _mul(gate, z_vals[p_step])
                            output[off] = BFloat16(_mul(weighted, gate))


def _vtypes(query: QwenFusedVerifyQuery):
    return (
        BFloat16,  # x
        _numeric_type(getattr(torch, query.conv_weight_dtype)),  # conv_weight
        _numeric_type(getattr(torch, query.conv_slots_dtype)),  # conv_slots
        Uint8,  # fresh
        Int32,  # accepted
        BFloat16,  # conv_state
        BFloat16,  # a
        BFloat16,  # b
        _numeric_type(getattr(torch, query.a_log_dtype)),  # a_log
        _numeric_type(getattr(torch, query.dt_bias_dtype)),  # dt_bias
        Float32,  # recurrent_state
        Int32,  # starts
        _numeric_type(getattr(torch, query.state_indices_dtype)),  # indices
        Int32,  # live_seqs
        Int32,  # live_tokens
        BFloat16,  # output
        BFloat16,  # z
        _numeric_type(getattr(torch, query.norm_weight_dtype)),  # norm_weight
        Float32,  # delta_rec
        Float32,  # keys_rec
        Float32,  # decay_rec
    )


def _compile_qwen_fused_verify(query_dict: dict[str, object], device_ordinal: int):
    """Importable compile factory for ``plan_qwen_fused_verify`` (runs in CompilePool)."""
    from b12x._lib.compile_plan import attach_programs

    query = QwenFusedVerifyQuery(**dict(query_dict))
    vtypes = _vtypes(query)
    key = (
        query.key_heads,
        query.value_heads,
        query.window,
        query.block_v,
        query.max_speculative_tokens,
        query.conv_channel_stride,
        query.conv_position_stride,
        query.null_state_index,
        query.in_place,
        query.sigmoid_gate,
        query.conv_weight_dtype,
        query.norm_weight_dtype,
        query.a_log_dtype,
        query.dt_bias_dtype,
        query.state_indices_dtype,
        query.conv_slots_dtype,
    )
    with torch.cuda.device(int(device_ordinal)):
        kernel = _QwenFusedVerify(query)
        launch = b12x_compile(
            kernel,
            *(_fake_pointer(t) for t in vtypes),
            *(Int64(1) for _ in range(11)),
            Int32(1),
            Int32(1),
            Float32(1.0),
            Float32(1e-6),
            current_cuda_stream(),
            compile_spec=KernelCompileSpec.from_key(
                "sequence.gdn_decode.qwen_fused_verify", 5, key
            ),
        )
    return attach_programs(launch, launch)


@dataclass(frozen=True)
class _PreparedQwenFusedVerifyState:
    query: QwenFusedVerifyQuery
    launch: object
    vtypes: tuple[type[cutlass.Numeric], ...]
    device: torch.device

    def run_tensors(
        self,
        x: torch.Tensor,
        conv_weight: torch.Tensor,
        conv_slots: torch.Tensor,
        fresh: torch.Tensor,
        accepted: torch.Tensor,
        conv_state: torch.Tensor,
        a: torch.Tensor,
        b: torch.Tensor,
        a_log: torch.Tensor,
        dt_bias: torch.Tensor,
        recurrent_state: torch.Tensor,
        query_start_loc: torch.Tensor,
        state_indices: torch.Tensor,
        num_seqs: torch.Tensor,
        num_tokens: torch.Tensor,
        output: torch.Tensor,
        z: torch.Tensor,
        norm_weight: torch.Tensor,
        delta: torch.Tensor | None,
        keys: torch.Tensor | None,
        decay: torch.Tensor | None,
        *,
        eps: float,
        scale: float,
    ) -> None:
        query = self.query
        channels = (2 * query.key_heads + query.value_heads) * 128
        depth = 3 + query.max_speculative_tokens
        if (
            state_indices.ndim not in (1, 2)
            or state_indices.shape[0] <= 0
            or (state_indices.ndim == 2 and state_indices.shape[1] <= 0)
        ):
            raise ValueError("Qwen fused verify requires 1D/2D non-empty state_indices")
        capacity = int(state_indices.shape[0])
        if output.ndim != 3 or output.shape[0] <= 0:
            raise ValueError("Qwen fused verify requires 3D non-empty output")
        token_capacity = int(output.shape[0])
        if query.in_place:
            delta_t = keys_t = decay_t = recurrent_state
            record_width = query.window
        else:
            if delta is None or keys is None or decay is None:
                raise ValueError(
                    "recorded Qwen fused verify requires delta, keys, and decay tensors"
                )
            delta_t, keys_t, decay_t = delta, keys, decay
            if delta_t.ndim != 4 or keys_t.ndim != 4 or decay_t.ndim != 3:
                raise ValueError(
                    "recorded Qwen fused verify requires 4D delta/keys and 3D decay buffers"
                )
            record_width = int(delta_t.shape[2])
            if (
                delta_t.shape[0] < capacity
                or keys_t.shape[0] < capacity
                or decay_t.shape[0] < capacity
                or delta_t.shape[1:] != (query.value_heads, record_width, 128)
                or keys_t.shape[1:] != (query.key_heads, record_width, 128)
                or decay_t.shape[1:] != (query.value_heads, record_width)
                or delta_t.dtype is not torch.float32
                or keys_t.dtype is not torch.float32
                or decay_t.dtype is not torch.float32
                or not (
                    delta_t.is_contiguous()
                    and keys_t.is_contiguous()
                    and decay_t.is_contiguous()
                )
                or record_width < query.window
            ):
                raise ValueError(
                    "recorded Qwen fused verify requires contiguous FP32 per-request record buffers"
                )
        if (
            x.shape != (token_capacity, channels)
            or a.shape != (token_capacity, query.value_heads)
            or b.shape != (token_capacity, query.value_heads)
            or z.shape != (token_capacity, query.value_heads, 128)
            or output.shape != (token_capacity, query.value_heads, 128)
            or recurrent_state.ndim != 4
            or recurrent_state.shape[0] <= 0
            or recurrent_state.shape[1:] != (query.value_heads, 128, 128)
            or conv_state.ndim != 3
            or conv_state.shape[0] <= 0
            or conv_state.shape[1:] != (channels, depth)
            or conv_weight.shape != (channels, 4)
            or norm_weight.shape != (128,)
            or a_log.shape != (query.value_heads,)
            or dt_bias.shape != (query.value_heads,)
            or conv_slots.ndim != 1
            or conv_slots.shape[0] < capacity
            or fresh.ndim != 1
            or fresh.shape[0] < capacity
            or accepted.ndim != 1
            or accepted.shape[0] < capacity
            or query_start_loc.ndim != 1
            or query_start_loc.shape[0] < capacity + 1
            or num_seqs.numel() < 1
            or num_tokens.numel() < 1
        ):
            raise ValueError(
                "Qwen fused verify tensor shapes do not match prepared geometry"
            )
        if (
            conv_state.stride(1) != query.conv_channel_stride
            or conv_state.stride(2) != query.conv_position_stride
        ):
            raise ValueError(
                "Qwen fused verify conv_state differs from prepared strides or depth"
            )
        conv_slot_span = (
            (channels - 1) * query.conv_channel_stride
            + (depth - 1) * query.conv_position_stride
            + 1
        )
        rec_slot_span = query.value_heads * 128 * 128
        if (
            conv_state.stride(0) < conv_slot_span
            or recurrent_state.stride(0) < rec_slot_span
            or output.stride(1) < 128
            or output.stride(0) < query.value_heads * output.stride(1)
        ):
            raise ValueError(
                "Qwen fused verify mutable operands must have non-overlapping strides"
            )
        if (
            x.stride(0) < 0
            or x.stride(1) != 1
            or a.stride(0) < 0
            or a.stride(1) != 1
            or b.stride(0) < 0
            or b.stride(1) != 1
            or z.stride(0) < 0
            or z.stride(1) < 0
            or z.stride(2) != 1
            or output.stride(2) != 1
            or state_indices.stride(0) < 0
            or recurrent_state.stride()[1:] != (128 * 128, 128, 1)
            or not (
                conv_weight.is_contiguous()
                and conv_slots.is_contiguous()
                and fresh.is_contiguous()
                and accepted.is_contiguous()
                and a_log.is_contiguous()
                and dt_bias.is_contiguous()
                and query_start_loc.is_contiguous()
                and num_seqs.is_contiguous()
                and num_tokens.is_contiguous()
                and norm_weight.is_contiguous()
            )
        ):
            raise ValueError(
                "Qwen fused verify requires valid non-negative strides, contiguous metadata, and packed FP32 state"
            )
        if (
            x.dtype is not torch.bfloat16
            or conv_state.dtype is not torch.bfloat16
            or a.dtype is not torch.bfloat16
            or b.dtype is not torch.bfloat16
            or z.dtype is not torch.bfloat16
            or output.dtype is not torch.bfloat16
            or recurrent_state.dtype is not torch.float32
            or fresh.dtype not in (torch.bool, torch.uint8)
            or accepted.dtype is not torch.int32
            or query_start_loc.dtype is not torch.int32
            or num_seqs.dtype is not torch.int32
            or num_tokens.dtype is not torch.int32
            or conv_weight.dtype is not getattr(torch, query.conv_weight_dtype)
            or conv_slots.dtype is not getattr(torch, query.conv_slots_dtype)
            or a_log.dtype is not getattr(torch, query.a_log_dtype)
            or dt_bias.dtype is not getattr(torch, query.dt_bias_dtype)
            or state_indices.dtype is not getattr(torch, query.state_indices_dtype)
            or norm_weight.dtype is not getattr(torch, query.norm_weight_dtype)
        ):
            raise ValueError(
                "Qwen fused verify tensor dtypes do not match prepared plan"
            )
        if not (math.isfinite(scale) and scale > 0 and math.isfinite(eps) and eps > 0):
            raise ValueError("Qwen fused verify requires finite positive scale and eps")
        fresh_u8 = fresh.view(torch.uint8)
        tensors = (
            x,
            conv_weight,
            conv_slots,
            fresh_u8,
            accepted,
            conv_state,
            a,
            b,
            a_log,
            dt_bias,
            recurrent_state,
            query_start_loc,
            state_indices,
            num_seqs,
            num_tokens,
            output,
            z,
            norm_weight,
            delta_t,
            keys_t,
            decay_t,
        )
        if any(t.device != self.device for t in tensors):
            raise ValueError(f"Qwen fused verify requires all tensors on {self.device}")
        checked_operands = [
            ("x", x),
            ("conv_weight", conv_weight),
            ("conv_slots", conv_slots),
            ("fresh", fresh_u8),
            ("accepted", accepted),
            ("conv_state", conv_state),
            ("a", a),
            ("b", b),
            ("a_log", a_log),
            ("dt_bias", dt_bias),
            ("recurrent_state", recurrent_state),
            ("query_start_loc", query_start_loc),
            ("state_indices", state_indices),
            ("num_seqs", num_seqs),
            ("num_tokens", num_tokens),
            ("output", output),
            ("z", z),
            ("norm_weight", norm_weight),
        ]
        if query.in_place:
            mutable = frozenset(("conv_state", "recurrent_state", "output"))
        else:
            checked_operands.extend(
                (("delta", delta_t), ("keys", keys_t), ("decay", decay_t))
            )
            mutable = frozenset(("conv_state", "output", "delta", "keys", "decay"))
        paged = frozenset(("conv_state", "recurrent_state"))
        paged_span_bytes = {
            "conv_state": conv_slot_span * conv_state.element_size(),
            "recurrent_state": rec_slot_span * recurrent_state.element_size(),
        }
        for idx, (left_name, left) in enumerate(checked_operands):
            for right_name, right in checked_operands[idx + 1 :]:
                if left_name not in mutable and right_name not in mutable:
                    continue
                if left_name in paged and right_name in paged:
                    overlapped = _paged_overlaps(left, right)
                    if not overlapped and _overlaps(left, right):
                        step = left.stride(0) * left.element_size()
                        delta_bytes = (right.data_ptr() - left.data_ptr()) % step
                        overlapped = (
                            delta_bytes < paged_span_bytes[left_name]
                            or step - delta_bytes < paged_span_bytes[right_name]
                        )
                else:
                    overlapped = _overlaps(left, right)
                if overlapped:
                    raise ValueError(
                        f"Qwen fused verify operands {left_name} and {right_name} must not overlap"
                    )
        ptrs = tuple(
            _pointer(t, ty) for t, ty in zip(tensors, self.vtypes, strict=True)
        )
        with torch.cuda.device(self.device):
            self.launch(
                *ptrs,
                x.stride(0),
                a.stride(0),
                b.stride(0),
                conv_state.stride(0),
                state_indices.stride(0),
                recurrent_state.stride(0),
                z.stride(0),
                z.stride(1),
                output.stride(0),
                output.stride(1),
                record_width,
                capacity,
                token_capacity,
                float(scale),
                float(eps),
                current_cuda_stream(),
            )


_QWEN_FUSED_VERIFY_CONTRACT = None


def _qwen_fused_verify_contract():
    global _QWEN_FUSED_VERIFY_CONTRACT
    if _QWEN_FUSED_VERIFY_CONTRACT is None:
        from b12x.preparation import make_fixed_contract

        _QWEN_FUSED_VERIFY_CONTRACT = make_fixed_contract(
            component_id="sequence.qwen_fused_verify",
            query_type=QwenFusedVerifyQuery,
            backend="cutedsl",
        )
    return _QWEN_FUSED_VERIFY_CONTRACT


def _dtype_name(dtype: torch.dtype) -> str:
    _numeric_type(dtype)
    return str(dtype).removeprefix("torch.")


def plan_qwen_fused_verify(
    *,
    device: torch.device,
    key_heads: int,
    value_heads: int,
    window: int,
    max_speculative_tokens: int,
    conv_state: torch.Tensor,
    conv_weight: torch.Tensor,
    norm_weight: torch.Tensor,
    a_log: torch.Tensor,
    dt_bias: torch.Tensor,
    state_indices: torch.Tensor,
    conv_slots: torch.Tensor,
    in_place: bool = False,
    gate_activation: str = "sigmoid",
    null_state_index: int | None = 0,
    block_v: int | None = None,
    dependencies: tuple[str, ...] = (),
) -> Plan:
    """Declare a first-class PreparationSession Plan for fused Qwen GDN verify/decode."""
    from b12x._lib.compile_plan import attach_programs, load_programs
    from b12x._lib.compile_pool import CompileJob
    from b12x.preparation import MemoryRequirements
    from b12x.preparation.types import custom_plan

    device = torch.device(device)
    if device.type != "cuda":
        raise ValueError(f"Qwen fused verify requires a CUDA device, got {device}")
    if device.index is None:
        device = torch.device("cuda", torch.cuda.current_device())
    if not is_qwen_fused_verify_supported(device):
        raise RuntimeError(
            f"Qwen fused verify requires SM90+ CUDA device with CuTeDSL, got {device}"
        )
    for name, value in (
        ("key_heads", key_heads),
        ("value_heads", value_heads),
        ("window", window),
        ("max_speculative_tokens", max_speculative_tokens),
    ):
        if type(value) is not int:
            raise TypeError(f"Qwen fused verify {name} must be an int")
    if type(in_place) is not bool:
        raise TypeError("Qwen fused verify in_place must be a bool")
    if block_v is not None and type(block_v) is not int:
        raise TypeError("Qwen fused verify block_v must be an int or None")
    if null_state_index is not None and type(null_state_index) is not int:
        raise TypeError("Qwen fused verify null_state_index must be an int or None")
    if key_heads <= 0 or value_heads <= 0 or value_heads % key_heads != 0:
        raise ValueError(
            "Qwen fused verify requires value_heads divisible by key_heads"
        )
    group_size = value_heads // key_heads
    if not 1 <= window <= 8:
        raise ValueError("Qwen fused verify supports window in [1, 8]")
    if not 0 <= max_speculative_tokens <= 15:
        raise ValueError("Qwen fused verify supports 0..15 speculative tokens")
    if window > max_speculative_tokens + 1:
        raise ValueError("Qwen fused verify window exceeds convolution state capacity")
    if gate_activation not in ("sigmoid", "silu"):
        raise ValueError("Qwen fused verify gate_activation must be sigmoid or silu")
    if null_state_index is not None:
        null_index = null_state_index
        if not -(1 << 63) <= null_index < (1 << 63):
            raise ValueError(
                "Qwen fused verify null_state_index must fit in signed int64"
            )
    else:
        null_index = -1
    channels = (2 * key_heads + value_heads) * 128
    depth = 3 + max_speculative_tokens
    float_dtypes = (torch.bfloat16, torch.float32)
    int_dtypes = (torch.int32, torch.int64)
    if (
        conv_weight.shape != (channels, 4)
        or not conv_weight.is_contiguous()
        or conv_weight.dtype not in float_dtypes
    ):
        raise ValueError(
            "Qwen fused verify requires contiguous BF16/FP32 [channels, 4] conv_weight"
        )
    if (
        norm_weight.shape != (128,)
        or not norm_weight.is_contiguous()
        or norm_weight.dtype not in float_dtypes
    ):
        raise ValueError(
            "Qwen fused verify requires contiguous BF16/FP32 [128] norm_weight"
        )
    if (
        a_log.shape != (value_heads,)
        or not a_log.is_contiguous()
        or a_log.dtype not in float_dtypes
    ):
        raise ValueError(
            "Qwen fused verify requires contiguous BF16/FP32 [value_heads] a_log"
        )
    if (
        dt_bias.shape != (value_heads,)
        or not dt_bias.is_contiguous()
        or dt_bias.dtype not in float_dtypes
    ):
        raise ValueError(
            "Qwen fused verify requires contiguous BF16/FP32 [value_heads] dt_bias"
        )
    if (
        state_indices.ndim not in (1, 2)
        or state_indices.shape[0] <= 0
        or (state_indices.ndim == 2 and state_indices.shape[1] <= 0)
        or state_indices.dtype not in int_dtypes
    ):
        raise ValueError(
            "Qwen fused verify requires non-empty int32/int64 1D/2D state_indices"
        )
    if (
        conv_slots.ndim != 1
        or conv_slots.shape[0] < state_indices.shape[0]
        or not conv_slots.is_contiguous()
        or conv_slots.dtype not in int_dtypes
    ):
        raise ValueError(
            "Qwen fused verify requires contiguous int32/int64 1D conv_slots covering state_indices"
        )
    if (
        conv_state.ndim != 3
        or conv_state.shape[0] <= 0
        or conv_state.shape[1:] != (channels, depth)
        or conv_state.dtype is not torch.bfloat16
    ):
        raise ValueError(
            "Qwen fused verify requires non-empty BF16 conv_state matching geometry"
        )
    channel_stride = int(conv_state.stride(1))
    position_stride = int(conv_state.stride(2))
    if (
        channel_stride <= 0
        or position_stride <= 0
        or (
            channel_stride < depth * position_stride
            and position_stride < channels * channel_stride
        )
    ):
        raise ValueError(
            "Qwen fused verify conv_state requires positive non-overlapping inner strides"
        )
    if block_v is None:
        # When capacity * value_heads < 96, splitting each value head across 2 CTAs
        # (block_v=64, 256 threads, cluster=2*group_size) doubles SM parallelism.
        # At >= 96 value heads, block_v=128 (512 threads, cluster=group_size) fills
        # the GPU while eliminating the inter-CTA RMSNorm exchange and barrier.
        capacity = int(state_indices.shape[0])
        block_v = 64 if (2 * group_size <= 8 and capacity * value_heads < 96) else 128
    block_v = int(block_v)
    if block_v not in (64, 128):
        raise ValueError("Qwen fused verify requires block_v 64 or 128")
    if (128 // block_v) * group_size > 8:
        raise ValueError(
            "Qwen fused verify cluster size (128 // block_v) * group_size must be <= 8"
        )

    query = QwenFusedVerifyQuery(
        key_heads=key_heads,
        value_heads=value_heads,
        window=window,
        block_v=block_v,
        max_speculative_tokens=max_speculative_tokens,
        conv_channel_stride=channel_stride,
        conv_position_stride=position_stride,
        null_state_index=null_index,
        in_place=bool(in_place),
        sigmoid_gate=gate_activation == "sigmoid",
        conv_weight_dtype=_dtype_name(conv_weight.dtype),
        norm_weight_dtype=_dtype_name(norm_weight.dtype),
        a_log_dtype=_dtype_name(a_log.dtype),
        dt_bias_dtype=_dtype_name(dt_bias.dtype),
        state_indices_dtype=_dtype_name(state_indices.dtype),
        conv_slots_dtype=_dtype_name(conv_slots.dtype),
    )
    contract = _qwen_fused_verify_contract()
    query_dict = contract.encode_query(query)

    def compile_jobs(_config, _detected_device):
        return (
            CompileJob.create(
                "b12x.sequence.gdn_decode._qwen_fused_verify:_compile_qwen_fused_verify",
                query_dict,
                CompileJob.DEVICE_ORDINAL,
            ),
        )

    def materialize(_selection, detected_device):
        launch = _compile_qwen_fused_verify(query_dict, detected_device.ordinal)
        load_programs(launch)
        state = _PreparedQwenFusedVerifyState(
            query=query,
            launch=launch,
            vtypes=_vtypes(query),
            device=torch.device("cuda", detected_device.ordinal),
        )
        return attach_programs(state, launch)

    return custom_plan(
        contract=contract,
        query=query,
        device=device,
        dependencies=tuple(dependencies),
        compile_jobs=compile_jobs,
        memory_requirements=lambda _config, _device: MemoryRequirements(),
        materialize=materialize,
    )


__all__ = [
    "QwenFusedVerifyQuery",
    "is_qwen_fused_verify_supported",
    "plan_qwen_fused_verify",
]
