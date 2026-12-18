"""MoETinyDecodeKernelBackend — small-batch W4A8-MX MoE decode for SM120.

Reads the N256/K128 in-place-repacked weight storage (the ``rp`` layout
produced by ``_logical_weight_to_w4a8_rp_inplace``) and E8M0 ``sfb`` grids
directly (inverse mappings verified in
``tests/test_w4a8_rp_inverse_mapping.py``), with BF16 activations (no input
quantization) and FP32 accumulation. Admits ``1 <= m <= 4`` in general and
``1 <= m <= 8`` for sparse ``clamped_relu2`` layers with at least 256 experts.

Execution uses two non-cooperative kernel launches with optional SM120
Programmatic Dependent Launch (PDL): FC1 computes gate+up (or ungated)
projections into an FP32 intermediate buffer and emits
``griddepcontrol.launch_dependents`` when PDL is enabled; FC2 prefetches its
first W2 weight tile and scales into L2, waits at ``griddepcontrol.wait``,
cooperatively loads and activates the intermediate slice into shared memory as
packed ``f16x2`` pairs, and folds router-weighted partials into the BF16 output
via scatter-add. The wrapper zeroes the intermediate and output buffers before
launch; there are no grid spin-barriers or CTA co-residency assumptions.

Thread mapping (256 threads/CTA): one ``rp`` ``(nt, kt)`` tile is 4096
contiguous int32 words whose flat index decomposes as
``k32<<10 | n8c<<7 | r8<<4 | cgrp<<2 | n8i``. Thread
``t = (n8c=t>>5, r8=(t>>2)&7, cgrp=t&3)`` issues one 16 B ``ld.global.nc.v4``
per ``k32`` covering all four ``n8i=0..3`` rows at once—so a warp (fixed
``n8c``) covers a coalesced 512 B run per ``k32``—and the 4-lane ``cgrp``
butterfly reduces across the K dimension.

The preparation rotation normalizes both declared ``w13`` layouts to the same
``rp`` tile order (tiles ``[0, N/256)`` hold up rows, ``[N/256, 2N/256)`` hold
gate rows of the same channels), so FC1 stores gated intermediate rows through
``(p + n) % 2n`` and FC2 reads gate at ``[0, n)`` and up at ``[n, 2n)``.

``swiglu_limit`` and ``relu2_clamp_scale`` are compile-time specializations on
phase 2. When ``swiglu_limit`` is set, FC2 clamps gate to ``max=limit`` and up
to ``[-limit, limit]`` before SiLU, matching ``reference._apply_gated_activation``
and the compact W4A8 micro activation; without it, FC2 computes plain SiLU-GLU.
"""

from __future__ import annotations

import math

import cutlass
import cutlass.cute as cute
import torch
from cutlass import Float32, Uint32
from cutlass.cutlass_dsl import Int32, Int64
from b12x.moe._shared.kernels.routing_ids import local_expert_id

from b12x._lib.utils.device import current_cuda_stream
from b12x._lib.utils.pointers import make_ptr
from b12x._lib.intrinsics.atomics import (
    cvt_bf16x2_to_f16x2,
    red_add_global_f32,
    scatter_add_bf16x2,
    st_shared_u32,
)
from b12x._lib.intrinsics.conversion import (
    cvt_e8m0_to_f32,
    pack_f32x2_to_f16x2,
    round_satfinite_bf16_f32,
)
from b12x._lib.intrinsics.dot import fp4_dot4_sum_f32acc
from b12x._lib.intrinsics.memory import (
    get_ptr_as_int64,
    ld_global_nc_u32,
    ld_global_nc_v2_u32,
    ld_global_nc_v4_u32,
    ld_global_v4_f32,
    ld_shared_v2_u32,
    ld_shared_v4_u32,
    prefetch_global_l2,
    shared_ptr_to_u32,
    st_global_f32,
)
from b12x._lib.intrinsics.mma import e2m1x8_unsplit_nibbles
from b12x._lib.intrinsics.reduction import warp_reduce
from b12x.moe._shared.kernels.activations import (
    CLAMPED_RELU2,
    is_gated_moe_activation,
    normalize_relu2_clamp_scale_for_activation,
)
from b12x.moe._shared.kernels.w4a8.weights import (
    W4A8_DEFAULT_WEIGHT_PACK,
    W4A8_WEIGHT_PACK_CANONICAL_PRESPLIT,
    get_compiled_w4a8_weight_pack,
    normalize_w4a8_weight_pack,
    require_compiled_w4a8_weight_pack,
    require_matching_w4a8_weight_pack,
)

_BLOCK_THREADS = 256
_FC1_KT_PER_TASK = 4
_FC2_KT_PER_TASK = 2
_TINY_DECODE_MAX_TOKENS = 4
_TINY_DECODE_SPARSE_CLAMPED_RELU2_MAX_TOKENS = 8
_TINY_DECODE_SPARSE_MIN_EXPERTS = 256


def tiny_decode_max_tokens(activation: str, num_experts: int | None = None) -> int:
    """Return the token-count upper bound for ``MoETinyDecodeKernelBackend``.

    Sparse ``clamped_relu2`` layers with at least 256 experts admit up to 8
    tokens so low per-expert occupancy avoids M16 tensor-core tile padding.
    All other activations and smaller expert counts retain the 4-token cap.
    """
    if (
        activation == CLAMPED_RELU2
        and num_experts is not None
        and int(num_experts) >= _TINY_DECODE_SPARSE_MIN_EXPERTS
    ):
        return _TINY_DECODE_SPARSE_CLAMPED_RELU2_MAX_TOKENS
    return _TINY_DECODE_MAX_TOKENS


class MoETinyDecodeKernelBackend:
    """Tiny-M (decode) W4A8-MX kernel reading the repacked weight layout."""

    def __init__(
        self,
        *,
        activation: str = "silu",
        w13_layout: str = "w31",
        compile_time_phase: int = 1,
        swiglu_limit: float | None = None,
        relu2_clamp_scale: float | None = None,
        weight_pack: str = W4A8_DEFAULT_WEIGHT_PACK,
        use_pdl: bool = False,
    ):
        if activation not in ("silu", CLAMPED_RELU2):
            raise ValueError(
                f"tiny_decode supports silu or clamped_relu2, got {activation!r}"
            )
        if int(compile_time_phase) not in (1, 2):
            raise ValueError(f"unsupported tiny_decode phase {compile_time_phase!r}")
        if activation == CLAMPED_RELU2:
            if swiglu_limit is not None:
                raise ValueError("tiny_decode swiglu_limit requires silu")
            if int(compile_time_phase) == 1:
                if relu2_clamp_scale is not None:
                    raise ValueError(
                        "tiny_decode relu2_clamp_scale applies to phase 2 only"
                    )
            else:
                relu2_clamp_scale = normalize_relu2_clamp_scale_for_activation(
                    activation, relu2_clamp_scale
                )
        else:
            if relu2_clamp_scale is not None:
                raise ValueError(
                    "relu2_clamp_scale is only valid for activation='clamped_relu2'"
                )
            if swiglu_limit is not None:
                # Only FC2 applies the activation; FC1 has no clamp specialization.
                if int(compile_time_phase) != 2:
                    raise ValueError("tiny_decode swiglu_limit applies to phase 2 only")
                swiglu_limit = float(swiglu_limit)
                if not math.isfinite(swiglu_limit) or swiglu_limit <= 0.0:
                    raise ValueError(
                        f"swiglu_limit must be positive and finite, got {swiglu_limit}"
                    )
        self.weight_pack = normalize_w4a8_weight_pack(weight_pack)
        self.canonical_presplit = (
            self.weight_pack == W4A8_WEIGHT_PACK_CANONICAL_PRESPLIT
        )
        self.compile_time_phase = int(compile_time_phase)
        self.activation = activation
        self.is_gated = is_gated_moe_activation(activation)
        self.is_clamped_relu2 = activation == CLAMPED_RELU2
        self.w13_layout = w13_layout
        self.swiglu_limit = swiglu_limit
        self.relu2_clamp_scale = relu2_clamp_scale
        self.relu2_inv_clamp_scale = (
            None if relu2_clamp_scale is None else 1.0 / float(relu2_clamp_scale)
        )
        self.use_pdl = bool(use_pdl)
        self._cfg_key = None
        self._c = None
        self._fc2_act_smem_words = 0
        self.grid_x = 0

    def configure(
        self,
        m: int,
        k: int,
        n: int,
        num_topk: int,
        weight_E: int,
        *,
        device: torch.device | None = None,
    ) -> None:
        del device
        # Weights arrive in the ceil-tiled rp layout: partial 256-row / 128-col
        # tiles are stored zero-filled, so any n % 32 shard works. FC1's
        # zero rows contribute exact +0.0 through the rotated scatter-add;
        # FC2 bounds its intermediate loads by k2_tail_g32 (see the kernel).
        if k % 256 != 0 or n % 32 != 0:
            raise ValueError("tiny_decode requires k % 256 == 0 and n % 32 == 0")
        max_m = tiny_decode_max_tokens(self.activation, weight_E)
        if m < 1 or m > max_m:
            raise ValueError(f"tiny_decode supports 1 <= m <= {max_m}")
        rt = m * num_topk
        kt13 = k // 128
        kt2 = -(-n // 128)
        inter_stride = (2 * n) if self.is_gated else n
        nt13 = -(-inter_stride // 256)
        fc1_kt_per_task = _FC1_KT_PER_TASK if kt13 % _FC1_KT_PER_TASK == 0 else 2
        # FC2 walks the intermediate dim in per-task groups of K tiles. Odd
        # tile counts (e.g. n=384 -> 3 tiles from GLM 2048/TP6 padded shards)
        # drop to one tile per task; partials are scatter-added, so the task
        # split does not change results.
        fc2_kt_per_task = _FC2_KT_PER_TASK if kt2 % _FC2_KT_PER_TASK == 0 else 1
        cfg = dict(
            m=m,
            k=k,
            n=n,
            two_n=2 * n,
            inter_stride=inter_stride,
            num_topk=num_topk,
            weight_E=weight_E,
            rt=rt,
            nt13=nt13,
            kt13=kt13,
            fc1_kt_per_task=fc1_kt_per_task,
            fc1_ktg=kt13 // fc1_kt_per_task,
            nt2=k // 256,
            kt2=kt2,
            # Index of the partial FC2 K tile (== kt2 when none) and how many
            # 32-value groups of it are logically valid.
            kt2_full=n // 128,
            k2_tail_g32=(n % 128) // 32,
            # Half-aligned rp storage: each gated half is zero-padded to a
            # 128-row boundary (up at [0, n_pad128), gate at [n_pad128, ...)).
            n_pad128=kt2 * 128,
            fc2_kt_per_task=fc2_kt_per_task,
            fc2_ktg=kt2 // fc2_kt_per_task,
            w13_words=nt13 * kt13 * 4096,
            w2_words=(k // 256) * kt2 * 4096,
            sfb13_bytes=nt13 * kt13 * 1024,
            sfb2_bytes=(k // 256) * kt2 * 1024,
            fc1_tasks=rt * nt13 * (kt13 // fc1_kt_per_task),
            fc2_tasks=rt * (k // 256) * (kt2 // fc2_kt_per_task),
        )
        self._c = cfg
        self._fc2_act_smem_words = cfg["fc2_kt_per_task"] * 64
        self._cfg_key = tuple(sorted(cfg.items()))
        self.grid_x = (
            cfg["fc1_tasks"] if self.compile_time_phase == 1 else cfg["fc2_tasks"]
        )

    @property
    def __cache_key__(self):
        base = (
            self.activation,
            self.w13_layout,
            self.compile_time_phase,
            self._cfg_key,
            self.grid_x,
            self.use_pdl,
            self.swiglu_limit,
            self.weight_pack,
        )
        if self.relu2_clamp_scale is not None:
            return base + (("relu2_clamp_scale", self.relu2_clamp_scale),)
        return base

    @cute.jit
    def _clamp_gate_up(self, gate: Float32, up: Float32):
        """SwiGLU input clamp: gate to max=limit, up to [-limit, limit]."""
        limit = Float32(self.swiglu_limit)
        gate = cutlass.min(gate, limit)
        up = cutlass.max(cutlass.min(up, limit), -limit)
        return gate, up

    @cute.jit
    def _activate_gated_elem(self, gate: Float32, up: Float32, rw: Float32) -> Float32:
        """Router-weighted SiLU-GLU activation for one intermediate channel."""
        g = gate
        u = up
        if cutlass.const_expr(self.swiglu_limit is not None):
            g, u = self._clamp_gate_up(g, u)
        s = Float32(1.0) / (Float32(1.0) + cute.math.exp(-g, fastmath=False))
        return s * g * u * rw

    @cute.jit
    def _clamped_relu2(self, x: Float32) -> Float32:
        """Tanh-clamped squared ReLU with BF16 intermediate rounding.

        Guarding on ``x > 0.0`` is bitwise identical to
        ``fmax(round_satfinite_bf16_f32(scale * tanh(x / scale)), 0.0) ** 2``
        for finite positive ``scale`` across ``<= 0.0``, ``-0.0``, ``+-inf``,
        and ``NaN`` (PTX ``max.f32(NaN, 0.0) == +0.0``).
        """
        out = Float32(0.0)
        if x > Float32(0.0):
            scale = Float32(self.relu2_clamp_scale)
            inv_scale = Float32(self.relu2_inv_clamp_scale)
            clamped = round_satfinite_bf16_f32(
                scale * cute.math.tanh(x * inv_scale, fastmath=False)
            )
            out = clamped * clamped
        return out

    @cute.jit
    def _row_block_dot_k32(
        self,
        word_addr: Int64,
        sv0: Uint32,
        sv1: Uint32,
        sv2: Uint32,
        sv3: Uint32,
        k32: cutlass.Constexpr[int],
        x0: Uint32,
        x1: Uint32,
        x2: Uint32,
        x3: Uint32,
        d0: Float32,
        d1: Float32,
        d2: Float32,
        d3: Float32,
    ):
        """Accumulate 4 n8i rows (v=0..3) over one 32-element K window.

        Issues one 128-bit weight load covering all four rows instead of
        re-issuing the side-effecting load once per row, while preserving the
        ``k32 = 0..3`` FP32 accumulation order for every row.
        """
        words = ld_global_nc_v4_u32(word_addr)
        svs = (sv0, sv1, sv2, sv3)
        ds = [d0, d1, d2, d3]
        for v in cutlass.range_constexpr(4):
            w_word = (
                e2m1x8_unsplit_nibbles(words[v])
                if cutlass.const_expr(self.canonical_presplit)
                else words[v]
            )
            sv_k = (
                svs[v] if cutlass.const_expr(k32 == 0) else (svs[v] >> Uint32(k32 * 8))
            )
            sk = cvt_e8m0_to_f32(sv_k)
            ds[v] = ds[v] + sk * fp4_dot4_sum_f32acc(w_word, x0, x1, x2, x3)
        return ds[0], ds[1], ds[2], ds[3]

    @cute.jit
    def _stage_fc2_quad(self, g_addr: Int64, rw: Float32):
        """Load 4 FP32 intermediates via 128-bit coherent load and pack 2 f16x2 pairs."""
        c = self._c
        g0, g1, g2, g3 = ld_global_v4_f32(g_addr)
        if cutlass.const_expr(self.is_gated):
            u0, u1, u2, u3 = ld_global_v4_f32(g_addr + Int64(c["n"] * 4))
            a0 = self._activate_gated_elem(g0, u0, rw)
            a1 = self._activate_gated_elem(g1, u1, rw)
            a2 = self._activate_gated_elem(g2, u2, rw)
            a3 = self._activate_gated_elem(g3, u3, rw)
        else:
            a0 = self._clamped_relu2(g0)
            a1 = self._clamped_relu2(g1)
            a2 = self._clamped_relu2(g2)
            a3 = self._clamped_relu2(g3)
        return pack_f32x2_to_f16x2(a0, a1), pack_f32x2_to_f16x2(a2, a3)

    @cute.kernel
    def kernel_phase1(
        self,
        a_input: cute.Tensor,  # bf16 [m*k]
        w13: cute.Tensor,  # u8 rp bytes, expert-major
        sfb13: cute.Tensor,  # u8 sfb bytes, expert-major
        inter: cute.Tensor,  # f32 [rt * inter_stride] (pre-zeroed for phase 1)
        topk_ids: cute.Tensor,  # i32 or i64 [rt]
    ):
        c = self._c
        tidx, _, _ = cute.arch.thread_idx()
        bidx, _, _ = cute.arch.block_idx()
        n8c = tidx // Int32(32)
        r8 = (tidx // Int32(4)) % Int32(8)
        cgrp = tidx % Int32(4)

        x_base = get_ptr_as_int64(a_input, Int32(0))
        w13_base = get_ptr_as_int64(w13, Int32(0))
        sfb13_base = get_ptr_as_int64(sfb13, Int32(0))
        inter_base = get_ptr_as_int64(inter, Int32(0))

        # ---- FC1: block = (rt, nt13, ktg) ----
        fc1_per_rt = Int32(c["nt13"] * c["fc1_ktg"])
        rt_idx = bidx // fc1_per_rt
        rem = bidx % fc1_per_rt
        nt = rem // Int32(c["fc1_ktg"])
        ktg = rem % Int32(c["fc1_ktg"])
        route_eid = local_expert_id(topk_ids[rt_idx], Int32(c["weight_E"]))
        route_active = route_eid >= Int32(0) and route_eid < Int32(c["weight_E"])
        # CUDA-graph padding and non-local EP routes carry an expert id outside
        # [0, weight_E). Inactive routes skip work and retain the pre-zeroed
        # intermediate and output buffers.
        if route_active:
            eid = Int64(route_eid)
            tok = rt_idx // Int32(c["num_topk"])
            we_base = w13_base + eid * Int64(c["w13_words"] * 4)
            se_base = sfb13_base + eid * Int64(c["sfb13_bytes"])
            xt_base = x_base + Int64(tok) * Int64(c["k"] * 2)
            srow_base = se_base + Int64(r8 * Int32(4) + n8c * Int32(128))
            word_off = Int64(
                n8c * Int32(128) + r8 * Int32(16) + cgrp * Int32(4)
            ) * Int64(4)

            acc0 = Float32(0.0)
            acc1 = Float32(0.0)
            acc2 = Float32(0.0)
            acc3 = Float32(0.0)
            for kt_i in cutlass.range_constexpr(c["fc1_kt_per_task"]):
                kt = ktg * Int32(c["fc1_kt_per_task"]) + Int32(kt_i)
                col_tile = nt * Int32(c["kt13"]) + kt
                tile_word = we_base + Int64(col_tile) * Int64(4096 * 4)
                srow = srow_base + Int64(col_tile) * Int64(1024)
                sv0 = ld_global_nc_u32(srow)
                sv1 = ld_global_nc_u32(srow + Int64(32))
                sv2 = ld_global_nc_u32(srow + Int64(64))
                sv3 = ld_global_nc_u32(srow + Int64(96))
                d0 = Float32(0.0)
                d1 = Float32(0.0)
                d2 = Float32(0.0)
                d3 = Float32(0.0)
                for k32 in cutlass.range_constexpr(4):
                    if cutlass.const_expr(self.canonical_presplit):
                        ax_lo = xt_base + (
                            Int64(kt * Int32(128) + cgrp * Int32(4)) + Int64(k32 * 32)
                        ) * Int64(2)
                        b0, b1 = ld_global_nc_v2_u32(ax_lo)
                        b2, b3 = ld_global_nc_v2_u32(ax_lo + Int64(32))
                        x0 = cvt_bf16x2_to_f16x2(b0)
                        x1 = cvt_bf16x2_to_f16x2(b1)
                        x2 = cvt_bf16x2_to_f16x2(b2)
                        x3 = cvt_bf16x2_to_f16x2(b3)
                    else:
                        ax = xt_base + (
                            Int64(kt * Int32(128) + cgrp * Int32(8)) + Int64(k32 * 32)
                        ) * Int64(2)
                        bq = ld_global_nc_v4_u32(ax)
                        x0 = cvt_bf16x2_to_f16x2(bq[0])
                        x1 = cvt_bf16x2_to_f16x2(bq[1])
                        x2 = cvt_bf16x2_to_f16x2(bq[2])
                        x3 = cvt_bf16x2_to_f16x2(bq[3])
                    d0, d1, d2, d3 = self._row_block_dot_k32(
                        tile_word + Int64(k32 * 4096) + word_off,
                        sv0,
                        sv1,
                        sv2,
                        sv3,
                        k32,
                        x0,
                        x1,
                        x2,
                        x3,
                        d0,
                        d1,
                        d2,
                        d3,
                    )
                acc0 += d0
                acc1 += d1
                acc2 += d2
                acc3 += d3
            acc0 = warp_reduce(acc0, lambda a, b: a + b, width=4)
            acc1 = warp_reduce(acc1, lambda a, b: a + b, width=4)
            acc2 = warp_reduce(acc2, lambda a, b: a + b, width=4)
            acc3 = warp_reduce(acc3, lambda a, b: a + b, width=4)
            if cutlass.const_expr(self.use_pdl):
                cute.arch.sync_threads()
                cute.arch.griddepcontrol_launch_dependents()
            if cgrp == Int32(0):
                ibase_rt = inter_base + Int64(rt_idx) * Int64(c["inter_stride"] * 4)
                accs = (acc0, acc1, acc2, acc3)
                for v in cutlass.range_constexpr(4):
                    p = nt * Int32(256) + n8c * Int32(32) + Int32(v * 8) + r8
                    if cutlass.const_expr(not self.is_gated):
                        if p < Int32(c["n"]):
                            addr = ibase_rt + Int64(p) * Int64(4)
                            if cutlass.const_expr(c["fc1_ktg"] == 1):
                                st_global_f32(addr, accs[v])
                            else:
                                red_add_global_f32(addr, accs[v])
                    elif cutlass.const_expr(c["k2_tail_g32"] > 0):
                        # Half-aligned tail storage: up rows at
                        # [0, n_pad128), gate rows at [n_pad128, 2*n_pad128),
                        # each half zero-padded past the logical n. Skip the
                        # dead rows' stores (their accs are exact zeros, but
                        # the mapped inter rows would go out of bounds).
                        is_gate = p >= Int32(c["n_pad128"])
                        half_dst = p
                        r_log = p + Int32(c["n"])
                        if is_gate:
                            half_dst = p - Int32(c["n_pad128"])
                            r_log = half_dst
                        if half_dst < Int32(c["n"]):
                            addr = ibase_rt + Int64(r_log) * Int64(4)
                            if cutlass.const_expr(c["fc1_ktg"] == 1):
                                st_global_f32(addr, accs[v])
                            else:
                                red_add_global_f32(addr, accs[v])
                    else:
                        r_log = p + Int32(c["n"])
                        if r_log >= Int32(c["two_n"]):
                            r_log -= Int32(c["two_n"])
                        addr = ibase_rt + Int64(r_log) * Int64(4)
                        if cutlass.const_expr(c["fc1_ktg"] == 1):
                            st_global_f32(addr, accs[v])
                        else:
                            red_add_global_f32(addr, accs[v])
        if cutlass.const_expr(self.use_pdl):
            if not route_active:
                cute.arch.griddepcontrol_launch_dependents()

    @cute.kernel
    def kernel_phase2(
        self,
        inter: cute.Tensor,  # f32 [rt * inter_stride]
        w2: cute.Tensor,  # u8 rp bytes
        sfb2: cute.Tensor,  # u8 sfb bytes
        topk_ids: cute.Tensor,  # i32 or i64 [rt]
        topk_weights: cute.Tensor,  # f32 [rt]
        out: cute.Tensor,  # bf16 [m*k] (pre-zeroed for phase 2)
    ):
        c = self._c
        tidx, _, _ = cute.arch.thread_idx()
        bidx, _, _ = cute.arch.block_idx()
        n8c = tidx // Int32(32)
        r8 = (tidx // Int32(4)) % Int32(8)
        cgrp = tidx % Int32(4)

        inter_base = get_ptr_as_int64(inter, Int32(0))
        w2_base = get_ptr_as_int64(w2, Int32(0))
        sfb2_base = get_ptr_as_int64(sfb2, Int32(0))
        out_base = get_ptr_as_int64(out, Int32(0))

        # ---- FC2: block = (rt, nt2, ktg2) ----
        fc2_per_rt = Int32(c["nt2"] * c["fc2_ktg"])
        rt_idx = bidx // fc2_per_rt
        rem = bidx % fc2_per_rt
        nt = rem // Int32(c["fc2_ktg"])
        ktg = rem % Int32(c["fc2_ktg"])
        route_eid = local_expert_id(topk_ids[rt_idx], Int32(c["weight_E"]))
        route_active = route_eid >= Int32(0) and route_eid < Int32(c["weight_E"])
        eid = Int64(0)
        if route_active:
            eid = Int64(route_eid)
        tok = rt_idx // Int32(c["num_topk"])
        rw = Float32(topk_weights[rt_idx])
        we_base = w2_base + eid * Int64(c["w2_words"] * 4)
        se_base = sfb2_base + eid * Int64(c["sfb2_bytes"])
        srow_base = se_base + Int64(r8 * Int32(4) + n8c * Int32(128))
        word_off = Int64(n8c * Int32(128) + r8 * Int32(16) + cgrp * Int32(4)) * Int64(4)
        ibase = rt_idx * Int32(c["inter_stride"])

        smem = cutlass.utils.SmemAllocator()

        @cute.struct
        class Storage:
            act_words: cute.struct.Align[
                cute.struct.MemRange[cutlass.Uint32, self._fc2_act_smem_words], 16
            ]

        storage = smem.allocate(Storage)
        act_smem_base = shared_ptr_to_u32(storage.act_words.data_ptr())

        # topk_ids, topk_weights, w2, and sfb2 are immutable across FC1->FC2.
        # Under SM120 PDL, prefetch the first W2 tile and its scales into L2
        # ahead of griddepcontrol.wait so cold weight loads overlap FC1's tail.
        if cutlass.const_expr(self.use_pdl):
            if route_active:
                kt0 = ktg * Int32(c["fc2_kt_per_task"])
                col_tile0 = nt * Int32(c["kt2"]) + kt0
                tile_word0 = we_base + Int64(col_tile0) * Int64(4096 * 4)
                srow0 = srow_base + Int64(col_tile0) * Int64(1024)
                if (tidx % Int32(8)) == Int32(0):
                    for k32 in cutlass.range_constexpr(4):
                        prefetch_global_l2(tile_word0 + Int64(k32 * 4096) + word_off)
                if (tidx % Int32(32)) == Int32(0):
                    prefetch_global_l2(srow0)
            cute.arch.griddepcontrol_wait()

        if route_active:
            # Cooperatively load all fc2_kt_per_task * 128 intermediate FP32
            # values once per CTA via 128-bit coherent global loads, evaluate
            # the activation once per channel, and stage packed f16x2 pairs in
            # shared memory. All 8 rows per warp share each cgrp pair address,
            # so subsequent shared-memory reads broadcast with zero bank
            # conflicts.
            if tidx < Int32(32 * c["fc2_kt_per_task"]):
                kt_i_stage = tidx // Int32(32)
                lane_stage = tidx % Int32(32)
                kt_stage = ktg * Int32(c["fc2_kt_per_task"]) + kt_i_stage
                elem_off = lane_stage * Int32(4)
                g_addr = inter_base + (
                    Int64(ibase) + Int64(kt_stage * Int32(128) + elem_off)
                ) * Int64(4)
                p01 = Uint32(0)
                p23 = Uint32(0)
                if cutlass.const_expr(c["k2_tail_g32"] > 0):
                    in_bounds = (kt_stage < Int32(c["kt2_full"])) or (
                        (lane_stage // Int32(8)) < Int32(c["k2_tail_g32"])
                    )
                    if in_bounds:
                        p01, p23 = self._stage_fc2_quad(g_addr, rw)
                else:
                    p01, p23 = self._stage_fc2_quad(g_addr, rw)
                smem_off = tidx * Int32(8)
                st_shared_u32(act_smem_base + smem_off, p01)
                st_shared_u32(act_smem_base + smem_off + Int32(4), p23)
            cute.arch.sync_threads()

            acc0 = Float32(0.0)
            acc1 = Float32(0.0)
            acc2 = Float32(0.0)
            acc3 = Float32(0.0)
            for kt_i in cutlass.range_constexpr(c["fc2_kt_per_task"]):
                kt = ktg * Int32(c["fc2_kt_per_task"]) + Int32(kt_i)
                col_tile = nt * Int32(c["kt2"]) + kt
                tile_word = we_base + Int64(col_tile) * Int64(4096 * 4)
                srow = srow_base + Int64(col_tile) * Int64(1024)
                tile_smem_base = act_smem_base + Int32(kt_i * 256)
                sv0 = ld_global_nc_u32(srow)
                sv1 = ld_global_nc_u32(srow + Int64(32))
                sv2 = ld_global_nc_u32(srow + Int64(64))
                sv3 = ld_global_nc_u32(srow + Int64(96))
                d0 = Float32(0.0)
                d1 = Float32(0.0)
                d2 = Float32(0.0)
                d3 = Float32(0.0)
                for k32 in cutlass.range_constexpr(4):
                    if cutlass.const_expr(self.canonical_presplit):
                        smem_lo = tile_smem_base + Int32(k32 * 64) + cgrp * Int32(8)
                        x0, x1 = ld_shared_v2_u32(smem_lo)
                        x2, x3 = ld_shared_v2_u32(smem_lo + Int32(32))
                    else:
                        x0, x1, x2, x3 = ld_shared_v4_u32(
                            tile_smem_base + Int32(k32 * 64) + cgrp * Int32(16)
                        )
                    d0, d1, d2, d3 = self._row_block_dot_k32(
                        tile_word + Int64(k32 * 4096) + word_off,
                        sv0,
                        sv1,
                        sv2,
                        sv3,
                        k32,
                        x0,
                        x1,
                        x2,
                        x3,
                        d0,
                        d1,
                        d2,
                        d3,
                    )
                acc0 += d0
                acc1 += d1
                acc2 += d2
                acc3 += d3
            acc0 = warp_reduce(acc0, lambda a, b: a + b, width=4)
            acc1 = warp_reduce(acc1, lambda a, b: a + b, width=4)
            acc2 = warp_reduce(acc2, lambda a, b: a + b, width=4)
            acc3 = warp_reduce(acc3, lambda a, b: a + b, width=4)
            if cutlass.const_expr(not self.is_gated):
                acc0 = acc0 * rw
                acc1 = acc1 * rw
                acc2 = acc2 * rw
                acc3 = acc3 * rw
            # pair consecutive output rows: partner lane differs in r8 bit0 (lane^4)
            o0 = cute.arch.shuffle_sync_bfly(acc0, offset=4)
            o1 = cute.arch.shuffle_sync_bfly(acc1, offset=4)
            o2 = cute.arch.shuffle_sync_bfly(acc2, offset=4)
            o3 = cute.arch.shuffle_sync_bfly(acc3, offset=4)
            if cgrp == Int32(0):
                if (r8 % Int32(2)) == Int32(0):
                    ob = out_base + Int64(tok) * Int64(c["k"] * 2)
                    accs = (acc0, acc1, acc2, acc3)
                    others = (o0, o1, o2, o3)
                    for v in cutlass.range_constexpr(4):
                        p2 = nt * Int32(256) + n8c * Int32(32) + Int32(v * 8) + r8
                        scatter_add_bf16x2(
                            ob + Int64(p2) * Int64(2), accs[v], others[v]
                        )

        if cutlass.const_expr(self.use_pdl):
            cute.arch.sync_threads()
            cute.arch.griddepcontrol_launch_dependents()

    @cute.jit
    def __call__(
        self,
        x_ptr: cute.Pointer,
        w13_ptr: cute.Pointer,
        sfb13_ptr: cute.Pointer,
        inter_ptr: cute.Pointer,
        w2_ptr: cute.Pointer,
        sfb2_ptr: cute.Pointer,
        tid_ptr: cute.Pointer,
        tw_ptr: cute.Pointer,
        out_ptr: cute.Pointer,
        stream,
    ):
        c = self._c
        inter = cute.make_tensor(
            inter_ptr, cute.make_layout(Int32(c["rt"] * c["inter_stride"]))
        )
        topk_ids = cute.make_tensor(tid_ptr, cute.make_layout(Int32(c["rt"])))

        if cutlass.const_expr(self.compile_time_phase == 1):
            a_input = cute.make_tensor(x_ptr, cute.make_layout(Int32(c["m"] * c["k"])))
            w13 = cute.make_tensor(
                w13_ptr, cute.make_layout(Int64(c["weight_E"] * c["w13_words"] * 4))
            )
            sfb13 = cute.make_tensor(
                sfb13_ptr, cute.make_layout(Int64(c["weight_E"] * c["sfb13_bytes"]))
            )
            self.kernel_phase1(
                a_input,
                w13,
                sfb13,
                inter,
                topk_ids,
            ).launch(
                grid=(Int32(self.grid_x), Int32(1), Int32(1)),
                block=(_BLOCK_THREADS, 1, 1),
                stream=stream,
            )
        else:
            w2 = cute.make_tensor(
                w2_ptr, cute.make_layout(Int64(c["weight_E"] * c["w2_words"] * 4))
            )
            sfb2 = cute.make_tensor(
                sfb2_ptr, cute.make_layout(Int64(c["weight_E"] * c["sfb2_bytes"]))
            )
            topk_weights = cute.make_tensor(tw_ptr, cute.make_layout(Int32(c["rt"])))
            out = cute.make_tensor(out_ptr, cute.make_layout(Int32(c["m"] * c["k"])))
            self.kernel_phase2(
                inter,
                w2,
                sfb2,
                topk_ids,
                topk_weights,
                out,
            ).launch(
                grid=(Int32(self.grid_x), Int32(1), Int32(1)),
                block=(_BLOCK_THREADS, 1, 1),
                stream=stream,
                use_pdl=self.use_pdl,
            )

    @staticmethod
    def launch(
        compiled_fc1,
        compiled_fc2,
        *,
        x: torch.Tensor,
        w13_rp: torch.Tensor,
        sfb13: torch.Tensor,
        inter_fp32: torch.Tensor,
        w2_rp: torch.Tensor,
        sfb2: torch.Tensor,
        topk_ids: torch.Tensor,
        topk_weights: torch.Tensor,
        out: torch.Tensor,
        weight_pack: str | None = None,
    ):
        if weight_pack is not None:
            require_compiled_w4a8_weight_pack(
                compiled_fc1,
                weight_pack,
                context="MoETinyDecodeKernelBackend.launch(fc1)",
            )
            require_compiled_w4a8_weight_pack(
                compiled_fc2,
                weight_pack,
                context="MoETinyDecodeKernelBackend.launch(fc2)",
            )
        else:
            fc1_pack = get_compiled_w4a8_weight_pack(compiled_fc1)
            fc2_pack = get_compiled_w4a8_weight_pack(compiled_fc2)
            if fc1_pack is None:
                require_compiled_w4a8_weight_pack(
                    compiled_fc1,
                    W4A8_DEFAULT_WEIGHT_PACK,
                    context="MoETinyDecodeKernelBackend.launch(fc1)",
                )
            if fc2_pack is None:
                require_compiled_w4a8_weight_pack(
                    compiled_fc2,
                    W4A8_DEFAULT_WEIGHT_PACK,
                    context="MoETinyDecodeKernelBackend.launch(fc2)",
                )
            if fc1_pack is not None and fc2_pack is not None:
                require_matching_w4a8_weight_pack(
                    fc1_pack,
                    fc2_pack,
                    context="MoETinyDecodeKernelBackend.launch(fc1 vs fc2)",
                )

        def ptr(dt, t, align=16):
            return make_ptr(
                dt, t.data_ptr(), cute.AddressSpace.gmem, assumed_align=align
            )

        inter_fp32.zero_()
        out.zero_()
        stream = current_cuda_stream()
        args = (
            ptr(cutlass.BFloat16, x),
            ptr(cutlass.Uint8, w13_rp.view(torch.uint8)),
            ptr(cutlass.Uint8, sfb13.view(torch.uint8)),
            ptr(cutlass.Float32, inter_fp32),
            ptr(cutlass.Uint8, w2_rp.view(torch.uint8)),
            ptr(cutlass.Uint8, sfb2.view(torch.uint8)),
            ptr(
                cutlass.Int32 if topk_ids.dtype == torch.int32 else cutlass.Int64,
                topk_ids,
                4 if topk_ids.dtype == torch.int32 else 8,
            ),
            ptr(cutlass.Float32, topk_weights, 4),
            ptr(cutlass.BFloat16, out),
            stream,
        )
        compiled_fc1(*args)
        compiled_fc2(*args)


class MoETinyDecodeKernelBackendPhase1(MoETinyDecodeKernelBackend):
    """Phase-1 compile identity for exact launch/resource attribution."""

    def __init__(
        self,
        *,
        activation: str = "silu",
        w13_layout: str = "w31",
        weight_pack: str = W4A8_DEFAULT_WEIGHT_PACK,
        use_pdl: bool = False,
    ):
        super().__init__(
            activation=activation,
            w13_layout=w13_layout,
            compile_time_phase=1,
            weight_pack=weight_pack,
            use_pdl=use_pdl,
        )


class MoETinyDecodeKernelBackendPhase2(MoETinyDecodeKernelBackend):
    """Phase-2 compile identity for exact launch/resource attribution."""

    def __init__(
        self,
        *,
        activation: str = "silu",
        w13_layout: str = "w31",
        swiglu_limit: float | None = None,
        relu2_clamp_scale: float | None = None,
        weight_pack: str = W4A8_DEFAULT_WEIGHT_PACK,
        use_pdl: bool = False,
    ):
        super().__init__(
            activation=activation,
            w13_layout=w13_layout,
            compile_time_phase=2,
            swiglu_limit=swiglu_limit,
            relu2_clamp_scale=relu2_clamp_scale,
            weight_pack=weight_pack,
            use_pdl=use_pdl,
        )
