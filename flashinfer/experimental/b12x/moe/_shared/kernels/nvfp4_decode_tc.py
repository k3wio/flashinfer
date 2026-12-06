# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""SM120 native NVFP4 Tensor-Core direct decode MoE kernels.

Uses SM120 ``mma.sync.aligned.block_scale.m16n8k64.row.col.f32.e2m1.e2m1.f32.ue4m3``
with transposed operands (weights as A[16, 64] and grouped token activations as
B[8, 64]) across a 4-kernel SM120 PDL chain:

1. ``Nvfp4DecodeRouteGroupAndZero``: parallel SMEM route grouping into <=8-token
   expert chunks (supporting up to 256 routed rows) and BF16 output zeroing.
2. ``Nvfp4DecodeQuantA``: per-group FP4 E2M1 + UE4M3 activation quantization.
3. ``Nvfp4DecodeTcFc1``: fused gate+up FC1 with SiLU activation and inline
   16-element NVFP4 intermediate quantization.
4. ``Nvfp4DecodeTcFc2``: zero-split-K FC2 with early weight prefetch before PDL
   wait and BF16x2 atomic scatter-add into the token output buffer.

Both standard contiguous expert tensors and arbitrary-stride slab-pool storage
(via indirect ``active_expert_ids`` / ``gather_src_slots`` tables) share the
same FC1 and FC2 kernels without cooperative grid barriers.
"""

from __future__ import annotations

import cuda.bindings.driver as cuda
import cutlass
import cutlass.cute as cute
import torch
from cutlass import BFloat16, Float32, Int32, Int64, Uint8, Uint32
from cutlass._mlir.dialects import llvm
from cutlass.cutlass_dsl import T, dsl_user_op

from b12x._lib.compiler import KernelCompileSpec, compile as b12x_compile, run_compiled
from b12x._lib.intrinsics.atomics import scatter_add_bf16x2
from b12x._lib.intrinsics.math import fabs_f32
from b12x._lib.intrinsics.memory import (
    ld_global_nc_u32,
    ld_global_nc_v4_u32,
    ld_global_u32,
    ld_global_v4_u32,
    st_global_u64,
)
from b12x._lib.intrinsics.mma import nvfp4_mma_m16n8k64_f32_e2m1
from b12x._lib.intrinsics.packed import bfloat2_to_float2_scaled
from b12x._lib.intrinsics.quantization import (
    quantize_block_fp4,
    quantize_block_fp4_fast,
)
from b12x._lib.program_cache import register_program_cache
from b12x._lib.utils.device import current_cuda_stream
from b12x._lib.utils.pdl import sm120_consumer_pdl_enabled
from b12x._lib.utils.pointers import make_ptr
from b12x.gemm.blockscaled._mxfp8_tc_gemv import _ld_global_nc_evict_v8_u32

_LANES = 32
NVFP4_DECODE_TC_MAX_ROUTED_ROWS = 256


@dsl_user_op
def _shfl_xor_u32(val: Uint32, mask: int, *, loc=None, ip=None) -> Uint32:
    return Uint32(
        llvm.inline_asm(
            T.i32(),
            [Uint32(val).ir_value(loc=loc, ip=ip)],
            f"shfl.sync.bfly.b32 $0, $1, {int(mask)}, 0x1f, 0xffffffff;",
            "=r,r",
            has_side_effects=False,
            is_align_stack=False,
            asm_dialect=llvm.AsmDialect.AD_ATT,
            loc=loc,
            ip=ip,
        )
    )


@dsl_user_op
def _shfl_xor_f32(val: Float32, mask: int, *, loc=None, ip=None) -> Float32:
    return Float32(
        llvm.inline_asm(
            T.f32(),
            [Float32(val).ir_value(loc=loc, ip=ip)],
            f"shfl.sync.bfly.b32 $0, $1, {int(mask)}, 0x1f, 0xffffffff;",
            "=f,f",
            has_side_effects=False,
            is_align_stack=False,
            asm_dialect=llvm.AsmDialect.AD_ATT,
            loc=loc,
            ip=ip,
        )
    )


@dsl_user_op
def _shfl_idx_u32(val: Uint32, src_lane: Int32, *, loc=None, ip=None) -> Uint32:
    return Uint32(
        llvm.inline_asm(
            T.i32(),
            [
                Uint32(val).ir_value(loc=loc, ip=ip),
                Int32(src_lane).ir_value(loc=loc, ip=ip),
            ],
            "shfl.sync.idx.b32 $0, $1, $2, 0x1f, 0xffffffff;",
            "=r,r,r",
            has_side_effects=False,
            is_align_stack=False,
            asm_dialect=llvm.AsmDialect.AD_ATT,
            loc=loc,
            ip=ip,
        )
    )


@dsl_user_op
def _st_global_u8(addr: Int64, val: Uint8, *, loc=None, ip=None) -> None:
    llvm.inline_asm(
        None,
        [Int64(addr).ir_value(loc=loc, ip=ip), Uint32(val).ir_value(loc=loc, ip=ip)],
        "st.global.u8 [$0], $1;",
        "l,r",
        has_side_effects=True,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )


@dsl_user_op
def _pdl_wait(*, loc=None, ip=None) -> None:
    llvm.inline_asm(
        None,
        [],
        "griddepcontrol.wait;",
        "",
        has_side_effects=True,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )


@dsl_user_op
def _pdl_launch(*, loc=None, ip=None) -> None:
    llvm.inline_asm(
        None,
        [],
        "griddepcontrol.launch_dependents;",
        "",
        has_side_effects=True,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )


@cute.jit
def _flat(p: cute.Pointer):
    return cute.make_tensor(p, cute.make_layout((Int64(1) << Int64(50),)))


@cute.jit
def _transpose4x4_quad(r0: Uint32, r1: Uint32, r2: Uint32, r3: Uint32, c: Int32):
    c0 = c & Int32(1)
    send1 = r0 if c0 == Int32(1) else r1
    send3 = r2 if c0 == Int32(1) else r3
    t1 = _shfl_xor_u32(send1, 1)
    t3 = _shfl_xor_u32(send3, 1)
    u0 = t1 if c0 == Int32(1) else r0
    u1 = r1 if c0 == Int32(1) else t1
    u2 = t3 if c0 == Int32(1) else r2
    u3 = r3 if c0 == Int32(1) else t3
    c1 = (c >> Int32(1)) & Int32(1)
    send_a = u0 if c1 == Int32(1) else u2
    send_b = u1 if c1 == Int32(1) else u3
    s0 = _shfl_xor_u32(send_a, 2)
    s1 = _shfl_xor_u32(send_b, 2)
    v0 = s0 if c1 == Int32(1) else u0
    v1 = s1 if c1 == Int32(1) else u1
    v2 = u2 if c1 == Int32(1) else s0
    v3 = u3 if c1 == Int32(1) else s1
    return v0, v1, v2, v3


@cute.jit
def _sfb_addr_f8_128x4(
    base: Int64,
    slot_idx: Int32,
    sfb_expert_stride: Int64,
    sfb_atom_bytes: Int64,
    n_local: Int32,
    k64_slice: Int32,
) -> Int64:
    return (
        base
        + Int64(slot_idx) * sfb_expert_stride
        + Int64(n_local >> Int32(7)) * sfb_atom_bytes
        + Int64(k64_slice * Int32(512))
        + Int64(((n_local & Int32(127)) % Int32(32)) * Int32(16))
        + Int64(((n_local & Int32(127)) >> Int32(5)) * Int32(4))
    )


def _select_fc1_warps(k: int) -> int:
    k_blocks256 = k // 256
    for w in (8, 6, 5, 4, 2, 1):
        if k_blocks256 % w == 0:
            return w
    return 1


def nvfp4_decode_tc_supported(
    *,
    k: int,
    inter: int,
    m: int,
    top_k: int,
    activation: str = "silu",
    w13_layout: str = "w13",
    io_dtype: str = "bfloat16",
    apply_router_weight_on_input: bool = False,
    collect_activation_amax: bool = False,
    csf_inline_scales: bool = False,
    split_fc1_scales: bool = False,
    output_layout: str = "token",
    deterministic_output: bool = False,
    swiglu_alpha: object = None,
    swiglu_beta: object = None,
) -> bool:
    routed_rows = int(m) * int(top_k)
    alpha_ok = swiglu_alpha is None or float(swiglu_alpha) == 1.0
    beta_ok = swiglu_beta is None or float(swiglu_beta) == 0.0
    return bool(
        activation == "silu"
        and w13_layout in ("w13", "w31")
        and io_dtype == "bfloat16"
        and int(m) >= 1
        and int(top_k) >= 1
        and 0 < routed_rows <= NVFP4_DECODE_TC_MAX_ROUTED_ROWS
        and int(k) >= 256
        and int(k) % 256 == 0
        and int(inter) >= 128
        and int(inter) % 128 == 0
        and not apply_router_weight_on_input
        and not collect_activation_amax
        and not csf_inline_scales
        and not split_fc1_scales
        and output_layout == "token"
        and not deterministic_output
        and alpha_ok
        and beta_ok
    )


def _align256(n: int) -> int:
    return (n + 255) & ~255


def nvfp4_decode_tc_scratch_layout(
    m: int, k: int, inter: int, top_k: int
) -> tuple[dict[str, tuple[int, int]], int]:
    r_max = int(m) * int(top_k)
    cursor = 0
    layout: dict[str, tuple[int, int]] = {}
    for name, nbytes in (
        ("u_expert", r_max * 4),
        ("u_slot", r_max * 4),
        ("u_count", r_max * 4),
        ("u_num", 16),
        ("u_tok", r_max * 8 * 4),
        ("u_wt", r_max * 8 * 4),
        ("a_fp4", r_max * 8 * (int(k) // 2)),
        ("a_sf", r_max * 8 * (int(k) // 16)),
        ("inter_fp4", r_max * 8 * (int(inter) // 2)),
        ("inter_sf", r_max * 8 * (int(inter) // 16)),
    ):
        off = _align256(cursor)
        layout[name] = (off, nbytes)
        cursor = off + nbytes
    return layout, _align256(cursor)


def nvfp4_decode_tc_scratch_nbytes(m: int, k: int, inter: int, top_k: int) -> int:
    return nvfp4_decode_tc_scratch_layout(m, k, inter, top_k)[1]


class Nvfp4DecodeRouteGroupAndZero:
    """Parallel SMEM route grouper (<= 256 routed rows, <= 8 tokens per chunk) + BF16 output zero."""

    def __init__(
        self,
        m: int,
        k: int,
        top_k: int,
        num_experts: int,
        *,
        use_slot_map: bool = False,
        use_pdl: bool = True,
    ):
        assert 0 < m * top_k <= NVFP4_DECODE_TC_MAX_ROUTED_ROWS
        self.m = int(m)
        self.k = int(k)
        self.top_k = int(top_k)
        self.r_max = self.m * self.top_k
        self.num_experts = int(num_experts)
        self.use_slot_map = bool(use_slot_map)
        self.use_pdl = bool(use_pdl)
        self.zero_ctas = max(1, (self.m * self.k // 2 + 255) // 256)

    def _smem_cls(self):
        class S:
            pass

        S.__annotations__ = {
            "eids": cute.struct.Align[cute.struct.MemRange[Int32, 256], 16],
            "wts": cute.struct.Align[cute.struct.MemRange[Float32, 256], 16],
            "leader": cute.struct.Align[cute.struct.MemRange[Int32, 256], 16],
            "u_of_r": cute.struct.Align[cute.struct.MemRange[Int32, 256], 16],
            "cnt_of_r": cute.struct.Align[cute.struct.MemRange[Int32, 256], 16],
        }
        return cute.struct(S)

    @cute.jit
    def __call__(
        self,
        topk_ids: cute.Pointer,
        topk_weights: cute.Pointer,
        active_count_ptr: cute.Pointer,
        active_expert_ids: cute.Pointer,
        slot_map: cute.Pointer,
        u_expert: cute.Pointer,
        u_slot: cute.Pointer,
        u_count: cute.Pointer,
        u_tok: cute.Pointer,
        u_wt: cute.Pointer,
        u_num: cute.Pointer,
        out_u32: cute.Pointer,
        runtime_m: Int32,
        runtime_routed_rows: Int32,
        stream: cuda.CUstream,
    ):
        self.kernel(
            topk_ids,
            topk_weights,
            active_count_ptr,
            active_expert_ids,
            slot_map,
            u_expert,
            u_slot,
            u_count,
            u_tok,
            u_wt,
            u_num,
            out_u32,
            runtime_m,
            runtime_routed_rows,
        ).launch(
            grid=(1 + self.zero_ctas, 1, 1),
            block=(256, 1, 1),
            use_pdl=self.use_pdl,
            stream=stream,
        )

    @cute.kernel
    def kernel(
        self,
        topk_ids: cute.Pointer,
        topk_weights: cute.Pointer,
        active_count_ptr: cute.Pointer,
        active_expert_ids: cute.Pointer,
        slot_map: cute.Pointer,
        u_expert: cute.Pointer,
        u_slot: cute.Pointer,
        u_count: cute.Pointer,
        u_tok: cute.Pointer,
        u_wt: cute.Pointer,
        u_num: cute.Pointer,
        out_u32: cute.Pointer,
        runtime_m: Int32,
        runtime_routed_rows: Int32,
    ):
        cta_x, _, _ = cute.arch.block_idx()
        tid_x, _, _ = cute.arch.thread_idx()
        cta = Int32(cta_x)
        tid = Int32(tid_x)
        if cta > Int32(0):
            idx = (cta - Int32(1)) * Int32(256) + tid
            if idx < runtime_m * Int32(self.k // 2):
                _flat(out_u32)[Int64(idx)] = Uint32(0)
        else:
            ids_t = _flat(topk_ids)
            wts_t = _flat(topk_weights)
            ac_t = _flat(active_count_ptr)
            ae_t = _flat(active_expert_ids)
            smap_t = _flat(slot_map)
            ue_t = _flat(u_expert)
            us_t = _flat(u_slot)
            uc_t = _flat(u_count)
            ut_t = _flat(u_tok)
            uw_t = _flat(u_wt)
            un_t = _flat(u_num)

            id_limit = (
                Int32(ac_t[Int64(0)])
                if cutlass.const_expr(self.use_slot_map)
                else Int32(self.num_experts)
            )

            if cutlass.const_expr(self.m == 1):
                if tid < runtime_routed_rows:
                    loc_or_eid = Int32(ids_t[Int64(tid)])
                    wt = Float32(wts_t[Int64(tid)])
                    valid = (
                        loc_or_eid >= Int32(0)
                        and loc_or_eid < id_limit
                        and wt != Float32(0.0)
                    )
                    if valid:
                        if cutlass.const_expr(self.use_slot_map):
                            ue_t[Int64(tid)] = Int32(ae_t[Int64(loc_or_eid)])
                            us_t[Int64(tid)] = Int32(smap_t[Int64(loc_or_eid)])
                        else:
                            ue_t[Int64(tid)] = loc_or_eid
                            us_t[Int64(tid)] = loc_or_eid
                        uc_t[Int64(tid)] = Int32(1)
                        ut_t[Int64(tid * Int32(8))] = Int32(0)
                        uw_t[Int64(tid * Int32(8))] = wt
                    else:
                        ue_t[Int64(tid)] = Int32(0)
                        us_t[Int64(tid)] = Int32(0)
                        uc_t[Int64(tid)] = Int32(0)
                        ut_t[Int64(tid * Int32(8))] = Int32(0)
                        uw_t[Int64(tid * Int32(8))] = Float32(0.0)
                if tid == Int32(0):
                    un_t[Int64(0)] = runtime_routed_rows
            else:
                storage = cutlass.memory.SmemAllocator().allocate(self._smem_cls())
                s_eids = storage.eids.get_tensor(cute.make_layout((256,)))
                s_wts = storage.wts.get_tensor(cute.make_layout((256,)))
                s_leader = storage.leader.get_tensor(cute.make_layout((256,)))
                s_u = storage.u_of_r.get_tensor(cute.make_layout((256,)))
                s_cnt = storage.cnt_of_r.get_tensor(cute.make_layout((256,)))

                if tid < runtime_routed_rows:
                    eid = Int32(ids_t[Int64(tid)])
                    wt = Float32(wts_t[Int64(tid)])
                    valid = eid >= Int32(0) and eid < id_limit and wt != Float32(0.0)
                    s_eids[tid] = eid if valid else Int32(-1)
                    s_wts[tid] = wt if valid else Float32(0.0)
                cute.arch.sync_threads()

                my_leader = Int32(-1)
                my_pos_in_chunk = Int32(0)
                my_chunk_cnt = Int32(0)
                if tid < runtime_routed_rows:
                    my_e = s_eids[tid]
                    if my_e >= Int32(0):
                        seen_before = Int32(0)
                        my_tot = Int32(0)
                        j = Int32(0)
                        while j < runtime_routed_rows:
                            if s_eids[j] == my_e:
                                if j < tid:
                                    if (seen_before & Int32(7)) == Int32(0):
                                        my_leader = j
                                    seen_before += Int32(1)
                                my_tot += Int32(1)
                            j += Int32(1)
                        my_pos_in_chunk = seen_before & Int32(7)
                        if my_pos_in_chunk == Int32(0):
                            my_leader = tid
                            rem = my_tot - seen_before
                            my_chunk_cnt = rem if rem < Int32(8) else Int32(8)
                    s_leader[tid] = my_leader
                    s_cnt[tid] = my_chunk_cnt
                cute.arch.sync_threads()

                if tid == Int32(0):
                    num_u = Int32(0)
                    r = Int32(0)
                    while r < runtime_routed_rows:
                        if s_leader[r] == r:
                            s_u[r] = num_u
                            num_u += Int32(1)
                        else:
                            s_u[r] = Int32(-1)
                        r += Int32(1)
                    un_t[Int64(0)] = num_u
                cute.arch.sync_threads()

                if tid < runtime_routed_rows:
                    if my_leader >= Int32(0):
                        u = s_u[my_leader]
                        if my_leader == tid:
                            loc_or_eid = s_eids[tid]
                            if cutlass.const_expr(self.use_slot_map):
                                ue_t[Int64(u)] = Int32(ae_t[Int64(loc_or_eid)])
                                us_t[Int64(u)] = Int32(smap_t[Int64(loc_or_eid)])
                            else:
                                ue_t[Int64(u)] = loc_or_eid
                                us_t[Int64(u)] = loc_or_eid
                            uc_t[Int64(u)] = s_cnt[tid]
                        ut_t[Int64(u * Int32(8) + my_pos_in_chunk)] = tid // Int32(
                            self.top_k
                        )
                        uw_t[Int64(u * Int32(8) + my_pos_in_chunk)] = s_wts[tid]
        if cutlass.const_expr(self.use_pdl):
            _pdl_launch()


class Nvfp4DecodeQuantA:
    """Quantize grouped BF16 token activations into NVFP4 E2M1 + UE4M3 scales."""

    def __init__(
        self,
        k: int,
        r_max: int,
        *,
        per_expert_a1: bool = True,
        fast_math: bool = False,
        use_pdl: bool = True,
    ):
        self.k = int(k)
        self.k_blocks = self.k // 16
        self.r_max = int(r_max)
        self.per_expert_a1 = bool(per_expert_a1)
        self.fast_math = bool(fast_math)
        self.use_pdl = bool(use_pdl)
        self.threads = ((self.k_blocks + 31) // 32) * 32

    @cute.jit
    def __call__(
        self,
        x_bf16: cute.Pointer,
        a1_gscale: cute.Pointer,
        u_expert: cute.Pointer,
        u_count: cute.Pointer,
        u_tok: cute.Pointer,
        u_num: cute.Pointer,
        a_fp4: cute.Pointer,
        a_sf_u8: cute.Pointer,
        stream: cuda.CUstream,
    ):
        self.kernel(
            x_bf16, a1_gscale, u_expert, u_count, u_tok, u_num, a_fp4, a_sf_u8
        ).launch(
            grid=(self.r_max, 1, 1),
            block=(self.threads, 1, 1),
            use_pdl=self.use_pdl,
            stream=stream,
        )

    @cute.kernel
    def kernel(
        self,
        x_bf16: cute.Pointer,
        a1_gscale: cute.Pointer,
        u_expert: cute.Pointer,
        u_count: cute.Pointer,
        u_tok: cute.Pointer,
        u_num: cute.Pointer,
        a_fp4: cute.Pointer,
        a_sf_u8: cute.Pointer,
    ):
        u_x, _, _ = cute.arch.block_idx()
        tid_x, _, _ = cute.arch.thread_idx()
        u = Int32(u_x)
        tid = Int32(tid_x)
        if cutlass.const_expr(self.use_pdl):
            _pdl_wait()
        num_u = Int32(_flat(u_num)[Int64(0)])
        if u < num_u and tid < Int32(self.k_blocks):
            cnt = Int32(_flat(u_count)[Int64(u)])
            if cnt > Int32(0):
                eid = (
                    Int32(_flat(u_expert)[Int64(u)])
                    if cutlass.const_expr(self.per_expert_a1)
                    else Int32(0)
                )
                gs = Float32(_flat(a1_gscale)[Int64(eid)])
                x_base = Int64(x_bf16.toint())
                a_base = Int64(a_fp4.toint())
                sf_base = Int64(a_sf_u8.toint())
                ut_t = _flat(u_tok)
                j = Int32(0)
                while j < cnt:
                    tok = Int32(ut_t[Int64(u * Int32(8) + j)])
                    px = x_base + (
                        Int64(tok) * Int64(self.k) + Int64(tid * Int32(16))
                    ) * Int64(2)
                    w0, w1, w2, w3 = ld_global_v4_u32(px)
                    w4, w5, w6, w7 = ld_global_v4_u32(px + Int64(16))
                    ws = (w0, w1, w2, w3, w4, w5, w6, w7)
                    vals = cute.make_rmem_tensor((16,), Float32)
                    amax = Float32(0.0)
                    for i in cutlass.range_constexpr(8):
                        v0, v1 = bfloat2_to_float2_scaled(ws[i], Float32(1.0))
                        vals[2 * i] = v0
                        vals[2 * i + 1] = v1
                        a0 = fabs_f32(v0)
                        a1 = fabs_f32(v1)
                        if a0 > amax:
                            amax = a0
                        if a1 > amax:
                            amax = a1
                    if cutlass.const_expr(self.fast_math):
                        packed64, scale_b = quantize_block_fp4_fast(vals, amax, gs)
                    else:
                        packed64, scale_b = quantize_block_fp4(vals, amax, gs)
                    dst_idx = Int64(u * Int32(8) + j) * Int64(self.k_blocks) + Int64(
                        tid
                    )
                    st_global_u64(a_base + dst_idx * Int64(8), packed64)
                    _st_global_u8(sf_base + dst_idx, scale_b)
                    j += Int32(1)
        if cutlass.const_expr(self.use_pdl):
            _pdl_launch()


class Nvfp4DecodeTcFc1:
    """FC1 gate+up NVFP4 Tensor-Core GEMM with fused SiLU + 16-elem FP4 requant."""

    def __init__(
        self,
        k: int,
        inter: int,
        r_max: int,
        *,
        w13_layout: str = "w13",
        per_expert_a2: bool = True,
        swiglu_limit: float | None = None,
        swiglu_clamp_after_silu: bool = False,
        fast_math: bool = False,
        use_pdl: bool = True,
    ):
        self.k = int(k)
        self.inter = int(inter)
        self.warps = _select_fc1_warps(self.k)
        self.k64 = self.k // 64
        self.k_steps_per_warp = (self.k // 256) // self.warps
        self.n_tiles = self.inter // 16
        self.r_max = int(r_max)
        self.threads = self.warps * _LANES
        self.w13_layout = str(w13_layout)
        self.up_row_offset = 0 if self.w13_layout == "w13" else self.inter
        self.gt_row_offset = self.inter if self.w13_layout == "w13" else 0
        self.per_expert_a2 = bool(per_expert_a2)
        self.has_limit = swiglu_limit is not None and float(swiglu_limit) < 1.0e30
        self.limit_val = float(swiglu_limit) if self.has_limit else 0.0
        self.clamp_after_silu = bool(swiglu_clamp_after_silu)
        self.fast_math = bool(fast_math)
        self.use_pdl = bool(use_pdl)
        self.w13_row_bytes = self.k // 2
        self.sfb13_atom_bytes = self.k64 * 512

    def _smem_cls(self):
        class S:
            pass

        S.__annotations__ = {
            "red": cute.struct.Align[
                cute.struct.MemRange[Float32, self.warps * 256], 16
            ],
        }
        return cute.struct(S)

    @cute.jit
    def __call__(
        self,
        a_fp4_u32: cute.Pointer,
        a_sf_u32: cute.Pointer,
        w13: cute.Pointer,
        sfb13: cute.Pointer,
        g1_alphas: cute.Pointer,
        a2_gscale: cute.Pointer,
        u_expert: cute.Pointer,
        u_slot: cute.Pointer,
        u_count: cute.Pointer,
        u_num: cute.Pointer,
        inter_fp4: cute.Pointer,
        inter_sf_u8: cute.Pointer,
        w13_base_off: Int64,
        sfb13_base_off: Int64,
        w13_expert_stride: Int64,
        sfb13_expert_stride: Int64,
        stream: cuda.CUstream,
    ):
        self.kernel(
            a_fp4_u32,
            a_sf_u32,
            w13,
            sfb13,
            g1_alphas,
            a2_gscale,
            u_expert,
            u_slot,
            u_count,
            u_num,
            inter_fp4,
            inter_sf_u8,
            w13_base_off,
            sfb13_base_off,
            w13_expert_stride,
            sfb13_expert_stride,
        ).launch(
            grid=(self.n_tiles, self.r_max, 1),
            block=(self.threads, 1, 1),
            use_pdl=self.use_pdl,
            stream=stream,
        )

    @cute.kernel
    def kernel(
        self,
        a_fp4_u32: cute.Pointer,
        a_sf_u32: cute.Pointer,
        w13: cute.Pointer,
        sfb13: cute.Pointer,
        g1_alphas: cute.Pointer,
        a2_gscale: cute.Pointer,
        u_expert: cute.Pointer,
        u_slot: cute.Pointer,
        u_count: cute.Pointer,
        u_num: cute.Pointer,
        inter_fp4: cute.Pointer,
        inter_sf_u8: cute.Pointer,
        w13_base_off: Int64,
        sfb13_base_off: Int64,
        w13_expert_stride: Int64,
        sfb13_expert_stride: Int64,
    ):
        n_tile_x, u_x, _ = cute.arch.block_idx()
        tid_x, _, _ = cute.arch.thread_idx()
        n_tile = Int32(n_tile_x)
        u = Int32(u_x)
        tid = Int32(tid_x)
        warp = tid // _LANES
        lane = tid % _LANES
        q = lane >> Int32(2)
        c = lane & Int32(3)

        if cutlass.const_expr(self.use_pdl):
            _pdl_wait()

        num_u = Int32(_flat(u_num)[Int64(0)])
        if u < num_u:
            cnt = Int32(_flat(u_count)[Int64(u)])
            if cnt > Int32(0):
                eid = Int32(_flat(u_expert)[Int64(u)])
                slot = Int32(_flat(u_slot)[Int64(u)])
                w_slot_base = (
                    Int64(w13.toint()) + w13_base_off + Int64(slot) * w13_expert_stride
                )
                sfb_base = Int64(sfb13.toint()) + sfb13_base_off
                a_base = Int64(a_fp4_u32.toint()) + Int64(u * Int32(8)) * Int64(
                    self.k // 2
                )
                asf_base = Int64(a_sf_u32.toint()) + Int64(u * Int32(8)) * Int64(
                    self.k64 * 4
                )
                sfb_atom = Int64(self.sfb13_atom_bytes)
                tok_valid = q < cnt
                a_row_addr = a_base + Int64(q) * Int64(self.k // 2)
                asf_row_addr = asf_base + Int64(q) * Int64(self.k64 * 4)

                ch_base = n_tile * Int32(16)
                up_r0 = Int32(self.up_row_offset) + ch_base + q
                up_r1 = up_r0 + Int32(8)
                gt_r0 = Int32(self.gt_row_offset) + ch_base + q
                gt_r1 = gt_r0 + Int32(8)
                sf_up_n = (
                    Int32(self.up_row_offset) + ch_base + q + Int32(8) * (c & Int32(1))
                )
                sf_gt_n = (
                    Int32(self.gt_row_offset) + ch_base + q + Int32(8) * (c & Int32(1))
                )

                u0 = Float32(0.0)
                u1 = Float32(0.0)
                u2 = Float32(0.0)
                u3 = Float32(0.0)
                g0 = Float32(0.0)
                g1 = Float32(0.0)
                g2 = Float32(0.0)
                g3 = Float32(0.0)

                for step in cutlass.range_constexpr(self.k_steps_per_warp):
                    k64_base = (
                        warp * Int32(self.k_steps_per_warp) + Int32(step)
                    ) * Int32(4)
                    k_byte = Int64(k64_base * Int32(32) + c * Int32(32))
                    wu0 = _ld_global_nc_evict_v8_u32(
                        w_slot_base + Int64(up_r0) * Int64(self.w13_row_bytes) + k_byte
                    )
                    wu1 = _ld_global_nc_evict_v8_u32(
                        w_slot_base + Int64(up_r1) * Int64(self.w13_row_bytes) + k_byte
                    )
                    wg0 = _ld_global_nc_evict_v8_u32(
                        w_slot_base + Int64(gt_r0) * Int64(self.w13_row_bytes) + k_byte
                    )
                    wg1 = _ld_global_nc_evict_v8_u32(
                        w_slot_base + Int64(gt_r1) * Int64(self.w13_row_bytes) + k_byte
                    )
                    ua0 = _transpose4x4_quad(wu0[0], wu0[1], wu0[2], wu0[3], c)
                    ua2 = _transpose4x4_quad(wu0[4], wu0[5], wu0[6], wu0[7], c)
                    ua1 = _transpose4x4_quad(wu1[0], wu1[1], wu1[2], wu1[3], c)
                    ua3 = _transpose4x4_quad(wu1[4], wu1[5], wu1[6], wu1[7], c)
                    ga0 = _transpose4x4_quad(wg0[0], wg0[1], wg0[2], wg0[3], c)
                    ga2 = _transpose4x4_quad(wg0[4], wg0[5], wg0[6], wg0[7], c)
                    ga1 = _transpose4x4_quad(wg1[0], wg1[1], wg1[2], wg1[3], c)
                    ga3 = _transpose4x4_quad(wg1[4], wg1[5], wg1[6], wg1[7], c)
                    for s in cutlass.range_constexpr(4):
                        ks = k64_base + Int32(s)
                        b0 = Uint32(0)
                        b1 = Uint32(0)
                        sfb = Uint32(0)
                        if tok_valid:
                            b_off = Int64(ks * Int32(32) + c * Int32(4))
                            b0 = ld_global_u32(a_row_addr + b_off)
                            b1 = ld_global_u32(a_row_addr + b_off + Int64(16))
                            sfb = ld_global_u32(asf_row_addr + Int64(ks * Int32(4)))
                        sfa_up = ld_global_nc_u32(
                            _sfb_addr_f8_128x4(
                                sfb_base,
                                slot,
                                sfb13_expert_stride,
                                sfb_atom,
                                sf_up_n,
                                ks,
                            )
                        )
                        sfa_gt = ld_global_nc_u32(
                            _sfb_addr_f8_128x4(
                                sfb_base,
                                slot,
                                sfb13_expert_stride,
                                sfb_atom,
                                sf_gt_n,
                                ks,
                            )
                        )
                        u0, u1, u2, u3 = nvfp4_mma_m16n8k64_f32_e2m1(
                            u0,
                            u1,
                            u2,
                            u3,
                            ua0[s],
                            ua1[s],
                            ua2[s],
                            ua3[s],
                            b0,
                            b1,
                            sfa_up,
                            sfb,
                        )
                        g0, g1, g2, g3 = nvfp4_mma_m16n8k64_f32_e2m1(
                            g0,
                            g1,
                            g2,
                            g3,
                            ga0[s],
                            ga1[s],
                            ga2[s],
                            ga3[s],
                            b0,
                            b1,
                            sfa_gt,
                            sfb,
                        )

                storage = cutlass.memory.SmemAllocator().allocate(self._smem_cls())
                smem_red = storage.red.get_tensor(cute.make_layout((self.warps * 256,)))
                m0 = c * Int32(2)
                m1 = m0 + Int32(1)
                wb = warp * Int32(256)
                smem_red[wb + m0 * Int32(16) + q] = u0
                smem_red[wb + m1 * Int32(16) + q] = u1
                smem_red[wb + m0 * Int32(16) + q + Int32(8)] = u2
                smem_red[wb + m1 * Int32(16) + q + Int32(8)] = u3
                smem_red[wb + Int32(128) + m0 * Int32(16) + q] = g0
                smem_red[wb + Int32(128) + m1 * Int32(16) + q] = g1
                smem_red[wb + Int32(128) + m0 * Int32(16) + q + Int32(8)] = g2
                smem_red[wb + Int32(128) + m1 * Int32(16) + q + Int32(8)] = g3
                cute.arch.sync_threads()

                if tid < cnt:
                    alpha = Float32(_flat(g1_alphas)[Int64(eid)])
                    a2_idx = eid if cutlass.const_expr(self.per_expert_a2) else Int32(0)
                    a2_gs = Float32(_flat(a2_gscale)[Int64(a2_idx)])
                    vals = cute.make_rmem_tensor((16,), Float32)
                    amax = Float32(0.0)
                    for ch in cutlass.range_constexpr(16):
                        up_v = Float32(0.0)
                        gt_v = Float32(0.0)
                        for ww in cutlass.range_constexpr(self.warps):
                            off = Int32(ww * 256) + tid * Int32(16) + Int32(ch)
                            up_v += smem_red[off]
                            gt_v += smem_red[off + Int32(128)]
                        gt_a = alpha * gt_v
                        up_a = alpha * up_v
                        if cutlass.const_expr(
                            self.has_limit and not self.clamp_after_silu
                        ):
                            lim = Float32(self.limit_val)
                            gt_a = cutlass.min(gt_a, lim)
                            up_a = cutlass.max(-lim, cutlass.min(up_a, lim))
                        sig = cute.arch.rcp_approx(
                            Float32(1.0) + cute.math.exp(-gt_a, fastmath=False)
                        )
                        silu_gt = gt_a * sig
                        if cutlass.const_expr(self.has_limit and self.clamp_after_silu):
                            lim = Float32(self.limit_val)
                            silu_gt = cutlass.min(silu_gt, lim)
                            up_a = cutlass.max(-lim, cutlass.min(up_a, lim))
                        act = Float32(BFloat16(silu_gt * up_a))
                        vals[ch] = act
                        av = fabs_f32(act)
                        if av > amax:
                            amax = av
                    if cutlass.const_expr(self.fast_math):
                        packed64, scale_b = quantize_block_fp4_fast(vals, amax, a2_gs)
                    else:
                        packed64, scale_b = quantize_block_fp4(vals, amax, a2_gs)
                    dst = Int64(u * Int32(8) + tid) * Int64(self.inter // 16) + Int64(
                        n_tile
                    )
                    st_global_u64(Int64(inter_fp4.toint()) + dst * Int64(8), packed64)
                    _st_global_u8(Int64(inter_sf_u8.toint()) + dst, scale_b)

        if cutlass.const_expr(self.use_pdl):
            _pdl_launch()


class Nvfp4DecodeTcFc2:
    """Zero-split-K NVFP4 Tensor-Core FC2 with early weight prefetch before PDL wait."""

    def __init__(
        self, k: int, inter: int, r_max: int, *, warps: int = 4, use_pdl: bool = True
    ):
        self.k = int(k)
        self.inter = int(inter)
        self.i64 = self.inter // 64
        self.full_v8_steps = self.i64 // 4
        self.tail_k64 = self.i64 % 4
        self.warps = int(warps)
        self.n_per_cta = self.warps * 16
        self.n_tiles = self.k // self.n_per_cta
        self.r_max = int(r_max)
        self.threads = self.warps * _LANES
        self.use_pdl = bool(use_pdl)
        self.w2_row_bytes = self.inter // 2
        self.sfb2_atom_bytes = self.i64 * 512

    @cute.jit
    def __call__(
        self,
        inter_fp4_u32: cute.Pointer,
        inter_sf_u32: cute.Pointer,
        w2: cute.Pointer,
        sfb2: cute.Pointer,
        g2_alphas: cute.Pointer,
        u_expert: cute.Pointer,
        u_slot: cute.Pointer,
        u_count: cute.Pointer,
        u_tok: cute.Pointer,
        u_wt: cute.Pointer,
        u_num: cute.Pointer,
        out_bf16: cute.Pointer,
        w2_base_off: Int64,
        sfb2_base_off: Int64,
        w2_expert_stride: Int64,
        sfb2_expert_stride: Int64,
        stream: cuda.CUstream,
    ):
        self.kernel(
            inter_fp4_u32,
            inter_sf_u32,
            w2,
            sfb2,
            g2_alphas,
            u_expert,
            u_slot,
            u_count,
            u_tok,
            u_wt,
            u_num,
            out_bf16,
            w2_base_off,
            sfb2_base_off,
            w2_expert_stride,
            sfb2_expert_stride,
        ).launch(
            grid=(self.n_tiles, self.r_max, 1),
            block=(self.threads, 1, 1),
            use_pdl=self.use_pdl,
            stream=stream,
        )

    @cute.kernel
    def kernel(
        self,
        inter_fp4_u32: cute.Pointer,
        inter_sf_u32: cute.Pointer,
        w2: cute.Pointer,
        sfb2: cute.Pointer,
        g2_alphas: cute.Pointer,
        u_expert: cute.Pointer,
        u_slot: cute.Pointer,
        u_count: cute.Pointer,
        u_tok: cute.Pointer,
        u_wt: cute.Pointer,
        u_num: cute.Pointer,
        out_bf16: cute.Pointer,
        w2_base_off: Int64,
        sfb2_base_off: Int64,
        w2_expert_stride: Int64,
        sfb2_expert_stride: Int64,
    ):
        n_tile_x, u_x, _ = cute.arch.block_idx()
        tid_x, _, _ = cute.arch.thread_idx()
        n_tile = Int32(n_tile_x)
        u = Int32(u_x)
        tid = Int32(tid_x)
        warp = tid // _LANES
        lane = tid % _LANES
        q = lane >> Int32(2)
        c = lane & Int32(3)

        num_u = Int32(_flat(u_num)[Int64(0)])
        if u < num_u:
            cnt = Int32(_flat(u_count)[Int64(u)])
            if cnt > Int32(0):
                eid = Int32(_flat(u_expert)[Int64(u)])
                slot = Int32(_flat(u_slot)[Int64(u)])
                w_slot_base = (
                    Int64(w2.toint()) + w2_base_off + Int64(slot) * w2_expert_stride
                )
                sfb_base = Int64(sfb2.toint()) + sfb2_base_off
                a_base = Int64(inter_fp4_u32.toint()) + Int64(u * Int32(8)) * Int64(
                    self.inter // 2
                )
                asf_base = Int64(inter_sf_u32.toint()) + Int64(u * Int32(8)) * Int64(
                    self.i64 * 4
                )
                row_base = n_tile * Int32(self.n_per_cta) + warp * Int32(16)
                r0 = row_base + q
                r1 = r0 + Int32(8)
                r0_addr = w_slot_base + Int64(r0) * Int64(self.w2_row_bytes)
                r1_addr = w_slot_base + Int64(r1) * Int64(self.w2_row_bytes)
                sf_n = row_base + q + Int32(8) * (c & Int32(1))
                sfb_atom = Int64(self.sfb2_atom_bytes)
                tok_valid = q < cnt
                a_row_addr = a_base + Int64(q) * Int64(self.inter // 2)
                asf_row_addr = asf_base + Int64(q) * Int64(self.i64 * 4)

                # Prefetch step 0 weights before waiting for FC1 intermediate quantization.
                if cutlass.const_expr(self.full_v8_steps > 0):
                    w0_pre = _ld_global_nc_evict_v8_u32(r0_addr + Int64(c * Int32(32)))
                    w1_pre = _ld_global_nc_evict_v8_u32(r1_addr + Int64(c * Int32(32)))
                if cutlass.const_expr(self.use_pdl):
                    _pdl_wait()

                d0 = Float32(0.0)
                d1 = Float32(0.0)
                d2 = Float32(0.0)
                d3 = Float32(0.0)
                for step in cutlass.range_constexpr(self.full_v8_steps):
                    k64_base = Int32(step * 4)
                    k_byte = Int64(k64_base * Int32(32) + c * Int32(32))
                    if cutlass.const_expr(step == 0):
                        w0, w1 = w0_pre, w1_pre
                    else:
                        w0 = _ld_global_nc_evict_v8_u32(r0_addr + k_byte)
                        w1 = _ld_global_nc_evict_v8_u32(r1_addr + k_byte)
                    a0 = _transpose4x4_quad(w0[0], w0[1], w0[2], w0[3], c)
                    a2 = _transpose4x4_quad(w0[4], w0[5], w0[6], w0[7], c)
                    a1 = _transpose4x4_quad(w1[0], w1[1], w1[2], w1[3], c)
                    a3 = _transpose4x4_quad(w1[4], w1[5], w1[6], w1[7], c)
                    for s in cutlass.range_constexpr(4):
                        ks = k64_base + Int32(s)
                        b0 = Uint32(0)
                        b1 = Uint32(0)
                        sfb = Uint32(0)
                        if tok_valid:
                            b_off = Int64(ks * Int32(32) + c * Int32(4))
                            b0 = ld_global_u32(a_row_addr + b_off)
                            b1 = ld_global_u32(a_row_addr + b_off + Int64(16))
                            sfb = ld_global_u32(asf_row_addr + Int64(ks * Int32(4)))
                        sfa = ld_global_nc_u32(
                            _sfb_addr_f8_128x4(
                                sfb_base, slot, sfb2_expert_stride, sfb_atom, sf_n, ks
                            )
                        )
                        d0, d1, d2, d3 = nvfp4_mma_m16n8k64_f32_e2m1(
                            d0, d1, d2, d3, a0[s], a1[s], a2[s], a3[s], b0, b1, sfa, sfb
                        )

                if cutlass.const_expr(self.tail_k64 == 2):
                    k64_base = Int32(self.full_v8_steps * 4)
                    k_byte = Int64(k64_base * Int32(32) + c * Int32(16))
                    tw0 = ld_global_nc_v4_u32(r0_addr + k_byte)
                    tw1 = ld_global_nc_v4_u32(r1_addr + k_byte)
                    for s in cutlass.range_constexpr(2):
                        ks = k64_base + Int32(s)
                        src_lo = (q << Int32(2)) | Int32(2 * s)
                        src_hi = (q << Int32(2)) | Int32(2 * s + 1)
                        p0_0 = _shfl_idx_u32(tw0[0], src_lo)
                        p0_1 = _shfl_idx_u32(tw0[1], src_lo)
                        p0_2 = _shfl_idx_u32(tw0[2], src_lo)
                        p0_3 = _shfl_idx_u32(tw0[3], src_lo)
                        p2_0 = _shfl_idx_u32(tw0[0], src_hi)
                        p2_1 = _shfl_idx_u32(tw0[1], src_hi)
                        p2_2 = _shfl_idx_u32(tw0[2], src_hi)
                        p2_3 = _shfl_idx_u32(tw0[3], src_hi)
                        p1_0 = _shfl_idx_u32(tw1[0], src_lo)
                        p1_1 = _shfl_idx_u32(tw1[1], src_lo)
                        p1_2 = _shfl_idx_u32(tw1[2], src_lo)
                        p1_3 = _shfl_idx_u32(tw1[3], src_lo)
                        p3_0 = _shfl_idx_u32(tw1[0], src_hi)
                        p3_1 = _shfl_idx_u32(tw1[1], src_hi)
                        p3_2 = _shfl_idx_u32(tw1[2], src_hi)
                        p3_3 = _shfl_idx_u32(tw1[3], src_hi)
                        ta0 = (
                            p0_0
                            if c == Int32(0)
                            else (
                                p0_1
                                if c == Int32(1)
                                else (p0_2 if c == Int32(2) else p0_3)
                            )
                        )
                        ta2 = (
                            p2_0
                            if c == Int32(0)
                            else (
                                p2_1
                                if c == Int32(1)
                                else (p2_2 if c == Int32(2) else p2_3)
                            )
                        )
                        ta1 = (
                            p1_0
                            if c == Int32(0)
                            else (
                                p1_1
                                if c == Int32(1)
                                else (p1_2 if c == Int32(2) else p1_3)
                            )
                        )
                        ta3 = (
                            p3_0
                            if c == Int32(0)
                            else (
                                p3_1
                                if c == Int32(1)
                                else (p3_2 if c == Int32(2) else p3_3)
                            )
                        )
                        b0 = Uint32(0)
                        b1 = Uint32(0)
                        sfb = Uint32(0)
                        if tok_valid:
                            b_off = Int64(ks * Int32(32) + c * Int32(4))
                            b0 = ld_global_u32(a_row_addr + b_off)
                            b1 = ld_global_u32(a_row_addr + b_off + Int64(16))
                            sfb = ld_global_u32(asf_row_addr + Int64(ks * Int32(4)))
                        sfa = ld_global_nc_u32(
                            _sfb_addr_f8_128x4(
                                sfb_base, slot, sfb2_expert_stride, sfb_atom, sf_n, ks
                            )
                        )
                        d0, d1, d2, d3 = nvfp4_mma_m16n8k64_f32_e2m1(
                            d0, d1, d2, d3, ta0, ta1, ta2, ta3, b0, b1, sfa, sfb
                        )

                alpha2 = Float32(_flat(g2_alphas)[Int64(eid)])
                ut_t = _flat(u_tok)
                uw_t = _flat(u_wt)
                m0 = c * Int32(2)
                m1 = m0 + Int32(1)
                w_m0 = alpha2 * (
                    Float32(uw_t[Int64(u * Int32(8) + m0)])
                    if m0 < cnt
                    else Float32(0.0)
                )
                w_m1 = alpha2 * (
                    Float32(uw_t[Int64(u * Int32(8) + m1)])
                    if m1 < cnt
                    else Float32(0.0)
                )
                d0 = d0 * w_m0
                d1 = d1 * w_m1
                d2 = d2 * w_m0
                d3 = d3 * w_m1
                d0_p = _shfl_xor_f32(d0, 4)
                d1_p = _shfl_xor_f32(d1, 4)
                d2_p = _shfl_xor_f32(d2, 4)
                d3_p = _shfl_xor_f32(d3, 4)
                if (q & Int32(1)) == Int32(0):
                    out_base = Int64(out_bf16.toint())
                    if m0 < cnt:
                        t0 = Int32(ut_t[Int64(u * Int32(8) + m0)])
                        scatter_add_bf16x2(
                            out_base
                            + (Int64(t0) * Int64(self.k) + Int64(r0)) * Int64(2),
                            d0,
                            d0_p,
                        )
                        scatter_add_bf16x2(
                            out_base
                            + (Int64(t0) * Int64(self.k) + Int64(r1)) * Int64(2),
                            d2,
                            d2_p,
                        )
                    if m1 < cnt:
                        t1 = Int32(ut_t[Int64(u * Int32(8) + m1)])
                        scatter_add_bf16x2(
                            out_base
                            + (Int64(t1) * Int64(self.k) + Int64(r0)) * Int64(2),
                            d1,
                            d1_p,
                        )
                        scatter_add_bf16x2(
                            out_base
                            + (Int64(t1) * Int64(self.k) + Int64(r1)) * Int64(2),
                            d3,
                            d3_p,
                        )


class _Nvfp4DecodeTcBundle(tuple):
    """Compiled 4-kernel NVFP4 decode TC bundle carrying compiled capacity metadata."""

    def __new__(cls, kernels, *, max_m: int, top_k: int, k: int, inter: int):
        obj = super().__new__(cls, kernels)
        obj.max_m = int(max_m)
        obj.top_k = int(top_k)
        obj.k = int(k)
        obj.inter = int(inter)
        return obj


_COMPILED_CACHE: dict[tuple[object, ...], _Nvfp4DecodeTcBundle] = {}
register_program_cache(_COMPILED_CACHE)


def _dtype_to_cute(dt: torch.dtype):
    if dt == torch.int32:
        return Int32
    if dt == torch.int64:
        return Int64
    if dt == torch.float32:
        return Float32
    if dt == torch.bfloat16:
        return BFloat16
    raise TypeError(f"unsupported dtype for NVFP4 decode TC MoE: {dt}")


def compile_nvfp4_decode_tc(
    *,
    m: int,
    k: int,
    inter: int,
    top_k: int,
    num_experts: int,
    ids_dtype: torch.dtype = torch.int32,
    weights_dtype: torch.dtype = torch.float32,
    w13_layout: str = "w13",
    per_expert_a1: bool = True,
    per_expert_a2: bool = True,
    swiglu_limit: float | None = None,
    swiglu_clamp_after_silu: bool = False,
    fast_math: bool = False,
    use_slot_map: bool = False,
    device_ordinal: int | None = None,
) -> _Nvfp4DecodeTcBundle:
    dev_idx = (
        torch.cuda.current_device() if device_ordinal is None else int(device_ordinal)
    )
    use_pdl = sm120_consumer_pdl_enabled(torch.device("cuda", dev_idx), default=True)
    lim_key = (
        None
        if (swiglu_limit is None or float(swiglu_limit) >= 1.0e30)
        else float(swiglu_limit)
    )
    key = (
        dev_idx,
        int(m),
        int(k),
        int(inter),
        int(top_k),
        int(num_experts),
        str(ids_dtype),
        str(weights_dtype),
        str(w13_layout),
        bool(per_expert_a1),
        bool(per_expert_a2),
        lim_key,
        bool(swiglu_clamp_after_silu),
        bool(fast_math),
        bool(use_slot_map),
        bool(use_pdl),
    )
    cached = _COMPILED_CACHE.get(key)
    if cached is not None:
        return cached
    gmem = cute.AddressSpace.gmem
    c_id = _dtype_to_cute(ids_dtype)
    c_wt = _dtype_to_cute(weights_dtype)
    id_align = 8 if ids_dtype == torch.int64 else 4
    wt_align = 4 if weights_dtype == torch.float32 else 2
    p_id = make_ptr(c_id, 16, gmem, assumed_align=id_align)
    p_wt = make_ptr(c_wt, 16, gmem, assumed_align=wt_align)
    p_i32 = make_ptr(Int32, 16, gmem, assumed_align=4)
    p_f32 = make_ptr(Float32, 16, gmem, assumed_align=4)
    p_u32 = make_ptr(Uint32, 16, gmem, assumed_align=16)
    p_u8 = make_ptr(Uint8, 16, gmem, assumed_align=16)
    p_bf = make_ptr(BFloat16, 16, gmem, assumed_align=16)
    r_max = int(m) * int(top_k)
    with torch.cuda.device(dev_idx):
        st = current_cuda_stream()
        k_grp = b12x_compile(
            Nvfp4DecodeRouteGroupAndZero(
                m, k, top_k, num_experts, use_slot_map=use_slot_map, use_pdl=use_pdl
            ),
            p_id,
            p_wt,
            p_i32,
            p_i32,
            p_i32,
            p_i32,
            p_i32,
            p_i32,
            p_i32,
            p_f32,
            p_i32,
            p_u32,
            Int32(m),
            Int32(r_max),
            st,
            compile_spec=KernelCompileSpec.from_key(
                "moe.nvfp4_decode_tc.group", 2, key
            ),
        )
        k_qa = b12x_compile(
            Nvfp4DecodeQuantA(
                k,
                r_max,
                per_expert_a1=per_expert_a1,
                fast_math=fast_math,
                use_pdl=use_pdl,
            ),
            p_bf,
            p_f32,
            p_i32,
            p_i32,
            p_i32,
            p_i32,
            p_u8,
            p_u8,
            st,
            compile_spec=KernelCompileSpec.from_key(
                "moe.nvfp4_decode_tc.quanta",
                1,
                (
                    dev_idx,
                    int(k),
                    r_max,
                    bool(per_expert_a1),
                    bool(fast_math),
                    bool(use_pdl),
                ),
            ),
        )
        k_fc1 = b12x_compile(
            Nvfp4DecodeTcFc1(
                k,
                inter,
                r_max,
                w13_layout=w13_layout,
                per_expert_a2=per_expert_a2,
                swiglu_limit=lim_key,
                swiglu_clamp_after_silu=swiglu_clamp_after_silu,
                fast_math=fast_math,
                use_pdl=use_pdl,
            ),
            p_u32,
            p_u32,
            p_u8,
            p_u8,
            p_f32,
            p_f32,
            p_i32,
            p_i32,
            p_i32,
            p_i32,
            p_u8,
            p_u8,
            Int64(0),
            Int64(0),
            Int64(2 * inter * (k // 2)),
            Int64(2 * inter * (k // 16)),
            st,
            compile_spec=KernelCompileSpec.from_key(
                "moe.nvfp4_decode_tc.fc1",
                1,
                (
                    dev_idx,
                    int(k),
                    int(inter),
                    r_max,
                    str(w13_layout),
                    bool(per_expert_a2),
                    lim_key,
                    bool(swiglu_clamp_after_silu),
                    bool(fast_math),
                    bool(use_pdl),
                ),
            ),
        )
        k_fc2 = b12x_compile(
            Nvfp4DecodeTcFc2(k, inter, r_max, warps=4, use_pdl=use_pdl),
            p_u32,
            p_u32,
            p_u8,
            p_u8,
            p_f32,
            p_i32,
            p_i32,
            p_i32,
            p_i32,
            p_f32,
            p_i32,
            p_bf,
            Int64(0),
            Int64(0),
            Int64(k * (inter // 2)),
            Int64(k * (inter // 16)),
            st,
            compile_spec=KernelCompileSpec.from_key(
                "moe.nvfp4_decode_tc.fc2",
                1,
                (dev_idx, int(k), int(inter), r_max, bool(use_pdl)),
            ),
        )
    bundle = _Nvfp4DecodeTcBundle(
        (k_grp, k_qa, k_fc1, k_fc2),
        max_m=int(m),
        top_k=int(top_k),
        k=int(k),
        inter=int(inter),
    )
    _COMPILED_CACHE[key] = bundle
    return bundle


def launch_nvfp4_decode_tc(
    *,
    a: torch.Tensor,
    topk_ids: torch.Tensor,
    topk_weights: torch.Tensor,
    w1_base: torch.Tensor,
    w1s_base: torch.Tensor,
    w2_base: torch.Tensor,
    w2s_base: torch.Tensor,
    w1_alphas: torch.Tensor,
    w2_alphas: torch.Tensor,
    a1_gscale: torch.Tensor,
    a2_gscale: torch.Tensor,
    scratch: torch.Tensor,
    output: torch.Tensor,
    num_experts: int,
    inter: int,
    w13_layout: str = "w13",
    swiglu_limit: float | None = None,
    swiglu_clamp_after_silu: bool = False,
    fast_math: bool = False,
    off_w1: int = 0,
    off_w1s: int = 0,
    off_w2: int = 0,
    off_w2s: int = 0,
    w1_expert_stride: int = 0,
    w1s_expert_stride: int = 0,
    w2_expert_stride: int = 0,
    w2s_expert_stride: int = 0,
    active_count: torch.Tensor | None = None,
    active_expert_ids: torch.Tensor | None = None,
    gather_src_slots: torch.Tensor | None = None,
    compiled: tuple[object, object, object, object] | None = None,
    max_tokens: int | None = None,
) -> torch.Tensor:
    if a.ndim != 2 or topk_ids.ndim != 2 or topk_weights.ndim != 2 or output.ndim != 2:
        raise ValueError(
            "NVFP4 decode TC requires 2D tensors for a, topk_ids, topk_weights, and output"
        )
    if a.dtype != torch.bfloat16 or output.dtype != torch.bfloat16:
        raise TypeError(
            f"NVFP4 decode TC requires bfloat16 a and output, "
            f"got a={a.dtype}, output={output.dtype}"
        )
    if (
        not a.is_contiguous()
        or not topk_ids.is_contiguous()
        or not topk_weights.is_contiguous()
        or not output.is_contiguous()
    ):
        raise ValueError(
            "NVFP4 decode TC requires contiguous a, topk_ids, topk_weights, and output"
        )
    m, k = int(a.shape[0]), int(a.shape[1])
    top_k = int(topk_ids.shape[1])
    if (
        int(topk_ids.shape[0]) != m
        or tuple(topk_weights.shape) != (m, top_k)
        or tuple(output.shape) != (m, k)
    ):
        raise ValueError(
            f"NVFP4 decode TC shape mismatch: a={tuple(a.shape)}, "
            f"topk_ids={tuple(topk_ids.shape)}, topk_weights={tuple(topk_weights.shape)}, "
            f"output={tuple(output.shape)}"
        )
    compiled_max_m = getattr(compiled, "max_m", None)
    if compiled_max_m is not None:
        if (
            int(compiled.k) != k
            or int(compiled.inter) != int(inter)
            or int(compiled.top_k) != top_k
        ):
            raise ValueError(
                "NVFP4 decode TC compiled bundle geometry "
                f"(k={compiled.k}, inter={compiled.inter}, top_k={compiled.top_k}) "
                f"does not match invocation (k={k}, inter={inter}, top_k={top_k})"
            )
        if max_tokens is not None and int(max_tokens) != int(compiled_max_m):
            raise ValueError(
                f"NVFP4 decode TC max_tokens={int(max_tokens)} does not match "
                f"compiled capacity {int(compiled_max_m)}"
            )
        plan_m = int(compiled_max_m)
    elif max_tokens is not None:
        plan_m = int(max_tokens)
    else:
        plan_m = m
    if m == 0:
        if plan_m > 0:
            _, req_bytes = nvfp4_decode_tc_scratch_layout(plan_m, k, inter, top_k)
            if scratch.nbytes < req_bytes:
                raise ValueError(
                    f"NVFP4 decode TC scratch requires {req_bytes} bytes, got {scratch.nbytes}"
                )
        return output
    if plan_m < 1 or m > plan_m:
        raise ValueError(
            f"NVFP4 decode TC runtime tokens {m} exceeds planned capacity {plan_m}"
        )
    if int(a.data_ptr()) % 16 != 0:
        raise ValueError("NVFP4 decode TC requires 16-byte aligned a")
    if int(output.data_ptr()) % 4 != 0:
        raise ValueError("NVFP4 decode TC requires 4-byte aligned output")
    use_slot_map = gather_src_slots is not None
    per_expert_a1 = int(a1_gscale.numel()) > 1
    per_expert_a2 = int(a2_gscale.numel()) > 1
    if compiled is None:
        compiled = compile_nvfp4_decode_tc(
            m=plan_m,
            k=k,
            inter=inter,
            top_k=top_k,
            num_experts=num_experts,
            ids_dtype=topk_ids.dtype,
            weights_dtype=topk_weights.dtype,
            w13_layout=w13_layout,
            per_expert_a1=per_expert_a1,
            per_expert_a2=per_expert_a2,
            swiglu_limit=swiglu_limit,
            swiglu_clamp_after_silu=swiglu_clamp_after_silu,
            fast_math=fast_math,
            use_slot_map=use_slot_map,
            device_ordinal=a.device.index,
        )
    k_grp, k_qa, k_fc1, k_fc2 = compiled
    layout, req_bytes = nvfp4_decode_tc_scratch_layout(plan_m, k, inter, top_k)
    if scratch.nbytes < req_bytes:
        raise ValueError(
            f"NVFP4 decode TC scratch requires {req_bytes} bytes, got {scratch.nbytes}"
        )
    sb = int(scratch.data_ptr())
    gmem = cute.AddressSpace.gmem
    c_id = _dtype_to_cute(topk_ids.dtype)
    c_wt = _dtype_to_cute(topk_weights.dtype)
    id_align = 8 if topk_ids.dtype == torch.int64 else 4
    wt_align = 4 if topk_weights.dtype == torch.float32 else 2

    u_expert_p = make_ptr(Int32, sb + layout["u_expert"][0], gmem, assumed_align=16)
    u_slot_p = make_ptr(Int32, sb + layout["u_slot"][0], gmem, assumed_align=16)
    u_count_p = make_ptr(Int32, sb + layout["u_count"][0], gmem, assumed_align=16)
    u_num_p = make_ptr(Int32, sb + layout["u_num"][0], gmem, assumed_align=16)
    u_tok_p = make_ptr(Int32, sb + layout["u_tok"][0], gmem, assumed_align=16)
    u_wt_p = make_ptr(Float32, sb + layout["u_wt"][0], gmem, assumed_align=16)
    a_fp4_u8 = make_ptr(Uint8, sb + layout["a_fp4"][0], gmem, assumed_align=16)
    a_fp4_u32 = make_ptr(Uint32, sb + layout["a_fp4"][0], gmem, assumed_align=16)
    a_sf_u8 = make_ptr(Uint8, sb + layout["a_sf"][0], gmem, assumed_align=16)
    a_sf_u32 = make_ptr(Uint32, sb + layout["a_sf"][0], gmem, assumed_align=16)
    inter_fp4_u8 = make_ptr(Uint8, sb + layout["inter_fp4"][0], gmem, assumed_align=16)
    inter_fp4_u32 = make_ptr(
        Uint32, sb + layout["inter_fp4"][0], gmem, assumed_align=16
    )
    inter_sf_u8 = make_ptr(Uint8, sb + layout["inter_sf"][0], gmem, assumed_align=16)
    inter_sf_u32 = make_ptr(Uint32, sb + layout["inter_sf"][0], gmem, assumed_align=16)

    dummy_i32 = u_num_p
    ac_p = (
        make_ptr(Int32, active_count.data_ptr(), gmem, assumed_align=4)
        if active_count is not None
        else dummy_i32
    )
    ae_p = (
        make_ptr(Int32, active_expert_ids.data_ptr(), gmem, assumed_align=4)
        if active_expert_ids is not None
        else dummy_i32
    )
    sm_p = (
        make_ptr(Int32, gather_src_slots.data_ptr(), gmem, assumed_align=4)
        if gather_src_slots is not None
        else dummy_i32
    )

    if w1_expert_stride == 0:
        w1_expert_stride = 2 * inter * (k // 2)
    if w1s_expert_stride == 0:
        w1s_expert_stride = int(w1s_base.nbytes) // num_experts
    if w2_expert_stride == 0:
        w2_expert_stride = k * (inter // 2)
    if w2s_expert_stride == 0:
        w2s_expert_stride = int(w2s_base.nbytes) // num_experts

    st = current_cuda_stream()
    run_compiled(
        k_grp,
        (
            make_ptr(c_id, topk_ids.data_ptr(), gmem, assumed_align=id_align),
            make_ptr(c_wt, topk_weights.data_ptr(), gmem, assumed_align=wt_align),
            ac_p,
            ae_p,
            sm_p,
            u_expert_p,
            u_slot_p,
            u_count_p,
            u_tok_p,
            u_wt_p,
            u_num_p,
            make_ptr(Uint32, output.data_ptr(), gmem, assumed_align=4),
            Int32(m),
            Int32(m * top_k),
            st,
        ),
    )
    run_compiled(
        k_qa,
        (
            make_ptr(BFloat16, a.data_ptr(), gmem, assumed_align=16),
            make_ptr(Float32, a1_gscale.data_ptr(), gmem, assumed_align=4),
            u_expert_p,
            u_count_p,
            u_tok_p,
            u_num_p,
            a_fp4_u8,
            a_sf_u8,
            st,
        ),
    )
    run_compiled(
        k_fc1,
        (
            a_fp4_u32,
            a_sf_u32,
            make_ptr(Uint8, w1_base.data_ptr(), gmem, assumed_align=16),
            make_ptr(Uint8, w1s_base.data_ptr(), gmem, assumed_align=16),
            make_ptr(Float32, w1_alphas.data_ptr(), gmem, assumed_align=4),
            make_ptr(Float32, a2_gscale.data_ptr(), gmem, assumed_align=4),
            u_expert_p,
            u_slot_p,
            u_count_p,
            u_num_p,
            inter_fp4_u8,
            inter_sf_u8,
            Int64(off_w1),
            Int64(off_w1s),
            Int64(w1_expert_stride),
            Int64(w1s_expert_stride),
            st,
        ),
    )
    run_compiled(
        k_fc2,
        (
            inter_fp4_u32,
            inter_sf_u32,
            make_ptr(Uint8, w2_base.data_ptr(), gmem, assumed_align=16),
            make_ptr(Uint8, w2s_base.data_ptr(), gmem, assumed_align=16),
            make_ptr(Float32, w2_alphas.data_ptr(), gmem, assumed_align=4),
            u_expert_p,
            u_slot_p,
            u_count_p,
            u_tok_p,
            u_wt_p,
            u_num_p,
            make_ptr(BFloat16, output.data_ptr(), gmem, assumed_align=4),
            Int64(off_w2),
            Int64(off_w2s),
            Int64(w2_expert_stride),
            Int64(w2s_expert_stride),
            st,
        ),
    )
    return output


@torch.library.custom_op(
    "b12x::nvfp4_decode_tc_direct_pool",
    mutates_args=("scratch", "output"),
)
def nvfp4_decode_tc_direct_pool(
    a: torch.Tensor,
    local_ids: torch.Tensor,
    local_weights: torch.Tensor,
    device_pool: torch.Tensor,
    active_count: torch.Tensor,
    active_expert_ids: torch.Tensor,
    gather_src_slots: torch.Tensor,
    a1_gscale: torch.Tensor,
    w1_alphas: torch.Tensor,
    a2_gscale: torch.Tensor,
    w2_alphas: torch.Tensor,
    scratch: torch.Tensor,
    output: torch.Tensor,
    num_experts: int,
    inter: int,
    slab_bytes: int,
    off_w1: int,
    off_w2: int,
    off_w1s: int,
    off_w2s: int,
    w13_layout: str,
    swiglu_limit: float,
    swiglu_clamp_after_silu: bool,
    fast_math: bool = True,
) -> None:
    """Legacy un-planned direct-pool custom op (deprecated).

    Prefer ``b12x.moe.fused_moe.plan_nvfp4_decode_tc_direct_pool`` with
    ``b12x::prepared_nvfp4_decode_tc_direct_pool`` so kernel compilation stays
    inside ``PreparationSession`` instead of lazily compiling on invocation.
    """
    lim = None if swiglu_limit >= 1.0e30 else float(swiglu_limit)
    launch_nvfp4_decode_tc(
        a=a,
        topk_ids=local_ids,
        topk_weights=local_weights,
        w1_base=device_pool,
        w1s_base=device_pool,
        w2_base=device_pool,
        w2s_base=device_pool,
        w1_alphas=w1_alphas,
        w2_alphas=w2_alphas,
        a1_gscale=a1_gscale,
        a2_gscale=a2_gscale,
        scratch=scratch,
        output=output,
        num_experts=int(num_experts),
        inter=int(inter),
        w13_layout=w13_layout,
        swiglu_limit=lim,
        swiglu_clamp_after_silu=bool(swiglu_clamp_after_silu),
        fast_math=bool(fast_math),
        off_w1=int(off_w1),
        off_w1s=int(off_w1s),
        off_w2=int(off_w2),
        off_w2s=int(off_w2s),
        w1_expert_stride=int(slab_bytes),
        w1s_expert_stride=int(slab_bytes),
        w2_expert_stride=int(slab_bytes),
        w2s_expert_stride=int(slab_bytes),
        active_count=active_count,
        active_expert_ids=active_expert_ids,
        gather_src_slots=gather_src_slots,
    )


@nvfp4_decode_tc_direct_pool.register_fake
def _fake_nvfp4_decode_tc_direct_pool(
    a,
    local_ids,
    local_weights,
    device_pool,
    active_count,
    active_expert_ids,
    gather_src_slots,
    a1_gscale,
    w1_alphas,
    a2_gscale,
    w2_alphas,
    scratch,
    output,
    num_experts,
    inter,
    slab_bytes,
    off_w1,
    off_w2,
    off_w1s,
    off_w2s,
    w13_layout,
    swiglu_limit,
    swiglu_clamp_after_silu,
    fast_math=True,
):
    pass
