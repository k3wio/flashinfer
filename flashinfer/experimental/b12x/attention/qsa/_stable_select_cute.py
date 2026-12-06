"""Construct exact QSA winners from a radix threshold in one CUDA block.

Indices-only selection returns the live prefix directly when it fits the budget;
its score outputs are unspecified. This mode requires unsegmented input order.
"""

import cuda.bindings.driver as cuda
import cutlass
import cutlass.cute as cute
import torch
from cutlass import Boolean, Float32, Int32, Int64, Uint32, Uint64

from b12x._lib.compiler import KernelCompileSpec
from b12x._lib.compiler import compile as b12x_compile
from b12x._lib.compile_plan import (
    compile_only_launches_enabled,
    program_keys,
    record_program,
)
from b12x._lib.intrinsics.memory import ld_global_v4_u32, u32_as_f32
from b12x._lib.program_cache import register_program_cache
from b12x._lib.runtime_control import raise_if_kernel_resolution_frozen
from b12x._lib.utils.device import current_cuda_stream
from b12x._lib.utils.pointers import make_ptr

_CACHE = {}
register_program_cache(_CACHE)
_TYPES = (Float32, Int32, Int32, Int32, Float32, Float32, Int32)
_WIDE_THREADS = 1024
_COMPACT_THREADS = 256
_WIDE_ROW_LIMIT = 128


class _StableSelectionBody:
    def __init__(self, budget, input_order=False, indices_only=False, threads=256):
        self.budget = int(budget)
        self.input_order = bool(input_order)
        self.indices_only = bool(indices_only)
        self.threads = int(threads)
        self.warps = self.threads // 32

    @cute.jit
    def _load_score_quad(
        self,
        scores: cute.Pointer,
        row_addr: Int64,
        score_base: Int64,
        col0: Int32,
        length: Int32,
        row_aligned: Boolean,
    ):
        neg_inf = Float32(-float("inf"))
        v0, v1, v2, v3 = neg_inf, neg_inf, neg_inf, neg_inf
        if row_aligned & (col0 + Int32(3) < length):
            w0, w1, w2, w3 = ld_global_v4_u32(row_addr + col0.to(Int64) * Int64(4))
            v0 = u32_as_f32(w0)
            v1 = u32_as_f32(w1)
            v2 = u32_as_f32(w2)
            v3 = u32_as_f32(w3)
        else:
            if col0 < length:
                v0 = Float32(scores[score_base + col0.to(Int64)])
            if col0 + Int32(1) < length:
                v1 = Float32(scores[score_base + (col0 + Int32(1)).to(Int64)])
            if col0 + Int32(2) < length:
                v2 = Float32(scores[score_base + (col0 + Int32(2)).to(Int64)])
            if col0 + Int32(3) < length:
                v3 = Float32(scores[score_base + (col0 + Int32(3)).to(Int64)])
        return v0, v1, v2, v3

    @cute.jit
    def _store_winner(
        self,
        destination: Int32,
        column: Int32,
        value: Float32,
        group_offset: Int32,
        carry: Int32,
        base: Int64,
        prior_ids: cute.Pointer,
        values: cute.Pointer,
        ids: cute.Pointer,
    ):
        global_id = group_offset + column - carry
        if column < carry:
            global_id = prior_ids[base + column.to(Int64)].to(Int32)
        if cutlass.const_expr(not self.indices_only):
            values[base + destination.to(Int64)] = value
        ids[base + destination.to(Int64)] = global_id

    @cute.jit
    def _emit_if_selected(
        self,
        is_greater: Boolean,
        is_tie: Boolean,
        column: Int32,
        value: Float32,
        gp_cur: Int32,
        tp_cur: Int32,
        need: Int32,
        total_greater: Int32,
        group_offset: Int32,
        carry: Int32,
        base: Int64,
        prior_ids: cute.Pointer,
        values: cute.Pointer,
        ids: cute.Pointer,
    ):
        if is_greater:
            destination = gp_cur
            if cutlass.const_expr(self.input_order):
                destination = gp_cur + cutlass.min(tp_cur, need)
            gp_cur += Int32(1)
            self._store_winner(
                destination,
                column,
                value,
                group_offset,
                carry,
                base,
                prior_ids,
                values,
                ids,
            )
        elif is_tie:
            tie_rank = tp_cur
            tp_cur += Int32(1)
            if tie_rank < need:
                destination = total_greater + tie_rank
                if cutlass.const_expr(self.input_order):
                    destination = gp_cur + tie_rank
                self._store_winner(
                    destination,
                    column,
                    value,
                    group_offset,
                    carry,
                    base,
                    prior_ids,
                    values,
                    ids,
                )
        return gp_cur, tp_cur

    @cute.kernel
    def kernel(self, pointers: tuple, stride: Int64, group_offset: Int32):
        scores, lengths, prior_ids, eligible, top_values, values, ids = pointers
        row, _, _ = cute.arch.block_idx()
        tid, _, _ = cute.arch.thread_idx()
        tid_i = Int32(tid)
        lane = tid_i % Int32(32)
        warp = tid_i // Int32(32)
        base = row.to(Int64) * Int64(self.budget)
        score_base = row.to(Int64) * stride
        length = lengths[row].to(Int32)
        selected = cutlass.min(length, Int32(self.budget))
        budget_iters = (self.budget + self.threads - 1) // self.threads
        if length <= Int32(self.budget):
            carry = cutlass.min(
                cutlass.min(eligible[row].to(Int32), group_offset), Int32(self.budget)
            )
            for part in cutlass.range_constexpr(budget_iters):
                column = tid_i + Int32(part * self.threads)
                if column < Int32(self.budget):
                    identifier = Int32(-1)
                    value = Float32(-float("inf"))
                    if column < length:
                        identifier = group_offset + column - carry
                        if column < carry:
                            identifier = prior_ids[base + column.to(Int64)].to(Int32)
                        if cutlass.const_expr(not self.indices_only):
                            value = scores[score_base + column.to(Int64)].to(Float32)
                    ids[base + column.to(Int64)] = identifier
                    if cutlass.const_expr(not self.indices_only):
                        values[base + column.to(Int64)] = value
        else:
            allocator = cutlass.utils.SmemAllocator()
            minima = allocator.allocate_tensor(
                Float32, cute.make_layout((self.warps,)), byte_alignment=16
            )
            greater_counts = allocator.allocate_tensor(
                Int32, cute.make_layout((self.warps,)), byte_alignment=16
            )
            tie_counts = allocator.allocate_tensor(
                Int32, cute.make_layout((self.warps,)), byte_alignment=16
            )
            greater_offsets = allocator.allocate_tensor(
                Int32, cute.make_layout((self.warps,)), byte_alignment=16
            )
            tie_offsets = allocator.allocate_tensor(
                Int32, cute.make_layout((self.warps,)), byte_alignment=16
            )
            threshold = allocator.allocate_tensor(
                Float32, cute.make_layout((1,)), byte_alignment=4
            )
            total_greater_smem = allocator.allocate_tensor(
                Int32, cute.make_layout((1,)), byte_alignment=4
            )
            minimum = Float32(float("inf"))
            for part in cutlass.range_constexpr(budget_iters):
                column = tid_i + Int32(part * self.threads)
                if column < Int32(self.budget):
                    if column < selected:
                        minimum = cutlass.min(
                            minimum, Float32(top_values[base + column.to(Int64)])
                        )
                    if cutlass.const_expr(not self.indices_only):
                        values[base + column.to(Int64)] = Float32(-float("inf"))
                    ids[base + column.to(Int64)] = Int32(-1)
            for shift in cutlass.range_constexpr(5):
                minimum = cutlass.min(
                    minimum, cute.arch.shuffle_sync_bfly(minimum, offset=16 >> shift)
                )
            if lane == Int32(0):
                minima[warp] = minimum
            cute.arch.sync_threads()
            if warp == Int32(0):
                w_min = Float32(float("inf"))
                if lane < Int32(self.warps):
                    w_min = Float32(minima[lane])
                for shift in cutlass.range_constexpr(5):
                    w_min = cutlass.min(
                        w_min, cute.arch.shuffle_sync_bfly(w_min, offset=16 >> shift)
                    )
                if lane == Int32(0):
                    threshold[0] = w_min
            cute.arch.sync_threads()
            cutoff = Float32(threshold[0])

            # Each warp owns a contiguous span of 128-element tiles so threshold
            # ties retain earlier input positions while loading 16B vectors.
            row_addr = (scores + score_base).toint().to(Int64)
            row_aligned = (row_addr & Int64(15)) == Int64(0)
            tile_elems = Int32(128)
            tiles = (length + Int32(self.warps * 128 - 1)) // Int32(self.warps * 128)
            span = tiles * tile_elems
            start = warp * span
            ng, nt = Int32(0), Int32(0)
            hit_mask = Uint64(0)
            for tile in cutlass.range(tiles):
                col0 = start + tile * tile_elems + lane * Int32(4)
                g0 = Boolean(False)
                g1 = Boolean(False)
                g2 = Boolean(False)
                g3 = Boolean(False)
                t0 = Boolean(False)
                t1 = Boolean(False)
                t2 = Boolean(False)
                t3 = Boolean(False)
                any_hit = Boolean(False)
                if col0 < length:
                    v0, v1, v2, v3 = self._load_score_quad(
                        scores, row_addr, score_base, col0, length, row_aligned
                    )
                    g0 = v0 > cutoff
                    t0 = v0 == cutoff
                    g1 = (col0 + Int32(1) < length) & (v1 > cutoff)
                    t1 = (col0 + Int32(1) < length) & (v1 == cutoff)
                    g2 = (col0 + Int32(2) < length) & (v2 > cutoff)
                    t2 = (col0 + Int32(2) < length) & (v2 == cutoff)
                    g3 = (col0 + Int32(3) < length) & (v3 > cutoff)
                    t3 = (col0 + Int32(3) < length) & (v3 == cutoff)
                    any_hit = g0 | g1 | g2 | g3 | t0 | t1 | t2 | t3
                if cute.arch.vote_ballot_sync(any_hit) != Uint32(0):
                    if tile < Int32(64):
                        hit_mask = hit_mask | (Uint64(1) << Uint64(tile))
                    ng += Int32(g0) + Int32(g1) + Int32(g2) + Int32(g3)
                    nt += Int32(t0) + Int32(t1) + Int32(t2) + Int32(t3)
            for shift in cutlass.range_constexpr(5):
                ng += cute.arch.shuffle_sync_bfly(ng, offset=16 >> shift)
                nt += cute.arch.shuffle_sync_bfly(nt, offset=16 >> shift)
            if lane == Int32(0):
                greater_counts[warp] = ng
                tie_counts[warp] = nt
            cute.arch.sync_threads()

            if warp == Int32(0):
                wg = Int32(0)
                wt = Int32(0)
                if lane < Int32(self.warps):
                    wg = Int32(greater_counts[lane])
                    wt = Int32(tie_counts[lane])
                pg = wg
                pt = wt
                for shift in cutlass.range_constexpr(5):
                    dist = Int32(1 << shift)
                    src = cutlass.max(lane - dist, Int32(0))
                    g_prev = cute.arch.shuffle_sync(pg, src)
                    t_prev = cute.arch.shuffle_sync(pt, src)
                    if lane >= dist:
                        pg += g_prev
                        pt += t_prev
                if lane < Int32(self.warps):
                    greater_offsets[lane] = pg - wg
                    tie_offsets[lane] = pt - wt
                if lane == Int32(self.warps - 1):
                    total_greater_smem[0] = pg
            cute.arch.sync_threads()

            greater_before = Int32(greater_offsets[warp])
            ties_before = Int32(tie_offsets[warp])
            total_greater = Int32(total_greater_smem[0])
            need = selected - total_greater
            warp_active = (ng > Int32(0)) | ((nt > Int32(0)) & (ties_before < need))
            if warp_active:
                carry = cutlass.min(
                    cutlass.min(eligible[row].to(Int32), group_offset),
                    Int32(self.budget),
                )
                lt_mask = (Uint32(1) << Uint32(lane)) - Uint32(1)
                for tile in cutlass.range(tiles):
                    safe_tile = cutlass.min(tile, Int32(63))
                    tile_may_hit = (tile >= Int32(64)) | (
                        ((hit_mask >> Uint64(safe_tile)) & Uint64(1)) != Uint64(0)
                    )
                    if tile_may_hit:
                        col0 = start + tile * tile_elems + lane * Int32(4)
                        v0 = Float32(-float("inf"))
                        v1 = Float32(-float("inf"))
                        v2 = Float32(-float("inf"))
                        v3 = Float32(-float("inf"))
                        g0 = Boolean(False)
                        g1 = Boolean(False)
                        g2 = Boolean(False)
                        g3 = Boolean(False)
                        t0 = Boolean(False)
                        t1 = Boolean(False)
                        t2 = Boolean(False)
                        t3 = Boolean(False)
                        if col0 < length:
                            v0, v1, v2, v3 = self._load_score_quad(
                                scores, row_addr, score_base, col0, length, row_aligned
                            )
                            g0 = v0 > cutoff
                            t0 = v0 == cutoff
                            g1 = (col0 + Int32(1) < length) & (v1 > cutoff)
                            t1 = (col0 + Int32(1) < length) & (v1 == cutoff)
                            g2 = (col0 + Int32(2) < length) & (v2 > cutoff)
                            t2 = (col0 + Int32(2) < length) & (v2 == cutoff)
                            g3 = (col0 + Int32(3) < length) & (v3 > cutoff)
                            t3 = (col0 + Int32(3) < length) & (v3 == cutoff)
                        mg0 = Uint32(cute.arch.vote_ballot_sync(g0))
                        mg1 = Uint32(cute.arch.vote_ballot_sync(g1))
                        mg2 = Uint32(cute.arch.vote_ballot_sync(g2))
                        mg3 = Uint32(cute.arch.vote_ballot_sync(g3))
                        mt0 = Uint32(cute.arch.vote_ballot_sync(t0))
                        mt1 = Uint32(cute.arch.vote_ballot_sync(t1))
                        mt2 = Uint32(cute.arch.vote_ballot_sync(t2))
                        mt3 = Uint32(cute.arch.vote_ballot_sync(t3))
                        if (mg0 | mg1 | mg2 | mg3 | mt0 | mt1 | mt2 | mt3) != Uint32(0):
                            g_before_lane = (
                                Int32(cute.arch.popc(mg0 & lt_mask))
                                + Int32(cute.arch.popc(mg1 & lt_mask))
                                + Int32(cute.arch.popc(mg2 & lt_mask))
                                + Int32(cute.arch.popc(mg3 & lt_mask))
                            )
                            t_before_lane = (
                                Int32(cute.arch.popc(mt0 & lt_mask))
                                + Int32(cute.arch.popc(mt1 & lt_mask))
                                + Int32(cute.arch.popc(mt2 & lt_mask))
                                + Int32(cute.arch.popc(mt3 & lt_mask))
                            )
                            gp_cur = greater_before + g_before_lane
                            tp_cur = ties_before + t_before_lane
                            gp_cur, tp_cur = self._emit_if_selected(
                                g0,
                                t0,
                                col0,
                                v0,
                                gp_cur,
                                tp_cur,
                                need,
                                total_greater,
                                group_offset,
                                carry,
                                base,
                                prior_ids,
                                values,
                                ids,
                            )
                            gp_cur, tp_cur = self._emit_if_selected(
                                g1,
                                t1,
                                col0 + Int32(1),
                                v1,
                                gp_cur,
                                tp_cur,
                                need,
                                total_greater,
                                group_offset,
                                carry,
                                base,
                                prior_ids,
                                values,
                                ids,
                            )
                            gp_cur, tp_cur = self._emit_if_selected(
                                g2,
                                t2,
                                col0 + Int32(2),
                                v2,
                                gp_cur,
                                tp_cur,
                                need,
                                total_greater,
                                group_offset,
                                carry,
                                base,
                                prior_ids,
                                values,
                                ids,
                            )
                            gp_cur, tp_cur = self._emit_if_selected(
                                g3,
                                t3,
                                col0 + Int32(3),
                                v3,
                                gp_cur,
                                tp_cur,
                                need,
                                total_greater,
                                group_offset,
                                carry,
                                base,
                                prior_ids,
                                values,
                                ids,
                            )
                            greater_before += (
                                Int32(cute.arch.popc(mg0))
                                + Int32(cute.arch.popc(mg1))
                                + Int32(cute.arch.popc(mg2))
                                + Int32(cute.arch.popc(mg3))
                            )
                            ties_before += (
                                Int32(cute.arch.popc(mt0))
                                + Int32(cute.arch.popc(mt1))
                                + Int32(cute.arch.popc(mt2))
                                + Int32(cute.arch.popc(mt3))
                            )


class StableSelectionKernel:
    """Shape-adaptive exact QSA winner compaction in one compiled callable.

    Small-row launches use 1024 threads per block to saturate memory bandwidth
    across long contexts when rows do not fill all SMs; large-row prefills
    switch to 256 threads per block so multiple CTAs stay resident per SM.
    """

    def __init__(self, budget, input_order=False, indices_only=False):
        self.wide = _StableSelectionBody(
            budget, input_order, indices_only, threads=_WIDE_THREADS
        )
        self.compact = _StableSelectionBody(
            budget, input_order, indices_only, threads=_COMPACT_THREADS
        )

    @cute.jit
    def __call__(
        self,
        pointers: tuple,
        stride: Int64,
        rows: Int32,
        group_offset: Int32,
        stream: cuda.CUstream,
    ):
        if rows <= Int32(_WIDE_ROW_LIMIT):
            self.wide.kernel(pointers, stride, group_offset).launch(
                grid=(rows, 1, 1), block=(self.wide.threads, 1, 1), stream=stream
            )
        else:
            self.compact.kernel(pointers, stride, group_offset).launch(
                grid=(rows, 1, 1), block=(self.compact.threads, 1, 1), stream=stream
            )


def compile_stable_selection(budget, device, input_order=False, indices_only=False):
    if indices_only and not input_order:
        raise ValueError(
            "indices-only selection requires input ordering and an unsegmented score row"
        )
    compile_key = (int(budget), bool(input_order), bool(indices_only))
    key = (device, compile_key)
    raw = _CACHE.get(key)
    if raw is None:
        kernel = StableSelectionKernel(budget, input_order, indices_only)
        raise_if_kernel_resolution_frozen("cute.compile", target=kernel, cache_key=key)
        pointers = tuple(
            make_ptr(t, 16, cute.AddressSpace.gmem, assumed_align=t.width // 8)
            for t in _TYPES
        )
        raw = b12x_compile(
            kernel,
            pointers,
            Int64(1),
            Int32(1),
            Int32(0),
            current_cuda_stream(),
            compile_spec=KernelCompileSpec.from_key(
                "attention.qsa.stable_selection",
                4,
                compile_key,
            ),
        )
        _CACHE[key] = raw
    return raw


def launch_stable_selection(
    *,
    scores,
    merge_lengths,
    prior_ids,
    eligible_counts,
    topk_values,
    stable_values,
    stable_ids,
    group_offset,
    group_budget,
    prepared=None,
    input_order=False,
    indices_only=False,
):
    if indices_only and group_offset != 0:
        raise ValueError("indices-only selection does not accept segmented scores")
    device = scores.device.index
    if device is None:
        device = torch.cuda.current_device()
    with torch.cuda.device(device):
        raw = (
            prepared
            if prepared is not None
            else compile_stable_selection(
                group_budget, device, input_order, indices_only
            )
        )
        if compile_only_launches_enabled():
            for key in program_keys(raw):
                record_program(key)
            return raw
        if scores.shape[0] == 0:
            return raw
        tensors = (
            scores,
            merge_lengths,
            prior_ids,
            eligible_counts,
            topk_values,
            stable_values,
            stable_ids,
        )
        pointers = tuple(
            make_ptr(
                t, tensor.data_ptr(), cute.AddressSpace.gmem, assumed_align=t.width // 8
            )
            for t, tensor in zip(_TYPES, tensors, strict=True)
        )
        raw(
            pointers,
            Int64(scores.stride(0)),
            Int32(scores.shape[0]),
            Int32(group_offset),
            current_cuda_stream(),
        )
        return raw
