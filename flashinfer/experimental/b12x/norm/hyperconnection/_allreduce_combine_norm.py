"""SM120 fused Lamport-sentinel PCIe AllReduce + 4-stream HyperConnection Combine/RMSNorm.

Replaces a standalone single-channel PCIe ``OneshotAllReduce`` (with optional BF16
input addend and optional rank-2 orthonormal subspace steering) followed by
4-stream HyperConnection residual injection and per-stream RMSNorm in one SM120
CuTeDSL kernel launch without materializing the intermediate ``[M, H]`` reduced
activation in HBM.
"""

from __future__ import annotations

import cuda.bindings.driver as cuda
import cutlass
import cutlass.cute as cute
import cutlass.utils as utils
import torch
from cutlass import BFloat16, Float32, Int32, Int64, Uint32, const_expr

from b12x._lib.compile_plan import attach_programs
from b12x._lib.compiler import KernelCompileSpec, compile as b12x_compile, run_compiled
from b12x._lib.intrinsics.dsmem import ld_dsm_f32
from b12x._lib.intrinsics.memory import (
    ld_global_nc_v4_u32,
    ld_global_v4_u32,
    prefetch_global_l2,
    shared_ptr_to_u32,
    st_global_v4_u32,
    u32_as_f32,
)
from b12x._lib.program_cache import program_cache
from b12x._lib.utils.device import (
    cuda_stream_from_int_or_current,
    cuda_stream_to_int,
    current_cuda_stream,
)
from b12x._lib.utils.pointers import make_ptr
from b12x.comm.pcie._cute_intrinsics import (
    add_bf16x2,
    ld_relaxed_gpu_u32,
    ld_relaxed_sys_global_v4_u32,
    pack_f32x2_to_bf16x2,
    plain_graph_epoch_arrive,
    st_relaxed_sys_global_v4_u32,
    sync_threads_after_u32,
    unpack_bf16x2,
)
from b12x.comm.pcie._oneshot_cute import (
    _MAX_RANKS,
    _PLAIN_GRAPH_ARRIVED_OFFSET,
    _PLAIN_GRAPH_EPOCH_OFFSET,
)
from b12x.norm.mhc._kernels import _warp_allreduce_sum
from b12x.norm.mhc._split_lagged import (
    _encode_bf16_sentinel_word,
    cluster_allreduce_transport,
    oneshot_channel_sentinel_params,
)
from ._allreduce_support import (
    GR_ALLREDUCE_CLUSTER_SIZES,
    GR_ALLREDUCE_MAX_TOKENS,
    GR_ALLREDUCE_STREAMS,
    GR_ALLREDUCE_WORLD_SIZES,
    _GR_ALLREDUCE_TRANSPORTS,
    _MAX_GR_CLUSTER_SIZE,
    _available_gr_sm_count,
    _default_gr_cluster_size,
    _is_legal_gr_cluster_size,
    _safe_gr_cluster_size,
    _sm120_or_newer,
    supports_fused_allreduce_combine_norm,
)


def _tensor_byte_span(tensor: torch.Tensor) -> int:
    if tensor.numel() == 0:
        return 0
    max_offset = sum(
        (size - 1) * stride
        for size, stride in zip(tensor.shape, tensor.stride())
        if size > 0
    )
    return (max_offset + 1) * tensor.element_size()


def _tensors_overlap(a: torch.Tensor, b: torch.Tensor) -> bool:
    if a.numel() == 0 or b.numel() == 0 or a.device != b.device:
        return False
    a_start = a.data_ptr()
    a_end = a_start + _tensor_byte_span(a)
    b_start = b.data_ptr()
    b_end = b_start + _tensor_byte_span(b)
    return a_start < b_end and b_start < a_end


@cute.jit
def _sigmoid_f32(value: Float32) -> Float32:
    return Float32(1.0) / (Float32(1.0) + cute.math.exp(-value, fastmath=True))


class ClusterGrAllReduceCombineNorm:
    """Fused Lamport-sentinel PCIe AllReduce + 4-stream GR Combine (+ optional Steering & RMSNorm).

    Executes in a single kernel launch:
    1. Rotated 1-hop oneshot or 2-hop warp-uniform RSAG Lamport-sentinel PCIe push
       of local ``block_output`` (optionally ``+ input_addend`` via ``add.rn.bf16x2``).
    2. Overlapped epoch arrive, 4-stream residual ``[M, 4, H]`` preload, injection scale
       computation, and 128B-strided L2 prefetches of cold ``norm_weight`` / ``steering_basis``
       while peer TLPs are in flight (with optional Early PDL release).
    3. Lamport-sentinel poll, immediate slot zero-reset, canonical rank-order FP32
       summation ``0 -> 1 -> ... -> world_size - 1``, and BF16 rounding seam.
    4. Optional compile-time specialized rank-2 orthonormal subspace steering in FP32
       registers with exact bypass when ``token_scale[row] == 0.0``.
    5. In-register 4-stream residual injection ``R_s = BF16(state_s + 2*sigmoid(logit_s/4)*y)``,
       single write of ``combined[M, 4*H]``, optional per-stream RMSNorm over the
       BF16-rounded combined values with single write of ``normalized[M, 4*H]``, and
       optional SM120 PDL ``griddepcontrol.launch_dependents``.
    """

    def __init__(
        self,
        hidden: int,
        world_size: int,
        rank: int,
        norm_eps: float,
        norm_is_bf16: bool,
        *,
        streams: int = GR_ALLREDUCE_STREAMS,
        zero_centered: bool = False,
        emit_norm: bool = True,
        has_addend: bool = False,
        has_steering: bool = False,
        cluster_size: int = 1,
        device_slot_selection: bool = True,
        slot_bias: int = 0,
        release_dependents: bool = False,
        transport: str = "oneshot",
    ):
        self.streams = int(streams)
        if self.streams != GR_ALLREDUCE_STREAMS:
            raise ValueError(
                f"ClusterGrAllReduceCombineNorm requires {GR_ALLREDUCE_STREAMS} streams, got {self.streams}"
            )
        self.hidden = int(hidden)
        if self.hidden <= 0 or self.hidden % 8 != 0:
            raise ValueError(
                f"hidden must be a positive multiple of 8, got {self.hidden}"
            )
        self.world_size = int(world_size)
        self.rank = int(rank)
        if self.world_size not in GR_ALLREDUCE_WORLD_SIZES:
            raise ValueError(
                f"world_size must be in {GR_ALLREDUCE_WORLD_SIZES}, got {self.world_size}"
            )
        if not 0 <= self.rank < self.world_size:
            raise ValueError(f"rank ({self.rank}) must be in [0, {self.world_size})")
        if transport not in _GR_ALLREDUCE_TRANSPORTS:
            raise ValueError(
                f"transport must be in {_GR_ALLREDUCE_TRANSPORTS}, got {transport!r}"
            )
        self.transport = str(transport)
        self.norm_eps = float(norm_eps)
        self.norm_is_bf16 = bool(norm_is_bf16)
        self.zero_centered = bool(zero_centered)
        self.emit_norm = bool(emit_norm)
        self.has_addend = bool(has_addend)
        self.has_steering = bool(has_steering)
        self.packs = self.hidden // 8
        self.cluster_size = int(cluster_size)
        if not _is_legal_gr_cluster_size(self.packs, self.cluster_size):
            raise ValueError(
                f"cluster_size={self.cluster_size} is not legal for hidden={self.hidden} (packs={self.packs})"
            )
        self.packs_per_cta = self.packs // self.cluster_size
        self.threads = ((self.packs_per_cta + 31) // 32) * 32
        self.num_warps = self.threads // 32
        self.device_slot_selection = bool(device_slot_selection)
        self.slot_bias = int(slot_bias) & 1 if self.device_slot_selection else 0
        self.release_dependents = bool(release_dependents)
        self.early_pdl = bool(
            self.release_dependents
            and self.cluster_size == 1
            and self.transport == "oneshot"
            and self.threads == self.packs_per_cta
        )

    @cute.jit
    def __call__(
        self,
        peer_ptrs: cute.Pointer,
        signal_ptrs: cute.Pointer,
        x_ptr: cute.Pointer,
        addend_ptr: cute.Pointer,
        state_ptr: cute.Pointer,
        logits_ptr: cute.Pointer,
        norm_ptr: cute.Pointer,
        combined_ptr: cute.Pointer,
        normalized_ptr: cute.Pointer,
        basis_ptr: cute.Pointer,
        token_scale_ptr: cute.Pointer,
        steering_strength: Float32,
        logit_stride: Int64,
        shard_packs: Int64,
        payload_ready_region_packs: Int64,
        tokens: Int32,
        stream: cuda.CUstream,
    ):
        launch_call = self.kernel(
            peer_ptrs,
            signal_ptrs,
            x_ptr,
            addend_ptr,
            state_ptr,
            cute.make_tensor(logits_ptr, cute.make_layout((Int64(1) << Int64(30),))),
            norm_ptr,
            cute.make_tensor(norm_ptr, cute.make_layout((Int64(1) << Int64(30),))),
            combined_ptr,
            normalized_ptr,
            basis_ptr,
            cute.make_tensor(
                token_scale_ptr, cute.make_layout((Int64(1) << Int64(30),))
            ),
            steering_strength,
            logit_stride,
            shard_packs,
            payload_ready_region_packs,
        )
        if const_expr(self.cluster_size > 1):
            launch_call.launch(
                grid=(self.cluster_size, tokens, 1),
                block=(self.threads, 1, 1),
                cluster=(self.cluster_size, 1, 1),
                stream=stream,
            )
        else:
            launch_call.launch(
                grid=(1, tokens, 1),
                block=(self.threads, 1, 1),
                stream=stream,
            )

    @cute.kernel
    def kernel(
        self,
        peer_ptrs: cute.Pointer,
        signal_ptrs: cute.Pointer,
        x_ptr: cute.Pointer,
        addend_ptr: cute.Pointer,
        state_ptr: cute.Pointer,
        logits_t: cute.Tensor,
        norm_ptr: cute.Pointer,
        norm_t: cute.Tensor,
        combined_ptr: cute.Pointer,
        normalized_ptr: cute.Pointer,
        basis_ptr: cute.Pointer,
        token_scale_t: cute.Tensor,
        steering_strength: Float32,
        logit_stride: Int64,
        shard_packs: Int64,
        payload_ready_region_packs: Int64,
    ):
        c_rank, row, _ = cute.arch.block_idx()
        tid, _, _ = cute.arch.thread_idx()
        gdim_x, gdim_y, _ = cute.arch.grid_dim()
        lane, warp = tid % 32, tid // 32

        smem = utils.SmemAllocator()
        warp_red = smem.allocate_tensor(
            Float32, cute.make_layout((4, 32), stride=(32, 1)), 16
        )
        cta_sq = smem.allocate_tensor(Float32, cute.make_layout((4,)), 16)
        cta_sq_u32 = shared_ptr_to_u32(cta_sq.iterator)
        steer_red = smem.allocate_tensor(
            Float32, cute.make_layout((2, 32), stride=(32, 1)), 16
        )
        cta_dots = smem.allocate_tensor(Float32, cute.make_layout((2,)), 16)
        cta_dots_u32 = shared_ptr_to_u32(cta_dots.iterator)

        slot_table = peer_ptrs
        self_signal = Int64(0)
        if const_expr(self.device_slot_selection):
            self_signal = Int64(signal_ptrs[self.rank])
            generation = ld_relaxed_gpu_u32(
                self_signal + Int64(_PLAIN_GRAPH_EPOCH_OFFSET)
            )
            generation = sync_threads_after_u32(generation)
            slot = (generation + Uint32(self.slot_bias)) % Uint32(2)
            slot_table = peer_ptrs + Int64(slot) * Int64(_MAX_RANKS)

        row_bytes = Int64(self.hidden * 2)
        state_base = Int64(state_ptr.toint()) + Int64(row) * Int64(4) * row_bytes
        combined_base = Int64(combined_ptr.toint()) + Int64(row) * Int64(4) * row_bytes
        normalized_base = (
            Int64(normalized_ptr.toint()) + Int64(row) * Int64(4) * row_bytes
        )
        x_base = Int64(x_ptr.toint()) + Int64(row) * row_bytes
        addend_base = Int64(addend_ptr.toint()) + Int64(row) * row_bytes
        norm_base = Int64(norm_ptr.toint())
        region_bytes = payload_ready_region_packs * Int64(16)

        pack = c_rank * self.packs_per_cta + tid
        active = tid < self.packs_per_cta
        pack_idx = Int64(row) * Int64(self.packs) + Int64(pack)
        boff = Int64(pack) * Int64(16)

        xw = cute.make_rmem_tensor((4,), Uint32)
        rw_buf = cute.make_rmem_tensor((4, 4), Uint32)
        logit_row_base = Int64(row) * logit_stride
        scales = cute.make_rmem_tensor((4,), Float32)

        if active:
            local_words = ld_global_v4_u32(x_base + boff)
            if const_expr(self.has_addend):
                extra_words = ld_global_v4_u32(addend_base + boff)
                self_enc0 = _encode_bf16_sentinel_word(
                    add_bf16x2(local_words[0], extra_words[0])
                )
                self_enc1 = _encode_bf16_sentinel_word(
                    add_bf16x2(local_words[1], extra_words[1])
                )
                self_enc2 = _encode_bf16_sentinel_word(
                    add_bf16x2(local_words[2], extra_words[2])
                )
                self_enc3 = _encode_bf16_sentinel_word(
                    add_bf16x2(local_words[3], extra_words[3])
                )
            else:
                self_enc0 = _encode_bf16_sentinel_word(local_words[0])
                self_enc1 = _encode_bf16_sentinel_word(local_words[1])
                self_enc2 = _encode_bf16_sentinel_word(local_words[2])
                self_enc3 = _encode_bf16_sentinel_word(local_words[3])

            self_shard_off = (Int64(self.rank) * shard_packs + pack_idx) * Int64(16)
            if const_expr(self.transport == "oneshot"):
                for peer_index in cutlass.range_constexpr(1, self.world_size):
                    target = (self.rank + peer_index) % self.world_size
                    dst_addr = Int64(slot_table[target]) + region_bytes + self_shard_off
                    st_relaxed_sys_global_v4_u32(
                        dst_addr, self_enc0, self_enc1, self_enc2, self_enc3
                    )

                if const_expr(self.early_pdl):
                    # All threads are active (threads == packs_per_cta) and have pushed
                    # PCIe TLPs; release consumer CTAs early so idle SMs prefetch static
                    # weights during the 5-8 us PCIe Lamport RTT before griddepcontrol_wait.
                    cute.arch.sync_threads()
                    cute.arch.griddepcontrol_launch_dependents()

                # Overlap epoch arrival, 4-stream residual preload, injection scales,
                # and L2 prefetches of cold static norm_weight/basis with the 5-8 us PCIe RTT.
                if const_expr(self.device_slot_selection):
                    if tid == Int32(0):
                        plain_graph_epoch_arrive(
                            self_signal + Int64(_PLAIN_GRAPH_EPOCH_OFFSET),
                            self_signal + Int64(_PLAIN_GRAPH_ARRIVED_OFFSET),
                            Uint32(gdim_x) * Uint32(gdim_y),
                        )
                if const_expr(self.emit_norm):
                    norm_elem_bytes_pf = 2 if self.norm_is_bf16 else 4
                    norm_row_bytes_pf = Int64(self.hidden * norm_elem_bytes_pf)
                    if const_expr(self.norm_is_bf16):
                        if (pack & Int32(7)) == Int32(0):
                            for s in cutlass.range_constexpr(4):
                                prefetch_global_l2(
                                    norm_base + Int64(s) * norm_row_bytes_pf + boff
                                )
                    else:
                        if (pack & Int32(3)) == Int32(0):
                            w_boff_pf = Int64(pack) * Int64(32)
                            for s in cutlass.range_constexpr(4):
                                prefetch_global_l2(
                                    norm_base + Int64(s) * norm_row_bytes_pf + w_boff_pf
                                )
                if const_expr(self.has_steering):
                    if steering_strength != Float32(0.0) and (pack & Int32(3)) == Int32(
                        0
                    ):
                        basis_base_pf = Int64(basis_ptr.toint())
                        basis_row_bytes_pf = Int64(self.hidden * 4)
                        b_boff_pf = Int64(pack) * Int64(32)
                        prefetch_global_l2(basis_base_pf + b_boff_pf)
                        prefetch_global_l2(
                            basis_base_pf + basis_row_bytes_pf + b_boff_pf
                        )
                for s in cutlass.range_constexpr(4):
                    rw = ld_global_v4_u32(state_base + Int64(s) * row_bytes + boff)
                    for wd in cutlass.range_constexpr(4):
                        rw_buf[s, wd] = rw[wd]
                    scales[s] = Float32(2.0) * _sigmoid_f32(
                        Float32(logits_t[logit_row_base + Int64(s)]) / Float32(4.0)
                    )

                local_base = Int64(slot_table[self.rank]) + region_bytes
                incoming_words = cute.make_rmem_tensor((self.world_size, 4), Uint32)
                incoming_words[self.rank, 0] = self_enc0
                incoming_words[self.rank, 1] = self_enc1
                incoming_words[self.rank, 2] = self_enc2
                incoming_words[self.rank, 3] = self_enc3

                waiting = cutlass.Boolean(True)
                while waiting:
                    waiting = cutlass.Boolean(False)
                    for peer_index in cutlass.range_constexpr(1, self.world_size):
                        peer = (self.rank + peer_index) % self.world_size
                        addr = local_base + (
                            Int64(peer) * shard_packs + pack_idx
                        ) * Int64(16)
                        words = ld_relaxed_sys_global_v4_u32(addr)
                        for wd in cutlass.range_constexpr(4):
                            incoming_words[peer, wd] = words[wd]
                            waiting = (
                                waiting
                                | ((words[wd] & Uint32(0xFFFF)) == Uint32(0))
                                | ((words[wd] & Uint32(0xFFFF0000)) == Uint32(0))
                            )

                for peer_index in cutlass.range_constexpr(1, self.world_size):
                    peer = (self.rank + peer_index) % self.world_size
                    addr = local_base + (Int64(peer) * shard_packs + pack_idx) * Int64(
                        16
                    )
                    st_relaxed_sys_global_v4_u32(
                        addr, Uint32(0), Uint32(0), Uint32(0), Uint32(0)
                    )

                for wd in cutlass.range_constexpr(4):
                    acc_lo = Float32(0.0)
                    acc_hi = Float32(0.0)
                    for peer in cutlass.range_constexpr(self.world_size):
                        lo, hi = unpack_bf16x2(incoming_words[peer, wd])
                        if const_expr(peer == 0):
                            acc_lo = lo
                            acc_hi = hi
                        else:
                            acc_lo = acc_lo + lo
                            acc_hi = acc_hi + hi
                    xw[wd] = pack_f32x2_to_bf16x2(acc_lo, acc_hi)
            else:
                owner = (
                    Int32(row) + Int32(c_rank) * Int32(self.num_warps) + Int32(warp)
                ) % Int32(self.world_size)
                local_base = Int64(slot_table[self.rank]) + region_bytes

                if owner != Int32(self.rank):
                    dst_addr = Int64(slot_table[owner]) + region_bytes + self_shard_off
                    st_relaxed_sys_global_v4_u32(
                        dst_addr, self_enc0, self_enc1, self_enc2, self_enc3
                    )

                if const_expr(self.device_slot_selection):
                    if tid == Int32(0):
                        plain_graph_epoch_arrive(
                            self_signal + Int64(_PLAIN_GRAPH_EPOCH_OFFSET),
                            self_signal + Int64(_PLAIN_GRAPH_ARRIVED_OFFSET),
                            Uint32(gdim_x) * Uint32(gdim_y),
                        )
                if const_expr(self.emit_norm):
                    norm_elem_bytes_pf = 2 if self.norm_is_bf16 else 4
                    norm_row_bytes_pf = Int64(self.hidden * norm_elem_bytes_pf)
                    if const_expr(self.norm_is_bf16):
                        if (pack & Int32(7)) == Int32(0):
                            for s in cutlass.range_constexpr(4):
                                prefetch_global_l2(
                                    norm_base + Int64(s) * norm_row_bytes_pf + boff
                                )
                    else:
                        if (pack & Int32(3)) == Int32(0):
                            w_boff_pf = Int64(pack) * Int64(32)
                            for s in cutlass.range_constexpr(4):
                                prefetch_global_l2(
                                    norm_base + Int64(s) * norm_row_bytes_pf + w_boff_pf
                                )
                if const_expr(self.has_steering):
                    if steering_strength != Float32(0.0) and (pack & Int32(3)) == Int32(
                        0
                    ):
                        basis_base_pf = Int64(basis_ptr.toint())
                        basis_row_bytes_pf = Int64(self.hidden * 4)
                        b_boff_pf = Int64(pack) * Int64(32)
                        prefetch_global_l2(basis_base_pf + b_boff_pf)
                        prefetch_global_l2(
                            basis_base_pf + basis_row_bytes_pf + b_boff_pf
                        )

                for s in cutlass.range_constexpr(4):
                    rw = ld_global_v4_u32(state_base + Int64(s) * row_bytes + boff)
                    for wd in cutlass.range_constexpr(4):
                        rw_buf[s, wd] = rw[wd]
                    scales[s] = Float32(2.0) * _sigmoid_f32(
                        Float32(logits_t[logit_row_base + Int64(s)]) / Float32(4.0)
                    )

                if owner == Int32(self.rank):
                    incoming_words = cute.make_rmem_tensor((self.world_size, 4), Uint32)
                    incoming_words[self.rank, 0] = self_enc0
                    incoming_words[self.rank, 1] = self_enc1
                    incoming_words[self.rank, 2] = self_enc2
                    incoming_words[self.rank, 3] = self_enc3

                    waiting = cutlass.Boolean(True)
                    while waiting:
                        waiting = cutlass.Boolean(False)
                        for peer_index in cutlass.range_constexpr(1, self.world_size):
                            peer = (self.rank + peer_index) % self.world_size
                            addr = local_base + (
                                Int64(peer) * shard_packs + pack_idx
                            ) * Int64(16)
                            words = ld_relaxed_sys_global_v4_u32(addr)
                            for wd in cutlass.range_constexpr(4):
                                incoming_words[peer, wd] = words[wd]
                                waiting = (
                                    waiting
                                    | ((words[wd] & Uint32(0xFFFF)) == Uint32(0))
                                    | ((words[wd] & Uint32(0xFFFF0000)) == Uint32(0))
                                )

                    for peer_index in cutlass.range_constexpr(1, self.world_size):
                        peer = (self.rank + peer_index) % self.world_size
                        addr = local_base + (
                            Int64(peer) * shard_packs + pack_idx
                        ) * Int64(16)
                        st_relaxed_sys_global_v4_u32(
                            addr, Uint32(0), Uint32(0), Uint32(0), Uint32(0)
                        )

                    for wd in cutlass.range_constexpr(4):
                        acc_lo = Float32(0.0)
                        acc_hi = Float32(0.0)
                        for peer in cutlass.range_constexpr(self.world_size):
                            lo, hi = unpack_bf16x2(incoming_words[peer, wd])
                            if const_expr(peer == 0):
                                acc_lo = lo
                                acc_hi = hi
                            else:
                                acc_lo = acc_lo + lo
                                acc_hi = acc_hi + hi
                        xw[wd] = _encode_bf16_sentinel_word(
                            pack_f32x2_to_bf16x2(acc_lo, acc_hi)
                        )

                    for peer_index in cutlass.range_constexpr(1, self.world_size):
                        target = (self.rank + peer_index) % self.world_size
                        dst_addr = (
                            Int64(slot_table[target]) + region_bytes + self_shard_off
                        )
                        st_relaxed_sys_global_v4_u32(
                            dst_addr, xw[0], xw[1], xw[2], xw[3]
                        )
                else:
                    addr = local_base + (Int64(owner) * shard_packs + pack_idx) * Int64(
                        16
                    )
                    waiting = cutlass.Boolean(True)
                    while waiting:
                        words = ld_relaxed_sys_global_v4_u32(addr)
                        waiting = cutlass.Boolean(False)
                        for wd in cutlass.range_constexpr(4):
                            xw[wd] = words[wd]
                            waiting = (
                                waiting
                                | ((words[wd] & Uint32(0xFFFF)) == Uint32(0))
                                | ((words[wd] & Uint32(0xFFFF0000)) == Uint32(0))
                            )
                    st_relaxed_sys_global_v4_u32(
                        addr, Uint32(0), Uint32(0), Uint32(0), Uint32(0)
                    )

        # Optional rank-2 orthonormal subspace steering in registers.
        # Uniform across all threads and CTAs in the row's cluster.
        if const_expr(self.has_steering):
            if steering_strength != Float32(0.0):
                s_tok = Float32(token_scale_t[Int64(row)])
                eff_scale = steering_strength * s_tok
                if eff_scale != Float32(0.0):
                    basis_base = Int64(basis_ptr.toint())
                    basis_row_bytes = Int64(self.hidden * 4)
                    b_boff = Int64(pack) * Int64(32)
                    b0 = cute.make_rmem_tensor((8,), Float32)
                    b1 = cute.make_rmem_tensor((8,), Float32)
                    dot0 = Float32(0.0)
                    dot1 = Float32(0.0)
                    if active:
                        b0_lo = ld_global_nc_v4_u32(basis_base + b_boff)
                        b0_hi = ld_global_nc_v4_u32(basis_base + b_boff + Int64(16))
                        b1_lo = ld_global_nc_v4_u32(
                            basis_base + basis_row_bytes + b_boff
                        )
                        b1_hi = ld_global_nc_v4_u32(
                            basis_base + basis_row_bytes + b_boff + Int64(16)
                        )
                        for e in cutlass.range_constexpr(4):
                            b0[e] = u32_as_f32(b0_lo[e])
                            b0[4 + e] = u32_as_f32(b0_hi[e])
                            b1[e] = u32_as_f32(b1_lo[e])
                            b1[4 + e] = u32_as_f32(b1_hi[e])
                        for wd in cutlass.range_constexpr(4):
                            lo, hi = unpack_bf16x2(xw[wd])
                            dot0 += lo * b0[wd * 2] + hi * b0[wd * 2 + 1]
                            dot1 += lo * b1[wd * 2] + hi * b1[wd * 2 + 1]

                    w0 = _warp_allreduce_sum(dot0)
                    w1 = _warp_allreduce_sum(dot1)
                    if lane == Int32(0):
                        steer_red[0, warp] = w0
                        steer_red[1, warp] = w1
                    cute.arch.sync_threads()
                    if const_expr(self.cluster_size > 1):
                        if warp == Int32(0):
                            c0 = (
                                steer_red[0, lane]
                                if lane < self.num_warps
                                else Float32(0.0)
                            )
                            c1 = (
                                steer_red[1, lane]
                                if lane < self.num_warps
                                else Float32(0.0)
                            )
                            c0 = _warp_allreduce_sum(c0)
                            c1 = _warp_allreduce_sum(c1)
                            if lane == Int32(0):
                                cta_dots[0] = c0
                                cta_dots[1] = c1
                        cute.arch.cluster_arrive()
                        cute.arch.cluster_wait()
                        tot0 = Float32(0.0)
                        tot1 = Float32(0.0)
                        for cr in cutlass.range_constexpr(self.cluster_size):
                            tot0 += ld_dsm_f32(cta_dots_u32, Int32(cr))
                            tot1 += ld_dsm_f32(cta_dots_u32 + Int32(4), Int32(cr))
                    else:
                        c0 = (
                            steer_red[0, lane]
                            if lane < self.num_warps
                            else Float32(0.0)
                        )
                        c1 = (
                            steer_red[1, lane]
                            if lane < self.num_warps
                            else Float32(0.0)
                        )
                        tot0 = _warp_allreduce_sum(c0)
                        tot1 = _warp_allreduce_sum(c1)
                    if active:
                        coeff0 = eff_scale * tot0
                        coeff1 = eff_scale * tot1
                        for wd in cutlass.range_constexpr(4):
                            e0 = wd * 2
                            e1 = e0 + 1
                            lo, hi = unpack_bf16x2(xw[wd])
                            n0 = lo - coeff0 * b0[e0] - coeff1 * b1[e0]
                            n1 = hi - coeff0 * b0[e1] - coeff1 * b1[e1]
                            xw[wd] = pack_f32x2_to_bf16x2(n0, n1)

        # 4-stream GR residual injection: R_s = BF16(state_s + 2*sigmoid(logit_s/4)*y).
        sq = cute.make_rmem_tensor((4,), Float32)
        for s in cutlass.range_constexpr(4):
            sq[s] = Float32(0.0)

        if active:
            y_lo = cute.make_rmem_tensor((4,), Float32)
            y_hi = cute.make_rmem_tensor((4,), Float32)
            for wd in cutlass.range_constexpr(4):
                lo, hi = unpack_bf16x2(xw[wd])
                y_lo[wd] = lo
                y_hi[wd] = hi

            for s in cutlass.range_constexpr(4):
                sc = scales[s]
                sq_s = Float32(0.0)
                for wd in cutlass.range_constexpr(4):
                    st_lo, st_hi = unpack_bf16x2(rw_buf[s, wd])
                    comb_word = pack_f32x2_to_bf16x2(
                        st_lo + sc * y_lo[wd],
                        st_hi + sc * y_hi[wd],
                    )
                    rw_buf[s, wd] = comb_word
                    if const_expr(self.emit_norm):
                        r_lo, r_hi = unpack_bf16x2(comb_word)
                        sq_s += r_lo * r_lo + r_hi * r_hi
                st_global_v4_u32(
                    combined_base + Int64(s) * row_bytes + boff,
                    rw_buf[s, 0],
                    rw_buf[s, 1],
                    rw_buf[s, 2],
                    rw_buf[s, 3],
                )
                sq[s] = sq_s

        if const_expr(self.emit_norm):
            for s in cutlass.range_constexpr(4):
                ws = _warp_allreduce_sum(sq[s])
                if lane == Int32(0):
                    warp_red[s, warp] = ws
            cute.arch.sync_threads()
            inv_rms = cute.make_rmem_tensor((4,), Float32)
            if const_expr(self.cluster_size > 1):
                if warp == Int32(0):
                    for s in cutlass.range_constexpr(4):
                        ct = (
                            warp_red[s, lane] if lane < self.num_warps else Float32(0.0)
                        )
                        ct = _warp_allreduce_sum(ct)
                        if lane == Int32(0):
                            cta_sq[s] = ct
                cute.arch.cluster_arrive()
                cute.arch.cluster_wait()
                for s in cutlass.range_constexpr(4):
                    tot = Float32(0.0)
                    for cr in cutlass.range_constexpr(self.cluster_size):
                        tot += ld_dsm_f32(cta_sq_u32 + Int32(s * 4), Int32(cr))
                    inv_rms[s] = cute.math.rsqrt(
                        tot / Float32(self.hidden) + Float32(self.norm_eps),
                        fastmath=True,
                    )
            else:
                for s in cutlass.range_constexpr(4):
                    ct = warp_red[s, lane] if lane < self.num_warps else Float32(0.0)
                    tot = _warp_allreduce_sum(ct)
                    inv_rms[s] = cute.math.rsqrt(
                        tot / Float32(self.hidden) + Float32(self.norm_eps),
                        fastmath=True,
                    )

            if active:
                norm_elem_bytes = 2 if self.norm_is_bf16 else 4
                norm_row_bytes = Int64(self.hidden * norm_elem_bytes)
                norm_aligned = (norm_base & Int64(15)) == Int64(0)
                outw = cute.make_rmem_tensor((4,), Uint32)
                for s in cutlass.range_constexpr(4):
                    inv_s = inv_rms[s]
                    if norm_aligned:
                        if const_expr(self.norm_is_bf16):
                            ww = ld_global_nc_v4_u32(
                                norm_base + Int64(s) * norm_row_bytes + boff
                            )
                            for wd in cutlass.range_constexpr(4):
                                r_lo, r_hi = unpack_bf16x2(rw_buf[s, wd])
                                w_lo, w_hi = unpack_bf16x2(ww[wd])
                                if const_expr(self.zero_centered):
                                    w_lo += Float32(1.0)
                                    w_hi += Float32(1.0)
                                outw[wd] = pack_f32x2_to_bf16x2(
                                    r_lo * inv_s * w_lo,
                                    r_hi * inv_s * w_hi,
                                )
                        else:
                            w_boff = Int64(pack) * Int64(32)
                            w_lo = ld_global_nc_v4_u32(
                                norm_base + Int64(s) * norm_row_bytes + w_boff
                            )
                            w_hi = ld_global_nc_v4_u32(
                                norm_base
                                + Int64(s) * norm_row_bytes
                                + w_boff
                                + Int64(16)
                            )
                            ws_f = (
                                u32_as_f32(w_lo[0]),
                                u32_as_f32(w_lo[1]),
                                u32_as_f32(w_lo[2]),
                                u32_as_f32(w_lo[3]),
                                u32_as_f32(w_hi[0]),
                                u32_as_f32(w_hi[1]),
                                u32_as_f32(w_hi[2]),
                                u32_as_f32(w_hi[3]),
                            )
                            for wd in cutlass.range_constexpr(4):
                                r_lo, r_hi = unpack_bf16x2(rw_buf[s, wd])
                                g_lo = ws_f[wd * 2]
                                g_hi = ws_f[wd * 2 + 1]
                                if const_expr(self.zero_centered):
                                    g_lo += Float32(1.0)
                                    g_hi += Float32(1.0)
                                outw[wd] = pack_f32x2_to_bf16x2(
                                    r_lo * inv_s * g_lo,
                                    r_hi * inv_s * g_hi,
                                )
                    else:
                        col_base = Int64(s * self.hidden) + Int64(pack) * Int64(8)
                        for wd in cutlass.range_constexpr(4):
                            r_lo, r_hi = unpack_bf16x2(rw_buf[s, wd])
                            g_lo = Float32(norm_t[col_base + Int64(wd * 2)])
                            g_hi = Float32(norm_t[col_base + Int64(wd * 2 + 1)])
                            if const_expr(self.zero_centered):
                                g_lo += Float32(1.0)
                                g_hi += Float32(1.0)
                            outw[wd] = pack_f32x2_to_bf16x2(
                                r_lo * inv_s * g_lo,
                                r_hi * inv_s * g_hi,
                            )
                    st_global_v4_u32(
                        normalized_base + Int64(s) * row_bytes + boff,
                        outw[0],
                        outw[1],
                        outw[2],
                        outw[3],
                    )

        if const_expr(self.cluster_size > 1 and (self.emit_norm or self.has_steering)):
            cute.arch.cluster_arrive()
            cute.arch.cluster_wait()

        if const_expr(self.release_dependents and not self.early_pdl):
            cute.arch.sync_threads()
            cute.arch.griddepcontrol_launch_dependents()


@program_cache
def compile_fused_allreduce_combine_norm(
    ordinal: int,
    hidden: int,
    world_size: int,
    rank: int,
    norm_eps: float,
    norm_dtype: torch.dtype,
    *,
    streams: int = GR_ALLREDUCE_STREAMS,
    zero_centered: bool = False,
    emit_norm: bool = True,
    has_addend: bool = False,
    has_steering: bool = False,
    cluster_size: int | None = None,
    device_slot_selection: bool = True,
    slot_bias: int = 0,
    release_dependents: bool = False,
    transport: str = "auto",
):
    if not _sm120_or_newer(ordinal):
        raise RuntimeError(
            f"ClusterGrAllReduceCombineNorm requires an SM120+ CUDA device, got device {ordinal!r}"
        )
    if norm_dtype not in (torch.bfloat16, torch.float32):
        raise ValueError(
            f"norm_dtype must be torch.bfloat16 or torch.float32, got {norm_dtype!r}"
        )
    ordinal_i = int(ordinal)
    hidden = int(hidden)
    world_size = int(world_size)
    rank = int(rank)
    norm_eps = float(norm_eps)
    norm_is_bf16 = norm_dtype == torch.bfloat16
    streams = int(streams)
    zero_centered = bool(zero_centered)
    emit_norm = bool(emit_norm)
    has_addend = bool(has_addend)
    has_steering = bool(has_steering)
    device_slot_selection = bool(device_slot_selection)
    slot_bias = int(slot_bias) & 1 if device_slot_selection else 0
    release_dependents = bool(release_dependents)
    if transport not in ("auto", *_GR_ALLREDUCE_TRANSPORTS):
        raise ValueError(
            f"transport must be 'auto' or in {_GR_ALLREDUCE_TRANSPORTS}, got {transport!r}"
        )
    norm_cute_dt = BFloat16 if norm_is_bf16 else Float32
    if cluster_size is not None:
        _safe_gr_cluster_size(1, cluster_size, None, hidden=hidden)

    specs: list[tuple[int, str]] = []
    for sample_tokens in (1, 2, 5):
        req_cs = (
            int(cluster_size)
            if cluster_size is not None
            else _default_gr_cluster_size(sample_tokens, hidden)
        )
        cs = _safe_gr_cluster_size(sample_tokens, req_cs, None, hidden=hidden)
        resolved_t = (
            cluster_allreduce_transport(sample_tokens, world_size)
            if transport == "auto"
            else transport
        )
        specs.append((cs, resolved_t))
    specs = list(dict.fromkeys(specs))

    fake = (
        make_ptr(cutlass.Uint64, 16, cute.AddressSpace.gmem, assumed_align=8),
        make_ptr(cutlass.Uint64, 16, cute.AddressSpace.gmem, assumed_align=8),
        make_ptr(BFloat16, 16, cute.AddressSpace.gmem, assumed_align=16),
        make_ptr(BFloat16, 16, cute.AddressSpace.gmem, assumed_align=16),
        make_ptr(BFloat16, 16, cute.AddressSpace.gmem, assumed_align=16),
        make_ptr(BFloat16, 16, cute.AddressSpace.gmem, assumed_align=2),
        make_ptr(
            norm_cute_dt,
            16,
            cute.AddressSpace.gmem,
            assumed_align=2 if norm_is_bf16 else 4,
        ),
        make_ptr(BFloat16, 16, cute.AddressSpace.gmem, assumed_align=16),
        make_ptr(BFloat16, 16, cute.AddressSpace.gmem, assumed_align=16),
        make_ptr(Float32, 16, cute.AddressSpace.gmem, assumed_align=16),
        make_ptr(Float32, 16, cute.AddressSpace.gmem, assumed_align=4),
    )
    compiled_by_spec: dict[tuple[int, str], object] = {}
    with torch.cuda.device(ordinal):
        for cs, resolved_t in specs:
            kernel = ClusterGrAllReduceCombineNorm(
                hidden,
                world_size,
                rank,
                norm_eps,
                norm_is_bf16,
                streams=streams,
                zero_centered=zero_centered,
                emit_norm=emit_norm,
                has_addend=has_addend,
                has_steering=has_steering,
                cluster_size=cs,
                device_slot_selection=device_slot_selection,
                slot_bias=slot_bias,
                release_dependents=release_dependents,
                transport=resolved_t,
            )
            key = (
                hidden,
                streams,
                world_size,
                rank,
                norm_eps,
                "bf16" if norm_is_bf16 else "fp32",
                zero_centered,
                emit_norm,
                has_addend,
                has_steering,
                cs,
                device_slot_selection,
                slot_bias,
                release_dependents,
                resolved_t,
            )
            compiled_by_spec[(cs, resolved_t)] = b12x_compile(
                kernel,
                *fake,
                Float32(0.0),
                Int64(4),
                Int64(1),
                Int64(0),
                Int32(1),
                current_cuda_stream(),
                compile_spec=KernelCompileSpec.from_key(
                    "norm.hyperconnection.fused_allreduce_combine_norm", 4, key
                ),
            )

    def run(
        peer_table_address: int,
        signal_table_address: int,
        x,
        state,
        injection_logits,
        combined,
        *,
        norm_weight=None,
        normalized=None,
        shard_packs: int,
        payload_ready_region_packs: int = 0,
        input_addend=None,
        steering_basis=None,
        steering_token_scale=None,
        steering_strength: float = 0.0,
        stream=None,
        available_sms: int | None = None,
    ):
        if state.ndim != 2 or state.shape[1] != 4 * hidden:
            raise ValueError(
                f"state must have shape [tokens, {4 * hidden}], got {tuple(state.shape)}"
            )
        tokens = int(state.shape[0])
        if tokens == 0:
            return
        if tokens > GR_ALLREDUCE_MAX_TOKENS:
            raise ValueError(
                f"ClusterGrAllReduceCombineNorm supports at most {GR_ALLREDUCE_MAX_TOKENS} tokens, got {tokens}"
            )
        expected_device = torch.device("cuda", ordinal_i)
        if state.device != expected_device:
            raise ValueError(
                f"ClusterGrAllReduceCombineNorm compiled for {expected_device}, got state on {state.device}"
            )

        def _check_bf16_aligned(tensor, shape: tuple[int, ...], name: str) -> None:
            if (
                tuple(tensor.shape) != shape
                or tensor.dtype != torch.bfloat16
                or tensor.device != expected_device
                or not tensor.is_contiguous()
                or tensor.data_ptr() % 16 != 0
            ):
                raise ValueError(
                    f"{name} must be 16-byte aligned contiguous BF16 {list(shape)} on {expected_device}"
                )

        _check_bf16_aligned(state, (tokens, 4 * hidden), "state")
        _check_bf16_aligned(x, (tokens, hidden), "x")
        _check_bf16_aligned(combined, (tokens, 4 * hidden), "combined")
        if (
            tuple(injection_logits.shape) != (tokens, 4)
            or injection_logits.dtype != torch.bfloat16
            or injection_logits.device != expected_device
            or injection_logits.stride(1) != 1
            or injection_logits.stride(0) < 4
        ):
            raise ValueError(
                f"injection_logits must be BF16 [{tokens}, 4] with unit column stride on {expected_device}"
            )
        if has_addend:
            if input_addend is None:
                raise ValueError(
                    "ClusterGrAllReduceCombineNorm compiled with has_addend=True requires input_addend"
                )
            _check_bf16_aligned(input_addend, (tokens, hidden), "input_addend")
        elif input_addend is not None:
            raise ValueError(
                "ClusterGrAllReduceCombineNorm compiled with has_addend=False does not accept input_addend"
            )
        if emit_norm:
            if norm_weight is None or normalized is None:
                raise ValueError(
                    "ClusterGrAllReduceCombineNorm compiled with emit_norm=True requires norm_weight and normalized"
                )
            _check_bf16_aligned(normalized, (tokens, 4 * hidden), "normalized")
            expected_nw_dtype = torch.bfloat16 if norm_is_bf16 else torch.float32
            if (
                tuple(norm_weight.shape) != (4 * hidden,)
                or norm_weight.dtype != expected_nw_dtype
                or norm_weight.device != expected_device
                or not norm_weight.is_contiguous()
            ):
                raise ValueError(
                    f"norm_weight must be contiguous {expected_nw_dtype} [{4 * hidden}] on {expected_device}"
                )
        if has_steering:
            if steering_basis is None or steering_token_scale is None:
                raise ValueError(
                    "ClusterGrAllReduceCombineNorm compiled with has_steering=True requires steering_basis and steering_token_scale"
                )
            if (
                tuple(steering_basis.shape) != (2, hidden)
                or steering_basis.dtype != torch.float32
                or steering_basis.device != expected_device
                or not steering_basis.is_contiguous()
                or steering_basis.data_ptr() % 16 != 0
            ):
                raise ValueError(
                    f"steering_basis must be 16-byte aligned contiguous FP32 [2, {hidden}] on {expected_device}"
                )
            if (
                tuple(steering_token_scale.shape) not in ((tokens,), (tokens, 1))
                or steering_token_scale.dtype != torch.float32
                or steering_token_scale.device != expected_device
                or not steering_token_scale.is_contiguous()
            ):
                raise ValueError(
                    f"steering_token_scale must be contiguous FP32 [{tokens}] or [{tokens}, 1] on {expected_device}"
                )
        elif steering_basis is not None or steering_token_scale is not None:
            raise ValueError(
                "ClusterGrAllReduceCombineNorm compiled with has_steering=False does not accept steering tensors"
            )
        if int(shard_packs) < tokens * (hidden // 8):
            raise ValueError(
                f"shard_packs ({shard_packs}) must cover payload packs ({tokens * (hidden // 8)})"
            )
        if int(payload_ready_region_packs) < 0:
            raise ValueError(
                f"payload_ready_region_packs must be >= 0, got {payload_ready_region_packs}"
            )
        if (
            _tensors_overlap(combined, state)
            and combined.data_ptr() != state.data_ptr()
        ):
            raise ValueError(
                "combined must not partially overlap state (exact in-place aliasing only)"
            )
        read_only_inputs: list[tuple[str, torch.Tensor]] = [
            ("x", x),
            ("injection_logits", injection_logits),
        ]
        if has_addend:
            read_only_inputs.append(("input_addend", input_addend))
        if emit_norm:
            read_only_inputs.append(("norm_weight", norm_weight))
        if has_steering:
            read_only_inputs.append(("steering_basis", steering_basis))
            read_only_inputs.append(("steering_token_scale", steering_token_scale))
        for name, inp in read_only_inputs:
            if _tensors_overlap(combined, inp):
                raise ValueError(f"combined must not overlap {name}")
        if emit_norm:
            for name, inp in (
                ("combined", combined),
                ("state", state),
                *read_only_inputs,
            ):
                if _tensors_overlap(normalized, inp):
                    raise ValueError(f"normalized must not overlap {name}")

        requested_cs = (
            int(cluster_size)
            if cluster_size is not None
            else _default_gr_cluster_size(tokens, hidden)
        )
        with torch.cuda.device(ordinal_i):
            stream_int = cuda_stream_to_int(stream)
            launch_stream = cuda_stream_from_int_or_current(stream_int)
            eff_sm_count = _available_gr_sm_count(
                expected_device,
                stream=launch_stream if launch_stream is not None else stream_int,
                available_sms=available_sms,
            )
            if eff_sm_count is None:
                raise ValueError(
                    f"ClusterGrAllReduceCombineNorm could not determine available SMs for {expected_device}"
                )
            cs = _safe_gr_cluster_size(
                tokens, requested_cs, eff_sm_count, hidden=hidden
            )
            resolved_t = (
                cluster_allreduce_transport(tokens, world_size)
                if transport == "auto"
                else transport
            )
            if (cs, resolved_t) not in compiled_by_spec:
                raise ValueError(
                    f"ClusterGrAllReduceCombineNorm has no compiled kernel for cluster_size={cs}, "
                    f"transport={resolved_t!r} (available={sorted(compiled_by_spec)})"
                )
            raw = compiled_by_spec[(cs, resolved_t)]
            add_t = input_addend if has_addend else x
            nw_t = norm_weight if (emit_norm and norm_weight is not None) else state
            norm_out_t = (
                normalized if (emit_norm and normalized is not None) else combined
            )
            basis_t = steering_basis if has_steering else state
            tscale_t = steering_token_scale if has_steering else state
            sig_addr = (
                int(signal_table_address)
                if device_slot_selection
                else int(peer_table_address)
            )
            run_compiled(
                raw,
                (
                    make_ptr(
                        cutlass.Uint64,
                        int(peer_table_address),
                        cute.AddressSpace.gmem,
                        assumed_align=8,
                    ),
                    make_ptr(
                        cutlass.Uint64,
                        sig_addr,
                        cute.AddressSpace.gmem,
                        assumed_align=8,
                    ),
                    make_ptr(
                        BFloat16,
                        x.data_ptr(),
                        cute.AddressSpace.gmem,
                        assumed_align=16,
                    ),
                    make_ptr(
                        BFloat16,
                        add_t.data_ptr(),
                        cute.AddressSpace.gmem,
                        assumed_align=16,
                    ),
                    make_ptr(
                        BFloat16,
                        state.data_ptr(),
                        cute.AddressSpace.gmem,
                        assumed_align=16,
                    ),
                    make_ptr(
                        BFloat16,
                        injection_logits.data_ptr(),
                        cute.AddressSpace.gmem,
                        assumed_align=2,
                    ),
                    make_ptr(
                        norm_cute_dt,
                        nw_t.data_ptr(),
                        cute.AddressSpace.gmem,
                        assumed_align=2 if norm_is_bf16 else 4,
                    ),
                    make_ptr(
                        BFloat16,
                        combined.data_ptr(),
                        cute.AddressSpace.gmem,
                        assumed_align=16,
                    ),
                    make_ptr(
                        BFloat16,
                        norm_out_t.data_ptr(),
                        cute.AddressSpace.gmem,
                        assumed_align=16,
                    ),
                    make_ptr(
                        Float32,
                        basis_t.data_ptr(),
                        cute.AddressSpace.gmem,
                        assumed_align=16,
                    ),
                    make_ptr(
                        Float32,
                        tscale_t.data_ptr(),
                        cute.AddressSpace.gmem,
                        assumed_align=4,
                    ),
                    Float32(float(steering_strength) if has_steering else 0.0),
                    Int64(int(injection_logits.stride(0))),
                    Int64(int(shard_packs)),
                    Int64(int(payload_ready_region_packs)),
                    Int32(tokens),
                    launch_stream,
                ),
            )

    return attach_programs(run, *compiled_by_spec.values())


__all__ = [
    "GR_ALLREDUCE_CLUSTER_SIZES",
    "GR_ALLREDUCE_MAX_TOKENS",
    "GR_ALLREDUCE_STREAMS",
    "GR_ALLREDUCE_WORLD_SIZES",
    "ClusterGrAllReduceCombineNorm",
    "compile_fused_allreduce_combine_norm",
    "oneshot_channel_sentinel_params",
    "supports_fused_allreduce_combine_norm",
]
