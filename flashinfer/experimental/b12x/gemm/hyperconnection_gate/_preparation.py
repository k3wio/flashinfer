"""Compile and retain a fused or separate hyperconnection gate invocation."""

from dataclasses import dataclass

import torch

from b12x._lib.compile_plan import attach_programs, load_programs
from b12x._lib.compile_pool import CompileJob
from b12x._lib.program_cache import program_cache
from b12x._lib.utils.pdl import sm120_consumer_pdl_enabled
from b12x.preparation import FrozenMapping, MemoryRequirements, PersistentMemory, Plan
from ._tuning import Config, Query, TUNING, projection_query, projection_config


def _gate_pdl_key(
    query_payload, config_payload, ordinal, emit_mxfp8=False, fuse_scaled_silu=False
):
    del query_payload, config_payload, emit_mxfp8, fuse_scaled_silu
    return sm120_consumer_pdl_enabled(ordinal, env_var="B12X_BF16_GEMV_PDL")


def _mxfp8_fused_tiles(q: Query, c: Config) -> tuple[int, int]:
    eff_tile_h = max(32, int(c.tile_h))
    eff_tile_m = min(int(c.tile_m), 16384 // (eff_tile_h * int(q.streams)))
    return eff_tile_m, eff_tile_h


@program_cache(scope="preparation", context_key=_gate_pdl_key)
def compile_gate(
    query_payload, config_payload, ordinal, emit_mxfp8=False, fuse_scaled_silu=False
):
    import triton
    from ._kernel import projection_gate, projection_gate_mxfp8, scaled_silu_2d
    from ...norm.hyperconnection import _kernels as hc
    from ..bf16_gemv._preparation import compile_gemv
    from ..bf16_gemv._tuning import TUNING as GEMV_TUNING

    q, c = Query(**dict(query_payload)), Config(**dict(config_payload))
    emit_mxfp8 = bool(emit_mxfp8)
    fuse_scaled_silu = bool(fuse_scaled_silu)
    with torch.cuda.device(ordinal):
        if c.implementation == "fused":
            programs = {
                "fused": projection_gate.warmup(
                    torch.bfloat16,
                    torch.bfloat16,
                    torch.bfloat16,
                    torch.bfloat16,
                    q.max_rows,
                    q.rank,
                    H=q.hidden_size,
                    S=q.streams,
                    R=q.rank,
                    BM=c.tile_m,
                    BH=c.tile_h,
                    BK=c.tile_k,
                    FUSE_SCALED_SILU=fuse_scaled_silu,
                    num_warps=c.num_warps,
                    num_stages=c.num_stages,
                    grid=(
                        triton.cdiv(q.max_rows, c.tile_m),
                        triton.cdiv(q.hidden_size, c.tile_h),
                    ),
                )
            }
            if emit_mxfp8:
                bm, bh = _mxfp8_fused_tiles(q, c)
                programs["fused_mxfp8"] = projection_gate_mxfp8.warmup(
                    torch.bfloat16,
                    torch.bfloat16,
                    torch.bfloat16,
                    torch.bfloat16,
                    torch.float8_e4m3fn,
                    torch.uint8,
                    q.max_rows,
                    q.rank,
                    H=q.hidden_size,
                    S=q.streams,
                    R=q.rank,
                    BM=bm,
                    BH=bh,
                    BK=c.tile_k,
                    FUSE_SCALED_SILU=fuse_scaled_silu,
                    num_warps=c.num_warps,
                    num_stages=c.num_stages,
                    grid=(
                        triton.cdiv(q.max_rows, bm),
                        triton.cdiv(q.hidden_size, bh),
                    ),
                )
            return programs
        programs = compile_gemv(
            GEMV_TUNING.encode_query(projection_query(q)),
            GEMV_TUNING.encode_config(projection_config(c)),
            ordinal,
        )
        result = {
            **programs,
            "gate": hc._gate_mean_kernel.warmup(
                torch.bfloat16,
                torch.bfloat16,
                torch.bfloat16,
                HIDDEN_SIZE=q.hidden_size,
                STREAMS=q.streams,
                BLOCK_H=c.gate_block,
                num_warps=4,
                grid=(q.max_rows, triton.cdiv(q.hidden_size, c.gate_block)),
            ),
        }
        if fuse_scaled_silu:
            result["scaled_silu"] = scaled_silu_2d.warmup(
                torch.bfloat16,
                torch.bfloat16,
                q.max_rows,
                q.rank,
                R=q.rank,
                S=q.streams,
                BLOCK=256,
                num_warps=4,
                grid=(triton.cdiv(q.max_rows * q.rank, 256),),
            )
        if emit_mxfp8:
            eff_block = max(32, int(c.gate_block))
            result["gate_mxfp8"] = hc._gate_mean_mxfp8_kernel.warmup(
                torch.bfloat16,
                torch.bfloat16,
                torch.bfloat16,
                torch.float8_e4m3fn,
                torch.uint8,
                HIDDEN_SIZE=q.hidden_size,
                STREAMS=q.streams,
                BLOCK_H=eff_block,
                num_warps=4,
                grid=(q.max_rows, triton.cdiv(q.hidden_size, eff_block)),
            )
        return result


@dataclass(frozen=True)
class State:
    query: Query
    config: Config
    device: torch.device
    programs: dict
    emit_mxfp8: bool = False
    fuse_scaled_silu: bool = False
    activated_buf: torch.Tensor | None = None

    def _validate_source(self, source: torch.Tensor, rows: int) -> None:
        q = self.query
        if (
            source.shape != (rows, q.rank)
            or source.dtype != torch.bfloat16
            or source.device != self.device
            or source.data_ptr() % 16
        ):
            raise ValueError(
                "hyperconnection gate requires aligned contiguous BF16 operands of the prepared shapes"
            )
        if self.fuse_scaled_silu:
            if source.stride(1) != 1 or (
                rows > 1 and (source.stride(0) < q.rank or source.stride(0) % 16 != 0)
            ):
                raise ValueError(
                    "hyperconnection gate with fuse_scaled_silu requires unit column stride "
                    "and 16-element aligned disjoint row strides"
                )
        elif not source.is_contiguous():
            raise ValueError(
                "hyperconnection gate requires aligned contiguous BF16 operands of the prepared shapes"
            )

    def _activate_nonfused_source(
        self, source: torch.Tensor, out: torch.Tensor, rows: int
    ) -> torch.Tensor:
        if not self.fuse_scaled_silu:
            return source
        import triton
        from ._kernel import scaled_silu_2d

        q = self.query
        if q.hidden_size >= q.rank:
            activated = out.view(-1)[: rows * q.rank].view(rows, q.rank)
        else:
            activated = self.activated_buf[:rows]
        x_stride = int(source.stride(0)) if rows > 1 else q.rank
        scaled_silu_2d[(triton.cdiv(rows * q.rank, 256),)](
            source,
            activated,
            rows,
            x_stride,
            R=q.rank,
            S=q.streams,
            BLOCK=256,
            num_warps=4,
        )
        return activated

    def run(self, source, weight, normalized, out, workspace):
        import triton
        from ._kernel import projection_gate
        from ...norm.hyperconnection import _kernels as hc
        from ...norm.hyperconnection._impl import _overlaps

        q, c = self.query, self.config
        rows = source.shape[0]
        if not 0 <= rows <= q.max_rows:
            raise ValueError("hyperconnection gate rows exceed prepared capacity")
        self._validate_source(source, rows)
        expected = (
            (q.streams * q.hidden_size, q.rank),
            (rows, q.streams * q.hidden_size),
            (rows, q.hidden_size),
        )
        tensors = (weight, normalized, out)
        for tensor, shape in zip(tensors, expected):
            if (
                tensor.shape != shape
                or tensor.dtype != torch.bfloat16
                or tensor.device != self.device
                or not tensor.is_contiguous()
                or tensor.data_ptr() % 16
            ):
                raise ValueError(
                    "hyperconnection gate requires aligned contiguous BF16 operands of the prepared shapes"
                )
        if (
            workspace.ndim != 2
            or workspace.shape[0] < rows
            or workspace.shape[1] != q.streams * q.hidden_size
            or workspace.dtype != torch.bfloat16
            or workspace.device != self.device
            or not workspace.is_contiguous()
            or workspace.data_ptr() % 16
        ):
            raise ValueError(
                "hyperconnection gate workspace must cover the BF16 logit capacity"
            )
        inputs = (source, weight, normalized)
        if any(
            _overlaps(target, tensor)
            for target in (out, workspace)
            for tensor in inputs
        ) or _overlaps(out, workspace):
            raise ValueError(
                "hyperconnection gate output and workspace must not overlap inputs or each other"
            )
        if not rows:
            return
        if c.implementation == "fused":
            x_stride = int(source.stride(0)) if rows > 1 else q.rank
            projection_gate[
                (triton.cdiv(rows, c.tile_m), triton.cdiv(q.hidden_size, c.tile_h))
            ](
                source,
                weight,
                normalized,
                out,
                rows,
                x_stride,
                H=q.hidden_size,
                S=q.streams,
                R=q.rank,
                BM=c.tile_m,
                BH=c.tile_h,
                BK=c.tile_k,
                FUSE_SCALED_SILU=self.fuse_scaled_silu,
                num_warps=c.num_warps,
                num_stages=c.num_stages,
            )
        else:
            activated = self._activate_nonfused_source(source, out, rows)
            logits = workspace[:rows]
            if c.implementation == "torch":
                torch.mm(activated, weight.T, out=logits)
            else:
                self.programs["gemv"](activated, weight, logits)
            hc._gate_mean_launch(
                normalized, logits, out, q.streams, q.hidden_size, c.gate_block
            )

    def run_mxfp8(self, source, weight, normalized, out, a_values, a_scales, workspace):
        import triton
        from ._kernel import projection_gate_mxfp8
        from ...norm.hyperconnection import _kernels as hc
        from ...norm.hyperconnection._impl import _overlaps

        if not self.emit_mxfp8:
            raise ValueError(
                "hyperconnection gate plan was not prepared with emit_mxfp8=True"
            )
        q, c = self.query, self.config
        rows = source.shape[0]
        if not 0 <= rows <= q.max_rows:
            raise ValueError("hyperconnection gate rows exceed prepared capacity")
        self._validate_source(source, rows)
        expected = (
            (q.streams * q.hidden_size, q.rank),
            (rows, q.streams * q.hidden_size),
            (rows, q.hidden_size),
        )
        tensors = (weight, normalized, out)
        for tensor, shape in zip(tensors, expected):
            if (
                tensor.shape != shape
                or tensor.dtype != torch.bfloat16
                or tensor.device != self.device
                or not tensor.is_contiguous()
                or tensor.data_ptr() % 16
            ):
                raise ValueError(
                    "hyperconnection gate requires aligned contiguous BF16 operands of the prepared shapes"
                )
        if (
            a_values.shape != (rows, q.hidden_size)
            or a_values.dtype != torch.float8_e4m3fn
            or a_values.device != self.device
            or not a_values.is_contiguous()
            or a_values.data_ptr() % 16
        ):
            raise ValueError(
                "hyperconnection gate a_values requires aligned contiguous float8_e4m3fn [rows, hidden]"
            )
        if (
            a_scales.shape != (rows, q.hidden_size // 32)
            or a_scales.dtype != torch.uint8
            or a_scales.device != self.device
            or not a_scales.is_contiguous()
            or a_scales.data_ptr() % 16
        ):
            raise ValueError(
                "hyperconnection gate a_scales requires aligned contiguous uint8 [rows, hidden // 32]"
            )
        if (
            workspace.ndim != 2
            or workspace.shape[0] < rows
            or workspace.shape[1] != q.streams * q.hidden_size
            or workspace.dtype != torch.bfloat16
            or workspace.device != self.device
            or not workspace.is_contiguous()
            or workspace.data_ptr() % 16
        ):
            raise ValueError(
                "hyperconnection gate workspace must cover the BF16 logit capacity"
            )
        inputs = (source, weight, normalized)
        outputs = (out, a_values, a_scales, workspace)
        if any(
            _overlaps(target, tensor) for target in outputs for tensor in inputs
        ) or any(
            _overlaps(outputs[i], outputs[j])
            for i in range(len(outputs))
            for j in range(i + 1, len(outputs))
        ):
            raise ValueError(
                "hyperconnection gate outputs and workspace must not overlap inputs or each other"
            )
        if not rows:
            return
        if c.implementation == "fused":
            bm, bh = _mxfp8_fused_tiles(q, c)
            x_stride = int(source.stride(0)) if rows > 1 else q.rank
            projection_gate_mxfp8[
                (triton.cdiv(rows, bm), triton.cdiv(q.hidden_size, bh))
            ](
                source,
                weight,
                normalized,
                out,
                a_values,
                a_scales,
                rows,
                x_stride,
                H=q.hidden_size,
                S=q.streams,
                R=q.rank,
                BM=bm,
                BH=bh,
                BK=c.tile_k,
                FUSE_SCALED_SILU=self.fuse_scaled_silu,
                num_warps=c.num_warps,
                num_stages=c.num_stages,
            )
        else:
            activated = self._activate_nonfused_source(source, out, rows)
            logits = workspace[:rows]
            if c.implementation == "torch":
                torch.mm(activated, weight.T, out=logits)
            else:
                self.programs["gemv"](activated, weight, logits)
            hc._gate_mean_mxfp8_launch(
                normalized,
                logits,
                out,
                a_values,
                a_scales,
                q.streams,
                q.hidden_size,
                c.gate_block,
            )


def plan(query, *, invocation=FrozenMapping(), override=None):
    unknown = set(invocation) - {"emit_mxfp8", "fuse_scaled_silu"}
    if unknown:
        raise ValueError(
            f"unsupported hyperconnection gate invocation keys: {sorted(unknown)}"
        )
    emit_mxfp8 = bool(invocation.get("emit_mxfp8", False))
    fuse_scaled_silu = bool(invocation.get("fuse_scaled_silu", False))
    if emit_mxfp8 and query.hidden_size % 32 != 0:
        raise ValueError("hyperconnection gate emit_mxfp8 requires hidden_size % 32 == 0")
    canonical_items = {}
    if emit_mxfp8:
        canonical_items["emit_mxfp8"] = True
    if fuse_scaled_silu:
        canonical_items["fuse_scaled_silu"] = True
    canonical_invocation = FrozenMapping(canonical_items)

    def memory_requirements(config, device):
        if (
            fuse_scaled_silu
            and config.implementation != "fused"
            and query.hidden_size < query.rank
        ):
            nbytes = int(query.max_rows) * int(query.rank) * 2
            return MemoryRequirements(
                persistent=(
                    PersistentMemory(
                        (
                            "gemm.hyperconnection_gate.activated",
                            device.ordinal,
                            query.max_rows,
                            query.rank,
                        ),
                        nbytes,
                        0,
                    ),
                )
            )
        return MemoryRequirements()

    def materialize(selection, device):
        programs = compile_gate(
            TUNING.encode_query(query),
            TUNING.encode_config(selection.config),
            device.ordinal,
            emit_mxfp8,
            fuse_scaled_silu,
        )
        load_programs(programs)
        resolved_device = torch.device("cuda", device.ordinal)
        activated_buf = (
            torch.empty(
                (query.max_rows, query.rank),
                dtype=torch.bfloat16,
                device=resolved_device,
            )
            if (
                fuse_scaled_silu
                and selection.config.implementation != "fused"
                and query.hidden_size < query.rank
            )
            else None
        )
        return attach_programs(
            State(
                query,
                selection.config,
                resolved_device,
                programs,
                emit_mxfp8=emit_mxfp8,
                fuse_scaled_silu=fuse_scaled_silu,
                activated_buf=activated_buf,
            ),
            programs,
        )

    return Plan(
        contract=TUNING,
        query=query,
        invocation=canonical_invocation,
        override=override,
        shared=True,
        _compile_jobs=lambda config, device: (
            CompileJob.create(
                "b12x.gemm.hyperconnection_gate._preparation:compile_gate",
                TUNING.encode_query(query),
                TUNING.encode_config(config),
                CompileJob.DEVICE_ORDINAL,
                emit_mxfp8,
                fuse_scaled_silu,
            ),
        ),
        _memory_requirements=memory_requirements,
        _materialize=materialize,
    )
