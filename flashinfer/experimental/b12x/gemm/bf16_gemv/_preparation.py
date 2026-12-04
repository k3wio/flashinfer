"""Metadata-only preparation and retained native unquantized projections."""

from __future__ import annotations

from dataclasses import dataclass, replace

import torch
from b12x._lib.compile_plan import attach_programs, load_programs
from b12x._lib.compile_pool import CompileJob
from b12x._lib.program_cache import program_cache
from b12x._lib.utils.dsmem import sm120_dsmem_context_key
from b12x._lib.utils.pdl import sm120_consumer_pdl_enabled
from b12x.preparation import FrozenMapping, MemoryRequirements, PersistentMemory, Plan
from b12x.preparation.types import plan_from_handle, require_prepared

from ._tuning import TUNING, GemvConfig, GemvQuery


def _is_aligned(tensor):
    return tensor.data_ptr() % 16 == 0


def query_from_call(
    x,
    weight,
    *,
    bias=None,
    out=None,
    output_dtype=None,
    consumer_pdl: bool = False,
    epilogue_scaled_silu_cols: int = 0,
    epilogue_scaled_silu_scale: float = 0.25,
):
    """Capture geometry, numerical types and layout eligibility without GPU work."""
    if x.ndim != 2 or weight.ndim != 2 or x.shape[1] != weight.shape[1]:
        raise ValueError("projection requires source[M,K] and weight[N,K]")
    if weight.device != x.device or (bias is not None and bias.device != x.device):
        raise ValueError("projection operands must share a device")
    dtype = x.dtype if output_dtype is None else output_dtype
    if out is not None:
        if output_dtype is not None and out.dtype != output_dtype:
            raise ValueError("output_dtype disagrees with caller-owned output")
        dtype = out.dtype
    query = GemvQuery(
        source_dtype=str(x.dtype).removeprefix("torch."),
        weight_dtype=str(weight.dtype).removeprefix("torch."),
        max_rows=int(x.shape[0]),
        in_features=int(x.shape[1]),
        out_features=int(weight.shape[0]),
        source_contiguous=x.is_contiguous(),
        source_aligned=_is_aligned(x),
        weight_contiguous=weight.is_contiguous(),
        weight_aligned=_is_aligned(weight),
        output_dtype=str(dtype).removeprefix("torch."),
        output_contiguous=out is None or out.is_contiguous(),
        output_aligned=out is None or _is_aligned(out),
        bias_dtype=None if bias is None else str(bias.dtype).removeprefix("torch."),
        consumer_pdl=consumer_pdl,
        epilogue_scaled_silu_cols=epilogue_scaled_silu_cols,
        epilogue_scaled_silu_scale=epilogue_scaled_silu_scale,
    )
    TUNING.validate_query(query, None)
    return query


def _bf16_gemv_pdl_key(query_payload, config_payload, ordinal):
    del config_payload
    default_pdl = bool(query_payload.get("consumer_pdl", False))
    return (
        sm120_consumer_pdl_enabled(
            ordinal, env_var="B12X_BF16_GEMV_PDL", default=default_pdl
        ),
        sm120_dsmem_context_key(
            ordinal, env_var="B12X_TC_GEMV_DSMEM_SPLIT", default=True
        ),
    )


@program_cache(scope="preparation", context_key=_bf16_gemv_pdl_key)
def compile_gemv(query_payload, config_payload, ordinal):
    """Compile only the selected kernel and retain its runtime launcher."""
    query = GemvQuery(**dict(query_payload))
    config = GemvConfig(**dict(config_payload))
    TUNING.validate_query(query, None)
    TUNING.validate_config(query, config, None)
    use_pdl = sm120_consumer_pdl_enabled(
        ordinal, env_var="B12X_BF16_GEMV_PDL", default=query.consumer_pdl
    )
    if config.backend == "torch":
        if query.epilogue_scaled_silu_cols > 0:
            return {"epilogue": _compile_torch_scaled_silu_epilogue(ordinal, query)}
        return {}
    if config.backend == "prefill":
        from ._prefill import compile_prefill

        launcher = compile_prefill(
            ordinal,
            query.max_rows,
            query.out_features,
            query.in_features,
            query.output_dtype,
            prefill_tile=config.prefill_tile,
        )
    elif config.backend == "tc":
        from ._tensor_core import compile_tc_projection

        launcher = compile_tc_projection(
            ordinal,
            query.max_rows,
            config.split_k,
            query.out_features,
            query.in_features,
            query.output_dtype,
            use_pdl=use_pdl,
            epilogue_scaled_silu_cols=query.epilogue_scaled_silu_cols,
            epilogue_scaled_silu_scale=query.epilogue_scaled_silu_scale,
        )
    else:
        from ._kernel import compile_projection

        launcher = compile_projection(
            ordinal,
            config.backend,
            config.rows_per_tile,
            query.out_features,
            query.in_features,
            query.source_dtype,
            query.weight_dtype,
            query.output_dtype,
            query.bias_dtype,
            config.block_threads,
            use_pdl=use_pdl,
            epilogue_scaled_silu_cols=query.epilogue_scaled_silu_cols,
            epilogue_scaled_silu_scale=query.epilogue_scaled_silu_scale,
        )
    return {"gemv": launcher}


def _get_scaled_silu_cols_inplace_kernel():
    global _SCALED_SILU_COLS_INPLACE
    if _SCALED_SILU_COLS_INPLACE is None:
        import triton
        import triton.language as tl

        @triton.jit(
            do_not_specialize=["out_stride"],
            do_not_specialize_on_alignment=["out_ptr"],
        )
        def _scaled_silu_cols_inplace(
            out_ptr,
            out_stride,
            COLS: tl.constexpr,
            SCALE: tl.constexpr,
            BLOCK: tl.constexpr,
        ):
            r = tl.program_id(0).to(tl.int64)
            c = tl.program_id(1).to(tl.int64) * BLOCK + tl.arange(0, BLOCK).to(tl.int64)
            mask = c < COLS
            ptr = out_ptr + r * tl.cast(out_stride, tl.int64) + c
            val = tl.load(ptr, mask=mask, other=0.0).to(tl.float32)
            scaled = (val * SCALE).to(tl.bfloat16).to(tl.float32)
            activated = (scaled * tl.sigmoid(scaled)).to(tl.bfloat16)
            tl.store(ptr, activated, mask=mask)

        _SCALED_SILU_COLS_INPLACE = _scaled_silu_cols_inplace
    return _SCALED_SILU_COLS_INPLACE


_SCALED_SILU_COLS_INPLACE = None


def _compile_torch_scaled_silu_epilogue(ordinal: int, query: GemvQuery):
    import triton

    kernel = _get_scaled_silu_cols_inplace_kernel()
    cols = int(query.epilogue_scaled_silu_cols)
    scale = float(query.epilogue_scaled_silu_scale)
    block = 256
    col_tiles = triton.cdiv(cols, block)
    with torch.cuda.device(ordinal):
        compiled = kernel.warmup(
            torch.bfloat16,
            query.out_features,
            COLS=cols,
            SCALE=scale,
            BLOCK=block,
            num_warps=4,
            grid=(query.max_rows, col_tiles),
        )

    def _run_torch_with_epilogue(x, weight, out, bias):
        _torch_projection(x, weight, out, bias)
        rows = int(x.shape[0])
        if rows:
            kernel[(rows, col_tiles)](
                out,
                out.stride(0),
                COLS=cols,
                SCALE=scale,
                BLOCK=block,
                num_warps=4,
            )

    return attach_programs(_run_torch_with_epilogue, compiled)


def _torch_projection(x, weight, out, bias):
    if out.dtype == torch.float32:
        torch.mm(x, weight.T, out_dtype=torch.float32, out=out)
    elif bias is None:
        torch.mm(x, weight.T, out=out)
    else:
        torch.addmm(bias, x, weight.T, out=out)


def _tensor_byte_span(t: torch.Tensor) -> int:
    return (
        1
        + sum(
            (size - 1) * abs(stride)
            for size, stride in zip(t.shape, t.stride(), strict=True)
        )
    ) * t.element_size()


def _tensors_overlap(a: torch.Tensor, b: torch.Tensor) -> bool:
    if a.numel() == 0 or b.numel() == 0 or a.device != b.device:
        return False
    a_start = a.data_ptr()
    a_end = a_start + _tensor_byte_span(a)
    b_start = b.data_ptr()
    b_end = b_start + _tensor_byte_span(b)
    return a_start < b_end and b_start < a_end


@dataclass(frozen=True)
class _GemvExecutionState:
    query: GemvQuery
    device: torch.device
    launcher: object
    tc_split_k: int = 1
    required_workspace: int = 0
    config: object = None
    flags: torch.Tensor | None = None
    flags_nbytes: int = 0

    def run(self, x, weight, *, out=None, bias=None, workspace=None):
        from ._kernel import _validate

        query = self.query
        if x.device != self.device or weight.device != self.device:
            raise ValueError("projection operands differ from the prepared device")
        if (
            x.ndim != 2
            or x.shape[1] != query.in_features
            or x.shape[0] > query.max_rows
        ):
            raise ValueError("projection source exceeds its declared geometry")
        if tuple(weight.shape) != (query.out_features, query.in_features):
            raise ValueError("projection weight geometry differs from preparation")
        if (
            str(x.dtype).removeprefix("torch.") != query.source_dtype
            or str(weight.dtype).removeprefix("torch.") != query.weight_dtype
        ):
            raise ValueError("projection operand dtypes differ from preparation")
        if (
            None if bias is None else str(bias.dtype).removeprefix("torch.")
        ) != query.bias_dtype:
            raise ValueError("projection bias differs from preparation")
        if out is None:
            out = torch.empty(
                (x.shape[0], query.out_features),
                dtype=getattr(torch, query.output_dtype),
                device=self.device,
            )
        if str(out.dtype).removeprefix("torch.") != query.output_dtype:
            raise ValueError("projection output dtype differs from preparation")
        for name, tensor in (("source", x), ("weight", weight), ("output", out)):
            if getattr(query, f"{name}_contiguous") and not tensor.is_contiguous():
                raise ValueError(f"projection {name} must retain contiguous layout")
            if getattr(query, f"{name}_aligned") and not _is_aligned(tensor):
                raise ValueError(f"projection {name} must retain 16-byte alignment")
        if workspace is not None:
            if (
                workspace.dtype != torch.uint8
                or workspace.device != self.device
                or not workspace.is_contiguous()
            ):
                raise ValueError(
                    "projection workspace must be contiguous uint8 storage on the prepared device"
                )
            if self.required_workspace:
                if workspace.numel() < self.required_workspace:
                    raise ValueError(
                        f"projection workspace requires at least {self.required_workspace} bytes, "
                        f"got {workspace.numel()}"
                    )
                if not _is_aligned(workspace):
                    raise ValueError("projection workspace must be 16-byte aligned")
                if _tensors_overlap(workspace, out):
                    raise ValueError("projection workspace must not overlap output")
        _validate(x, weight, out, bias)
        if x.shape[0]:
            if self.required_workspace:
                # Callers wired through ScratchArena pass a disjoint workspace;
                # when consumer_pdl owns a persistent self-resetting flags buffer,
                # pass it directly to avoid cuMemsetD32Async breaking Early PDL.
                # Callers without a workspace allocate stream-local temporary
                # storage (partials + flags) so concurrent streams never alias.
                if workspace is not None:
                    self.launcher(
                        x,
                        weight,
                        out,
                        bias,
                        scratch=workspace,
                        flags=self.flags,
                    )
                else:
                    from ._tensor_core import tc_splitk_workspace_bytes

                    scratch = torch.empty(
                        tc_splitk_workspace_bytes(
                            query.max_rows, query.out_features, self.tc_split_k
                        ),
                        dtype=torch.uint8,
                        device=self.device,
                    )
                    self.launcher(x, weight, out, bias, scratch=scratch, flags=None)
            else:
                self.launcher(x, weight, out, bias)
        return out


def plan(query: GemvQuery, *, invocation=FrozenMapping(), override=None) -> Plan:
    if not isinstance(query, GemvQuery):
        raise TypeError("projection plan requires GemvQuery")
    invocation = FrozenMapping(invocation)
    if invocation:
        raise ValueError("projection invocation semantics belong in GemvQuery")
    compile_query = TUNING.encode_query(replace(query, autotune_effort="default"))

    def compile_jobs(config, device):
        if config.backend == "torch" and query.epilogue_scaled_silu_cols == 0:
            return ()
        return (
            CompileJob.create(
                "b12x.gemm.bf16_gemv._preparation:compile_gemv",
                compile_query,
                TUNING.encode_config(config),
                CompileJob.DEVICE_ORDINAL,
            ),
        )

    def memory(config, device):
        from b12x.preparation import current_plan, current_prepared_state

        TUNING.validate_config(query, config, device)
        if config.backend == "tc" and config.split_k > 1:
            from b12x._lib.scratch import scratch_buffer_spec
            from ._tensor_core import (
                tc_gemv_auto_dsmem,
                tc_splitk_flags_bytes,
                tc_splitk_partials_bytes,
                tc_splitk_workspace_bytes,
            )

            try:
                existing = current_prepared_state()
                plan_key = current_plan()
            except RuntimeError:
                existing = None
                plan_key = plan_obj
            if (
                existing is not None
                and getattr(existing, "config", None) == config
                and getattr(existing, "required_workspace", None) is not None
            ):
                total = int(existing.required_workspace)
                flags_bytes = int(getattr(existing, "flags_nbytes", 0))
                scratch = (
                    (
                        scratch_buffer_spec(
                            "bf16_gemv.tc_splitk",
                            nbytes=total,
                            device=torch.device("cuda", device.ordinal),
                        ),
                    )
                    if total > 0
                    else ()
                )
                persistent = (
                    (
                        PersistentMemory(
                            ("bf16_gemv.tc_flags", plan_key),
                            flags_bytes,
                            flags_bytes,
                        ),
                    )
                    if flags_bytes > 0
                    else ()
                )
                return MemoryRequirements(scratch=scratch, persistent=persistent)
            if tc_gemv_auto_dsmem(
                device.ordinal,
                query.max_rows,
                config.split_k,
                query.out_features,
                query.in_features,
            ):
                return MemoryRequirements()
            if query.consumer_pdl:
                total = tc_splitk_partials_bytes(
                    query.max_rows, query.out_features, config.split_k
                )
                flags_bytes = tc_splitk_flags_bytes(query.out_features, config.split_k)
                return MemoryRequirements(
                    scratch=(
                        scratch_buffer_spec(
                            "bf16_gemv.tc_splitk",
                            nbytes=total,
                            device=torch.device("cuda", device.ordinal),
                        ),
                    ),
                    persistent=(
                        PersistentMemory(
                            ("bf16_gemv.tc_flags", plan_key),
                            flags_bytes,
                            0,
                        ),
                    ),
                )
            total = tc_splitk_workspace_bytes(
                query.max_rows, query.out_features, config.split_k
            )
            return MemoryRequirements(
                scratch=(
                    scratch_buffer_spec(
                        "bf16_gemv.tc_splitk",
                        nbytes=total,
                        device=torch.device("cuda", device.ordinal),
                    ),
                ),
            )
        return MemoryRequirements()

    def materialize(selection, device):
        if selection.config.backend == "torch":
            if query.epilogue_scaled_silu_cols > 0:
                programs = compile_gemv(
                    compile_query,
                    TUNING.encode_config(selection.config),
                    device.ordinal,
                )
                load_programs(programs)
                return attach_programs(
                    _GemvExecutionState(
                        query,
                        torch.device("cuda", device.ordinal),
                        programs["epilogue"],
                        config=selection.config,
                    ),
                    programs,
                )
            return _GemvExecutionState(
                query,
                torch.device("cuda", device.ordinal),
                _torch_projection,
                config=selection.config,
            )
        programs = compile_gemv(
            compile_query,
            TUNING.encode_config(selection.config),
            device.ordinal,
        )
        load_programs(programs)
        resolved = torch.device("cuda", device.ordinal)
        tc_split_k = 1
        required_workspace = 0
        flags = None
        flags_nbytes = 0
        if (
            selection.config.backend == "tc"
            and selection.config.split_k > 1
            and not getattr(programs["gemv"], "use_dsmem", False)
        ):
            from ._tensor_core import (
                tc_splitk_flags_bytes,
                tc_splitk_partials_bytes,
                tc_splitk_workspace_bytes,
            )

            tc_split_k = int(selection.config.split_k)
            if query.consumer_pdl:
                flags_nbytes = tc_splitk_flags_bytes(query.out_features, tc_split_k)
                flags = torch.zeros(
                    (flags_nbytes // 4,), dtype=torch.uint32, device=resolved
                )
                required_workspace = tc_splitk_partials_bytes(
                    query.max_rows, query.out_features, tc_split_k
                )
            else:
                required_workspace = tc_splitk_workspace_bytes(
                    query.max_rows, query.out_features, tc_split_k
                )
        return attach_programs(
            _GemvExecutionState(
                query,
                resolved,
                programs["gemv"],
                tc_split_k=tc_split_k,
                required_workspace=required_workspace,
                config=selection.config,
                flags=flags,
                flags_nbytes=flags_nbytes,
            ),
            programs,
        )

    plan_obj = Plan(
        contract=TUNING,
        query=query,
        invocation=invocation,
        override=override,
        # consumer_pdl non-DSMEM split-K allocates a persistent self-resetting
        # atomic flags buffer on _GemvExecutionState; keep consumer_pdl plans
        # unshared so distinct callsites running on concurrent streams never
        # alias the same flags tensor.
        shared=not query.consumer_pdl,
        _compile_jobs=compile_jobs,
        _memory_requirements=memory,
        _materialize=materialize,
    )
    return plan_obj


@torch.library.custom_op("b12x::bf16_gemv_small_n", mutates_args=())
def bf16_gemv_small_n(
    x: torch.Tensor,
    weight: torch.Tensor,
    plan_handle: int,
    bias: torch.Tensor | None = None,
    output_dtype: torch.dtype | None = None,
) -> torch.Tensor:
    state = require_prepared(plan_from_handle(plan_handle), "gemm.bf16_gemv", x.device)
    if output_dtype is not None and output_dtype != getattr(
        torch, state.query.output_dtype
    ):
        raise ValueError("output_dtype differs from preparation")
    return state.run(x, weight, bias=bias)


@bf16_gemv_small_n.register_fake
def _bf16_gemv_small_n_fake(
    x: torch.Tensor,
    weight: torch.Tensor,
    plan_handle: int,
    bias: torch.Tensor | None = None,
    output_dtype: torch.dtype | None = None,
) -> torch.Tensor:
    return x.new_empty(
        (x.shape[0], weight.shape[0]),
        dtype=x.dtype if output_dtype is None else output_dtype,
    )


@torch.library.custom_op("b12x::bf16_gemv_small_n_out", mutates_args=("out",))
def bf16_gemv_small_n_out(
    x: torch.Tensor,
    weight: torch.Tensor,
    out: torch.Tensor,
    plan_handle: int,
    bias: torch.Tensor | None = None,
) -> None:
    require_prepared(plan_from_handle(plan_handle), "gemm.bf16_gemv", x.device).run(
        x, weight, out=out, bias=bias
    )


@bf16_gemv_small_n_out.register_fake
def _bf16_gemv_small_n_out_fake(
    x: torch.Tensor,
    weight: torch.Tensor,
    out: torch.Tensor,
    plan_handle: int,
    bias: torch.Tensor | None = None,
) -> None:
    return None


@torch.library.custom_op(
    "b12x::bf16_gemv_small_n_workspace", mutates_args=("workspace",)
)
def bf16_gemv_small_n_workspace(
    x: torch.Tensor,
    weight: torch.Tensor,
    workspace: torch.Tensor,
    plan_handle: int,
    bias: torch.Tensor | None = None,
    output_dtype: torch.dtype | None = None,
) -> torch.Tensor:
    state = require_prepared(plan_from_handle(plan_handle), "gemm.bf16_gemv", x.device)
    if output_dtype is not None and output_dtype != getattr(
        torch, state.query.output_dtype
    ):
        raise ValueError("output_dtype differs from preparation")
    return state.run(x, weight, bias=bias, workspace=workspace)


@bf16_gemv_small_n_workspace.register_fake
def _bf16_gemv_small_n_workspace_fake(
    x: torch.Tensor,
    weight: torch.Tensor,
    workspace: torch.Tensor,
    plan_handle: int,
    bias: torch.Tensor | None = None,
    output_dtype: torch.dtype | None = None,
) -> torch.Tensor:
    return x.new_empty(
        (x.shape[0], weight.shape[0]),
        dtype=x.dtype if output_dtype is None else output_dtype,
    )


@torch.library.custom_op(
    "b12x::bf16_gemv_small_n_out_workspace", mutates_args=("out", "workspace")
)
def bf16_gemv_small_n_out_workspace(
    x: torch.Tensor,
    weight: torch.Tensor,
    out: torch.Tensor,
    workspace: torch.Tensor,
    plan_handle: int,
    bias: torch.Tensor | None = None,
) -> None:
    require_prepared(plan_from_handle(plan_handle), "gemm.bf16_gemv", x.device).run(
        x, weight, out=out, bias=bias, workspace=workspace
    )


@bf16_gemv_small_n_out_workspace.register_fake
def _bf16_gemv_small_n_out_workspace_fake(
    x: torch.Tensor,
    weight: torch.Tensor,
    out: torch.Tensor,
    workspace: torch.Tensor,
    plan_handle: int,
    bias: torch.Tensor | None = None,
) -> None:
    return None
