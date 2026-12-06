"""Forbid global @lru_cache/@cache and unregistered module-global dict CUDA-tensor caches in b12x."""

from __future__ import annotations

import ast
from pathlib import Path

import pytest
import torch

B12X_ROOT = Path(__file__).resolve().parents[4] / "flashinfer/experimental/b12x"

_CACHE_DECORATORS = frozenset({"lru_cache", "cache"})
_TENSOR_FACTORIES = frozenset(
    {
        "arange",
        "as_tensor",
        "empty",
        "empty_like",
        "empty_strided",
        "eye",
        "from_numpy",
        "full",
        "full_like",
        "linspace",
        "ones",
        "ones_like",
        "rand",
        "randint",
        "randn",
        "scalar_tensor",
        "tensor",
        "zeros",
        "zeros_like",
    }
)

# Tight allowlist for module-level dicts that are NOT immutable device-constant caches:
# - moe/fused_moe/_impl.py:_W13_NORMALIZED_STORAGES tracks caller-owned weight tensors
#   already normalized in-place from w31 to w13 (cleared by clear_tp_moe_caches()).
# - quantization/mxfp6/fp6_dense_weights.py:{_QUANT_SCRATCH,_CAPTURE_ASSIGNED} hold
#   mutable stream-local decode workspaces claimed per capture stream.
# - testing/vllm_routing_trace.py:_owners holds opt-in vLLM routing trace buffers.
_ALLOWED_NON_CONSTANT_TENSOR_DICTS = frozenset(
    {
        ("moe/fused_moe/_impl.py", "_W13_NORMALIZED_STORAGES"),
        ("quantization/mxfp6/fp6_dense_weights.py", "_QUANT_SCRATCH"),
        ("quantization/mxfp6/fp6_dense_weights.py", "_CAPTURE_ASSIGNED"),
        ("testing/vllm_routing_trace.py", "_owners"),
    }
)


def _is_cache_decorator(decorator: ast.expr) -> bool:
    target = decorator.func if isinstance(decorator, ast.Call) else decorator
    if isinstance(target, ast.Name):
        return target.id in _CACHE_DECORATORS
    if isinstance(target, ast.Attribute):
        return target.attr in _CACHE_DECORATORS
    return False


def _is_literal_cpu(expr: ast.expr) -> bool:
    if isinstance(expr, ast.Constant) and expr.value == "cpu":
        return True
    if (
        isinstance(expr, ast.Call)
        and isinstance(expr.func, ast.Attribute)
        and expr.func.attr == "device"
        and len(expr.args) == 1
        and isinstance(expr.args[0], ast.Constant)
        and expr.args[0].value == "cpu"
    ):
        return True
    return False


def _call_allocates_non_cpu_tensor(sub: ast.Call) -> str | None:
    if not isinstance(sub.func, ast.Attribute):
        return None
    attr = sub.func.attr
    if attr == "cuda":
        return ".cuda()"
    if attr in _TENSOR_FACTORIES:
        for kw in sub.keywords:
            if kw.arg == "device" and not _is_literal_cpu(kw.value):
                return ast.unparse(sub)
        return None
    if attr == "to":
        for kw in sub.keywords:
            if kw.arg == "device" and not _is_literal_cpu(kw.value):
                return ast.unparse(sub)
        if sub.args and isinstance(sub.args[0], ast.Constant):
            if isinstance(sub.args[0].value, str) and sub.args[0].value.startswith(
                "cuda"
            ):
                return ast.unparse(sub)
    return None


def _find_cached_device_tensor_allocations(tree: ast.AST, label: str) -> list[str]:
    violations: list[str] = []
    for node in ast.walk(tree):
        if not isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            continue
        if not any(_is_cache_decorator(dec) for dec in node.decorator_list):
            continue
        for sub in ast.walk(node):
            if not isinstance(sub, ast.Call):
                continue
            detail = _call_allocates_non_cpu_tensor(sub)
            if detail is not None:
                violations.append(f"{label}:{sub.lineno} ({node.name}): {detail}")
    return violations


def _is_empty_dict_expr(expr: ast.expr | None) -> bool:
    if isinstance(expr, ast.Dict):
        return True
    if isinstance(expr, ast.Call):
        callee = expr.func
        if isinstance(callee, ast.Name) and callee.id in {"dict", "defaultdict"}:
            return True
        if isinstance(callee, ast.Attribute) and callee.attr == "defaultdict":
            return True
    return False


def _root_subscript_name(target: ast.AST) -> str | None:
    node = target
    seen_subscript = False
    while isinstance(node, ast.Subscript):
        seen_subscript = True
        node = node.value
    if seen_subscript and isinstance(node, ast.Name):
        return node.id
    return None


def _annotation_mentions_tensor(annotation: ast.expr | None) -> bool:
    if annotation is None:
        return False
    return "Tensor" in ast.unparse(annotation)


def _find_unregistered_global_cuda_tensor_dicts(
    tree: ast.Module, label: str
) -> list[str]:
    if label == "_lib/device_constants.py":
        return []

    program_caches: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Call):
            callee = node.func
            is_register = (
                isinstance(callee, ast.Name) and callee.id == "register_program_cache"
            ) or (
                isinstance(callee, ast.Attribute)
                and callee.attr == "register_program_cache"
            )
            if is_register and node.args and isinstance(node.args[0], ast.Name):
                program_caches.add(node.args[0].id)

    module_dicts: dict[str, tuple[int, bool]] = {}
    for node in tree.body:
        if isinstance(node, ast.AnnAssign) and isinstance(node.target, ast.Name):
            if _is_empty_dict_expr(node.value):
                module_dicts[node.target.id] = (
                    node.lineno,
                    _annotation_mentions_tensor(node.annotation),
                )
        elif isinstance(node, ast.Assign):
            if _is_empty_dict_expr(node.value):
                for target in node.targets:
                    if isinstance(target, ast.Name):
                        module_dicts[target.id] = (node.lineno, False)

    violations: list[str] = []
    reported: set[str] = set()

    for name, (lineno, annotated_tensor) in module_dicts.items():
        if (
            name in program_caches
            or (label, name) in _ALLOWED_NON_CONSTANT_TENSOR_DICTS
        ):
            continue
        if annotated_tensor:
            reported.add(name)
            violations.append(
                f"{label}:{lineno} ({name}): unregistered module-global Tensor dict; "
                "use b12x._lib.device_constants"
            )

    # Collect module-level helper functions whose body allocates a non-CPU tensor.
    tensor_helpers: set[str] = set()
    for node in tree.body:
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            for sub in ast.walk(node):
                if (
                    isinstance(sub, ast.Call)
                    and _call_allocates_non_cpu_tensor(sub) is not None
                ):
                    tensor_helpers.add(node.name)
                    break

    _SCALAR_CONVERTERS = frozenset({"bool", "int", "float", "str", "len"})

    def _expr_taint(expr: ast.AST, tainted_names: set[str]) -> str | None:
        if isinstance(expr, ast.Call):
            if isinstance(expr.func, ast.Name) and expr.func.id in _SCALAR_CONVERTERS:
                return None
            detail = _call_allocates_non_cpu_tensor(expr)
            if detail is not None:
                return detail
            if isinstance(expr.func, ast.Name) and expr.func.id in tensor_helpers:
                return f"{expr.func.id}(...)"
        elif isinstance(expr, ast.Name) and expr.id in tainted_names:
            return expr.id
        for child in ast.iter_child_nodes(expr):
            reason = _expr_taint(child, tainted_names)
            if reason is not None:
                return reason
        return None

    for fn in ast.walk(tree):
        if not isinstance(fn, (ast.FunctionDef, ast.AsyncFunctionDef)):
            continue
        tainted: dict[str, str] = {}
        # Propagate local variable taint across statements in the function.
        changed = True
        while changed:
            changed = False
            for sub in ast.walk(fn):
                if isinstance(sub, ast.Assign):
                    reason = _expr_taint(sub.value, set(tainted))
                    if reason is not None:
                        for tgt in sub.targets:
                            for name_node in ast.walk(tgt):
                                if (
                                    isinstance(name_node, ast.Name)
                                    and isinstance(name_node.ctx, ast.Store)
                                    and name_node.id not in tainted
                                ):
                                    tainted[name_node.id] = reason
                                    changed = True
                elif isinstance(sub, ast.AnnAssign) and sub.value is not None:
                    reason = _expr_taint(sub.value, set(tainted))
                    if (
                        reason is not None
                        and isinstance(sub.target, ast.Name)
                        and sub.target.id not in tainted
                    ):
                        tainted[sub.target.id] = reason
                        changed = True

        for sub in ast.walk(fn):
            writes: list[tuple[str, ast.AST]] = []
            if isinstance(sub, ast.Assign):
                for tgt in sub.targets:
                    root_name = _root_subscript_name(tgt)
                    if root_name is not None and root_name in module_dicts:
                        writes.append((root_name, sub.value))
            elif isinstance(sub, ast.AugAssign) and isinstance(sub.op, ast.BitOr):
                if isinstance(sub.target, ast.Name) and sub.target.id in module_dicts:
                    writes.append((sub.target.id, sub.value))
                else:
                    root_name = _root_subscript_name(sub.target)
                    if root_name is not None and root_name in module_dicts:
                        writes.append((root_name, sub.value))
            elif (
                isinstance(sub, ast.Call)
                and isinstance(sub.func, ast.Attribute)
                and isinstance(sub.func.value, ast.Name)
                and sub.func.value.id in module_dicts
            ):
                if sub.func.attr == "setdefault" and len(sub.args) >= 2:
                    writes.append((sub.func.value.id, sub.args[1]))
                elif sub.func.attr == "update":
                    for arg in sub.args:
                        writes.append((sub.func.value.id, arg))
                    for kw in sub.keywords:
                        writes.append((sub.func.value.id, kw.value))
            for name, rhs in writes:
                if (
                    name in reported
                    or name in program_caches
                    or (label, name) in _ALLOWED_NON_CONSTANT_TENSOR_DICTS
                ):
                    continue
                reason = _expr_taint(rhs, set(tainted))
                if reason is None:
                    continue
                lineno = module_dicts[name][0]
                reported.add(name)
                violations.append(
                    f"{label}:{lineno} ({name} via {fn.name}): unregistered "
                    f"module-global CUDA tensor dict ({reason}); use "
                    "b12x._lib.device_constants"
                )

    return violations


def test_b12x_forbids_global_lru_cache_cuda_tensor_allocators():
    violations: list[str] = []
    checked = 0
    for path in sorted(B12X_ROOT.rglob("*.py")):
        checked += 1
        tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
        violations.extend(
            _find_cached_device_tensor_allocations(
                tree, str(path.relative_to(B12X_ROOT))
            )
        )
    assert checked > 100
    assert violations == [], (
        "Global @lru_cache/@cache CUDA-tensor allocators leak transient pool "
        "addresses across capture and replay:\n" + "\n".join(violations)
    )


def test_b12x_forbids_unregistered_global_cuda_tensor_dicts():
    violations: list[str] = []
    checked = 0
    for path in sorted(B12X_ROOT.rglob("*.py")):
        checked += 1
        tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
        violations.extend(
            _find_unregistered_global_cuda_tensor_dicts(
                tree, str(path.relative_to(B12X_ROOT))
            )
        )
    assert checked > 100
    assert violations == [], (
        "Unregistered module-global CUDA-tensor dicts bypass the persistent-constant "
        "allocator hook and pin or dangle across CoreStorage.transient():\n"
        + "\n".join(violations)
    )


def test_detector_rejects_cached_cuda_allocators_and_allows_cpu_tables():
    bad = ast.parse(
        "from functools import lru_cache\n"
        "import torch\n"
        "@lru_cache(maxsize=16)\n"
        "def bad_zero(idx):\n"
        "    return torch.zeros((1,), dtype=torch.int64, device=torch.device('cuda', idx))\n"
        "@lru_cache(maxsize=16)\n"
        "def bad_to(dev):\n"
        "    return torch.arange(4).to(device=dev)\n"
    )
    assert len(_find_cached_device_tensor_allocations(bad, "synthetic.py")) == 2

    good = ast.parse(
        "from functools import lru_cache\n"
        "import torch\n"
        "@lru_cache(maxsize=4)\n"
        "def cpu_lut():\n"
        "    return torch.arange(16, dtype=torch.int32, device='cpu')\n"
    )
    assert _find_cached_device_tensor_allocations(good, "synthetic.py") == []


def test_detector_rejects_unregistered_global_cuda_tensor_dicts():
    bad_annotated = ast.parse(
        "import torch\n"
        "_TBL: dict[int, torch.Tensor] = {}\n"
        "def get(idx):\n"
        "    if idx not in _TBL:\n"
        "        _TBL[idx] = torch.zeros((1,), device=torch.device('cuda', idx))\n"
        "    return _TBL[idx]\n"
    )
    assert (
        len(_find_unregistered_global_cuda_tensor_dicts(bad_annotated, "synthetic.py"))
        == 1
    )

    bad_unannotated = ast.parse(
        "import torch\n"
        "_ALPHA = {}\n"
        "def alpha(dev):\n"
        "    if dev not in _ALPHA:\n"
        "        _ALPHA[dev] = torch.ones((1,), dtype=torch.float32, device=dev)\n"
        "    return _ALPHA[dev]\n"
    )
    assert (
        len(
            _find_unregistered_global_cuda_tensor_dicts(bad_unannotated, "synthetic.py")
        )
        == 1
    )

    good_program_cache = ast.parse(
        "import torch\n"
        "from b12x._lib.program_cache import register_program_cache\n"
        "_PROGS = {}\n"
        "register_program_cache(_PROGS)\n"
        "def compile_it(dev):\n"
        "    _ = torch.empty((1,), device=dev)\n"
        "    _PROGS[dev] = object()\n"
    )
    assert (
        _find_unregistered_global_cuda_tensor_dicts(good_program_cache, "synthetic.py")
        == []
    )

    good_cpu_dict = ast.parse(
        "import torch\n"
        "_CPU = {}\n"
        "def get_cpu():\n"
        "    _CPU[0] = torch.ones((4,), device='cpu')\n"
        "    return _CPU[0]\n"
    )
    assert (
        _find_unregistered_global_cuda_tensor_dicts(good_cpu_dict, "synthetic.py") == []
    )

    bad_defaultdict_nested = ast.parse(
        "from collections import defaultdict\n"
        "import torch\n"
        "_NESTED = defaultdict(dict)\n"
        "def store(dev, key):\n"
        "    _NESTED[dev][key] = torch.ones((1,), device=dev)\n"
    )
    assert (
        len(
            _find_unregistered_global_cuda_tensor_dicts(
                bad_defaultdict_nested, "synthetic.py"
            )
        )
        == 1
    )

    bad_update = ast.parse(
        "import torch\n"
        "_UPD = {}\n"
        "def store(dev):\n"
        "    _UPD.update({dev: torch.zeros((1,), device=dev)})\n"
    )
    assert (
        len(_find_unregistered_global_cuda_tensor_dicts(bad_update, "synthetic.py"))
        == 1
    )

    bad_bitor = ast.parse(
        "import torch\n"
        "_OR = {}\n"
        "def store(dev):\n"
        "    _OR |= {dev: torch.zeros((1,), device=dev)}\n"
    )
    assert (
        len(_find_unregistered_global_cuda_tensor_dicts(bad_bitor, "synthetic.py")) == 1
    )


def test_device_constants_allocator_calling_convention():
    from b12x._lib import device_constants
    from b12x._lib.quant import lut_e4m3
    from b12x.moe.fused_moe import trellis_layout

    kw_calls: list[tuple[tuple[int, ...], torch.dtype, torch.device]] = []
    pos_kw_calls: list[tuple[tuple[int, ...], torch.dtype, torch.device]] = []

    def kw_only_alloc(
        shape: tuple[int, ...], *, dtype: torch.dtype, device: torch.device
    ) -> torch.Tensor:
        kw_calls.append((tuple(shape), dtype, torch.device(device)))
        return torch.empty(shape, dtype=dtype, device=device)

    def pos_or_kw_alloc(
        shape: tuple[int, ...], dtype: torch.dtype, device: torch.device
    ) -> torch.Tensor:
        pos_kw_calls.append((tuple(shape), dtype, torch.device(device)))
        return torch.empty(shape, dtype=dtype, device=device)

    extent = trellis_layout.TrellisExtent(
        global_intermediate_size=128,
        first_slot=0,
        slot_count=4,
    )

    # Every allocator matching ConstantAllocator works via both allocate= and scoped hook.
    for alloc_fn, log in (
        (kw_only_alloc, kw_calls),
        (pos_or_kw_alloc, pos_kw_calls),
        (torch.empty, None),
    ):
        before = 0 if log is None else len(log)
        t1 = device_constants.allocate_constant(
            (4,), dtype=torch.float32, device="cpu", allocate=alloc_fn
        )
        t2 = device_constants.copy_to_device_constant(
            torch.arange(4, dtype=torch.int32), "cpu", allocate=alloc_fn
        )
        with device_constants.persistent_constant_allocator(None):
            t3 = lut_e4m3.lut_e4m3_direct_table("cpu", allocate=alloc_fn)
        t4 = trellis_layout.intermediate_hadamard_sign_table(
            extent=extent, device="cpu", allocate=alloc_fn
        )
        assert t1.shape == (4,) and t2.tolist() == [0, 1, 2, 3]
        assert t3.shape == (3 * (1 << 16),) and t4.shape == (8, 3 * 128)
        if log is not None:
            assert len(log) - before == 4

        before_scoped = 0 if log is None else len(log)
        with device_constants.persistent_constant_allocator(alloc_fn):
            s1 = device_constants.allocate_constant(
                (2,), dtype=torch.float16, device="cpu"
            )
            s2 = lut_e4m3.lut_e4m3_direct_table("cpu")
            s3 = trellis_layout.intermediate_hadamard_sign_table(
                extent=extent, device="cpu"
            )
        assert s1.shape == (2,) and s2.shape == (3 * (1 << 16),)
        assert s3.shape == (8, 3 * 128)
        if log is not None:
            assert len(log) - before_scoped == 3


def test_migrated_caches_use_central_device_constants_registry():
    from b12x._lib import device_constants
    from b12x._lib.dense_gemm import buffers as dense_buffers
    from b12x._lib.quant import iq2_xs, lut_e4m3, lut_fp16
    from b12x.attention._shared.contiguous import api as contig_api
    from b12x.gemm._shared import wo_mxfp8
    from b12x.gemm.blockscaled import _linear as blockscaled_linear
    from b12x.moe._shared.kernels.w4a16.kernel import buffers as w4a16_buffers
    from b12x.moe.fused_moe import trellis_layout
    from b12x.quantization.mxfp6 import fp6_checkpoint

    assert not hasattr(dense_buffers, "_ALPHA_ONE_CACHE")
    assert not hasattr(wo_mxfp8, "_ALPHA_ONE_CACHE")
    assert wo_mxfp8._cached_alpha_one is dense_buffers._cached_alpha_one
    assert not hasattr(blockscaled_linear, "_UNIT_SCALE_MMA_CACHE")
    assert not hasattr(blockscaled_linear, "_UNIT_BLOCK_SCALE_CACHE")
    assert not hasattr(contig_api, "_ATTENTION_SINK_PLACEHOLDERS")
    assert not hasattr(iq2_xs, "_DEVICE_TABLES")
    assert not hasattr(lut_e4m3, "_LUT_E4M3_VALUE_TABLE_DEVICE")
    assert not hasattr(lut_e4m3, "_LUT_E4M3_DIRECT_TABLE_DEVICE")
    assert not hasattr(lut_fp16, "_LUT_FP16_SEGMENT_TABLE_DEVICE")
    assert not hasattr(w4a16_buffers, "_ROT_SCALES_DUMMY")
    assert not hasattr(trellis_layout, "_INTERMEDIATE_SIGN_TABLE_CACHE")
    assert not hasattr(fp6_checkpoint, "_FP6_ROUND_CACHE")

    # Persistent allocator hook intercepts CPU/device allocations and isolates scopes.
    allocations: list[tuple[tuple[int, ...], torch.dtype, torch.device]] = []

    def tracking_allocator(shape, dtype, device):
        allocations.append((tuple(shape), dtype, torch.device(device)))
        return torch.empty(shape, dtype=dtype, device=device)

    with device_constants.persistent_constant_allocator(tracking_allocator) as scope:
        alpha = dense_buffers._cached_alpha_one("cpu")
        assert dense_buffers.alpha_one_resident("cpu") is alpha
        assert wo_mxfp8._cached_alpha_one("cpu") is alpha
        lut_val = lut_e4m3.lut_e4m3_value_table("cpu")
        assert lut_e4m3.lut_e4m3_value_table_resident("cpu") is lut_val
        lut_dir = lut_e4m3.lut_e4m3_direct_table("cpu")
        assert lut_e4m3.lut_e4m3_direct_table_resident("cpu") is lut_dir
        lut_seg = lut_fp16.lut_fp16_segment_table("cpu")
        assert lut_fp16.lut_fp16_segment_table_resident("cpu") is lut_seg
        iq2 = iq2_xs.iq2_xs_execution_lut("cpu", prepare=True)
        assert iq2_xs.iq2_xs_execution_lut_resident("cpu") is iq2
        rot = w4a16_buffers._rot_scales_dummy(torch.device("cpu"))
        assert rot.shape == (1,) and rot.dtype == torch.float16
        fp6 = fp6_checkpoint._fp6_round_tables("e2m3", torch.device("cpu"))
        assert len(fp6) == 3
        assert len(scope) == 7
        assert len(allocations) == 9  # 6 single-tensor constants + 3 tensors for fp6

    # Exiting the persistent scope isolates its entries from the process default scope.
    assert dense_buffers.alpha_one_resident("cpu") is not alpha


def test_removed_dsa_and_paged_lru_tensor_singletons_and_active_width():
    from b12x.attention.dsa_indexer import _impl, contiguous_kernel, kernel
    from b12x.attention.paged import _forward

    assert not hasattr(_impl, "_cached_width_cap_tensor")
    assert not hasattr(contiguous_kernel, "_dummy_contiguous_k_tma_desc_ptrs")
    assert not hasattr(kernel, "_dummy_paged_index_k_tma_desc_ptrs")
    assert not hasattr(kernel, "_cached_int32_scalar")
    assert not hasattr(_forward, "_dummy_plane_tma_desc_ptrs")

    seqlens = torch.tensor([128, 1024, 512], dtype=torch.int32)
    first = _impl._make_active_width_tensor(seqlens_per_query=seqlens, width=512)
    second = _impl._make_active_width_tensor(seqlens_per_query=seqlens, width=512)
    assert first.tolist() == [512]
    assert second.tolist() == [512]
    assert first.data_ptr() != second.data_ptr()

    unclamped = _impl._make_active_width_tensor(seqlens_per_query=seqlens, width=2048)
    assert unclamped.tolist() == [1024]


def test_device_constants_allocator_hook_keeps_transient_mempool_clean():
    if not torch.cuda.is_available():
        pytest.skip("CUDA is unavailable")

    from b12x._lib import device_constants
    from b12x._lib.dense_gemm import buffers as dense_buffers
    from b12x._lib.quant import lut_e4m3
    from b12x.attention._shared.contiguous import api as contig_api
    from b12x.moe._shared.kernels.w4a16.kernel import buffers as w4a16_buffers

    device = torch.device("cuda", 0)
    persistent_backing: list[torch.Tensor] = []
    persistent_pool = torch.cuda.MemPool()
    transient_pool = torch.cuda.MemPool()

    def persistent_alloc(shape, *, dtype, device):
        # Allocate into a distinct persistent pool outside the active transient pool.
        with torch.cuda.use_mem_pool(persistent_pool, device=device):
            t = torch.empty(shape, dtype=dtype, device=device)
        persistent_backing.append(t)
        return t

    with device_constants.persistent_constant_allocator(persistent_alloc) as scope:
        with torch.cuda.use_mem_pool(transient_pool, device=device):
            alpha = dense_buffers._cached_alpha_one(device)
            sink = contig_api._attention_sink_placeholder(0)
            lut = lut_e4m3.lut_e4m3_direct_table(device)
            rot = w4a16_buffers._rot_scales_dummy(device)

        torch.cuda.synchronize(device)
        # Transient pool must contain zero pinned active blocks.
        active_transient = [
            blk
            for seg in torch.cuda.memory_snapshot(
                transient_pool.id, include_traces=False
            )
            for blk in seg["blocks"]
            if blk["state"] != "inactive"
        ]
        assert active_transient == []

        # Cached constants live in persistent_pool and survive transient_pool release.
        del transient_pool
        torch.cuda.empty_cache()
        assert float(alpha.item()) == 1.0
        assert float(sink.item()) == 0.0
        assert lut.shape == (3 * (1 << 16),)
        assert float(rot.item()) == 0.0
        assert len(scope) == 4
        scope.clear()


def test_active_width_and_scalar_fill_respect_cuda_mempool_and_graph_capture():
    if not torch.cuda.is_available():
        pytest.skip("CUDA is unavailable")

    from b12x.attention.dsa_indexer import _impl

    device = torch.device("cuda")
    seqlens = torch.tensor([64, 4096], dtype=torch.int32, device=device)

    pool_a = torch.cuda.MemPool()
    pool_b = torch.cuda.MemPool()
    with torch.cuda.use_mem_pool(pool_a):
        width_a = _impl._make_active_width_tensor(seqlens_per_query=seqlens, width=2048)
        scalar_a = torch.full((1,), 1, dtype=torch.int32, device=device)
    with torch.cuda.use_mem_pool(pool_b):
        width_b = _impl._make_active_width_tensor(seqlens_per_query=seqlens, width=2048)
        scalar_b = torch.full((1,), 1, dtype=torch.int32, device=device)
    assert width_a.data_ptr() != width_b.data_ptr()
    assert scalar_a.data_ptr() != scalar_b.data_ptr()
    assert int(width_a.item()) == 2048
    assert int(width_b.item()) == 2048

    # Verify fresh device-side fill and active-width clamping capture cleanly.
    stream = torch.cuda.Stream(device=device)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.stream(stream):
        _impl._make_active_width_tensor(seqlens_per_query=seqlens, width=512)
        torch.full((1,), 1, dtype=torch.int32, device=device)
        torch.zeros((1,), dtype=torch.int64, device=device)
    stream.synchronize()
    with torch.cuda.graph(graph, stream=stream):
        captured_width = _impl._make_active_width_tensor(
            seqlens_per_query=seqlens, width=512
        )
        captured_scalar = torch.full((1,), 1, dtype=torch.int32, device=device)
        captured_dummy = torch.zeros((1,), dtype=torch.int64, device=device)
    graph.replay()
    torch.cuda.synchronize(device)
    assert int(captured_width.item()) == 512
    assert int(captured_scalar.item()) == 1
    assert int(captured_dummy.item()) == 0
