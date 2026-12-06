"""Central registry and persistent-allocator hook for device-resident constants.

Small immutable GPU lookup tables, unit scales, and placeholder scalars must not
live in ad-hoc module-global dicts or ``@lru_cache`` singletons: when first
materialized inside a transient memory pool (such as Ignition's
``CoreStorage.transient()``), an untracked allocation pins transient storage or
dangles after transient backing is unmapped.

All b12x device-resident constants register through this module. Callers that
own persistent export storage (such as ``CoreStorage.__enter__``) bind a
``DeviceConstantScope`` via ``persistent_constant_allocator(...)`` so every
constant materialized inside that scope allocates in persistent storage and is
isolated from process-global entries.
"""

from __future__ import annotations

from collections.abc import Callable
from contextlib import contextmanager
from contextvars import ContextVar
from threading import RLock
from typing import Protocol, TypeVar

import torch

T = TypeVar("T")


class ConstantAllocator(Protocol):
    """Allocator hook matching ``torch.empty(shape, dtype=..., device=...)``."""

    def __call__(
        self,
        shape: tuple[int, ...],
        *,
        dtype: torch.dtype,
        device: torch.device,
    ) -> torch.Tensor: ...


def _default_allocate(
    shape: tuple[int, ...],
    dtype: torch.dtype,
    device: torch.device,
) -> torch.Tensor:
    return torch.empty(shape, dtype=dtype, device=device)


def normalize_device(
    device: torch.device | str,
) -> tuple[torch.device, str, int | None]:
    """Return ``(resolved_device, device_type, device_index)`` without unnecessary CUDA init."""
    resolved = torch.device(device)
    index = resolved.index
    if resolved.type == "cuda" and index is None:
        index = torch.cuda.current_device()
        resolved = torch.device("cuda", index)
    return resolved, resolved.type, index


def _contains_cuda_tensor(value: object) -> bool:
    if isinstance(value, torch.Tensor):
        return value.is_cuda
    if isinstance(value, (tuple, list)):
        return any(_contains_cuda_tensor(item) for item in value)
    if isinstance(value, dict):
        return any(_contains_cuda_tensor(item) for item in value.values())
    return False


class DeviceConstantScope:
    """Isolated constant cache paired with an optional persistent tensor allocator."""

    def __init__(self, allocator: ConstantAllocator | None = None) -> None:
        self._allocator: ConstantAllocator | None = allocator
        self._entries: dict[tuple[object, ...], object] = {}
        self._lock = RLock()

    @property
    def allocator(self) -> ConstantAllocator | None:
        return self._allocator

    def lookup(self, full_key: tuple[object, ...]) -> object | None:
        with self._lock:
            return self._entries.get(full_key)

    def snapshot(self) -> dict[tuple[object, ...], object]:
        with self._lock:
            return dict(self._entries)

    def clear(self, *, name: str | None = None) -> None:
        with self._lock:
            if name is None:
                self._entries.clear()
                return
            stale = [key for key in self._entries if key and key[0] == name]
            for key in stale:
                del self._entries[key]

    def __len__(self) -> int:
        with self._lock:
            return len(self._entries)


_DEFAULT_SCOPE = DeviceConstantScope()
_ACTIVE_SCOPE: ContextVar[DeviceConstantScope | None] = ContextVar(
    "b12x_device_constant_scope",
    default=None,
)


def active_scope() -> DeviceConstantScope:
    """Return the active persistent-constant scope, or the process default scope."""
    scope = _ACTIVE_SCOPE.get()
    return _DEFAULT_SCOPE if scope is None else scope


@contextmanager
def persistent_constant_allocator(
    allocator: ConstantAllocator | None,
    *,
    scope: DeviceConstantScope | None = None,
):
    """Bind a persistent-constant allocator and isolated constant cache scope.

    The active scope is stored in a ``ContextVar``, so it is thread- and
    task-local and is not inherited by spawned ``CompilePool`` worker processes
    or newly created threads.

    Passing an existing ``scope`` re-enters the same cache across repeated
    ``with storage:`` entries while keeping allocations isolated from other
    scopes and from the process default cache.
    """
    if scope is None:
        scope = DeviceConstantScope(allocator)
    elif allocator is not None and scope._allocator is not allocator:
        raise ValueError("DeviceConstantScope allocator mismatch")
    token = _ACTIVE_SCOPE.set(scope)
    try:
        yield scope
    finally:
        _ACTIVE_SCOPE.reset(token)


def allocate_constant(
    shape: tuple[int, ...],
    *,
    dtype: torch.dtype,
    device: torch.device | str,
    allocate: ConstantAllocator | None = None,
) -> torch.Tensor:
    """Allocate a contiguous tensor through the explicit or active persistent allocator."""
    resolved, _, _ = normalize_device(device)
    if allocate is not None:
        return allocate(shape, dtype=dtype, device=resolved)
    hook = active_scope().allocator
    if hook is not None:
        return hook(shape, dtype=dtype, device=resolved)
    return _default_allocate(shape, dtype=dtype, device=resolved)


def copy_to_device_constant(
    cpu_tensor: torch.Tensor,
    device: torch.device | str,
    *,
    allocate: ConstantAllocator | None = None,
) -> torch.Tensor:
    """Copy a host constant tensor into persistent device storage."""
    src = cpu_tensor.contiguous()
    dst = allocate_constant(
        tuple(src.shape),
        dtype=src.dtype,
        device=device,
        allocate=allocate,
    )
    dst.copy_(src)
    return dst


def _make_alloc_fn(
    resolved_device: torch.device,
    *,
    allocate: ConstantAllocator | None = None,
):
    def _alloc(
        shape: tuple[int, ...],
        dtype: torch.dtype,
        device: torch.device | str | None = None,
    ) -> torch.Tensor:
        target = resolved_device if device is None else device
        return allocate_constant(
            shape,
            dtype=dtype,
            device=target,
            allocate=allocate,
        )

    return _alloc


def lookup_device_constant(
    name: str,
    device: torch.device | str,
    *,
    key: tuple[object, ...] = (),
) -> object | None:
    """Return a resident constant from the active scope without allocating."""
    _, dev_type, dev_index = normalize_device(device)
    return active_scope().lookup((name, dev_type, dev_index, *key))


def get_device_constant(
    name: str,
    device: torch.device | str,
    factory: Callable[[torch.device, Callable[..., torch.Tensor]], T],
    *,
    key: tuple[object, ...] = (),
    allocate: ConstantAllocator | None = None,
) -> T:
    """Return or persistently materialize a named device-resident constant."""
    resolved, dev_type, dev_index = normalize_device(device)
    full_key = (name, dev_type, dev_index, *key)
    scope = active_scope()
    with scope._lock:
        cached = scope._entries.get(full_key)
        if cached is not None:
            return cached  # type: ignore[return-value]
        if (
            dev_type == "cuda"
            and torch.cuda.is_initialized()
            and torch.cuda.is_current_stream_capturing()
        ):
            raise RuntimeError(
                f"b12x device constant {name!r} is not initialized for CUDA graph "
                "capture; prewarm before capturing"
            )
        alloc = _make_alloc_fn(resolved, allocate=allocate)
        value = factory(resolved, alloc)
        if (
            dev_type == "cuda"
            and torch.cuda.is_initialized()
            and _contains_cuda_tensor(value)
            and not torch.cuda.is_current_stream_capturing()
        ):
            # Make one-time constant initialization visible across all streams
            # before any auxiliary or capture stream consumes the cached pointer.
            torch.cuda.current_stream(resolved).synchronize()
        scope._entries[full_key] = value
        return value


def clear_device_constants(
    *,
    name: str | None = None,
    scope: DeviceConstantScope | None = None,
) -> None:
    """Clear resident constants in the given or active scope."""
    target = active_scope() if scope is None else scope
    target.clear(name=name)


def device_constant_snapshot(
    *,
    scope: DeviceConstantScope | None = None,
) -> dict[tuple[object, ...], object]:
    """Return a shallow snapshot of resident constants in the given or active scope."""
    target = active_scope() if scope is None else scope
    return target.snapshot()


__all__ = [
    "ConstantAllocator",
    "DeviceConstantScope",
    "active_scope",
    "allocate_constant",
    "clear_device_constants",
    "copy_to_device_constant",
    "device_constant_snapshot",
    "get_device_constant",
    "lookup_device_constant",
    "normalize_device",
    "persistent_constant_allocator",
]
