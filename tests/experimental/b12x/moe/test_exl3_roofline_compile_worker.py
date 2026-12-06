"""CPU regression tests for EXL3 roofline compilation in CPU-only compiler workers."""

from __future__ import annotations

from contextlib import nullcontext

import torch

from b12x.moe._shared.kernels import exl3_roofline_launch as erl


def _stub_compile_env(monkeypatch, *, cuda_initialized: bool):
    lut_calls: list[torch.device] = []
    sentinel_lut = torch.empty((1,), dtype=torch.uint8)

    monkeypatch.setattr(torch.cuda, "is_initialized", lambda: cuda_initialized)
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda _dev: (12, 0))
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: False)
    monkeypatch.setattr(torch.cuda, "device", lambda _ordinal: nullcontext())
    monkeypatch.setattr(erl, "get_num_sm", lambda _device: 188)
    monkeypatch.setattr(erl, "current_cuda_stream", lambda: None)
    monkeypatch.setattr(
        erl,
        "b12x_compile",
        lambda *args, **kwargs: ("compiled", kwargs.get("compile_spec")),
    )
    monkeypatch.setattr(
        erl,
        "compile_w4a16_route_pack_launches",
        lambda **kwargs: ("route_pack", kwargs["tokens"], kwargs["block_size"]),
    )

    def fake_lut(device):
        lut_calls.append(device)
        return sentinel_lut

    monkeypatch.setattr(erl, "lut_e4m3_direct_table", fake_lut)
    return lut_calls, sentinel_lut


def test_compile_exl3_roofline_skips_direct_lut_when_cuda_uninitialized(monkeypatch):
    lut_calls, _ = _stub_compile_env(monkeypatch, cuda_initialized=False)
    launches = erl.compile_exl3_roofline_launches(
        capacity_tokens=8,
        hidden_size=512,
        intermediate_size=128,
        num_experts=8,
        top_k=2,
        trellis_bits=2,
        prefill_mode="w2a16",
        device=torch.device("cuda", 0),
    )
    assert lut_calls == []
    assert launches.direct_lut is None


def test_compile_exl3_roofline_materializes_direct_lut_when_cuda_initialized(
    monkeypatch,
):
    lut_calls, sentinel_lut = _stub_compile_env(monkeypatch, cuda_initialized=True)
    launches = erl.compile_exl3_roofline_launches(
        capacity_tokens=8,
        hidden_size=512,
        intermediate_size=128,
        num_experts=8,
        top_k=2,
        trellis_bits=2,
        prefill_mode="w2a16",
        device=torch.device("cuda", 0),
    )
    assert lut_calls == [torch.device("cuda", 0)]
    assert launches.direct_lut is sentinel_lut
