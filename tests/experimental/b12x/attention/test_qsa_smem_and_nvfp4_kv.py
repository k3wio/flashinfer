# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Tests for shape-adaptive QSA stable selection, 4-warp QK^T, and NVFP4 KV caches."""

from __future__ import annotations

import math

import pytest
import torch
import torch.nn.functional as F

from b12x.attention import paged_kv_write, qsa
from b12x.attention.paged._selected_forward import (
    launch_selected_paged_gqa_direct,
    launch_sparse_gqa_merge,
    launch_sparse_gqa_split,
)
from b12x.attention.paged._selected_forward_config import SELECTION_WIDTH
from b12x.attention.paged_kv_write._tuning import PagedKVWriteQuery
from b12x.attention.qsa._stable_select_cute import launch_stable_selection
from b12x.preparation import PreparationSession, PreparedCall


def _require_sm120() -> torch.device:
    if not torch.cuda.is_available():
        pytest.skip("CUDA device required")
    major, minor = torch.cuda.get_device_capability(0)
    if (major, minor) not in ((12, 0), (12, 1)):
        pytest.skip(f"SM120/121 required, got SM{major}{minor}")
    return torch.device("cuda:0")


def _dequant_nvfp4(packed_u8: torch.Tensor) -> torch.Tensor:
    lut = torch.tensor(
        [
            0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0,
            -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0,
        ],
        device=packed_u8.device,
        dtype=torch.float32,
    )
    *prefix, last = packed_u8.shape
    head_dim = last * 16 // 9
    data = packed_u8[..., : head_dim // 2]
    scales = packed_u8[..., head_dim // 2 :].view(torch.float8_e4m3fn).float()
    lo = lut[(data & 0x0F).long()]
    hi = lut[((data >> 4) & 0x0F).long()]
    vals = torch.stack([lo, hi], dim=-1).reshape(*prefix, head_dim // 16, 16)
    return (vals * scales.unsqueeze(-1)).reshape(*prefix, head_dim)


def _ref_stable_select(
    scores: torch.Tensor,
    lengths: torch.Tensor,
    prior_ids: torch.Tensor,
    eligible: torch.Tensor,
    group_offset: int,
    budget: int,
    input_order: bool,
    indices_only: bool,
) -> tuple[torch.Tensor, torch.Tensor]:
    rows = scores.shape[0]
    out_vals = torch.full(
        (rows, budget), float("-inf"), device=scores.device, dtype=torch.float32
    )
    out_ids = torch.full((rows, budget), -1, device=scores.device, dtype=torch.int32)
    for r in range(rows):
        length = int(lengths[r].item())
        carry = min(min(int(eligible[r].item()), group_offset), budget)
        row_scores = scores[r, :length]
        if length <= budget:
            for c in range(length):
                gid = (
                    int(prior_ids[r, c].item())
                    if c < carry
                    else (group_offset + c - carry)
                )
                out_ids[r, c] = gid
                if not indices_only:
                    out_vals[r, c] = row_scores[c]
        else:
            cutoff = torch.topk(row_scores, budget, sorted=False).values.min().item()
            gt_idx = torch.nonzero(row_scores > cutoff, as_tuple=False).flatten()
            eq_idx = torch.nonzero(row_scores == cutoff, as_tuple=False).flatten()
            chosen_eq = eq_idx[: budget - gt_idx.numel()]
            chosen = (
                torch.sort(torch.cat([gt_idx, chosen_eq])).values
                if input_order
                else torch.cat([gt_idx, chosen_eq])
            )
            for j, col in enumerate(chosen.tolist()):
                gid = (
                    int(prior_ids[r, col].item())
                    if col < carry
                    else (group_offset + col - carry)
                )
                out_ids[r, j] = gid
                out_vals[r, j] = row_scores[col]
    return out_vals, out_ids


def test_qsa_nvfp4_cache_requirements_and_query_validation():
    fp8_req = qsa.cache_requirements(
        main_page_size=64,
        kv_heads=1,
        head_dim=256,
        position_axes=3,
        max_speculative_tokens=7,
        kv_dtype=torch.float8_e4m3fn,
    )
    for nvfp4_spec in ("nvfp4", "uint8", torch.uint8):
        nv_req = qsa.cache_requirements(
            main_page_size=64,
            kv_heads=1,
            head_dim=256,
            position_axes=3,
            max_speculative_tokens=7,
            kv_dtype=nvfp4_spec,
        )
        assert nv_req.kv_dtype == torch.uint8
        assert nv_req.dtype == torch.bfloat16
        assert nv_req.main_k_page_shape == (64, 1, 144)
        assert nv_req.main_v_page_shape == (64, 1, 144)
        assert nv_req.compressed_page_shape == fp8_req.compressed_page_shape
        assert nv_req.main_kv_page_nbytes == 2 * 64 * 144
        assert fp8_req.main_kv_page_nbytes / nv_req.main_kv_page_nbytes == pytest.approx(
            256 / 144
        )

    valid_query = PagedKVWriteQuery(
        num_kv_heads=1,
        head_dim_k=256,
        head_dim_v=256,
        page_size=64,
        kv_dtype="nvfp4",
    )
    assert valid_query.kv_dtype == "nvfp4"
    with pytest.raises(ValueError, match="16-byte aligned"):
        PagedKVWriteQuery(
            num_kv_heads=1,
            head_dim_k=128,
            head_dim_v=128,
            page_size=64,
            kv_dtype="nvfp4",
        )


@pytest.mark.parametrize("input_order,indices_only", [(False, False), (True, False), (True, True)])
@pytest.mark.parametrize("rows_mode", ["wide", "compact"])
def test_stable_selection_bit_exact_wide_and_compact(input_order, indices_only, rows_mode):
    device = _require_sm120()
    torch.manual_seed(17)
    budget = 512
    group_offset = 0 if indices_only else 1024
    if rows_mode == "wide":
        length_list = [128, 512, 513, 1027, 4099, 16384, 32768]
        unaligned = True
    else:
        length_list = [4096] * 160
        length_list[0] = 512
        length_list[1] = 515
        length_list[-1] = 4093
        unaligned = False
    rows = len(length_list)
    max_len = max(length_list)
    stride = max_len + (1 if unaligned else 0)
    buf = torch.randn(rows, stride + 4, device=device, dtype=torch.float32)
    scores = buf[:, 1 : 1 + stride] if unaligned else buf[:, :stride]
    scores = torch.round(scores * 4.0) / 4.0
    lengths = torch.tensor(length_list, device=device, dtype=torch.int32)
    prior_ids = (
        torch.arange(budget, device=device, dtype=torch.int32)
        .unsqueeze(0)
        .expand(rows, -1)
        .contiguous()
        * 5
        + 1
    )
    eligible = torch.full((rows,), budget, device=device, dtype=torch.int32)
    topk_values = torch.full((rows, budget), float("-inf"), device=device, dtype=torch.float32)
    for r, length in enumerate(length_list):
        k = min(length, budget)
        topk_values[r, :k] = torch.topk(scores[r, :length], k, sorted=False).values
    out_vals = torch.empty((rows, budget), device=device, dtype=torch.float32)
    out_ids = torch.empty((rows, budget), device=device, dtype=torch.int32)
    launch_stable_selection(
        scores=scores,
        merge_lengths=lengths,
        prior_ids=prior_ids,
        eligible_counts=eligible,
        topk_values=topk_values,
        stable_values=out_vals,
        stable_ids=out_ids,
        group_offset=group_offset,
        group_budget=budget,
        input_order=input_order,
        indices_only=indices_only,
    )
    check_rows = list(range(rows)) if rows_mode == "wide" else [0, 1, 63, 128, rows - 1]
    ref_vals, ref_ids = _ref_stable_select(
        scores[check_rows],
        lengths[check_rows],
        prior_ids[check_rows],
        eligible[check_rows],
        group_offset,
        budget,
        input_order,
        indices_only,
    )
    assert torch.equal(out_ids[check_rows], ref_ids)
    if not indices_only:
        assert torch.equal(out_vals[check_rows], ref_vals)


@pytest.mark.parametrize("q_heads,kv_warps", [(12, 2), (24, 2), (12, 4)])
def test_selected_forward_4warp_qk_and_nvfp4_roundtrip(q_heads, kv_warps):
    device = _require_sm120()
    torch.manual_seed(42)
    rows, kv_heads, head_dim = 6, 1, 256
    page_size, num_pages = 64, 32
    q = torch.randn(rows, q_heads, head_dim, device=device, dtype=torch.bfloat16) * 0.5
    k_bf16 = torch.randn(num_pages * page_size, kv_heads, head_dim, device=device, dtype=torch.bfloat16) * 0.5
    v_bf16 = torch.randn(num_pages * page_size, kv_heads, head_dim, device=device, dtype=torch.bfloat16) * 0.5
    k_bf16[0, 0, :16] = 0.0
    k_bf16[0, 0, 16:32] = 0.003
    k_bf16[0, 0, 32:48] = 5000.0

    k_nv = torch.zeros(num_pages, page_size, kv_heads, 144, device=device, dtype=torch.uint8)
    v_nv = torch.zeros_like(k_nv)
    slots = torch.arange(num_pages * page_size, device=device, dtype=torch.int64)
    wplan = paged_kv_write.plan(
        paged_kv_write.Caps(
            device=device,
            num_kv_heads=kv_heads,
            head_dim_k=head_dim,
            head_dim_v=head_dim,
            page_size=page_size,
            kv_dtype="nvfp4",
        )
    )
    wargs = dict(key=k_bf16, value=v_bf16, k_cache=k_nv, v_cache=v_nv, slot_mapping=slots)
    with PreparationSession(device=device, compile_workers=1, autotune=False) as sess:
        sess.prepare(
            (wplan.request(name=f"nvfp4_w_{q_heads}_{kv_warps}", prepare_call=lambda st: PreparedCall(run=lambda: st.run(**wargs))),)
        )
        paged_kv_write.run(wplan, **wargs)
        torch.cuda.synchronize()

    k_dq = _dequant_nvfp4(k_nv).bfloat16()
    v_dq = _dequant_nvfp4(v_nv).bfloat16()
    assert torch.all(k_dq[0, 0, 0, :16] == 0.0)
    assert k_dq[0, 0, 0, 16:32].abs().mean().item() > 0.002
    assert torch.isfinite(k_dq[0, 0, 0, 32:48]).all()

    block_table = torch.arange(num_pages, device=device, dtype=torch.int32).view(2, 16)
    req_ids = torch.tensor([0, 1, -1, 0, 1, 0], device=device, dtype=torch.int32)
    q_pos = torch.tensor([900, 1000, 500, 10, 500, 1020], device=device, dtype=torch.int64)
    sel_pos = torch.full((rows, SELECTION_WIDTH), -1, device=device, dtype=torch.int32)
    for r in range(rows):
        if req_ids[r] >= 0:
            n_valid = min(int(q_pos[r].item()) + 1, SELECTION_WIDTH)
            sel_pos[r, :n_valid] = torch.arange(n_valid, device=device, dtype=torch.int32)
    scale = 1.0 / math.sqrt(head_dim)

    out_dq = torch.empty_like(q)
    lse_dq = torch.empty(rows, q_heads, device=device, dtype=torch.float32)
    launch_selected_paged_gqa_direct(
        query=q, key_cache=k_dq, value_cache=v_dq,
        k_descale=None, v_descale=None, block_table=block_table,
        request_ids=req_ids, selected_positions=sel_pos, query_positions=q_pos,
        output=out_dq, output_lse=lse_dq, softmax_scale=scale, kv_warps=kv_warps,
    )
    out_nv = torch.empty_like(q)
    lse_nv = torch.empty(rows, q_heads, device=device, dtype=torch.float32)
    launch_selected_paged_gqa_direct(
        query=q, key_cache=k_nv, value_cache=v_nv,
        k_descale=None, v_descale=None, block_table=block_table,
        request_ids=req_ids, selected_positions=sel_pos, query_positions=q_pos,
        output=out_nv, output_lse=lse_nv, softmax_scale=scale, kv_warps=kv_warps,
    )
    assert torch.equal(out_nv, out_dq)
    assert torch.equal(lse_nv, lse_dq)
    assert torch.all(out_nv[2] == 0.0)
    assert torch.all(torch.isneginf(lse_nv[2]))

    if kv_warps == 2:
        splits = 8
        po = torch.empty(rows, splits, q_heads, head_dim, device=device, dtype=torch.float32)
        pl = torch.empty(rows, splits, q_heads, device=device, dtype=torch.float32)
        out_sp = torch.empty_like(q)
        lse_sp = torch.empty(rows, q_heads, device=device, dtype=torch.float32)
        launch_sparse_gqa_split(
            query=q, key_cache=k_nv, value_cache=v_nv,
            k_descale=None, v_descale=None, block_table=block_table,
            request_ids=req_ids, selected_positions=sel_pos, query_positions=q_pos,
            partial_output=po, partial_lse=pl, softmax_scale=scale, splits=splits,
        )
        launch_sparse_gqa_merge(
            partial_output=po, partial_lse=pl, output=out_sp, output_lse=lse_sp,
            rows=rows, splits=splits,
        )
        assert (out_sp.float() - out_dq.float()).abs().max().item() < 0.01
        assert torch.all(out_sp[2] == 0.0)
        assert torch.all(torch.isneginf(lse_sp[2]))


def test_qsa_nvfp4_cuda_graph_and_long_context_needle_retrieval():
    device = _require_sm120()
    M, batch, ctx, page_size = 8, 1, 65536, 64
    table_w = ctx // page_size
    hist_pages = table_w - 1
    num_pages = table_w + 1

    def run_once(kv_dtype_arg):
        torch.manual_seed(314)
        req = qsa.cache_requirements(
            main_page_size=page_size, kv_heads=1, head_dim=256,
            position_axes=3, max_speculative_tokens=7, kv_dtype=kv_dtype_arg,
        )
        caps = qsa.Caps(
            device=device, max_batch=batch, max_raw_state_slots=batch + 1,
            max_q_rows=M, max_seq_len=ctx, num_main_cache_pages=num_pages,
            num_compressed_cache_pages=num_pages, main_page_size=page_size,
            compressed_page_size=page_size // 4, max_speculative_tokens=7,
            q_heads=12, kv_heads=1, position_axes=3,
            mrope_sections=(11, 11, 10), mrope_interleaved=True,
            rms_norm_eps=1e-6, kv_dtype=kv_dtype_arg,
        )
        k_bf16 = torch.randn(num_pages, page_size, 1, 256, dtype=torch.bfloat16, device=device) * 0.4
        v_bf16 = torch.randn(num_pages, page_size, 1, 256, dtype=torch.bfloat16, device=device) * 0.4
        # Plant a strong needle key/value at logical position 20000 (group 5000).
        needle_pos = 20000
        needle_page, needle_off = divmod(needle_pos, page_size)
        needle_vec = torch.ones(256, dtype=torch.bfloat16, device=device) * 1.5
        k_bf16[needle_page, needle_off, 0] = needle_vec
        v_bf16[needle_page, needle_off, 0] = -needle_vec

        if req.kv_dtype == torch.uint8:
            main_k = torch.zeros((num_pages, *req.main_k_page_shape), dtype=torch.uint8, device=device)
            main_v = torch.zeros_like(main_k)
            wplan = paged_kv_write.plan(
                paged_kv_write.Caps(
                    device=device, num_kv_heads=1, head_dim_k=256, head_dim_v=256,
                    page_size=page_size, kv_dtype="nvfp4",
                )
            )
            wargs = dict(
                key=k_bf16.reshape(-1, 1, 256),
                value=v_bf16.reshape(-1, 1, 256),
                k_cache=main_k,
                v_cache=main_v,
                slot_mapping=torch.arange(num_pages * page_size, device=device, dtype=torch.int64),
            )
            with PreparationSession(device=device, compile_workers=1, autotune=False) as ws:
                ws.prepare((wplan.request(name="w_needle", prepare_call=lambda st: PreparedCall(run=lambda: st.run(**wargs))),))
                paged_kv_write.run(wplan, **wargs)
        else:
            main_k = k_bf16.to(req.kv_dtype)
            main_v = v_bf16.to(req.kv_dtype)

        comp_k = torch.randn((num_pages, *req.compressed_page_shape), dtype=torch.bfloat16, device=device) * 0.1
        comp_k[needle_page, needle_off // 4] = 4.0  # guarantee needle group is selected
        raw_k = torch.zeros((batch + 1, *req.raw_k_ring_shape), dtype=torch.bfloat16, device=device)
        raw_pos = torch.full((batch + 1, *req.raw_logical_positions_shape), -1, dtype=torch.int64, device=device)
        raw_rope = torch.full((batch + 1, *req.raw_rope_positions_shape), -1, dtype=torch.int64, device=device)
        raw_start = torch.full((batch + 1,), -1, dtype=torch.int64, device=device)
        main_bt = torch.arange(table_w, dtype=torch.int32, device=device).unsqueeze(0)
        comp_bt = main_bt.clone()
        raw_slots = torch.zeros(batch, dtype=torch.int64, device=device)
        iq_norm = torch.ones(128, dtype=torch.float32, device=device)
        ik_norm = torch.ones(128, dtype=torch.float32, device=device)
        cos = torch.ones(ctx, 32, dtype=torch.bfloat16, device=device)
        sin = torch.zeros(ctx, 32, dtype=torch.bfloat16, device=device)
        q_in = needle_vec.view(1, 1, 256).expand(M, 12, 256).contiguous()
        iq = torch.ones(M, 4, 128, dtype=torch.bfloat16, device=device)
        ik = torch.zeros(M, 128, dtype=torch.bfloat16, device=device)
        out = torch.empty_like(q_in)
        sel_out = torch.full((M, req.selection_width), -1, dtype=torch.int32, device=device)
        req_ids = torch.zeros(M, dtype=torch.int64, device=device)
        hist_len = hist_pages * page_size
        q_pos = hist_len + torch.arange(M, dtype=torch.int64, device=device)
        rope_pos = q_pos[:, None].expand(M, 3).contiguous()
        qsl = torch.tensor([0, M], dtype=torch.int32, device=device)
        seq_lens = torch.tensor([hist_len + M], dtype=torch.int32, device=device)
        acc = torch.tensor([1], dtype=torch.int32, device=device)
        pref = torch.tensor([False], dtype=torch.bool, device=device)
        descale = torch.ones(1, dtype=torch.float32, device=device)

        binding_kw = dict(
            main_k_cache=main_k, main_v_cache=main_v, compressed_k_cache=comp_k,
            raw_k_ring=raw_k, raw_logical_positions=raw_pos, raw_rope_positions=raw_rope,
            raw_interval_start_positions=raw_start, main_block_table=main_bt,
            compressed_block_table=comp_bt, raw_state_slot_ids=raw_slots,
            index_q_norm_weight=iq_norm, index_k_norm_weight=ik_norm,
            rope_cos=cos, rope_sin=sin, output=out, selected_positions=sel_out,
            k_descale=descale, v_descale=descale,
        )
        inv = qsa.invocation_from_tensors(
            caps, request_ids=req_ids, rope_positions=rope_pos,
            index_query=iq, raw_index_key=ik,
            **{k: binding_kw[k] for k in binding_kw if k not in ("output", "selected_positions", "k_descale", "v_descale")},
        )
        plan = qsa.plan(caps, invocation=inv)
        dyn = dict(
            query=q_in, index_query=iq, raw_index_key=ik, request_ids=req_ids,
            query_positions=q_pos, rope_positions=rope_pos, sequence_lengths=seq_lens,
            query_start_loc=qsl, num_accepted_tokens=acc, is_prefilling=pref,
        )
        with PreparationSession(device=device, compile_workers=1, autotune=False) as sess:
            def prep(mat):
                scr = {s.name: torch.empty(s.nbytes, dtype=torch.uint8, device=device) for s in mat.scratch_specs()}
                b = mat.bind_for_preparation(scratch=scr, **binding_kw)
                return PreparedCall(run=lambda: mat.run_for_preparation(b, **dyn))
            sess.prepare((plan.request(name=f"qsa_needle_{kv_dtype_arg}", prepare_call=prep),))
            scr = {s.name: torch.empty(s.nbytes, dtype=torch.uint8, device=device) for s in plan.scratch_specs()}
            binding = qsa.bind(plan, scratch=scr, **binding_kw)
            qsa.run(binding, **dyn)
            torch.cuda.synchronize()
            g = torch.cuda.CUDAGraph()
            with torch.cuda.graph(g):
                qsa.run(binding, **dyn)
            out.fill_(123.0)
            sel_out.fill_(-99)
            g.replay()
            torch.cuda.synchronize()
        return out.clone(), sel_out.clone()

    out_fp8, sel_fp8 = run_once("float8_e4m3fn")
    out_nv4, sel_nv4 = run_once("nvfp4")
    # Compressed selector keys remain BF16 -> selected_positions are bit-exact.
    assert torch.equal(sel_fp8, sel_nv4)
    assert (sel_nv4 == 20000).any()
    cos = F.cosine_similarity(out_nv4.float().flatten(), out_fp8.float().flatten(), dim=0).item()
    assert cos > 0.995
