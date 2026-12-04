"""Host contract and SM120 CUDA parity tests for vectorized shape-adaptive QSA StableSelectionKernel."""

from __future__ import annotations

import ast
import inspect
from pathlib import Path

import pytest
import torch

import b12x.attention.qsa._contract as qsa_contract
from b12x._lib.runtime_control import kernel_resolution_guard
from b12x.attention import qsa
from b12x.attention.qsa import _stable_select_cute as select_mod
from b12x.preparation import PreparationSession, PreparedCall

from ..conftest import require_b12x


def _cuda_device() -> torch.device:
    require_b12x()
    return torch.device("cuda", torch.cuda.current_device())


def _ref_stable_select_vectorized(
    scores: torch.Tensor,
    lengths: torch.Tensor,
    prior_ids: torch.Tensor,
    eligible: torch.Tensor,
    topk_values: torch.Tensor,
    group_offset: int,
    budget: int,
    input_order: bool,
) -> tuple[torch.Tensor, torch.Tensor]:
    device = scores.device
    rows, width = scores.shape
    out_vals = torch.full(
        (rows, budget), -float("inf"), dtype=torch.float32, device=device
    )
    out_ids = torch.full((rows, budget), -1, dtype=torch.int32, device=device)

    col_budget = torch.arange(budget, device=device, dtype=torch.int32).unsqueeze(0)
    carry = eligible.clamp(max=group_offset).clamp(max=budget)

    short_mask = lengths <= budget
    if bool(short_mask.any().item()):
        short_rows = torch.nonzero(short_mask, as_tuple=False).flatten()
        s_len = lengths[short_rows].unsqueeze(1)
        s_carry = carry[short_rows].unsqueeze(1)
        in_len = col_budget < s_len
        use_prior = col_budget < s_carry
        gids = torch.where(
            use_prior,
            prior_ids[short_rows],
            group_offset + col_budget - s_carry,
        )
        out_ids[short_rows] = torch.where(
            in_len, gids, torch.tensor(-1, dtype=torch.int32, device=device)
        )
        avail = min(width, budget)
        vals_buf = torch.full(
            (short_rows.numel(), budget),
            -float("inf"),
            dtype=torch.float32,
            device=device,
        )
        vals_buf[:, :avail] = scores[short_rows, :avail]
        out_vals[short_rows] = torch.where(
            in_len,
            vals_buf,
            torch.tensor(-float("inf"), dtype=torch.float32, device=device),
        )

    long_mask = ~short_mask
    if bool(long_mask.any().item()):
        long_rows = torch.nonzero(long_mask, as_tuple=False).flatten()
        l_scores = scores[long_rows]
        l_lengths = lengths[long_rows].unsqueeze(1)
        l_carry = carry[long_rows].unsqueeze(1)
        l_prior = prior_ids[long_rows]
        cutoff = topk_values[long_rows].amin(dim=1, keepdim=True)
        cols = torch.arange(width, device=device, dtype=torch.int32).unsqueeze(0)
        valid = cols < l_lengths
        is_gt = valid & (l_scores > cutoff)
        is_eq = valid & (l_scores == cutoff)
        gt_count = is_gt.sum(dim=1, keepdim=True, dtype=torch.int32)
        need = budget - gt_count
        eq_rank = is_eq.to(torch.int32).cumsum(dim=1) - 1
        chosen_eq = is_eq & (eq_rank < need)
        chosen = is_gt | chosen_eq

        if input_order:
            nz = torch.nonzero(chosen, as_tuple=False)
            assert nz.shape[0] == long_rows.numel() * budget
            sel_cols = nz[:, 1].reshape(long_rows.numel(), budget).to(torch.int32)
            sel_vals = torch.gather(l_scores, 1, sel_cols.long())
            sel_gids = torch.where(
                sel_cols < l_carry,
                torch.gather(l_prior, 1, sel_cols.clamp(max=budget - 1).long()),
                group_offset + sel_cols - l_carry,
            )
            out_ids[long_rows] = sel_gids
            out_vals[long_rows] = sel_vals
        else:
            gt_dest = is_gt.to(torch.int32).cumsum(dim=1) - 1
            eq_dest = gt_count + eq_rank
            dest = torch.where(is_gt, gt_dest, eq_dest)
            nz = torch.nonzero(chosen, as_tuple=False)
            r_idx = nz[:, 0]
            c_idx = nz[:, 1]
            d_idx = dest[r_idx, c_idx].long()
            c_i32 = c_idx.to(torch.int32)
            r_carry = l_carry[r_idx, 0]
            gids = torch.where(
                c_i32 < r_carry,
                l_prior[r_idx, c_i32.clamp(max=budget - 1).long()],
                group_offset + c_i32 - r_carry,
            )
            l_out_ids = torch.full(
                (long_rows.numel(), budget), -1, dtype=torch.int32, device=device
            )
            l_out_vals = torch.full(
                (long_rows.numel(), budget),
                -float("inf"),
                dtype=torch.float32,
                device=device,
            )
            l_out_ids[r_idx, d_idx] = gids
            l_out_vals[r_idx, d_idx] = l_scores[r_idx, c_idx]
            out_ids[long_rows] = l_out_ids
            out_vals[long_rows] = l_out_vals

    return out_vals, out_ids


def _compute_topk_values(
    scores: torch.Tensor,
    lengths: torch.Tensor,
    budget: int,
) -> torch.Tensor:
    rows, width = scores.shape
    device = scores.device
    cols = torch.arange(width, device=device, dtype=torch.int32).unsqueeze(0)
    valid = cols < lengths.unsqueeze(1)
    neg_inf = torch.tensor(-float("inf"), dtype=torch.float32, device=device)
    clean = torch.where(valid & ~torch.isnan(scores), scores, neg_inf)
    if width >= budget:
        return torch.topk(clean, k=budget, dim=1, sorted=False).values.contiguous()
    out = torch.full((rows, budget), -float("inf"), dtype=torch.float32, device=device)
    out[:, :width] = clean
    return out


def test_stable_selection_shape_adaptive_constants_and_contract() -> None:
    assert select_mod._WIDE_THREADS == 1024
    assert select_mod._COMPACT_THREADS == 256
    assert select_mod._WIDE_ROW_LIMIT == 128

    for budget in (64, 512, 2048):
        kernel = select_mod.StableSelectionKernel(
            budget, input_order=True, indices_only=True
        )
        assert kernel.wide.threads == 1024
        assert kernel.wide.warps == 32
        assert kernel.compact.threads == 256
        assert kernel.compact.warps == 8

    with pytest.raises(ValueError, match="indices-only"):
        select_mod.compile_stable_selection(
            512, 0, input_order=False, indices_only=True
        )
    with pytest.raises(ValueError, match="segmented"):
        select_mod.launch_stable_selection(
            scores=torch.empty((1, 8), dtype=torch.float32),
            merge_lengths=torch.empty((1,), dtype=torch.int32),
            prior_ids=torch.empty((1, 4), dtype=torch.int32),
            eligible_counts=torch.empty((1,), dtype=torch.int32),
            topk_values=torch.empty((1, 4), dtype=torch.float32),
            stable_values=torch.empty((1, 4), dtype=torch.float32),
            stable_ids=torch.empty((1, 4), dtype=torch.int32),
            group_offset=512,
            group_budget=4,
            input_order=True,
            indices_only=True,
        )

    src = Path(inspect.getfile(select_mod)).read_text(encoding="utf-8")
    tree = ast.parse(src)
    names = {node.id for node in ast.walk(tree) if isinstance(node, ast.Name)}
    attrs = {node.attr for node in ast.walk(tree) if isinstance(node, ast.Attribute)}
    assert "Uint64" in names
    assert "ld_global_v4_u32" in names
    assert "vote_ballot_sync" in attrs
    assert "popc" in attrs


@pytest.mark.parametrize("ctx", [4096, 16384, 32768, 65536, 131072, 262144, 266240])
@pytest.mark.parametrize(
    "input_order,indices_only",
    [(False, False), (True, False), (True, True)],
)
def test_stable_selection_long_context_hit_mask_bit_exact(
    ctx: int, input_order: bool, indices_only: bool
) -> None:
    device = _cuda_device()
    budget = 512
    rows = 8
    group_offset = 0 if indices_only else 1024
    gen = torch.Generator(device="cpu").manual_seed(3100 + ctx)

    # Low background + sparse winners placed across early, middle, high (tile 63),
    # and >256K (tile >= 64) positions plus multi-warp ties at the threshold.
    scores = torch.full((rows, ctx), -10.0, dtype=torch.float32, device=device)
    rand_cols = torch.randint(0, ctx, (rows, budget * 2), generator=gen).to(device)
    rand_vals = (
        torch.randint(0, 8, (rows, budget * 2), generator=gen).float().to(device)
    )
    scores.scatter_(1, rand_cols, rand_vals)
    # Plant deterministic spikes in first, mid, and last tiles to stress all 64 hit_mask bits.
    spike_cols = [
        0,
        3,
        127,
        ctx // 4,
        ctx // 2,
        max(0, ctx - 4096),
        max(0, ctx - 131),
        ctx - 1,
    ]
    for col in spike_cols:
        scores[:, col] = 100.0 + float(col % 7)

    lengths = torch.tensor(
        [0, 1, budget - 1, budget, budget + 1, ctx - 3, ctx - 1, ctx],
        dtype=torch.int32,
        device=device,
    )
    eligible = lengths.clone()
    if group_offset:
        eligible = torch.where(lengths <= budget, lengths, lengths + group_offset)
    prior_ids = (
        torch.arange(budget, dtype=torch.int32, device=device)
        .unsqueeze(0)
        .expand(rows, -1)
        .contiguous()
        * 3
        + 7
    )
    topk_values = _compute_topk_values(scores, lengths, budget)
    sentinel = 12345.0
    out_vals = torch.full((rows, budget), sentinel, dtype=torch.float32, device=device)
    out_ids = torch.full((rows, budget), -999, dtype=torch.int32, device=device)

    select_mod.launch_stable_selection(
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
    torch.cuda.synchronize(device)

    ref_vals, ref_ids = _ref_stable_select_vectorized(
        scores,
        lengths,
        prior_ids,
        eligible,
        topk_values,
        group_offset,
        budget,
        input_order,
    )
    assert torch.equal(out_ids, ref_ids)
    if indices_only:
        assert bool((out_vals == sentinel).all().item())
    else:
        assert torch.equal(out_vals, ref_vals)


@pytest.mark.parametrize("rows", [1, 8, 64, 128, 129, 256, 512, 1024])
@pytest.mark.parametrize(
    "input_order,indices_only",
    [(False, False), (True, False), (True, True)],
)
@pytest.mark.parametrize("aligned", [True, False])
def test_stable_selection_wide_and_compact_regimes_bit_exact(
    rows: int, input_order: bool, indices_only: bool, aligned: bool
) -> None:
    device = _cuda_device()
    budget = 512
    width = 4096 if aligned else 4099
    group_offset = 0 if indices_only else 1024
    gen = torch.Generator(device="cpu").manual_seed(4200 + rows + int(aligned))

    raw = torch.randint(-4, 12, (rows, width + 4), generator=gen).float().to(device)
    scores = raw[:, :width] if aligned else raw[:, 1 : 1 + width]
    if not aligned:
        assert (scores.data_ptr() & 15) != 0

    lengths = torch.full((rows,), width, dtype=torch.int32, device=device)
    pattern = [
        0,
        1,
        31,
        budget - 1,
        budget,
        budget + 1,
        budget + 5,
        width - 3,
        width - 1,
    ]
    for idx, val in enumerate(pattern):
        if idx < rows:
            lengths[idx] = val
    if rows > 128:
        lengths[128] = width - 2
        lengths[-1] = width - 1
    eligible = lengths.clone()
    if group_offset:
        eligible = torch.where(lengths <= budget, lengths, lengths + group_offset)
    prior_ids = (
        torch.arange(budget, dtype=torch.int32, device=device)
        .unsqueeze(0)
        .expand(rows, -1)
        .contiguous()
        * 5
        + 1
    )
    topk_values = _compute_topk_values(scores, lengths, budget)
    sentinel = 12345.0
    out_vals = torch.full((rows, budget), sentinel, dtype=torch.float32, device=device)
    out_ids = torch.full((rows, budget), -999, dtype=torch.int32, device=device)

    select_mod.launch_stable_selection(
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
    torch.cuda.synchronize(device)

    ref_vals, ref_ids = _ref_stable_select_vectorized(
        scores,
        lengths,
        prior_ids,
        eligible,
        topk_values,
        group_offset,
        budget,
        input_order,
    )
    assert torch.equal(out_ids, ref_ids)
    if indices_only:
        assert bool((out_vals == sentinel).all().item())
    else:
        assert torch.equal(out_vals, ref_vals)


@pytest.mark.parametrize(
    "input_order,indices_only",
    [(False, False), (True, False), (True, True)],
)
def test_stable_selection_compact_exceeds_64k_hit_mask_bit_exact(
    input_order: bool, indices_only: bool
) -> None:
    """Compact 256-thread path (rows > 128) handles tiles >= 64 (> 64K) without skipping."""
    device = _cuda_device()
    rows, ctx, budget = 129, 69632, 512
    group_offset = 0 if indices_only else 2048
    scores = torch.full((rows, ctx), -5.0, dtype=torch.float32, device=device)
    # Place hits in tile 0, tile 63 (bit 63), and tile 67 (beyond 64-bit mask in compact mode).
    hit_cols = torch.cat(
        [
            torch.arange(0, 128, device=device),
            torch.arange(63 * 1024, 63 * 1024 + 192, device=device),
            torch.arange(ctx - 256, ctx, device=device),
        ]
    )
    scores[:, hit_cols] = (
        torch.arange(hit_cols.numel(), device=device, dtype=torch.float32) % 9
    )
    lengths = torch.full((rows,), ctx, dtype=torch.int32, device=device)
    lengths[0] = ctx - 3
    lengths[128] = ctx - 1
    eligible = lengths.clone()
    if group_offset:
        eligible = lengths + group_offset
    prior_ids = (
        torch.arange(budget, dtype=torch.int32, device=device)
        .unsqueeze(0)
        .expand(rows, -1)
        .contiguous()
    )
    topk_values = _compute_topk_values(scores, lengths, budget)
    sentinel = 12345.0
    out_vals = torch.full((rows, budget), sentinel, dtype=torch.float32, device=device)
    out_ids = torch.full((rows, budget), -999, dtype=torch.int32, device=device)

    select_mod.launch_stable_selection(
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
    torch.cuda.synchronize(device)

    ref_vals, ref_ids = _ref_stable_select_vectorized(
        scores,
        lengths,
        prior_ids,
        eligible,
        topk_values,
        group_offset,
        budget,
        input_order,
    )
    assert torch.equal(out_ids, ref_ids)
    if indices_only:
        assert bool((out_vals == sentinel).all().item())
    else:
        assert torch.equal(out_vals, ref_vals)


@pytest.mark.parametrize("budget", [64, 512, 2048])
@pytest.mark.parametrize("rows", [8, 136])
@pytest.mark.parametrize("aligned", [True, False])
@pytest.mark.parametrize(
    "input_order,indices_only",
    [(False, False), (True, False), (True, True)],
)
def test_stable_selection_ties_duplicates_nan_and_boundaries(
    budget: int, rows: int, aligned: bool, input_order: bool, indices_only: bool
) -> None:
    device = _cuda_device()
    width = budget + 259  # deliberately non-4-aligned tail
    group_offset = 0 if indices_only else 512
    # Pad stride to multiple of 4 when aligned=True so every row hits 128-bit ld_global_v4_u32
    # (with scalar tail for the final 3 columns), and shift by 3 floats when aligned=False.
    stride_pad = 5 if aligned else 7
    raw = torch.zeros((rows, width + stride_pad), dtype=torch.float32, device=device)
    scores = raw[:, :width] if aligned else raw[:, 3 : 3 + width]
    if aligned:
        assert (scores.data_ptr() & 15) == 0 and (scores.stride(0) % 4) == 0
    else:
        assert (scores.data_ptr() & 15) != 0
    lengths = torch.full((rows,), width, dtype=torch.int32, device=device)

    # Row 0: empty
    lengths[0] = 0
    # Row 1: single element (< budget)
    lengths[1] = 1
    scores[1, 0] = 3.5
    # Row 2: exact budget
    lengths[2] = budget
    scores[2, :budget] = torch.linspace(-1.0, 1.0, budget, device=device)
    # Row 3: budget + 1, all ties with mixed +0.0 / -0.0
    lengths[3] = budget + 1
    scores[3, : budget + 1] = 0.0
    scores[3, 1 : budget + 1 : 2] = -0.0
    # Row 4: all -inf with non-4-aligned length (cutoff == -inf; out-of-range lanes must not be picked)
    lengths[4] = budget + 7
    scores[4, :] = -float("inf")
    # Row 5: +inf, -inf, subnormals, exact threshold duplicates
    lengths[5] = width
    scores[5, :] = -float("inf")
    scores[5, 0] = float("inf")
    scores[5, 1 : budget // 2] = 1e-40
    scores[5, budget // 2 : width] = 0.0
    # Row 6: NaNs scattered in non-selected columns (must be ignored by > and == cutoff)
    lengths[6] = width
    scores[6, :budget] = 2.0
    scores[6, budget:] = float("nan")
    scores[6, width - 3] = 5.0
    # Row 7: carry < budget boundary (eligible < group_offset)
    lengths[7] = budget + 19
    scores[7, : budget + 19] = (
        torch.arange(budget + 19, device=device, dtype=torch.float32) % 5
    )

    if rows > 8:
        for r in range(8, rows):
            src_r = r % 8
            scores[r].copy_(scores[src_r])
            lengths[r] = lengths[src_r]

    eligible = lengths.clone()
    if group_offset:
        eligible = torch.where(lengths <= budget, lengths, lengths + group_offset)
        eligible[7::8] = min(budget // 2, group_offset // 2)

    prior_ids = (
        torch.arange(budget, dtype=torch.int32, device=device)
        .unsqueeze(0)
        .expand(rows, -1)
        .contiguous()
        * 11
        + 3
    )
    topk_values = _compute_topk_values(scores, lengths, budget)
    sentinel = 12345.0
    out_vals = torch.full((rows, budget), sentinel, dtype=torch.float32, device=device)
    out_ids = torch.full((rows, budget), -999, dtype=torch.int32, device=device)

    select_mod.launch_stable_selection(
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
    torch.cuda.synchronize(device)

    ref_vals, ref_ids = _ref_stable_select_vectorized(
        scores,
        lengths,
        prior_ids,
        eligible,
        topk_values,
        group_offset,
        budget,
        input_order,
    )
    assert torch.equal(out_ids, ref_ids)
    if indices_only:
        assert bool((out_vals == sentinel).all().item())
    else:
        assert torch.equal(out_vals, ref_vals)


@pytest.mark.parametrize(
    "input_order,indices_only",
    [(False, False), (True, False), (True, True)],
)
def test_stable_selection_cuda_graph_poison_replay_wide_and_compact(
    input_order: bool, indices_only: bool
) -> None:
    device = _cuda_device()
    budget = 512
    max_rows = 192
    width = 8192
    group_offset = 0 if indices_only else 1024

    prepared = select_mod.compile_stable_selection(
        budget, device.index, input_order=input_order, indices_only=indices_only
    )
    resolved = dict(select_mod._CACHE)

    scores = torch.empty((max_rows, width), dtype=torch.float32, device=device)
    lengths = torch.full((max_rows,), width, dtype=torch.int32, device=device)
    eligible = lengths.clone()
    if group_offset:
        eligible.add_(group_offset)
    prior_ids = (
        torch.arange(budget, dtype=torch.int32, device=device)
        .unsqueeze(0)
        .expand(max_rows, -1)
        .contiguous()
    )
    topk_values = torch.empty((max_rows, budget), dtype=torch.float32, device=device)
    out_vals = torch.empty((max_rows, budget), dtype=torch.float32, device=device)
    out_ids = torch.empty((max_rows, budget), dtype=torch.int32, device=device)

    def run(live_rows: int) -> None:
        select_mod.launch_stable_selection(
            scores=scores[:live_rows],
            merge_lengths=lengths[:live_rows],
            prior_ids=prior_ids[:live_rows],
            eligible_counts=eligible[:live_rows],
            topk_values=topk_values[:live_rows],
            stable_values=out_vals[:live_rows],
            stable_ids=out_ids[:live_rows],
            group_offset=group_offset,
            group_budget=budget,
            prepared=prepared,
            input_order=input_order,
            indices_only=indices_only,
        )

    # Warm both wide (<=128) and compact (>128) branches before capture.
    scores.zero_()
    topk_values.zero_()
    run(8)
    run(max_rows)
    torch.cuda.synchronize(device)

    graphs = {}
    with kernel_resolution_guard("Shape-adaptive stable selection graph capture"):
        for live_rows in (8, max_rows):
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph):
                run(live_rows)
            graphs[live_rows] = graph

    sentinel = 12345.0
    try:
        for step in range(3):
            gen = torch.Generator(device="cpu").manual_seed(8100 + step)
            scores.copy_(
                torch.randint(-5, 10, (max_rows, width), generator=gen).float()
            )
            lengths.fill_(width - step * 3)
            lengths[0] = budget - 1
            lengths[1] = budget + 1
            if group_offset:
                eligible.copy_(
                    torch.where(lengths <= budget, lengths, lengths + group_offset)
                )
            else:
                eligible.copy_(lengths)
            topk_values.copy_(_compute_topk_values(scores, lengths, budget))

            ref_vals, ref_ids = _ref_stable_select_vectorized(
                scores,
                lengths,
                prior_ids,
                eligible,
                topk_values,
                group_offset,
                budget,
                input_order,
            )

            for live_rows, graph in graphs.items():
                out_ids.fill_(-98765)
                out_vals.fill_(sentinel)
                before = torch.cuda.memory_stats(device)["allocation.all.allocated"]
                graph.replay()
                torch.cuda.synchronize(device)
                assert (
                    torch.cuda.memory_stats(device)["allocation.all.allocated"]
                    == before
                )
                assert torch.equal(out_ids[:live_rows], ref_ids[:live_rows])
                assert bool((out_ids[live_rows:] == -98765).all().item())
                if indices_only:
                    assert bool((out_vals == sentinel).all().item())
                else:
                    assert torch.equal(out_vals[:live_rows], ref_vals[:live_rows])
                    assert bool((out_vals[live_rows:] == sentinel).all().item())
        assert select_mod._CACHE.keys() == resolved.keys()
        assert all(select_mod._CACHE[k] is v for k, v in resolved.items())
    finally:
        for graph in graphs.values():
            graph.reset()


def test_qsa_end_to_end_fullgraph_compile_and_poison_replay() -> None:
    """Verify public qsa.run with length > group_budget under torch.compile(fullgraph=True) + CUDA graph."""
    device = _cuda_device()
    caps = qsa.Caps(
        device=device,
        max_batch=1,
        max_raw_state_slots=1,
        max_q_rows=2,
        max_seq_len=4096,
        num_main_cache_pages=128,
        num_compressed_cache_pages=128,
        main_page_size=32,
        compressed_page_size=8,
        q_heads=6,
        kv_heads=1,
        head_dim=256,
        index_heads=1,
        index_kv_heads=1,
        index_head_dim=128,
        index_rotary_dim=64,
        compress_ratio=4,
        budget=2048,
    )
    operands = dict(qsa_contract._canonical_abi(caps))
    invocation = qsa.invocation_from_descriptors(caps, operands=operands)
    declaration = qsa.plan(caps, invocation=invocation)

    gen = torch.Generator(device="cpu").manual_seed(9401)
    main_k = (
        torch.randn(
            (
                caps.num_main_cache_pages,
                caps.main_page_size,
                caps.kv_heads,
                caps.head_dim,
            ),
            generator=gen,
        )
        * 0.25
    ).to(device=device, dtype=caps.kv_dtype)
    main_v = (
        torch.randn(
            (
                caps.num_main_cache_pages,
                caps.main_page_size,
                caps.kv_heads,
                caps.head_dim,
            ),
            generator=gen,
        )
        * 0.25
    ).to(device=device, dtype=caps.kv_dtype)
    main_table = (
        torch.arange(caps.main_table_width, dtype=torch.int32, device=device)
        .unsqueeze(0)
        .contiguous()
    )
    compressed = (
        torch.randn(
            (
                caps.num_compressed_cache_pages,
                caps.compressed_page_size,
                caps.index_head_dim,
            ),
            generator=gen,
        )
        * 0.25
    ).to(device=device, dtype=torch.bfloat16)
    compressed_table = (
        torch.arange(caps.compressed_table_width, dtype=torch.int32, device=device)
        .unsqueeze(0)
        .contiguous()
    )
    raw_ring = torch.zeros(
        (caps.max_raw_state_slots, caps.raw_ring_capacity, caps.index_head_dim),
        dtype=torch.bfloat16,
        device=device,
    )
    raw_tags = torch.full(
        (caps.max_raw_state_slots, caps.raw_ring_capacity),
        -1,
        dtype=torch.int64,
        device=device,
    )
    raw_rope = torch.full(
        (caps.max_raw_state_slots, caps.raw_ring_capacity, caps.position_axes),
        -1,
        dtype=torch.int64,
        device=device,
    )
    raw_interval_start = torch.full(
        (caps.max_raw_state_slots,), 3500, dtype=torch.int64, device=device
    )
    slot_ids = torch.zeros((caps.max_batch,), dtype=torch.int64, device=device)
    q_weight = torch.ones((caps.index_head_dim,), dtype=torch.float32, device=device)
    k_weight = torch.ones_like(q_weight)
    rope_cos = torch.ones(
        (caps.max_seq_len, caps.index_rotary_dim // 2),
        dtype=torch.float32,
        device=device,
    )
    rope_sin = torch.zeros_like(rope_cos)
    output = torch.empty(
        (caps.max_q_rows, caps.q_heads, caps.head_dim),
        dtype=torch.bfloat16,
        device=device,
    )
    selected = torch.empty(
        (caps.max_q_rows, caps.selection_width),
        dtype=torch.int32,
        device=device,
    )
    binding_kwargs = dict(
        main_k_cache=main_k,
        main_v_cache=main_v,
        k_descale=torch.ones(1, device=device)
        if caps.kv_dtype == torch.float8_e4m3fn
        else None,
        v_descale=torch.ones(1, device=device)
        if caps.kv_dtype == torch.float8_e4m3fn
        else None,
        main_block_table=main_table,
        compressed_k_cache=compressed,
        compressed_block_table=compressed_table,
        raw_k_ring=raw_ring,
        raw_logical_positions=raw_tags,
        raw_rope_positions=raw_rope,
        raw_interval_start_positions=raw_interval_start,
        raw_state_slot_ids=slot_ids,
        index_q_norm_weight=q_weight,
        index_k_norm_weight=k_weight,
        rope_cos=rope_cos,
        rope_sin=rope_sin,
        output=output,
        selected_positions=selected,
    )

    # Position 3500 -> 875 compressed groups > group_budget=512 -> vectorized selection path.
    query = (torch.randn((1, caps.q_heads, caps.head_dim), generator=gen) * 0.25).to(
        device=device, dtype=torch.bfloat16
    )
    index_query = (
        torch.randn((1, caps.index_heads, caps.index_head_dim), generator=gen) * 0.25
    ).to(device=device, dtype=torch.bfloat16)
    raw_index_key = (torch.randn((1, caps.index_head_dim), generator=gen) * 0.25).to(
        device=device, dtype=torch.bfloat16
    )
    request_ids = torch.zeros((1,), dtype=torch.int64, device=device)
    query_positions = torch.tensor([3500], dtype=torch.int64, device=device)
    rope_positions = query_positions[:, None].expand(1, caps.position_axes).contiguous()
    sequence_lengths = torch.tensor([3501], dtype=torch.int32, device=device)
    query_start_loc = torch.tensor([0, 1], dtype=torch.int32, device=device)
    num_accepted_tokens = torch.tensor([1], dtype=torch.int32, device=device)
    is_prefilling = torch.tensor([False], dtype=torch.bool, device=device)

    dynamic = dict(
        query=query,
        index_query=index_query,
        raw_index_key=raw_index_key,
        request_ids=request_ids,
        query_positions=query_positions,
        rope_positions=rope_positions,
        sequence_lengths=sequence_lengths,
        query_start_loc=query_start_loc,
        num_accepted_tokens=num_accepted_tokens,
        is_prefilling=is_prefilling,
    )

    def prepare_call(state):
        spec = state.scratch_specs()[0]
        sc = torch.empty(spec.shape, dtype=spec.dtype, device=spec.device)
        bd = state.bind_for_preparation(scratch=sc, **binding_kwargs)
        return PreparedCall(
            run=lambda: state.run_for_preparation(bd, **dynamic),
            owners=(sc, bd),
        )

    with PreparationSession(
        device=device, autotune=False, compile_workers=0
    ) as session:
        session.prepare(
            (declaration.request(name="qsa-sel", prepare_call=prepare_call),)
        )
        spec = declaration.scratch_specs()[0]
        scratch = torch.empty(spec.shape, dtype=spec.dtype, device=spec.device)
        binding = qsa.bind(declaration, scratch=scratch, **binding_kwargs)

        def decode_step(
            q_in, iq_in, rk_in, req_in, qp_in, rp_in, sl_in, qsl_in, acc_in, pref_in
        ):
            return qsa.run(
                binding,
                query=q_in,
                index_query=iq_in,
                raw_index_key=rk_in,
                request_ids=req_in,
                query_positions=qp_in,
                rope_positions=rp_in,
                sequence_lengths=sl_in,
                query_start_loc=qsl_in,
                num_accepted_tokens=acc_in,
                is_prefilling=pref_in,
            )

        args = (
            query,
            index_query,
            raw_index_key,
            request_ids,
            query_positions,
            rope_positions,
            sequence_lengths,
            query_start_loc,
            num_accepted_tokens,
            is_prefilling,
        )

        # Capture eager reference on a clean state snapshot.
        raw_interval_start.fill_(3499)
        raw_tags.fill_(-1)
        raw_rope.fill_(-1)
        selected.fill_(-999)
        output.fill_(float("nan"))
        qsa.run(binding, **dynamic)
        torch.cuda.synchronize(device)
        eager_selected = selected[:1].clone()
        eager_output = output[:1].clone()
        assert torch.isfinite(eager_output).all()
        assert int((eager_selected >= 0).sum().item()) > 0

        torch.compiler.reset()
        compiled_step = torch.compile(decode_step, fullgraph=True, dynamic=False)
        raw_interval_start.fill_(3499)
        raw_tags.fill_(-1)
        raw_rope.fill_(-1)
        compiled_step(*args)
        torch.cuda.synchronize(device)

        graph = torch.cuda.CUDAGraph()
        with session.capture(), torch.cuda.graph(graph):
            compiled_step(*args)
        session.freeze()

        try:
            for _ in range(2):
                raw_interval_start.fill_(3499)
                raw_tags.fill_(-1)
                raw_rope.fill_(-1)
                selected.fill_(-999)
                output.fill_(float("nan"))
                before = torch.cuda.memory_stats(device)["allocation.all.allocated"]
                graph.replay()
                torch.cuda.synchronize(device)
                assert (
                    torch.cuda.memory_stats(device)["allocation.all.allocated"]
                    == before
                )
                assert torch.equal(selected[:1], eager_selected)
                assert torch.equal(output[:1], eager_output)
        finally:
            graph.reset()


def test_stable_selection_zero_rows_noop() -> None:
    """Zero-row stable selection must early-return without launching grid=(0, 1, 1)."""
    device = _cuda_device()
    budget = 64
    scores = torch.empty((0, 128), dtype=torch.float32, device=device)
    lengths = torch.empty((0,), dtype=torch.int32, device=device)
    prior_ids = torch.empty((0, budget), dtype=torch.int32, device=device)
    eligible = torch.empty((0,), dtype=torch.int32, device=device)
    topk_values = torch.empty((0, budget), dtype=torch.float32, device=device)
    out_vals = torch.empty((0, budget), dtype=torch.float32, device=device)
    out_ids = torch.empty((0, budget), dtype=torch.int32, device=device)

    select_mod.launch_stable_selection(
        scores=scores,
        merge_lengths=lengths,
        prior_ids=prior_ids,
        eligible_counts=eligible,
        topk_values=topk_values,
        stable_values=out_vals,
        stable_ids=out_ids,
        group_offset=0,
        group_budget=budget,
        input_order=True,
        indices_only=True,
    )
    torch.cuda.synchronize(device)
