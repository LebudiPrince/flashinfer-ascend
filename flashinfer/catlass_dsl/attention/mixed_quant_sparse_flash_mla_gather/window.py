#!/usr/bin/python
# -*- coding: utf-8 -*-
# -----------------------------------------------------------------------------------------------------------
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""Paged model QSMLA, one right-aligned 128-token window per query."""

import math

import catlass.tla as tla
from catlass.tla.runtime import from_dlpack
import torch

from . import mode2_base as base


@tla.kernel
def qsmla_window_kernel(
    q: tla.Tensor,
    kv: tla.Tensor,
    ramp: tla.Tensor,
    block_table: tla.Tensor,
    cu: tla.Tensor,
    used: tla.Tensor,
    out: tla.Tensor,
    lse: tla.Tensor,
    scale: tla.Float32,
    total: tla.Int32,
    batch: tla.Int32,
    span: tla.Int32,
    pages: tla.Int32,
    width: tla.Int32,
    want_lse: tla.Constexpr[bool],
):
    dt = tla.BFloat16
    bufs = base.alloc_buffers(
        dt,
        kv_pad=4,
        kv_raw_pad=5,
        stat_pad=base.VL,
        one_ub_score=True,
        keep_q=True,
        single_p_l1=True,
        query_columns=576 - base.D_CHUNK,
        key_columns=576,
    )
    sync = base.declare_sync(need_fused_dequant=True, direct_kv=True)
    table = tla.allocate(8, tla.Int32, tla.AddressSpace.ub, 256)
    ids = tla.allocate(128, tla.Int32, tla.AddressSpace.ub, 256)
    resolved = tla.allocate(128, tla.UInt32, tla.AddressSpace.ub, 256)
    weights = tla.allocate(128, tla.Float32, tla.AddressSpace.ub, 256)
    q_l1 = tla.make_tensor(
        bufs.l1_q, tla.make_layout_with_tag((64, 576 - base.D_CHUNK), dt, tla.arch.zN)
    )
    base.init_sync(sync)
    for task in tla.range(tla.arch.block_idx(), total, tla.arch.block_num()):
        seq, end = base._mode2_query_bounds(
            task, cu, used, batch, span, width, True, True
        )
        begin = end - 128 if end > 128 else tla.as_numeric(0)
        page = begin // 128
        local_end = end - page * 128
        n_pages = 2 if local_end > 128 else tla.as_numeric(1)
        with tla.vector():
            layout = base._vector_layout(n_pages, 1)
            tla.copy(
                tla.make_tensor(table, layout),
                tla.make_tensor(block_table.ptr + seq * width + page, layout),
            )
        prefix = base._mode2_query_prefix(bufs, 2 % base.KV_SLOTS, False)
        base._mode2_fetch_query(sync, q_l1, prefix, q, task)
        base._mode2_install_query(sync, bufs, prefix)
        base.vec_init_from_sinks(sync, bufs, lse, task, 64, 32, dt, has_sinks=0)
        base._mode2_stage_tile(
            sync,
            bufs,
            kv,
            ramp,
            ids,
            table,
            resolved,
            weights,
            begin % 128,
            None,
            local_end,
            pages,
            0,
            tla.Int32(0),
        )
        base._mode2_qk(sync, bufs, q_l1, 0)
        base._mode2_softmax(sync, bufs, weights, scale, True, None, False)
        base.wait_p_ready(sync)
        for seg in base.static_range(base.V_SEGS):
            base.iterate_bmm2_seg(
                sync, bufs, seg, 0, 64, dt, single_p_l1=True, key_columns=576
            )
        base.iterate_bmm2_fixpipe(sync, bufs, 64, start_output=True)
        base._csa_pv_update(
            sync,
            bufs,
            out,
            lse,
            task,
            64,
            32,
            0,
            dt,
            True,
            True,
            False,
            emit_lse=want_lse,
        )
        with tla.cube():
            tla.set_flag(sync.q_l0a_free)


# Both vector subcores seed the two rolling windows. Their writes must finish
# before either subcore replaces a token originally owned by its peer.
@tla.jit
def _prime_windows(sync, bufs, kv, bt, begin, pages, weights):
    with tla.vector():
        # Layout uses absolute token modulo 128 as the key column throughout.
        pivot = begin % 128 if begin >= 0 else begin + 128
        page = begin // 128 if begin >= 0 else tla.as_numeric(-1)
        p0 = bt[page] if page >= 0 else tla.as_numeric(-1)
        p1 = bt[page + 1] if pivot > 0 else p0
        ok0 = p0 >= 0 and p0 < pages
        ok1 = p1 >= 0 and p1 < pages
        phys0 = p0 if ok0 else tla.as_numeric(0)
        phys1 = p1 if ok1 else tla.as_numeric(0)
        for half in base.static_range(2):
            with tla.vec.func(mode="simd"):
                lanes = tla.add(
                    tla.arange(dtype=tla.Int32), tla.full(half * 64, dtype=tla.Int32)
                )
                newer = tla.cmp(lanes, pivot, mode="lt")
                w = tla.where(
                    newer,
                    tla.full(0.0 if ok1 else float("-inf"), dtype=tla.Float32),
                    tla.full(0.0 if ok0 else float("-inf"), dtype=tla.Float32),
                )
                base._vector_view(base._vector_tensor(weights, 256, 1), half, 64).store(
                    w
                )
                base._vector_view(
                    base._vector_tensor(weights, 256, 1), half + 2, 64
                ).store(w)
                tla.local_mem_bar(
                    tla.params.MemType.VEC_STORE, tla.params.MemType.VEC_LOAD
                )
        for part in base.static_range(4):
            row = tla.arch.sub_block_idx() * 64 + part * 16
            nr = pivot - row
            nr = nr if nr > 0 else tla.as_numeric(0)
            nr = nr if nr < 16 else tla.as_numeric(16)
            raw = tla.recast_ptr(bufs.ub_kv0, dtype=tla.UInt8) + ((part % 2) * 16 * 672)
            packed = tla.recast_ptr(
                bufs.ub_kv1 if part % 2 == 0 else bufs.ub_o16, dtype=tla.BFloat16
            )
            rlock = sync.m_dq_rec0 if part % 2 == 0 else sync.m_dq_rec1
            plock = sync.m_dq_out0 if part % 2 == 0 else sync.m_o16
            rlock.lock(pipe=tla.arch.MTE2)
            if nr > 0:
                off = (
                    phys1.to(tla.Int64) * tla.Int64(128) + row.to(tla.Int64)
                ) * tla.Int64(656)
                base._mode2_copy_records(
                    raw, kv.ptr + off, nr, 656, tla.params.CachePolicy.NORMAL
                )
            if nr < 16:
                off2 = (
                    phys0.to(tla.Int64) * tla.Int64(128) + (row + nr).to(tla.Int64)
                ) * tla.Int64(656)
                base._mode2_copy_records(
                    raw + nr * 672,
                    kv.ptr + off2,
                    16 - nr,
                    656,
                    tla.params.CachePolicy.NORMAL,
                )
            rlock.unlock(pipe=tla.arch.MTE2)
            rlock.lock(pipe=tla.arch.VECTOR)
            plock.lock(pipe=tla.arch.VECTOR)
            base._mode2_pack_records(raw, packed, weights + row, False, True)
            rlock.unlock(pipe=tla.arch.VECTOR)
            plock.unlock(pipe=tla.arch.VECTOR)
            plock.lock(pipe=tla.arch.MTE3)
            for dest in base.static_range(2):
                base._single_query_insert_nz(
                    base._k_slot_ptr(bufs, dest, 576) + row * 16,
                    packed,
                    16,
                    128,
                    17,
                    576,
                )
            plock.unlock(pipe=tla.arch.MTE3)
        base._signal_pipe(sync.phy_m3v)
        base._set_both_aiv(sync.kv_stage_ready, tla.arch.MTE3)


# Each parity slot advances two logical tokens on a subsequent visit.
@tla.jit
def _advance_window(sync, bufs, kv, block_table, token0, lane0, pages, weights, slot):
    with tla.vector():
        sub = tla.arch.sub_block_idx()
        token = token0 + sub
        lane = (lane0 + sub) % 128
        physical = block_table[token // 128] if token >= 0 else tla.as_numeric(-1)
        valid = physical >= 0 and physical < pages
        w = base._vector_tensor(weights, 128, 1)
        for half in base.static_range(2):
            p = (
                block_table[(token0 + half) // 128]
                if token0 + half >= 0
                else tla.as_numeric(-1)
            )
            good = p >= 0 and p < pages
            pos = (lane0 + half) % 128
            with tla.vec.func(mode="simd"):
                value = tla.full(0.0 if good else float("-inf"), dtype=tla.Float32)
                mask = tla.cmp(tla.arange(dtype=tla.Int32), pos % 64, mode="eq")
                base._vector_view(w, pos // 64, 64).store(value, mask=mask)
                tla.local_mem_bar(
                    tla.params.MemType.VEC_STORE, tla.params.MemType.VEC_LOAD
                )
        raw = tla.recast_ptr(bufs.ub_kv0, dtype=tla.UInt8)
        dest = tla.recast_ptr(bufs.ub_kv1, dtype=tla.BFloat16)
        safe = physical if valid else tla.as_numeric(0)
        token_lane = token % 128 if token >= 0 else tla.as_numeric(0)
        address = (
            safe.to(tla.Int64) * tla.Int64(128) + token_lane.to(tla.Int64)
        ) * tla.Int64(656)
        base._signal_pipe(sync.bc_v2m)
        base._mode2_copy_records(
            raw, kv.ptr + address, 1, 656, tla.params.CachePolicy.NORMAL
        )
        base._signal_pipe(sync.phy_m2v)
        fp8 = base._matrix_tensor(
            tla.recast_ptr(raw, dtype=tla.Float8E4M3FN),
            1,
            512,
            656,
            1,
            tla.arch.RowMajor,
        )
        scales = base._vector_tensor(tla.recast_ptr(raw + 640, dtype=tla.Float32), 4, 1)
        rope = base._vector_tensor(tla.recast_ptr(raw + 512, dtype=tla.BFloat16), 64, 1)
        dst = base._vector_tensor(dest, 576, 1)
        if valid:
            with tla.vec.func(mode="simd"):
                bf = tla.create_mask(pattern=tla.mask.ALL, dtype=tla.Float8E4M3FN)
                fl = tla.create_mask(pattern=tla.mask.ALL, dtype=tla.Float32)
                brc = tla.params.NormalLoadParams(
                    load_dist=tla.params.LoadDist.DIST_BRC_B32
                )
                for g in base.static_range(4):
                    scale = base._vector_view(scales, g, 1).load(params=brc)
                    value = base._mode2_unpack_group(
                        fp8, 0, g * 128, scale, bf, fl, False
                    )
                    base._vector_view(dst, g, 128).store(value)
                rmask, _ = tla.update_mask(64, dtype=tla.BFloat16)
                base._vector_view(dst, 8, 64).store(rope.load(), mask=rmask)
        else:
            with tla.vec.func(mode="simd"):
                for group in base.static_range(4):
                    base._vector_view(dst, group, 128).store(
                        tla.full(0.0, dtype=tla.BFloat16)
                    )
                tail, _ = tla.update_mask(64, dtype=tla.BFloat16)
                base._vector_view(dst, 8, 64).store(
                    tla.full(0.0, dtype=tla.BFloat16), mask=tail
                )
        base._signal_pipe(sync.phy_v_mte3)
        base._single_query_insert_nz(
            base._k_slot_ptr(bufs, slot, 576) + lane * 16, dest, 1, 128, 1, 576
        )
        base._signal_pipe(sync.phy_m3v)
        base._set_both_aiv(sync.kv_stage_ready, tla.arch.MTE3)


# Accumulate the denominator in FP32 and normalize before casting P for PV.
@tla.jit
def _softmax_tile(scores, probs, max_write, sum_write, weights, scale):
    rows = base.Q_ROWS // 2
    scores = base._matrix_tensor(
        scores, rows, base.KV_BLOCK, base.KV_BLOCK, 1, tla.arch.RowMajor
    )
    packed = base._matrix_tensor(
        probs, rows, rows * base.KV_BLOCK, 16, 1, tla.arch.RowMajor
    )
    max_write = base._vector_tensor(max_write, rows, 1)
    sum_write = base._vector_tensor(sum_write, rows, 1)
    weights = base._vector_tensor(weights, base.KV_BLOCK, 1)
    with tla.vec.func(mode="simd"):
        full = tla.create_mask(pattern=tla.mask.ALL, dtype=tla.Float32)
        first, _ = tla.update_mask(1, dtype=tla.Float32)
        other_lanes = tla.bitwise_not(first)
        zero = tla.full(0.0, dtype=tla.Float32)
        lane_zero = tla.full(0, dtype=tla.Int32)
        weight0 = base._vector_view(weights, 0, base.VL).load()
        weight1 = base._vector_view(weights, 1, base.VL).load()
        brc = tla.params.NormalLoadParams(load_dist=tla.params.LoadDist.DIST_BRC_B32)
        bf16_cast = tla.params.CastParams(
            reg_slot=tla.params.RegSlot.ZERO,
            sat_mode=tla.params.SatMode.SAT,
            round_mode=tla.params.RoundMode.CAST_RINT,
        )
        block_store = tla.params.BlockStoreParams(block_stride=rows)
        stat_store = tla.params.UnalignStoreParams(
            post_mode=tla.params.PostMode.POST_MODE_UPDATE
        )
        max_out = base._vector_view(max_write, 0, 1)
        sum_out = base._vector_view(sum_write, 0, 1)
        for row in tla.range(rows):
            logits0 = tla.add(
                tla.mul(base._matrix_tile(scores, row, 0, 1, base.VL).load(), scale),
                weight0,
            )
            logits1 = tla.add(
                tla.mul(
                    base._matrix_tile(scores, row, base.VL, 1, base.VL).load(), scale
                ),
                weight1,
            )
            peak = tla.max(logits0, logits1).reduce(tla.ReductionOp.MAX, mask=full)
            peak_lanes = tla.where(other_lanes, zero, peak)
            new_peak = tla.max(
                tla.gather(peak_lanes, lane_zero), tla.full(-3.4e38, dtype=tla.Float32)
            )
            a = tla.exp(tla.sub(logits0, new_peak))
            b = tla.exp(tla.sub(logits1, new_peak))
            denom = (a + b).reduce(tla.ReductionOp.ADD, mask=full)
            denom_lanes = tla.where(other_lanes, zero, denom)
            divisor = tla.gather(denom_lanes, lane_zero)
            divisor = tla.max(divisor, tla.full(1.0, dtype=tla.Float32))
            inv = tla.div(tla.full(1.0, dtype=tla.Float32), divisor)
            a = tla.mul(a, inv)
            b = tla.mul(b, inv)
            pa = a.to(tla.BFloat16, bf16_cast, mask=full)
            pb = b.to(tla.BFloat16, bf16_cast, mask=full)
            probabilities, _ = tla.deinterleave(pa, pb)
            base._matrix_tile(packed, row, 0, 1, base.KV_BLOCK).store(
                probabilities, params=block_store
            )
            max_out = max_out.store(new_peak, params=stat_store)
            sum_out = sum_out.store(denom, params=stat_store)
        tla.local_mem_bar(tla.params.MemType.VEC_STORE, tla.params.MemType.VEC_LOAD)


@tla.jit
def _stage_probabilities(sync, bufs, slot, weights, scale):
    with tla.vector():
        base._wait_both_aiv(sync.s_ready, tla.arch.VECTOR)
        sync.m_p.lock(pipe=tla.arch.VECTOR)
        probs = base._ub_p(bufs, 32)
        sums = base._sum(bufs, 32, slot).ptr
        peak = base._max(bufs, 32, slot).ptr
        _softmax_tile(bufs.ub_s, probs.ptr, peak, sums, weights, scale)
        base._mode2_guard_empty_rows(sums, peak)
        base._set_both_aiv(sync.s_free, tla.arch.VECTOR)
        sync.m_p.unlock(pipe=tla.arch.VECTOR)
        sync.m_p.lock(pipe=tla.arch.MTE3)
        l1 = base.l1_p_tensor(bufs.l1_p + slot * 64 * 128, tla.BFloat16, 64)
        tla.copy(base._matrix_view(l1, tla.arch.sub_block_idx(), 0, 32, 128), probs)
        sync.m_p.unlock(pipe=tla.arch.MTE3)
        base._set_both_aiv(sync.p_ready, tla.arch.MTE3)


@tla.jit
def _compute_pv(sync, bufs, slot, flip: tla.Constexpr[bool]):
    with tla.cube():
        dt = tla.BFloat16
        l1p = base.l1_p_tensor(bufs.l1_p + slot * 64 * 128, dt, 64)
        for col in base.static_range(2):
            c = tla.make_tensor(
                bufs.l0c_o + col * 64 * 256,
                tla.make_layout_with_tag((64, 256), tla.Float32, tla.arch.L0Clayout),
            )
            vf = tla.make_tensor(
                base._k_slot_ptr(bufs, slot, 576) + col * 256 * 128,
                tla.make_layout_with_tag((128, 256), dt, tla.arch.zN),
            )
            for half in base.static_range(2):
                bank = (half + int(flip)) % 2
                free = sync.ab_free0 if bank == 0 else sync.ab_free1
                ready = sync.ab_ready0 if bank == 0 else sync.ab_ready1
                ap = bufs.l0a0 if bank == 0 else bufs.l0a1
                bp = bufs.l0b0 if bank == 0 else bufs.l0b1
                av = tla.make_tensor(
                    ap, tla.make_layout_with_tag((64, 64), dt, tla.arch.zN)
                )
                bv = tla.make_tensor(
                    bp, tla.make_layout_with_tag((64, 256), dt, tla.arch.nZ)
                )
                tla.wait_flag(free)
                tla.copy(bv, base._matrix_tile(vf, half * 64, 0, 64, 256))
                if col == 0:
                    if half == 0:
                        base._wait_both_aiv(sync.p_ready, tla.arch.MTE1)
                    tla.copy(av, base._matrix_tile(l1p, 0, half * 64, 64, 64))
                base._signal_pipe(ready)
                if col == 0 and half == 0:
                    tla.wait_flag(sync.o_fix_done0)
                tla.mmad(c, av, bv, init_c=half == 0)
                tla.set_flag(free)


@tla.jit
def _compute_qk(
    sync,
    bufs,
    q_l1,
    slot,
    swap_l0: tla.Constexpr[bool] = False,
):
    with tla.cube():
        dt = tla.BFloat16
        m = base.Q_ROWS
        scores = tla.make_tensor(
            bufs.l0c_s,
            tla.make_layout_with_tag(
                (m, base.KV_BLOCK), tla.Float32, tla.arch.L0Clayout
            ),
        )
        score_layout = base._matrix_layout(
            m, base.KV_BLOCK, base.KV_BLOCK, 1, tla.arch.RowMajor
        )
        tla.wait_flag(sync.s_fix_done)
        for panel in base.static_range(base.NUM_D_CHUNKS + 1):
            depth = base.ROPE_DIM if panel == base.NUM_D_CHUNKS else base.D_CHUNK
            ptr = (
                base._k_slot_ptr(bufs, slot, base._MODE2_QUERY_DIM)
                + panel * base.D_CHUNK * base.KV_BLOCK
            )
            k_panel = tla.make_tensor(
                ptr, tla.make_layout_with_tag((depth, base.KV_BLOCK), dt, tla.arch.nZ)
            )
            bank = (panel + int(swap_l0)) % 2
            free = sync.ab_free0 if bank == 0 else sync.ab_free1
            ready = sync.ab_ready0 if bank == 0 else sync.ab_ready1
            q_ptr = bufs.l0a0 if bank == 0 else bufs.l0a1
            a = tla.make_tensor(
                q_ptr, tla.make_layout_with_tag((m, depth), dt, tla.arch.zN)
            )
            b = tla.make_tensor_like(bufs.l0b0 if bank == 0 else bufs.l0b1, k_panel)
            tla.wait_flag(free)
            tla.copy(a, base._matrix_tile(q_l1, 0, panel * base.D_CHUNK, m, depth))
            if panel == 0:
                base._wait_both_aiv(
                    sync.kv_stage_ready,
                    tla.arch.MTE1,
                )
            tla.copy(b, k_panel)
            base._signal_pipe(ready)
            tla.mmad(scores, a, b, init_c=panel == 0)
            tla.set_flag(free)
        base._signal_pipe(sync.s_mm_ready)
        base._wait_both_aiv(sync.s_free, tla.arch.FIX)
        tla.copy(
            tla.make_tensor(bufs.ub_s, score_layout),
            scores,
            tla.params.CopyL0C2DstParams(l0c2ub_mode=tla.params.L0C2UBMode.SPLIT_M),
        )
        tla.set_flag(sync.s_fix_done)
        base._set_both_aiv(sync.s_ready, tla.arch.FIX)


@tla.kernel
def qsmla_prefill_kernel(
    q: tla.Tensor,
    kv: tla.Tensor,
    ramp: tla.Tensor,
    block_table: tla.Tensor,
    cu: tla.Tensor,
    used: tla.Tensor,
    out: tla.Tensor,
    lse: tla.Tensor,
    scale: tla.Float32,
    total: tla.Int32,
    batch: tla.Int32,
    span: tla.Int32,
    pages: tla.Int32,
    width: tla.Int32,
    want_lse: tla.Constexpr[bool],
):
    dt = tla.BFloat16
    bufs = base.alloc_buffers(
        dt,
        kv_pad=4,
        kv_raw_pad=5,
        stat_pad=base.VL,
        one_ub_score=True,
        keep_q=True,
        single_p_l1=False,
        rolling=True,
        query_columns=2 * 576,
        key_columns=576,
    )
    sync = base.declare_sync(need_fused_dequant=True, direct_kv=True, vector_query=True)
    weights = tla.allocate(256, tla.Float32, tla.AddressSpace.ub, 256)
    base.init_sync(sync)

    empty = total - used[0] if total > used[0] else tla.as_numeric(0)
    live = total - empty
    cores = tla.arch.block_num()
    core = tla.arch.block_idx()
    first = empty + (live * core) // cores
    stop = empty + (live * (core + 1)) // cores
    with tla.vector():
        if empty > 0:
            half = tla.arch.sub_block_idx()
            zeros = tla.recast_ptr(bufs.ub_otmp_full, dtype=tla.BFloat16)
            nz = 32 * 512
            vector = base._vector_tensor(zeros, nz, 1)
            with tla.vec.func(mode="simd"):
                for chunk in tla.range(nz // 128):
                    base._vector_view(vector, chunk, 128).store(
                        tla.full(0.0, dtype=tla.BFloat16)
                    )
                tla.local_mem_bar(
                    tla.params.MemType.VEC_STORE, tla.params.MemType.VEC_LOAD
                )
            base._signal_pipe(sync.phy_v_mte3)
            for row0 in tla.range(core, empty, cores):
                buffer = base._vector_tensor(
                    out.ptr + row0 * 64 * 512 + half * nz, nz, 1
                )
                tla.copy(buffer, vector)
            base._signal_pipe(sync.phy_m3v)
    length = stop - first
    reverse = (core // 1) % 2 == 1
    start_q = stop - 1 if reverse else first
    step_q = tla.Int32(-1) if reverse else tla.Int32(1)
    with tla.cube():
        if length > 0:
            dst = tla.make_tensor(
                bufs.l1_q, tla.make_layout_with_tag((64, 576), dt, tla.arch.zN)
            )
            gm = base._matrix_tensor(
                q.ptr + start_q * 64 * 576, 64, 576, 576, 1, tla.arch.RowMajor
            )
            tla.wait_flag(sync.q_l0a_free)
            tla.copy(dst, gm, cache_policy=tla.params.CachePolicy.DISABLE)
            tla.set_flag(sync.q_l1_ready)
    # Cube consumes QK for this query and PV for the preceding query.
    for tick in tla.range(length + 2):
        if tick < length:
            task = start_q + tick * step_q
            end = used[0] - total + task + 1
            slot = tick % 2
            if tick == 0:
                _prime_windows(sync, bufs, kv, block_table, end - 128, pages, weights)
            else:
                if tick == 1:
                    with tla.vector():
                        base._wait_both_aiv(sync.q_vector_free, tla.arch.MTE3)
                if tick >= 2:
                    with tla.vector():
                        base._wait_both_aiv(sync.kv_l1_free, tla.arch.MTE3)
                token0 = end - 128 if reverse else end - 2
                lane0 = (token0 + 128) % 128
                _advance_window(
                    sync,
                    bufs,
                    kv,
                    block_table,
                    token0,
                    lane0,
                    pages,
                    weights + slot * 128,
                    slot,
                )
            with tla.cube():
                if slot == 0:
                    tla.wait_flag(sync.q_l1_ready)
                else:
                    tla.wait_flag(sync.k_l1_ready0)
                if tick + 1 < length:
                    if slot == 0:
                        tla.wait_flag(sync.k_l0b_free0)
                    else:
                        tla.wait_flag(sync.q_l0a_free)
                    nxt = tla.make_tensor(
                        bufs.l1_q + (1 - slot) * 64 * 576,
                        tla.make_layout_with_tag((64, 576), dt, tla.arch.zN),
                    )
                    next_q = base._matrix_tensor(
                        q.ptr + (task + step_q) * 64 * 576,
                        64,
                        576,
                        576,
                        1,
                        tla.arch.RowMajor,
                    )
                    tla.copy(nxt, next_q, cache_policy=tla.params.CachePolicy.DISABLE)
                    if slot == 0:
                        tla.set_flag(sync.k_l1_ready0)
                    else:
                        tla.set_flag(sync.q_l1_ready)
            current = tla.make_tensor(
                bufs.l1_q + slot * 64 * 576,
                tla.make_layout_with_tag((64, 576), dt, tla.arch.zN),
            )
            if slot == 0:
                _compute_qk(sync, bufs, current, slot, False)
            else:
                _compute_qk(sync, bufs, current, slot, True)
            with tla.cube():
                if tick == 0 and length > 1:
                    base._set_both_aiv(sync.q_vector_free, tla.arch.MTE1)
                if tick + 2 < length:
                    if slot == 0:
                        tla.set_flag(sync.q_l0a_free)
                    else:
                        tla.set_flag(sync.k_l0b_free0)
        if tick > 0 and tick <= length:
            prev = (tick - 1) % 2
            _stage_probabilities(sync, bufs, prev, weights + prev * 128, scale)
            if prev == 0:
                _compute_pv(sync, bufs, prev, False)
            else:
                _compute_pv(sync, bufs, prev, True)
            if tick + 1 < length:
                with tla.cube():
                    base._set_both_aiv(sync.kv_l1_free, tla.arch.MTE1)
            with tla.cube():
                base._signal_pipe(sync.o_mm_ready0)
                l0c = tla.make_tensor(
                    bufs.l0c_o,
                    tla.make_layout_with_tag(
                        (64, 512), tla.Float32, tla.arch.L0Clayout
                    ),
                )
                gm_out = base._matrix_tensor(
                    out.ptr + (start_q + (tick - 1) * step_q) * 64 * 512,
                    64,
                    512,
                    512,
                    1,
                    tla.arch.RowMajor,
                )
                tla.copy(gm_out, l0c, cache_policy=tla.params.CachePolicy.DISABLE)
                tla.set_flag(sync.o_fix_done0)


@tla.jit
def _decode_unpack(raw, packed, valid):
    fp8 = base._matrix_tensor(
        tla.recast_ptr(raw, dtype=tla.UInt16), 16, 256, 336, 1, tla.arch.RowMajor
    )
    scales = base._matrix_tensor(
        tla.recast_ptr(raw + 640, dtype=tla.Float32), 16, 4, 168, 1, tla.arch.RowMajor
    )
    rope = base._matrix_tensor(
        tla.recast_ptr(raw + 512, dtype=tla.BFloat16), 16, 64, 336, 1, tla.arch.RowMajor
    )
    dst = base._matrix_tensor(packed, 16, 576 * 17, 16, 1, tla.arch.RowMajor)
    if valid:
        with tla.vec.func(mode="simd"):
            fp8_mask = tla.create_mask(pattern=tla.mask.ALL, dtype=tla.Float8E4M3FN)
            fp32_mask = tla.create_mask(pattern=tla.mask.ALL, dtype=tla.Float32)
            rope_mask, _ = tla.update_mask(64, dtype=tla.BFloat16)
            broadcast = tla.params.NormalLoadParams(
                load_dist=tla.params.LoadDist.DIST_BRC_B32
            )
            store = tla.params.BlockStoreParams(block_stride=17)
            for row in tla.range(16):
                for group in base.static_range(4):
                    scale = base._matrix_tile(scales, row, group, 1, 1).load(
                        params=broadcast
                    )
                    values = base._mode2_unpack_group(
                        fp8, row, group * 128, scale, fp8_mask, fp32_mask, True
                    )
                    base._matrix_tile(dst, row, group * 128 * 17, 1, 128).store(
                        values, params=store
                    )
                rope_values = base._matrix_tile(rope, row, 0, 1, 64).load()
                base._matrix_tile(dst, row, 512 * 17, 1, 64).store(
                    rope_values, params=store, mask=rope_mask
                )
    else:
        with tla.vec.func(mode="simd"):
            dst_flat = base._vector_tensor(packed, 17 * 576, 1)
            zero = tla.full(0.0, dtype=tla.BFloat16)
            for j in tla.range((17 * 576) // 128):
                base._vector_view(dst_flat, j, 128).store(zero)
            last, _ = tla.update_mask(64, dtype=tla.BFloat16)
            base._vector_view(dst_flat, ((17 * 576) // 128) * 2, 64).store(
                zero, mask=last
            )


@tla.jit
def _decode_stage_chunk(
    sync,
    bufs,
    key,
    key_rows: tla.Constexpr[int],
    kv,
    address,
    row,
    part: tla.Constexpr[int],
    valid,
):
    raw = tla.recast_ptr(bufs.ub_kv0, dtype=tla.UInt8) + (part % 2) * 16 * 672
    packed = tla.recast_ptr(
        bufs.ub_kv1 if part % 2 == 0 else bufs.ub_o16, dtype=tla.BFloat16
    )
    reads = sync.m_dq_rec0 if part % 2 == 0 else sync.m_dq_rec1
    writes = sync.m_dq_out0 if part % 2 == 0 else sync.m_o16
    reads.lock(pipe=tla.arch.MTE2)
    base._mode2_copy_records(
        raw, kv.ptr + address, 16, 656, tla.params.CachePolicy.NORMAL
    )
    reads.unlock(pipe=tla.arch.MTE2)
    reads.lock(pipe=tla.arch.VECTOR)
    writes.lock(pipe=tla.arch.VECTOR)
    _decode_unpack(raw, packed, valid)
    reads.unlock(pipe=tla.arch.VECTOR)
    writes.unlock(pipe=tla.arch.VECTOR)
    writes.lock(pipe=tla.arch.MTE3)
    base._single_query_insert_nz(key + row * 16, packed, 16, key_rows, 17, 576)
    writes.unlock(pipe=tla.arch.MTE3)


@tla.jit
def _load_contiguous_window(
    kv_ready, sync, bufs, key, key_rows: tla.Constexpr[int], kv, address
):
    with tla.vector():
        for part in base.static_range(4):
            row = (part * 2 + tla.arch.sub_block_idx()) * 16
            _decode_stage_chunk(
                sync,
                bufs,
                key,
                key_rows,
                kv,
                address + row.to(tla.Int64) * tla.Int64(656),
                row,
                part,
                True,
            )
        base._set_both_aiv(kv_ready, tla.arch.MTE3)


@tla.jit
def _decode_load_kv(
    kv_ready,
    sync,
    bufs,
    key,
    key_rows: tla.Constexpr[int],
    kv,
    first_page,
    next_page,
    third_page,
    base_page,
    origin,
    length,
    offset,
    pages,
):
    with tla.vector():
        chunks = (128 + length - 1 + offset + 15) // 16
        # Each vector subcore converts alternate 16-token chunks. Separate
        # mutexes protect both input and output buffers while DMA overlaps conversion.
        for part in base.static_range(5):
            chunk = part * 2 + tla.arch.sub_block_idx()
            if chunk < chunks:
                row = chunk * 16
                token = origin + row
                page = token // 128
                physical_page = (
                    first_page
                    if page == base_page
                    else (next_page if page == base_page + 1 else third_page)
                )
                valid = physical_page >= 0 and physical_page < pages
                safe = physical_page if valid else tla.as_numeric(0)
                address = (
                    safe.to(tla.Int64) * tla.Int64(128) + (token % 128).to(tla.Int64)
                ) * tla.Int64(656)
                _decode_stage_chunk(
                    sync, bufs, key, key_rows, kv, address, row, part, valid
                )
        base._set_both_aiv(kv_ready, tla.arch.MTE3)


@tla.jit
def _decode_page_mask(
    weights, first_page, next_page, third_page, base_page, begin, pages
):
    with tla.vector():
        page = begin // 128
        split = 128 - begin % 128
        first_page_id = first_page if page == base_page else next_page
        second_page_id = next_page if page == base_page else third_page
        first_valid = first_page_id >= 0 and first_page_id < pages
        second_valid = second_page_id >= 0 and second_page_id < pages
        for part in base.static_range(2):
            with tla.vec.func(mode="simd"):
                window_offset = tla.add(
                    tla.arange(dtype=tla.Int32), tla.full(part * 64, dtype=tla.Int32)
                )
                vals = tla.where(
                    tla.cmp(window_offset, split, mode="lt"),
                    tla.full(0.0 if first_valid else float("-inf"), dtype=tla.Float32),
                    tla.full(0.0 if second_valid else float("-inf"), dtype=tla.Float32),
                )
                base._vector_view(base._vector_tensor(weights, 128, 1), part, 64).store(
                    vals
                )
                tla.local_mem_bar(
                    tla.params.MemType.VEC_STORE, tla.params.MemType.VEC_LOAD
                )


@tla.jit
def _decode_pv(
    sync,
    bufs,
    key,
    key_rows: tla.Constexpr[int],
    slot,
    flip: tla.Constexpr[bool],
    window_offset,
):
    with tla.cube():
        dt = tla.BFloat16
        l1p = base.l1_p_tensor(bufs.l1_p + slot * 64 * 128, dt, 64)
        for col in base.static_range(2):
            c = tla.make_tensor(
                bufs.l0c_o + col * 64 * 256,
                tla.make_layout_with_tag((64, 256), tla.Float32, tla.arch.L0Clayout),
            )
            value_tile = tla.make_tensor(
                key + window_offset * 16 + col * 256 * key_rows,
                tla.make_layout_with_tag((key_rows, 256), dt, tla.arch.zN),
            )
            for half in base.static_range(2):
                bank = (half + int(flip)) % 2
                free = sync.ab_free0 if bank == 0 else sync.ab_free1
                ready = sync.ab_ready0 if bank == 0 else sync.ab_ready1
                probability_ptr = bufs.l0a0 if bank == 0 else bufs.l0a1
                value_ptr = bufs.l0b0 if bank == 0 else bufs.l0b1
                probability_l0 = tla.make_tensor(
                    probability_ptr, tla.make_layout_with_tag((64, 64), dt, tla.arch.zN)
                )
                value_l0 = tla.make_tensor(
                    value_ptr, tla.make_layout_with_tag((64, 256), dt, tla.arch.nZ)
                )
                tla.wait_flag(free)
                tla.copy(value_l0, base._matrix_tile(value_tile, half * 64, 0, 64, 256))
                if col == 0:
                    if half == 0:
                        base._wait_both_aiv(sync.p_ready, tla.arch.MTE1)
                    tla.copy(
                        probability_l0, base._matrix_tile(l1p, 0, half * 64, 64, 64)
                    )
                base._signal_pipe(ready)
                if col == 0 and half == 0:
                    tla.wait_flag(sync.o_fix_done0)
                tla.mmad(c, probability_l0, value_l0, init_c=half == 0)
                tla.set_flag(free)


@tla.jit
def _decode_qk(
    kv_ready,
    sync,
    bufs,
    key,
    key_rows: tla.Constexpr[int],
    q_l1,
    slot,
    swap_l0: tla.Constexpr[bool] = False,
    window_offset=None,
    fresh=False,
):
    with tla.cube():
        dt = tla.BFloat16
        m = base.Q_ROWS
        scores = tla.make_tensor(
            bufs.l0c_s,
            tla.make_layout_with_tag(
                (m, base.KV_BLOCK), tla.Float32, tla.arch.L0Clayout
            ),
        )
        score_layout = base._matrix_layout(
            m, base.KV_BLOCK, base.KV_BLOCK, 1, tla.arch.RowMajor
        )
        tla.wait_flag(sync.s_fix_done)
        for panel in base.static_range(base.NUM_D_CHUNKS + 1):
            depth = base.ROPE_DIM if panel == base.NUM_D_CHUNKS else base.D_CHUNK
            ptr = key + window_offset * 16 + panel * 128 * key_rows
            key_panel = tla.make_tensor(
                ptr, tla.make_layout_with_tag((depth, key_rows), dt, tla.arch.nZ)
            )
            k_panel = base._matrix_tile(key_panel, 0, 0, depth, 128)
            bank = (panel + int(swap_l0)) % 2
            free = sync.ab_free0 if bank == 0 else sync.ab_free1
            ready = sync.ab_ready0 if bank == 0 else sync.ab_ready1
            q_ptr = bufs.l0a0 if bank == 0 else bufs.l0a1
            a = tla.make_tensor(
                q_ptr, tla.make_layout_with_tag((m, depth), dt, tla.arch.zN)
            )
            b = tla.make_tensor(
                bufs.l0b0 if bank == 0 else bufs.l0b1,
                tla.make_layout_with_tag((depth, 128), dt, tla.arch.nZ),
            )
            tla.wait_flag(free)
            tla.copy(a, base._matrix_tile(q_l1, 0, panel * base.D_CHUNK, m, depth))
            if panel == 0 and fresh:
                base._wait_both_aiv(
                    kv_ready,
                    tla.arch.MTE1,
                )
            tla.copy(b, k_panel)
            base._signal_pipe(ready)
            tla.mmad(scores, a, b, init_c=panel == 0)
            tla.set_flag(free)
        base._signal_pipe(sync.s_mm_ready)
        base._wait_both_aiv(sync.s_free, tla.arch.FIX)
        tla.copy(
            tla.make_tensor(bufs.ub_s, score_layout),
            scores,
            tla.params.CopyL0C2DstParams(l0c2ub_mode=tla.params.L0C2UBMode.SPLIT_M),
        )
        tla.set_flag(sync.s_fix_done)
        base._set_both_aiv(sync.s_ready, tla.arch.FIX)


@tla.jit
def _prepare_window(
    sync,
    bufs,
    kv,
    block_table,
    used,
    pages,
    width,
    uniform_kv_length,
    span: tla.Constexpr[int],
    queries_per_block: tla.Constexpr[int],
    page_aligned: tla.Constexpr[bool],
    sequence,
    query_offset,
    key,
    key_rows: tla.Constexpr[int],
    kv_ready,
):
    length = queries_per_block
    page_table = tla.make_tensor(
        block_table.ptr + sequence * width, base._vector_layout(width, 1)
    )
    sequence_kv_length = uniform_kv_length if uniform_kv_length >= 0 else used[sequence]
    if tla.const_expr(page_aligned):
        page_shift = (129 - span + query_offset) // 128 - 2
        intra = (129 - span + query_offset) % 128
        base_page = sequence_kv_length // 128 + page_shift
        begin = base_page * 128 + intra
        offset = intra % 16
        origin = begin - offset
    else:
        begin = sequence_kv_length - span + query_offset + 1 - 128
        base_page = begin // 128
        offset = begin % 16
        origin = begin - offset
    first_page = page_table[base_page]
    next_page = (
        page_table[base_page + 1] if base_page + 1 < width else tla.as_numeric(-1)
    )
    # A grouped tile can span up to three physical pages.
    third_page = (
        tla.as_numeric(-1)
        if tla.const_expr(page_aligned)
        else (
            page_table[base_page + 2] if base_page + 2 < width else tla.as_numeric(-1)
        )
    )
    # One query can read exactly 128 records when its physical pages are adjacent.
    contiguous_window = (
        first_page >= 0
        and first_page < pages
        and (begin % 128 == 0 or (next_page == first_page + 1 and next_page < pages))
    )
    tile_offset = offset
    if tla.const_expr(queries_per_block == 1):
        if contiguous_window:
            address = (
                first_page.to(tla.Int64) * tla.Int64(128) + (begin % 128).to(tla.Int64)
            ) * tla.Int64(656)
            _load_contiguous_window(kv_ready, sync, bufs, key, key_rows, kv, address)
            tile_offset = tla.as_numeric(0)
        else:
            _decode_load_kv(
                kv_ready,
                sync,
                bufs,
                key,
                key_rows,
                kv,
                first_page,
                next_page,
                third_page,
                base_page,
                origin,
                length,
                offset,
                pages,
            )
    else:
        _decode_load_kv(
            kv_ready,
            sync,
            bufs,
            key,
            key_rows,
            kv,
            first_page,
            next_page,
            third_page,
            base_page,
            origin,
            length,
            offset,
            pages,
        )
    return first_page, next_page, third_page, base_page, begin, tile_offset


@tla.jit
def _group_body(
    q,
    kv,
    block_table,
    used,
    out,
    scale,
    pages,
    width,
    uniform_kv_length,
    span: tla.Constexpr[int],
    queries_per_block: tla.Constexpr[int],
    page_aligned: tla.Constexpr[bool],
    sequence,
    query_offset,
    bufs,
    sync,
    weights,
    key,
    key_rows: tla.Constexpr[int],
    front: tla.Constexpr[int],
):
    dt = tla.BFloat16
    first = sequence * span + query_offset
    length = queries_per_block
    with tla.cube():
        if length > 0:
            dst = tla.make_tensor(
                bufs.l1_q, tla.make_layout_with_tag((64, 576), dt, tla.arch.zN)
            )
            gm = base._matrix_tensor(
                q.ptr + first * 64 * 576, 64, 576, 576, 1, tla.arch.RowMajor
            )
            tla.wait_flag(sync.q_l0a_free)
            tla.copy(dst, gm, cache_policy=tla.params.CachePolicy.NORMAL)
            tla.set_flag(sync.q_l1_ready)
    key0 = key
    first0, next0, third0, page0, begin0, tile0 = _prepare_window(
        sync,
        bufs,
        kv,
        block_table,
        used,
        pages,
        width,
        uniform_kv_length,
        span,
        front,
        page_aligned,
        sequence,
        query_offset,
        key0,
        key_rows,
        sync.kv_stage_ready,
    )
    if tla.const_expr(front < queries_per_block):
        key1 = key0 + key_rows * 576
        first1, next1, third1, page1, begin1, tile1 = _prepare_window(
            sync,
            bufs,
            kv,
            block_table,
            used,
            pages,
            width,
            uniform_kv_length,
            span,
            queries_per_block - front,
            page_aligned,
            sequence + 1,
            0,
            key1,
            key_rows,
            sync.kv_l1_free,
        )
    else:
        key1 = key0
        first1, next1, third1, page1, begin1, tile1 = (
            first0,
            next0,
            third0,
            page0,
            begin0,
            tile0,
        )
    # QK for the current query overlaps softmax and PV for its predecessor.
    for tick in base.static_range(queries_per_block + 1):
        if tick < length:
            key = key1 if tick >= front else key0
            tile_offset = tile1 - front if tick >= front else tile0
            kv_ready = sync.kv_l1_free if tick >= front else sync.kv_stage_ready
            task = first + tick
            slot = tick % 2
            with tla.cube():
                if slot == 0:
                    tla.wait_flag(sync.q_l1_ready)
                else:
                    tla.wait_flag(sync.k_l1_ready0)
                if tick + 1 < length:
                    if slot == 0:
                        tla.wait_flag(sync.k_l0b_free0)
                    else:
                        tla.wait_flag(sync.q_l0a_free)
                    nxt = tla.make_tensor(
                        bufs.l1_q + (1 - slot) * 64 * 576,
                        tla.make_layout_with_tag((64, 576), dt, tla.arch.zN),
                    )
                    next_q = base._matrix_tensor(
                        q.ptr + (task + 1) * 64 * 576,
                        64,
                        576,
                        576,
                        1,
                        tla.arch.RowMajor,
                    )
                    tla.copy(nxt, next_q, cache_policy=tla.params.CachePolicy.NORMAL)
                    if slot == 0:
                        tla.set_flag(sync.k_l1_ready0)
                    else:
                        tla.set_flag(sync.q_l1_ready)
            current = tla.make_tensor(
                bufs.l1_q + slot * 64 * 576,
                tla.make_layout_with_tag((64, 576), dt, tla.arch.zN),
            )
            if slot == 0:
                _decode_qk(
                    kv_ready,
                    sync,
                    bufs,
                    key,
                    key_rows,
                    current,
                    slot,
                    False,
                    tile_offset + tick,
                    tick == 0 or tick == front,
                )
            else:
                _decode_qk(
                    kv_ready,
                    sync,
                    bufs,
                    key,
                    key_rows,
                    current,
                    slot,
                    True,
                    tile_offset + tick,
                    tick == 0 or tick == front,
                )
            with tla.cube():
                if slot == 0:
                    tla.set_flag(sync.q_l0a_free)
                else:
                    tla.set_flag(sync.k_l0b_free0)
        if tick > 0 and tick <= length:
            prev = (tick - 1) % 2
            prev_key = key1 if tick > front else key0
            prev_tile = tile1 - front if tick > front else tile0
            first_page = first1 if tick > front else first0
            next_page = next1 if tick > front else next0
            third_page = third1 if tick > front else third0
            base_page = page1 if tick > front else page0
            begin = begin1 - front if tick > front else begin0
            _decode_page_mask(
                weights + prev * 128,
                first_page,
                next_page,
                third_page,
                base_page,
                begin + tick - 1,
                pages,
            )
            _stage_probabilities(sync, bufs, prev, weights + prev * 128, scale)
            if prev == 0:
                _decode_pv(
                    sync, bufs, prev_key, key_rows, prev, False, prev_tile + tick - 1
                )
            else:
                _decode_pv(
                    sync, bufs, prev_key, key_rows, prev, True, prev_tile + tick - 1
                )
            with tla.cube():
                base._signal_pipe(sync.o_mm_ready0)
                l0c = tla.make_tensor(
                    bufs.l0c_o,
                    tla.make_layout_with_tag(
                        (64, 512), tla.Float32, tla.arch.L0Clayout
                    ),
                )
                gm_out = base._matrix_tensor(
                    out.ptr + (first + tick - 1) * 64 * 512,
                    64,
                    512,
                    512,
                    1,
                    tla.arch.RowMajor,
                )
                tla.copy(gm_out, l0c, cache_policy=tla.params.CachePolicy.NORMAL)
                tla.set_flag(sync.o_fix_done0)


@tla.jit
def _flat_segment(
    q,
    kv,
    block_table,
    used,
    out,
    scale,
    pages,
    width,
    uniform_kv_length,
    span: tla.Constexpr[int],
    tasks: tla.Constexpr[int],
    sequence,
    local: tla.Constexpr[int],
    bufs,
    sync,
    weights,
):
    front = min(span - local, tasks)
    _group_body(
        q,
        kv,
        block_table,
        used,
        out,
        scale,
        pages,
        width,
        uniform_kv_length,
        span,
        tasks,
        True,
        sequence,
        local,
        bufs,
        sync,
        weights,
        bufs.l1_k,
        144,
        front,
    )


@tla.kernel
def qsmla_decode_kernel(
    q_address: tla.Int64,
    kv_address: tla.Int64,
    block_table_address: tla.Int64,
    used_address: tla.Int64,
    out_address: tla.Int64,
    scale: tla.Float32,
    pages: tla.Int32,
    width: tla.Int32,
    uniform_kv_length: tla.Int32,
    span: tla.Constexpr[int],
    queries_per_block: tla.Constexpr[int],
    page_aligned: tla.Constexpr[bool],
    stride: tla.Constexpr[int],
    tail: tla.Constexpr[int],
    batch_size: tla.Constexpr[int],
):
    q = base._vector_tensor(
        tla.make_ptr(tla.BFloat16, q_address, tla.AddressSpace.gm),
        batch_size * span * 64 * 576,
        1,
    )
    kv = base._vector_tensor(
        tla.make_ptr(tla.UInt8, kv_address, tla.AddressSpace.gm),
        pages.to(tla.Int64) * tla.Int64(128 * 656),
        1,
    )
    block_table = base._vector_tensor(
        tla.make_ptr(tla.Int32, block_table_address, tla.AddressSpace.gm),
        batch_size * width,
        1,
    )
    used = base._vector_tensor(
        tla.make_ptr(tla.Int32, used_address, tla.AddressSpace.gm), batch_size, 1
    )
    out = base._vector_tensor(
        tla.make_ptr(tla.BFloat16, out_address, tla.AddressSpace.gm),
        batch_size * span * 64 * 512,
        1,
    )
    dt = tla.BFloat16
    bufs = base.alloc_buffers(
        dt,
        kv_pad=4,
        kv_raw_pad=5,
        stat_pad=base.VL,
        one_ub_score=True,
        keep_q=True,
        single_p_l1=False,
        rolling=True,
        query_columns=2 * 576,
        key_columns=648 if stride else 360,
    )
    sync = base.declare_sync(need_fused_dequant=True, direct_kv=True, vector_query=True)
    weights = tla.allocate(256, tla.Float32, tla.AddressSpace.ub, 256)
    base.init_sync(sync)

    # A flat tile can end in the next sequence. Each segment owns a separate
    # L1 window, so both vector subcores can unpack it while Cube finishes PV.
    if tla.const_expr(stride > 0):
        tile = queries_per_block
        job = tla.arch.block_idx()
        sequence = job * tile // span
        local = job * tile % span
        for residue in base.static_range(span // stride):
            if local == residue * stride:
                if tla.const_expr(tail > 0):
                    if job == tla.arch.block_num() - 1:
                        _flat_segment(
                            q,
                            kv,
                            block_table,
                            used,
                            out,
                            scale,
                            pages,
                            width,
                            uniform_kv_length,
                            span,
                            tail,
                            sequence,
                            residue * stride,
                            bufs,
                            sync,
                            weights,
                        )
                    else:
                        _flat_segment(
                            q,
                            kv,
                            block_table,
                            used,
                            out,
                            scale,
                            pages,
                            width,
                            uniform_kv_length,
                            span,
                            tile,
                            sequence,
                            residue * stride,
                            bufs,
                            sync,
                            weights,
                        )
                else:
                    _flat_segment(
                        q,
                        kv,
                        block_table,
                        used,
                        out,
                        scale,
                        pages,
                        width,
                        uniform_kv_length,
                        span,
                        tile,
                        sequence,
                        residue * stride,
                        bufs,
                        sync,
                        weights,
                    )
    else:
        groups = span // queries_per_block
        job = tla.arch.block_idx()
        sequence = job // groups
        part = job % groups
        if tla.const_expr(groups == 1):
            _group_body(
                q,
                kv,
                block_table,
                used,
                out,
                scale,
                pages,
                width,
                uniform_kv_length,
                span,
                queries_per_block,
                page_aligned,
                sequence,
                0,
                bufs,
                sync,
                weights,
                bufs.l1_k,
                160,
                queries_per_block,
            )
        elif tla.const_expr(page_aligned and groups <= 3):
            for index in base.static_range(groups):
                if part == index:
                    _group_body(
                        q,
                        kv,
                        block_table,
                        used,
                        out,
                        scale,
                        pages,
                        width,
                        uniform_kv_length,
                        span,
                        queries_per_block,
                        page_aligned,
                        sequence,
                        index * queries_per_block,
                        bufs,
                        sync,
                        weights,
                        bufs.l1_k,
                        160,
                        queries_per_block,
                    )
        else:
            _group_body(
                q,
                kv,
                block_table,
                used,
                out,
                scale,
                pages,
                width,
                uniform_kv_length,
                span,
                queries_per_block,
                page_aligned,
                sequence,
                part * queries_per_block,
                bufs,
                sync,
                weights,
                bufs.l1_k,
                160,
                queries_per_block,
            )


@tla.jit
def _decode_softmax(scores, probs, weights, scale, head_rows: tla.Constexpr[int] = 64):
    rows = head_rows // 2
    scores = base._matrix_tensor(
        scores, rows, base.KV_BLOCK, base.KV_BLOCK, 1, tla.arch.RowMajor
    )
    packed = base._matrix_tensor(
        probs, rows, rows * base.KV_BLOCK, 16, 1, tla.arch.RowMajor
    )
    weights = base._vector_tensor(weights, base.KV_BLOCK, 1)
    with tla.vec.func(mode="simd"):
        full = tla.create_mask(pattern=tla.mask.ALL, dtype=tla.Float32)
        first, _ = tla.update_mask(1, dtype=tla.Float32)
        other_lanes = tla.bitwise_not(first)
        zero = tla.full(0.0, dtype=tla.Float32)
        lane_zero = tla.full(0, dtype=tla.Int32)
        weight0 = base._vector_view(weights, 0, base.VL).load()
        weight1 = base._vector_view(weights, 1, base.VL).load()
        brc = tla.params.NormalLoadParams(load_dist=tla.params.LoadDist.DIST_BRC_B32)
        bf16_cast = tla.params.CastParams(
            reg_slot=tla.params.RegSlot.ZERO,
            sat_mode=tla.params.SatMode.SAT,
            round_mode=tla.params.RoundMode.CAST_RINT,
        )
        block_store = tla.params.BlockStoreParams(block_stride=rows)
        for group in tla.range(rows // 8):
            logits00 = tla.add(
                tla.mul(
                    base._matrix_tile(scores, group * 8 + 0, 0, 1, base.VL).load(),
                    scale,
                ),
                weight0,
            )
            logits01 = tla.add(
                tla.mul(
                    base._matrix_tile(scores, group * 8 + 1, 0, 1, base.VL).load(),
                    scale,
                ),
                weight0,
            )
            logits02 = tla.add(
                tla.mul(
                    base._matrix_tile(scores, group * 8 + 2, 0, 1, base.VL).load(),
                    scale,
                ),
                weight0,
            )
            logits03 = tla.add(
                tla.mul(
                    base._matrix_tile(scores, group * 8 + 3, 0, 1, base.VL).load(),
                    scale,
                ),
                weight0,
            )
            logits04 = tla.add(
                tla.mul(
                    base._matrix_tile(scores, group * 8 + 4, 0, 1, base.VL).load(),
                    scale,
                ),
                weight0,
            )
            logits05 = tla.add(
                tla.mul(
                    base._matrix_tile(scores, group * 8 + 5, 0, 1, base.VL).load(),
                    scale,
                ),
                weight0,
            )
            logits06 = tla.add(
                tla.mul(
                    base._matrix_tile(scores, group * 8 + 6, 0, 1, base.VL).load(),
                    scale,
                ),
                weight0,
            )
            logits07 = tla.add(
                tla.mul(
                    base._matrix_tile(scores, group * 8 + 7, 0, 1, base.VL).load(),
                    scale,
                ),
                weight0,
            )
            logits10 = tla.add(
                tla.mul(
                    base._matrix_tile(
                        scores, group * 8 + 0, base.VL, 1, base.VL
                    ).load(),
                    scale,
                ),
                weight1,
            )
            logits11 = tla.add(
                tla.mul(
                    base._matrix_tile(
                        scores, group * 8 + 1, base.VL, 1, base.VL
                    ).load(),
                    scale,
                ),
                weight1,
            )
            logits12 = tla.add(
                tla.mul(
                    base._matrix_tile(
                        scores, group * 8 + 2, base.VL, 1, base.VL
                    ).load(),
                    scale,
                ),
                weight1,
            )
            logits13 = tla.add(
                tla.mul(
                    base._matrix_tile(
                        scores, group * 8 + 3, base.VL, 1, base.VL
                    ).load(),
                    scale,
                ),
                weight1,
            )
            logits14 = tla.add(
                tla.mul(
                    base._matrix_tile(
                        scores, group * 8 + 4, base.VL, 1, base.VL
                    ).load(),
                    scale,
                ),
                weight1,
            )
            logits15 = tla.add(
                tla.mul(
                    base._matrix_tile(
                        scores, group * 8 + 5, base.VL, 1, base.VL
                    ).load(),
                    scale,
                ),
                weight1,
            )
            logits16 = tla.add(
                tla.mul(
                    base._matrix_tile(
                        scores, group * 8 + 6, base.VL, 1, base.VL
                    ).load(),
                    scale,
                ),
                weight1,
            )
            logits17 = tla.add(
                tla.mul(
                    base._matrix_tile(
                        scores, group * 8 + 7, base.VL, 1, base.VL
                    ).load(),
                    scale,
                ),
                weight1,
            )
            peak0 = tla.max(logits00, logits10).reduce(tla.ReductionOp.MAX, mask=full)
            peak1 = tla.max(logits01, logits11).reduce(tla.ReductionOp.MAX, mask=full)
            peak2 = tla.max(logits02, logits12).reduce(tla.ReductionOp.MAX, mask=full)
            peak3 = tla.max(logits03, logits13).reduce(tla.ReductionOp.MAX, mask=full)
            peak4 = tla.max(logits04, logits14).reduce(tla.ReductionOp.MAX, mask=full)
            peak5 = tla.max(logits05, logits15).reduce(tla.ReductionOp.MAX, mask=full)
            peak6 = tla.max(logits06, logits16).reduce(tla.ReductionOp.MAX, mask=full)
            peak7 = tla.max(logits07, logits17).reduce(tla.ReductionOp.MAX, mask=full)
            peak_lanes0 = tla.where(other_lanes, zero, peak0)
            peak_lanes1 = tla.where(other_lanes, zero, peak1)
            peak_lanes2 = tla.where(other_lanes, zero, peak2)
            peak_lanes3 = tla.where(other_lanes, zero, peak3)
            peak_lanes4 = tla.where(other_lanes, zero, peak4)
            peak_lanes5 = tla.where(other_lanes, zero, peak5)
            peak_lanes6 = tla.where(other_lanes, zero, peak6)
            peak_lanes7 = tla.where(other_lanes, zero, peak7)
            new_peak0 = tla.max(
                tla.gather(peak_lanes0, lane_zero), tla.full(-3.4e38, dtype=tla.Float32)
            )
            new_peak1 = tla.max(
                tla.gather(peak_lanes1, lane_zero), tla.full(-3.4e38, dtype=tla.Float32)
            )
            new_peak2 = tla.max(
                tla.gather(peak_lanes2, lane_zero), tla.full(-3.4e38, dtype=tla.Float32)
            )
            new_peak3 = tla.max(
                tla.gather(peak_lanes3, lane_zero), tla.full(-3.4e38, dtype=tla.Float32)
            )
            new_peak4 = tla.max(
                tla.gather(peak_lanes4, lane_zero), tla.full(-3.4e38, dtype=tla.Float32)
            )
            new_peak5 = tla.max(
                tla.gather(peak_lanes5, lane_zero), tla.full(-3.4e38, dtype=tla.Float32)
            )
            new_peak6 = tla.max(
                tla.gather(peak_lanes6, lane_zero), tla.full(-3.4e38, dtype=tla.Float32)
            )
            new_peak7 = tla.max(
                tla.gather(peak_lanes7, lane_zero), tla.full(-3.4e38, dtype=tla.Float32)
            )
            a0 = tla.exp(tla.sub(logits00, new_peak0))
            a1 = tla.exp(tla.sub(logits01, new_peak1))
            a2 = tla.exp(tla.sub(logits02, new_peak2))
            a3 = tla.exp(tla.sub(logits03, new_peak3))
            a4 = tla.exp(tla.sub(logits04, new_peak4))
            a5 = tla.exp(tla.sub(logits05, new_peak5))
            a6 = tla.exp(tla.sub(logits06, new_peak6))
            a7 = tla.exp(tla.sub(logits07, new_peak7))
            b0 = tla.exp(tla.sub(logits10, new_peak0))
            b1 = tla.exp(tla.sub(logits11, new_peak1))
            b2 = tla.exp(tla.sub(logits12, new_peak2))
            b3 = tla.exp(tla.sub(logits13, new_peak3))
            b4 = tla.exp(tla.sub(logits14, new_peak4))
            b5 = tla.exp(tla.sub(logits15, new_peak5))
            b6 = tla.exp(tla.sub(logits16, new_peak6))
            b7 = tla.exp(tla.sub(logits17, new_peak7))
            denom0 = (a0 + b0).reduce(tla.ReductionOp.ADD, mask=full)
            denom1 = (a1 + b1).reduce(tla.ReductionOp.ADD, mask=full)
            denom2 = (a2 + b2).reduce(tla.ReductionOp.ADD, mask=full)
            denom3 = (a3 + b3).reduce(tla.ReductionOp.ADD, mask=full)
            denom4 = (a4 + b4).reduce(tla.ReductionOp.ADD, mask=full)
            denom5 = (a5 + b5).reduce(tla.ReductionOp.ADD, mask=full)
            denom6 = (a6 + b6).reduce(tla.ReductionOp.ADD, mask=full)
            denom7 = (a7 + b7).reduce(tla.ReductionOp.ADD, mask=full)
            denom_lanes0 = tla.where(other_lanes, zero, denom0)
            denom_lanes1 = tla.where(other_lanes, zero, denom1)
            denom_lanes2 = tla.where(other_lanes, zero, denom2)
            denom_lanes3 = tla.where(other_lanes, zero, denom3)
            denom_lanes4 = tla.where(other_lanes, zero, denom4)
            denom_lanes5 = tla.where(other_lanes, zero, denom5)
            denom_lanes6 = tla.where(other_lanes, zero, denom6)
            denom_lanes7 = tla.where(other_lanes, zero, denom7)
            divisor0 = tla.gather(denom_lanes0, lane_zero)
            divisor1 = tla.gather(denom_lanes1, lane_zero)
            divisor2 = tla.gather(denom_lanes2, lane_zero)
            divisor3 = tla.gather(denom_lanes3, lane_zero)
            divisor4 = tla.gather(denom_lanes4, lane_zero)
            divisor5 = tla.gather(denom_lanes5, lane_zero)
            divisor6 = tla.gather(denom_lanes6, lane_zero)
            divisor7 = tla.gather(denom_lanes7, lane_zero)
            divisor0 = tla.max(divisor0, tla.full(1.0, dtype=tla.Float32))
            divisor1 = tla.max(divisor1, tla.full(1.0, dtype=tla.Float32))
            divisor2 = tla.max(divisor2, tla.full(1.0, dtype=tla.Float32))
            divisor3 = tla.max(divisor3, tla.full(1.0, dtype=tla.Float32))
            divisor4 = tla.max(divisor4, tla.full(1.0, dtype=tla.Float32))
            divisor5 = tla.max(divisor5, tla.full(1.0, dtype=tla.Float32))
            divisor6 = tla.max(divisor6, tla.full(1.0, dtype=tla.Float32))
            divisor7 = tla.max(divisor7, tla.full(1.0, dtype=tla.Float32))
            inv0 = tla.div(tla.full(1.0, dtype=tla.Float32), divisor0)
            inv1 = tla.div(tla.full(1.0, dtype=tla.Float32), divisor1)
            inv2 = tla.div(tla.full(1.0, dtype=tla.Float32), divisor2)
            inv3 = tla.div(tla.full(1.0, dtype=tla.Float32), divisor3)
            inv4 = tla.div(tla.full(1.0, dtype=tla.Float32), divisor4)
            inv5 = tla.div(tla.full(1.0, dtype=tla.Float32), divisor5)
            inv6 = tla.div(tla.full(1.0, dtype=tla.Float32), divisor6)
            inv7 = tla.div(tla.full(1.0, dtype=tla.Float32), divisor7)
            a0 = tla.mul(a0, inv0)
            a1 = tla.mul(a1, inv1)
            a2 = tla.mul(a2, inv2)
            a3 = tla.mul(a3, inv3)
            a4 = tla.mul(a4, inv4)
            a5 = tla.mul(a5, inv5)
            a6 = tla.mul(a6, inv6)
            a7 = tla.mul(a7, inv7)
            b0 = tla.mul(b0, inv0)
            b1 = tla.mul(b1, inv1)
            b2 = tla.mul(b2, inv2)
            b3 = tla.mul(b3, inv3)
            b4 = tla.mul(b4, inv4)
            b5 = tla.mul(b5, inv5)
            b6 = tla.mul(b6, inv6)
            b7 = tla.mul(b7, inv7)
            pa0 = a0.to(tla.BFloat16, bf16_cast, mask=full)
            pa1 = a1.to(tla.BFloat16, bf16_cast, mask=full)
            pa2 = a2.to(tla.BFloat16, bf16_cast, mask=full)
            pa3 = a3.to(tla.BFloat16, bf16_cast, mask=full)
            pa4 = a4.to(tla.BFloat16, bf16_cast, mask=full)
            pa5 = a5.to(tla.BFloat16, bf16_cast, mask=full)
            pa6 = a6.to(tla.BFloat16, bf16_cast, mask=full)
            pa7 = a7.to(tla.BFloat16, bf16_cast, mask=full)
            pb0 = b0.to(tla.BFloat16, bf16_cast, mask=full)
            pb1 = b1.to(tla.BFloat16, bf16_cast, mask=full)
            pb2 = b2.to(tla.BFloat16, bf16_cast, mask=full)
            pb3 = b3.to(tla.BFloat16, bf16_cast, mask=full)
            pb4 = b4.to(tla.BFloat16, bf16_cast, mask=full)
            pb5 = b5.to(tla.BFloat16, bf16_cast, mask=full)
            pb6 = b6.to(tla.BFloat16, bf16_cast, mask=full)
            pb7 = b7.to(tla.BFloat16, bf16_cast, mask=full)
            probabilities0, _ = tla.deinterleave(pa0, pb0)
            probabilities1, _ = tla.deinterleave(pa1, pb1)
            probabilities2, _ = tla.deinterleave(pa2, pb2)
            probabilities3, _ = tla.deinterleave(pa3, pb3)
            probabilities4, _ = tla.deinterleave(pa4, pb4)
            probabilities5, _ = tla.deinterleave(pa5, pb5)
            probabilities6, _ = tla.deinterleave(pa6, pb6)
            probabilities7, _ = tla.deinterleave(pa7, pb7)
            base._matrix_tile(packed, group * 8 + 0, 0, 1, base.KV_BLOCK).store(
                probabilities0, params=block_store
            )
            base._matrix_tile(packed, group * 8 + 1, 0, 1, base.KV_BLOCK).store(
                probabilities1, params=block_store
            )
            base._matrix_tile(packed, group * 8 + 2, 0, 1, base.KV_BLOCK).store(
                probabilities2, params=block_store
            )
            base._matrix_tile(packed, group * 8 + 3, 0, 1, base.KV_BLOCK).store(
                probabilities3, params=block_store
            )
            base._matrix_tile(packed, group * 8 + 4, 0, 1, base.KV_BLOCK).store(
                probabilities4, params=block_store
            )
            base._matrix_tile(packed, group * 8 + 5, 0, 1, base.KV_BLOCK).store(
                probabilities5, params=block_store
            )
            base._matrix_tile(packed, group * 8 + 6, 0, 1, base.KV_BLOCK).store(
                probabilities6, params=block_store
            )
            base._matrix_tile(packed, group * 8 + 7, 0, 1, base.KV_BLOCK).store(
                probabilities7, params=block_store
            )
        tla.local_mem_bar(tla.params.MemType.VEC_STORE, tla.params.MemType.VEC_LOAD)


@tla.jit
def _decode_prob(
    sync,
    bufs,
    slot,
    weights,
    scale,
    last: tla.Constexpr[bool],
    head_rows: tla.Constexpr[int] = 64,
):
    with tla.vector():
        base._wait_both_aiv(sync.s_ready, tla.arch.VECTOR)
        sync.m_p.lock(pipe=tla.arch.VECTOR)
        probs = base._ub_p(bufs, head_rows // 2)
        _decode_softmax(bufs.ub_s, probs.ptr, weights, scale, head_rows)
        if not last:
            base._set_both_aiv(sync.s_free, tla.arch.VECTOR)
        sync.m_p.unlock(pipe=tla.arch.VECTOR)
        sync.m_p.lock(pipe=tla.arch.MTE3)
        l1 = base.l1_p_tensor(bufs.l1_p + slot * 64 * 128, tla.BFloat16, head_rows)
        tla.copy(
            base._matrix_view(l1, tla.arch.sub_block_idx(), 0, head_rows // 2, 128),
            probs,
        )
        sync.m_p.unlock(pipe=tla.arch.MTE3)
        base._set_both_aiv(sync.p_ready, tla.arch.MTE3)


@tla.jit
def _full_decode_pv(
    sync,
    bufs,
    key,
    key_rows: tla.Constexpr[int],
    slot,
    flip: tla.Constexpr[bool],
    window_offset,
    out,
    task,
    first: tla.Constexpr[bool],
    last: tla.Constexpr[bool],
    head_rows: tla.Constexpr[int] = 64,
    head_offset=0,
):
    with tla.cube():
        dt = tla.BFloat16
        l1p = base.l1_p_tensor(bufs.l1_p + slot * 64 * 128, dt, head_rows)
        for col in base.static_range(2):
            c = tla.make_tensor(
                bufs.l0c_o + col * 64 * 256,
                tla.make_layout_with_tag(
                    (head_rows, 256), tla.Float32, tla.arch.L0Clayout
                ),
            )
            value_tile = tla.make_tensor(
                key + window_offset * 16 + col * 256 * key_rows,
                tla.make_layout_with_tag((key_rows, 256), dt, tla.arch.zN),
            )
            for half in base.static_range(2):
                bank = (half + int(flip)) % 2
                free = sync.ab_free0 if bank == 0 else sync.ab_free1
                ready = sync.ab_ready0 if bank == 0 else sync.ab_ready1
                probability_ptr = bufs.l0a0 if bank == 0 else bufs.l0a1
                value_ptr = bufs.l0b0 if bank == 0 else bufs.l0b1
                probability_l0 = tla.make_tensor(
                    probability_ptr,
                    tla.make_layout_with_tag((head_rows, 64), dt, tla.arch.zN),
                )
                value_l0 = tla.make_tensor(
                    value_ptr, tla.make_layout_with_tag((64, 256), dt, tla.arch.nZ)
                )
                tla.wait_flag(free)
                tla.copy(value_l0, base._matrix_tile(value_tile, half * 64, 0, 64, 256))
                if col == 0:
                    if half == 0:
                        base._wait_both_aiv(sync.p_ready, tla.arch.MTE1)
                    tla.copy(
                        probability_l0,
                        base._matrix_tile(l1p, 0, half * 64, head_rows, 64),
                    )
                base._signal_pipe(ready)
                if half == 0 and not first:
                    tla.wait_flag(sync.o_fix_done0 if col == 0 else sync.o_fix_done1)
                tla.mmad(c, probability_l0, value_l0, init_c=half == 0)
                if col == 0 or not last:
                    tla.set_flag(free)
            base._signal_pipe(sync.o_mm_ready0)
            gm = base._matrix_tensor(
                out.ptr + (task * 64 + head_offset) * 512 + col * 256,
                head_rows,
                256,
                512,
                1,
                tla.arch.RowMajor,
            )
            tla.copy(gm, c, cache_policy=tla.params.CachePolicy.NORMAL)
            if not last:
                tla.set_flag(sync.o_fix_done0 if col == 0 else sync.o_fix_done1)


@tla.jit
def _full_decode_qk(
    kv_ready,
    sync,
    bufs,
    key,
    key_rows: tla.Constexpr[int],
    q_l1,
    slot,
    swap_l0: tla.Constexpr[bool] = False,
    window_offset=None,
    fresh=False,
    first: tla.Constexpr[bool] = False,
    last: tla.Constexpr[bool] = False,
    head_rows: tla.Constexpr[int] = 64,
):
    with tla.cube():
        dt = tla.BFloat16
        m = head_rows
        scores = tla.make_tensor(
            bufs.l0c_s,
            tla.make_layout_with_tag(
                (m, base.KV_BLOCK), tla.Float32, tla.arch.L0Clayout
            ),
        )
        score_layout = base._matrix_layout(
            m, base.KV_BLOCK, base.KV_BLOCK, 1, tla.arch.RowMajor
        )
        if not first:
            tla.wait_flag(sync.s_fix_done)
        for panel in base.static_range(base.NUM_D_CHUNKS + 1):
            depth = base.ROPE_DIM if panel == base.NUM_D_CHUNKS else base.D_CHUNK
            ptr = key + window_offset * 16 + panel * 128 * key_rows
            key_panel = tla.make_tensor(
                ptr, tla.make_layout_with_tag((depth, key_rows), dt, tla.arch.nZ)
            )
            k_panel = base._matrix_tile(key_panel, 0, 0, depth, 128)
            bank = (panel + int(swap_l0)) % 2
            free = sync.ab_free0 if bank == 0 else sync.ab_free1
            ready = sync.ab_ready0 if bank == 0 else sync.ab_ready1
            q_ptr = bufs.l0a0 if bank == 0 else bufs.l0a1
            a = tla.make_tensor(
                q_ptr, tla.make_layout_with_tag((m, depth), dt, tla.arch.zN)
            )
            b = tla.make_tensor(
                bufs.l0b0 if bank == 0 else bufs.l0b1,
                tla.make_layout_with_tag((depth, 128), dt, tla.arch.nZ),
            )
            if panel >= 2 or not first:
                tla.wait_flag(free)
            tla.copy(a, base._matrix_tile(q_l1, 0, panel * base.D_CHUNK, m, depth))
            if panel == 0 and fresh:
                base._wait_both_aiv(
                    kv_ready,
                    tla.arch.MTE1,
                )
            tla.copy(b, k_panel)
            base._signal_pipe(ready)
            tla.mmad(scores, a, b, init_c=panel == 0)
            tla.set_flag(free)
        base._signal_pipe(sync.s_mm_ready)
        if not first:
            base._wait_both_aiv(sync.s_free, tla.arch.FIX)
        tla.copy(
            tla.make_tensor(bufs.ub_s, score_layout),
            scores,
            tla.params.CopyL0C2DstParams(l0c2ub_mode=tla.params.L0C2UBMode.SPLIT_M),
        )
        if not last:
            tla.set_flag(sync.s_fix_done)
        base._set_both_aiv(sync.s_ready, tla.arch.FIX)


@tla.jit
def _full_prepare_window(
    sync,
    bufs,
    kv,
    block_table,
    used,
    pages,
    width,
    uniform_kv_length,
    span: tla.Constexpr[int],
    queries_per_block: tla.Constexpr[int],
    page_aligned: tla.Constexpr[bool],
    sequence,
    query_offset,
    key,
    key_rows: tla.Constexpr[int],
    kv_ready,
):
    length = queries_per_block
    page_table = tla.make_tensor(
        block_table.ptr + sequence * width, base._vector_layout(width, 1)
    )
    sequence_kv_length = width * 128
    if tla.const_expr(page_aligned):
        page_shift = (129 - span + query_offset) // 128 - 2
        intra = (129 - span + query_offset) % 128
        base_page = sequence_kv_length // 128 + page_shift
        begin = base_page * 128 + intra
        offset = intra % 16
        origin = begin - offset
    else:
        begin = sequence_kv_length - span + query_offset + 1 - 128
        base_page = begin // 128
        offset = begin % 16
        origin = begin - offset
    first_page = page_table[base_page]
    next_page = (
        page_table[base_page + 1] if base_page + 1 < width else tla.as_numeric(-1)
    )
    # A grouped tile can span up to three physical pages.
    third_page = (
        tla.as_numeric(-1)
        if tla.const_expr(page_aligned)
        else (
            page_table[base_page + 2] if base_page + 2 < width else tla.as_numeric(-1)
        )
    )
    # One query can read exactly 128 records when its physical pages are adjacent.
    contiguous_window = (
        first_page >= 0
        and first_page < pages
        and (begin % 128 == 0 or (next_page == first_page + 1 and next_page < pages))
    )
    tile_offset = offset
    if tla.const_expr(queries_per_block == 1):
        if contiguous_window:
            address = (
                first_page.to(tla.Int64) * tla.Int64(128) + (begin % 128).to(tla.Int64)
            ) * tla.Int64(656)
            _load_contiguous_window(kv_ready, sync, bufs, key, key_rows, kv, address)
            tile_offset = tla.as_numeric(0)
        else:
            _decode_load_kv(
                kv_ready,
                sync,
                bufs,
                key,
                key_rows,
                kv,
                first_page,
                next_page,
                third_page,
                base_page,
                origin,
                length,
                offset,
                pages,
            )
    else:
        _decode_load_kv(
            kv_ready,
            sync,
            bufs,
            key,
            key_rows,
            kv,
            first_page,
            next_page,
            third_page,
            base_page,
            origin,
            length,
            offset,
            pages,
        )
    return first_page, next_page, third_page, base_page, begin, tile_offset


@tla.jit
def _full_group_body(
    q,
    kv,
    block_table,
    used,
    out,
    scale,
    pages,
    width,
    uniform_kv_length,
    span: tla.Constexpr[int],
    queries_per_block: tla.Constexpr[int],
    page_aligned: tla.Constexpr[bool],
    sequence,
    query_offset,
    bufs,
    sync,
    weights,
    key,
    key_rows: tla.Constexpr[int],
    front: tla.Constexpr[int],
):
    dt = tla.BFloat16
    first = sequence * span + query_offset
    length = queries_per_block
    key0 = key
    first0, next0, third0, page0, begin0, tile0 = _full_prepare_window(
        sync,
        bufs,
        kv,
        block_table,
        used,
        pages,
        width,
        uniform_kv_length,
        span,
        front,
        page_aligned,
        sequence,
        query_offset,
        key0,
        key_rows,
        sync.kv_stage_ready,
    )
    if tla.const_expr(front < queries_per_block):
        key1 = key0 + key_rows * 576
        first1, next1, third1, page1, begin1, tile1 = _full_prepare_window(
            sync,
            bufs,
            kv,
            block_table,
            used,
            pages,
            width,
            uniform_kv_length,
            span,
            queries_per_block - front,
            page_aligned,
            sequence + 1,
            0,
            key1,
            key_rows,
            sync.kv_l1_free,
        )
    else:
        key1 = key0
        first1, next1, third1, page1, begin1, tile1 = (
            first0,
            next0,
            third0,
            page0,
            begin0,
            tile0,
        )
    # QK for the current query overlaps softmax and PV for its predecessor.
    for tick in base.static_range(queries_per_block + 1):
        if tick < length:
            key = key1 if tick >= front else key0
            tile_offset = tile1 - front if tick >= front else tile0
            kv_ready = sync.kv_l1_free if tick >= front else sync.kv_stage_ready
            task = first + tick
            slot = tick % 2
            with tla.cube():
                if slot == 0:
                    tla.wait_flag(sync.q_l1_ready)
                else:
                    tla.wait_flag(sync.k_l1_ready0)
                if 0 < tick and tick + 1 < length:
                    if tick > 0:
                        if slot == 0:
                            tla.wait_flag(sync.k_l0b_free0)
                        else:
                            tla.wait_flag(sync.q_l0a_free)
                    nxt = tla.make_tensor(
                        bufs.l1_q + (1 - slot) * 64 * 576,
                        tla.make_layout_with_tag((64, 576), dt, tla.arch.zN),
                    )
                    next_q = base._matrix_tensor(
                        q.ptr + (task + 1) * 64 * 576,
                        64,
                        576,
                        576,
                        1,
                        tla.arch.RowMajor,
                    )
                    tla.copy(nxt, next_q, cache_policy=tla.params.CachePolicy.NORMAL)
                    if slot == 0:
                        tla.set_flag(sync.k_l1_ready0)
                    else:
                        tla.set_flag(sync.q_l1_ready)
            current = tla.make_tensor(
                bufs.l1_q + slot * 64 * 576,
                tla.make_layout_with_tag((64, 576), dt, tla.arch.zN),
            )
            if slot == 0:
                _full_decode_qk(
                    kv_ready,
                    sync,
                    bufs,
                    key,
                    key_rows,
                    current,
                    slot,
                    False,
                    tile_offset + tick,
                    tick == 0 or tick == front,
                    tick == 0,
                    tick + 1 == length,
                )
            else:
                _full_decode_qk(
                    kv_ready,
                    sync,
                    bufs,
                    key,
                    key_rows,
                    current,
                    slot,
                    True,
                    tile_offset + tick,
                    tick == 0 or tick == front,
                    tick == 0,
                    tick + 1 == length,
                )
            with tla.cube():
                if tick + 2 < length:
                    if slot == 0:
                        tla.set_flag(sync.q_l0a_free)
                    else:
                        tla.set_flag(sync.k_l0b_free0)
        if tick > 0 and tick <= length:
            prev = (tick - 1) % 2
            prev_key = key1 if tick > front else key0
            prev_tile = tile1 - front if tick > front else tile0
            first_page = first1 if tick > front else first0
            next_page = next1 if tick > front else next0
            third_page = third1 if tick > front else third0
            base_page = page1 if tick > front else page0
            begin = begin1 - front if tick > front else begin0
            _decode_page_mask(
                weights + prev * 128,
                first_page,
                next_page,
                third_page,
                base_page,
                begin + tick - 1,
                pages,
            )
            _decode_prob(sync, bufs, prev, weights + prev * 128, scale, tick == length)
            if prev == 0:
                _full_decode_pv(
                    sync,
                    bufs,
                    prev_key,
                    key_rows,
                    prev,
                    False,
                    prev_tile + tick - 1,
                    out,
                    first + tick - 1,
                    tick == 1,
                    tick == length,
                )
            else:
                _full_decode_pv(
                    sync,
                    bufs,
                    prev_key,
                    key_rows,
                    prev,
                    True,
                    prev_tile + tick - 1,
                    out,
                    first + tick - 1,
                    tick == 1,
                    tick == length,
                )


@tla.jit
def _full_flat_segment(
    q,
    kv,
    block_table,
    used,
    out,
    scale,
    pages,
    width,
    uniform_kv_length,
    span: tla.Constexpr[int],
    tasks: tla.Constexpr[int],
    sequence,
    local: tla.Constexpr[int],
    bufs,
    sync,
    weights,
):
    front = min(span - local, tasks)
    _full_group_body(
        q,
        kv,
        block_table,
        used,
        out,
        scale,
        pages,
        width,
        uniform_kv_length,
        span,
        tasks,
        True,
        sequence,
        local,
        bufs,
        sync,
        weights,
        bufs.l1_k,
        144,
        front,
    )


@tla.kernel
def qsmla_full_pages_decode_kernel(
    q_address: tla.Int64,
    kv_address: tla.Int64,
    block_table_address: tla.Int64,
    out_address: tla.Int64,
    width: tla.Int32,
    span: tla.Constexpr[int],
    queries_per_block: tla.Constexpr[int],
    page_aligned: tla.Constexpr[bool],
    stride: tla.Constexpr[int],
    tail: tla.Constexpr[int],
    batch_size: tla.Constexpr[int],
    split_heads: tla.Constexpr[bool],
):
    pages = batch_size * width
    uniform_kv_length = width * 128
    scale = tla.Float32(0.041666666666666664)
    q = base._vector_tensor(
        tla.make_ptr(tla.BFloat16, q_address, tla.AddressSpace.gm),
        batch_size * span * 64 * 576,
        1,
    )
    kv = base._vector_tensor(
        tla.make_ptr(tla.UInt8, kv_address, tla.AddressSpace.gm),
        pages.to(tla.Int64) * tla.Int64(128 * 656),
        1,
    )
    block_table = base._vector_tensor(
        tla.make_ptr(tla.Int32, block_table_address, tla.AddressSpace.gm),
        batch_size * width,
        1,
    )
    used = block_table
    out = base._vector_tensor(
        tla.make_ptr(tla.BFloat16, out_address, tla.AddressSpace.gm),
        batch_size * span * 64 * 512,
        1,
    )
    dt = tla.BFloat16
    bufs = base.alloc_buffers(
        dt,
        kv_pad=4,
        kv_raw_pad=5,
        stat_pad=base.VL,
        one_ub_score=True,
        keep_q=True,
        single_p_l1=False,
        rolling=True,
        query_columns=2 * 576,
        key_columns=648 if stride else 360,
    )
    sync = base.declare_sync(need_fused_dequant=True, direct_kv=True, vector_query=True)
    weights = tla.allocate(256, tla.Float32, tla.AddressSpace.ub, 256)

    if tla.const_expr(split_heads):
        job = tla.arch.block_idx()
        task = job // 2
        head = (job % 2) * 32
        query = base._matrix_tensor(
            q.ptr + (task * 64 + head) * 576, 32, 576, 576, 1, tla.arch.RowMajor
        )
        qm = tla.make_tensor(
            bufs.l1_q, tla.make_layout_with_tag((32, 576), dt, tla.arch.zN)
        )
        with tla.cube():
            tla.copy(qm, query, cache_policy=tla.params.CachePolicy.NORMAL)
            tla.set_flag(sync.q_l1_ready)
        key = bufs.l1_k
        fid, sid, tid, base_page, begin, tile = _full_prepare_window(
            sync,
            bufs,
            kv,
            block_table,
            used,
            pages,
            width,
            uniform_kv_length,
            span,
            1,
            True,
            task // span,
            task % span,
            key,
            144,
            sync.kv_stage_ready,
        )
        with tla.cube():
            tla.wait_flag(sync.q_l1_ready)
        _full_decode_qk(
            sync.kv_stage_ready,
            sync,
            bufs,
            key,
            144,
            qm,
            0,
            False,
            tile,
            True,
            True,
            True,
            32,
        )
        _decode_page_mask(weights, fid, sid, tid, base_page, begin, pages)
        _decode_prob(sync, bufs, 0, weights, scale, True, 32)
        _full_decode_pv(
            sync, bufs, key, 144, 0, False, tile, out, task, True, True, 32, head
        )
    else:
        with tla.cube():
            first_task = tla.arch.block_idx() * queries_per_block
            q0 = tla.make_tensor(
                bufs.l1_q, tla.make_layout_with_tag((64, 576), dt, tla.arch.zN)
            )
            gm0 = base._matrix_tensor(
                q.ptr + first_task * 64 * 576, 64, 576, 576, 1, tla.arch.RowMajor
            )
            tla.copy(q0, gm0, cache_policy=tla.params.CachePolicy.NORMAL)
            tla.set_flag(sync.q_l1_ready)
            if tla.const_expr(queries_per_block > 1):
                if tail != 1 or tla.arch.block_idx() + 1 < tla.arch.block_num():
                    q1 = tla.make_tensor(
                        bufs.l1_q + 64 * 576,
                        tla.make_layout_with_tag((64, 576), dt, tla.arch.zN),
                    )
                    gm1 = base._matrix_tensor(
                        q.ptr + (first_task + 1) * 64 * 576,
                        64,
                        576,
                        576,
                        1,
                        tla.arch.RowMajor,
                    )
                    tla.copy(q1, gm1, cache_policy=tla.params.CachePolicy.NORMAL)
                    tla.set_flag(sync.k_l1_ready0)
        # A flat tile can end in the next sequence. Each segment owns a separate
        # L1 window, so both vector subcores can unpack it while Cube finishes PV.
        if tla.const_expr(stride > 0):
            tile = queries_per_block
            job = tla.arch.block_idx()
            sequence = job * tile // span
            local = job * tile % span
            for residue in base.static_range(span // stride):
                if local == residue * stride:
                    if tla.const_expr(tail > 0):
                        if job == tla.arch.block_num() - 1:
                            _full_flat_segment(
                                q,
                                kv,
                                block_table,
                                used,
                                out,
                                scale,
                                pages,
                                width,
                                uniform_kv_length,
                                span,
                                tail,
                                sequence,
                                residue * stride,
                                bufs,
                                sync,
                                weights,
                            )
                        else:
                            _full_flat_segment(
                                q,
                                kv,
                                block_table,
                                used,
                                out,
                                scale,
                                pages,
                                width,
                                uniform_kv_length,
                                span,
                                tile,
                                sequence,
                                residue * stride,
                                bufs,
                                sync,
                                weights,
                            )
                    else:
                        _full_flat_segment(
                            q,
                            kv,
                            block_table,
                            used,
                            out,
                            scale,
                            pages,
                            width,
                            uniform_kv_length,
                            span,
                            tile,
                            sequence,
                            residue * stride,
                            bufs,
                            sync,
                            weights,
                        )
        else:
            groups = span // queries_per_block
            job = tla.arch.block_idx()
            sequence = job // groups
            part = job % groups
            if tla.const_expr(groups == 1):
                _full_group_body(
                    q,
                    kv,
                    block_table,
                    used,
                    out,
                    scale,
                    pages,
                    width,
                    uniform_kv_length,
                    span,
                    queries_per_block,
                    page_aligned,
                    sequence,
                    0,
                    bufs,
                    sync,
                    weights,
                    bufs.l1_k,
                    160,
                    queries_per_block,
                )
            elif tla.const_expr(page_aligned and groups <= 3):
                for index in base.static_range(groups):
                    if part == index:
                        _full_group_body(
                            q,
                            kv,
                            block_table,
                            used,
                            out,
                            scale,
                            pages,
                            width,
                            uniform_kv_length,
                            span,
                            queries_per_block,
                            page_aligned,
                            sequence,
                            index * queries_per_block,
                            bufs,
                            sync,
                            weights,
                            bufs.l1_k,
                            160,
                            queries_per_block,
                        )
            else:
                _full_group_body(
                    q,
                    kv,
                    block_table,
                    used,
                    out,
                    scale,
                    pages,
                    width,
                    uniform_kv_length,
                    span,
                    queries_per_block,
                    page_aligned,
                    sequence,
                    part * queries_per_block,
                    bufs,
                    sync,
                    weights,
                    bufs.l1_k,
                    160,
                    queries_per_block,
                )


def run(
    q,
    quant_mode=2,
    *,
    ori_kv,
    ori_block_table,
    seqused_ori_kv,
    cmp_kv=None,
    cmp_sparse_indices=None,
    cmp_block_table=None,
    seqused_cmp_kv=None,
    cmp_topk_length=None,
    cmp_ratio=1,
    cmp_mask_mode=3,
    cmp_residual=None,
    cu_seqlens_q=None,
    seqused_q=None,
    softmax_scale=None,
    rope_head_dim=64,
    ori_mask_mode=4,
    ori_win_left=127,
    ori_win_right=0,
    layout_q="TND",
    layout_kv="PA_BSND",
    layer_id=0,
    return_softmax_lse=False,
    fused_gather=False,
    force_online=False,
    force_general=False,
    host_dva=False,
    ori_host_address=None,
    cmp_host_address=None,
    ori_host=None,
    cmp_host=None,
    ori_host_row_by_token=None,
    cmp_host_row_by_token=None,
):
    if (
        quant_mode,
        rope_head_dim,
        ori_mask_mode,
        ori_win_left,
        ori_win_right,
        layout_q,
    ) != (2, 64, 4, 127, 0, "TND"):
        raise ValueError("Expected mode 2, RoPE 64, causal SWA (127,0), TND")
    if layout_kv not in ("PA_BSND", "PA_BBND", "PA_BNBD", "PA_BLNBD"):
        raise ValueError("Expected layout_kv PA_BSND/PA_BBND/PA_BNBD/PA_BLNBD")
    hot_ori_stride = None
    hot_cmp_stride = None
    if layout_kv == "PA_BNBD":
        if fused_gather:
            # kv_n == 1: the flat byte order already matches PA_BSND, so keep the
            # caller's tensor and let the kernel refill it in place.
            hot_ori_stride = (128 * 656, 0)
            hot_cmp_stride = (128 * 656, 0)
        elif ori_kv.dim() == 5:
            ori_kv = ori_kv.permute(0, 1, 3, 2, 4).contiguous()
            if cmp_kv is not None:
                cmp_kv = cmp_kv.permute(0, 1, 3, 2, 4).contiguous()
        else:
            ori_kv = ori_kv.permute(0, 2, 1, 3).contiguous()
            if cmp_kv is not None:
                cmp_kv = cmp_kv.permute(0, 2, 1, 3).contiguous()
    elif layout_kv == "PA_BLNBD":
        if not 0 <= int(layer_id) < ori_kv.shape[1]:
            raise ValueError("layer_id out of range")
        if fused_gather:
            if ori_kv.dim() != 5:
                raise ValueError("fused PA_BLNBD expects a single [P,L,1,128,656] pool")
            hot_ori_stride = (ori_kv.shape[1] * 128 * 656, int(layer_id) * 128 * 656)
            if cmp_kv is not None:
                hot_cmp_stride = (cmp_kv.shape[1] * 128 * 656, int(layer_id) * 128 * 656)
        else:
            ori_kv = ori_kv[:, int(layer_id)].permute(0, 2, 1, 3).contiguous()
            if cmp_kv is not None:
                cmp_kv = cmp_kv[:, int(layer_id)].permute(0, 2, 1, 3).contiguous()
        if ori_block_table.dim() == 3:
            ori_block_table = ori_block_table[:, int(layer_id)]
        if cmp_block_table is not None and cmp_block_table.dim() == 3:
            cmp_block_table = cmp_block_table[:, int(layer_id)]
    base._check_tensor("q", q, torch.bfloat16, 3)
    if q.device.type != "npu" or q.dim() != 3 or q.shape[2] != 576 or q.shape[1] not in (8, 16, 32, 64):
        raise ValueError("Expected NPU BF16 q[T,8/16/32/64,576]")
    if hot_ori_stride is None:
        ori_ok = ori_kv.shape[1:] == (128, 1, 656)
    else:
        tail = ori_kv.shape[1:]
        ori_ok = tail == (1, 128, 656) or tail[1:] == (1, 128, 656)
    if (
        ori_kv.dtype not in (torch.uint8, torch.float8_e4m3fn)
        or not ori_ok
        or not 0 < ori_kv.shape[0] < (1 << 25)
        or not ori_kv.is_contiguous()
    ):
        raise ValueError("Expected contiguous FP8/byte KV [pages,128,1,656]")
    base._check_tensor("ori_block_table", ori_block_table, torch.int32, 2)
    batch, width = ori_block_table.shape
    base._check_tensor("seqused_ori_kv", seqused_ori_kv, torch.int32, 1)
    if (
        not 1 <= width <= 8192
        or not batch
        or seqused_ori_kv.numel() != batch
        or any(x.device != q.device for x in (ori_kv, ori_block_table, seqused_ori_kv))
    ):
        raise ValueError("Invalid page table, batch lengths, or input devices")
    if (cu_seqlens_q is None) == (seqused_q is None):
        raise ValueError("Supply either cumulative query offsets or query lengths")
    lens = seqused_q if cu_seqlens_q is None else cu_seqlens_q
    if lens.device != q.device or lens.numel() != batch + int(cu_seqlens_q is not None):
        raise ValueError("Invalid query metadata")
    host_cmp_lengths = None
    if (cmp_kv is not None and cu_seqlens_q is not None and seqused_cmp_kv is not None
            and seqused_cmp_kv.shape == (batch,) and seqused_cmp_kv.device == q.device):
        base._check_tensor("cu_seqlens", lens, torch.int32, 1)
        base._check_tensor("seqused_cmp_kv", seqused_cmp_kv, torch.int32, 1)
        # Take a fresh snapshot on the caller's stream in every invocation.
        host_cu = lens.to("cpu", non_blocking=True)
        host_ori = seqused_ori_kv.to("cpu", non_blocking=True)
        host_cmp = seqused_cmp_kv.to("cpu", non_blocking=True)
        torch.npu.current_stream(q.device).synchronize()
        offsets = host_cu.tolist()
        kv_lengths = host_ori.tolist()
        host_cmp_lengths = host_cmp.tolist()
    else:
        cu, offsets = base._build_cu_impl(cu_seqlens_q, seqused_q, batch, None, q.device)
        kv_lengths = seqused_ori_kv.tolist()
    rows = len(q)
    if (
        offsets[0] != 0
        or offsets[-1] != rows
        or any(a > b for a, b in zip(offsets, offsets[1:]))
    ):
        raise ValueError("Query offsets must span the TND rows in increasing order")
    if any(k < 0 or k > width * 128 for k in kv_lengths):
        raise ValueError("KV lengths exceed page-table capacity")
    if any(x is not None for x in (cmp_kv, cmp_sparse_indices, cmp_block_table, seqused_cmp_kv, cmp_topk_length)):
        from .csa import run_csa
        cu_ori_t = cu_cmp_t = None
        if fused_gather:
            zero = torch.zeros(1, dtype=torch.int32, device=q.device)
            cu_ori_t = torch.cat((zero, torch.cumsum(
                seqused_ori_kv.reshape(-1).to(torch.int32), 0, dtype=torch.int32)))
            cu_cmp_t = torch.cat((zero, torch.cumsum(
                seqused_cmp_kv.reshape(-1).to(torch.int32), 0, dtype=torch.int32)))
        return run_csa(q, ori_kv, ori_block_table, kv_lengths, offsets,
                       cmp_kv, cmp_block_table, cmp_sparse_indices, seqused_cmp_kv,
                       cmp_topk_length, cmp_ratio, cmp_mask_mode, softmax_scale,
                       return_softmax_lse, host_cmp_lengths, cmp_residual,
                       fused_gather, ori_host, cmp_host,
                       ori_host_row_by_token, cmp_host_row_by_token, force_online,
                       force_general, host_dva, ori_host_address, cmp_host_address,
                       None, cu_ori_t, cu_cmp_t, hot_ori_stride, hot_cmp_stride)
    out = q.new_empty((rows, 64, 512))
    lse = q.new_empty(
        (1, rows, 64) if return_softmax_lse else (0,), dtype=torch.float32
    )
    if rows:
        span = (
            offsets[1] if all(v == i * offsets[1] for i, v in enumerate(offsets)) else 0
        )
        cores = base._cube_cores(q.device)
        if (
            not return_softmax_lse
            and 0 < span < cores
            and batch <= cores
            and min(kv_lengths) >= span + 127
            and q.numel() <= 2147483647
        ):
            # Choose the smallest equal partition that fits one wave of cores.
            available = cores // batch
            queries_per_block = next(
                (
                    n
                    for n in range(1, min(span, 16) + 1)
                    if span % n == 0 and span // n <= available
                ),
                0,
            )
            if queries_per_block:
                # The kernel reconstructs its contiguous GM views from the checked
                # model shapes. Keep tensor owners alive through the launch.
                addresses = tuple(
                    tla.Int64(t.data_ptr())
                    for t in (q, ori_kv, ori_block_table, seqused_ori_kv, out)
                )
                scale = 576**-0.5 if softmax_scale is None else softmax_scale
                uniform = (
                    kv_lengths[0] if all(k == kv_lengths[0] for k in kv_lengths) else -1
                )
                if (
                    uniform == width * 128
                    and len(ori_kv) == batch * width
                    and scale == 576**-0.5
                ):
                    # All lengths and the physical page count follow from the page
                    # table shape. Individual page IDs still require validation.
                    kernel = qsmla_full_pages_decode_kernel
                    args = addresses[:3] + (addresses[-1], tla.Int32(width))
                else:
                    kernel = qsmla_decode_kernel
                    args = addresses + (
                        tla.Float32(scale),
                        tla.Int32(len(ori_kv)),
                        tla.Int32(width),
                        tla.Int32(uniform),
                    )
                page_aligned = all(k % 128 == 0 for k in kv_lengths)
                blocks = batch * (span // queries_per_block)
                stride = 0
                tail = 0
                tile = (rows + cores - 1) // cores
                if page_aligned and span <= 16 and tile < queries_per_block:
                    step = math.gcd(span, tile)
                    # Limit the number of statically emitted starting offsets.
                    if span // step <= 3:
                        stride = step
                        tail = rows % tile
                        queries_per_block = tile
                        blocks = (rows + tile - 1) // tile
                split_heads = (
                    kernel is qsmla_full_pages_decode_kernel and 2 * rows <= cores
                )
                if split_heads:
                    blocks = 2 * rows
                specialization = (
                    span,
                    queries_per_block,
                    page_aligned,
                    stride,
                    tail,
                    batch,
                )
                if kernel is qsmla_full_pages_decode_kernel:
                    specialization += (split_heads,)
                key = (
                    batch,
                    stride,
                    tail,
                    page_aligned,
                    id(kernel),
                    split_heads,
                    str(q.device),
                    span,
                    queries_per_block,
                )
                with torch.npu.device(q.device):
                    if key not in base._EXECUTOR_CACHE:
                        base._EXECUTOR_CACHE[key] = tla.compile(
                            kernel,
                            *args,
                            *specialization,
                            options=base.NPU_ARCH,
                        )
                    base._EXECUTOR_CACHE[key](*args, block_num=blocks)
                return out, lse
        ramp = torch.arange(256, dtype=torch.int32, device=q.device)
        tensors = (
            q,
            ori_kv.view(torch.uint8),
            ramp,
            ori_block_table,
            cu,
            seqused_ori_kv,
            out,
            lse if return_softmax_lse else base._dummy(q.device, torch.float32),
        )
        args = tuple(
            from_dlpack(
                t, layout_tag=tla.arch.RowMajor, origin_shape=(t.numel(),)
            ).mark_layout_dynamic()
            for t in tensors
        ) + (
            tla.Float32(576**-0.5 if softmax_scale is None else softmax_scale),
            tla.Int32(rows),
            tla.Int32(batch),
            tla.Int32(span),
            tla.Int32(len(ori_kv)),
            tla.Int32(width),
        )
        kernel = (
            qsmla_prefill_kernel
            if not return_softmax_lse
            and batch == 1
            and rows >= base._cube_cores(q.device)
            and kv_lengths[0] > 0
            else qsmla_window_kernel
        )
        key = (id(kernel), str(q.device), return_softmax_lse)
        if key not in base._EXECUTOR_CACHE:
            base._EXECUTOR_CACHE[key] = tla.compile(
                kernel, *args, return_softmax_lse, options=base.NPU_ARCH
            )
        base._EXECUTOR_CACHE[key](
            *args, block_num=min(rows, base._cube_cores(q.device))
        )
    return out, lse
