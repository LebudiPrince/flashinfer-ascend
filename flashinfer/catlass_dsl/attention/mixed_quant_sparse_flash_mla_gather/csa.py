"""CSA with a joint softmax over one SWA tile and up to 16 sparse tiles."""
import os
import torch
from .flat_binding import launch_args
import catlass.tla as tla
from catlass.tla.runtime import from_dlpack
from . import mode2_base as base


@tla.jit
def _csa_online_rows(sync, bufs, q_l1, resolved, weights, q, ori, cmp, indices, out, lse,
                     scale, rows, tiles, want_lse: tla.Constexpr[bool],
                     host_ori=None, host_cmp=None, host_desc=None, host_ub=None,
                     do_refill: tla.Constexpr[bool] = False,
                     ori_page_stride=None, ori_base=None, cmp_page_stride=None, cmp_base=None,
                     strided_hot: tla.Constexpr[bool] = False,
                     m: tla.Constexpr[int] = base.Q_ROWS, heads: tla.Constexpr[int] = base.Q_ROWS):
    dt = tla.BFloat16
    for task in tla.range(tla.arch.block_idx(), rows, tla.arch.block_num()):
        prefix = base._mode2_query_prefix(bufs, 2, False, m)
        base._mode2_fetch_query(sync, q_l1, prefix, q, task, m)
        base._mode2_install_query(sync, bufs, prefix, m)
        base.vec_init_from_sinks(sync, bufs, lse, task, m, m // 2, dt, has_sinks=0)
        first = task * tiles * 128
        base._mode2_stage_tile(sync, bufs, ori, indices, None, None, resolved, weights,
                               first, None, 0, 0, 0, 0, True,
                               host=host_ori, host_rows=host_desc, host_ub=host_ub,
                               host_first=first, do_refill=do_refill,
                               hot_page_stride=ori_page_stride, hot_base=ori_base,
                               strided_hot=strided_hot)
        for tile in tla.range(tiles):
            slot = tile % 2
            last = tile + 1 == tiles
            base._mode2_qk(sync, bufs, q_l1, slot, m=m)
            base._mode2_softmax(sync, bufs, weights + slot * 128, scale, last, None, False, m=m)
            base.wait_p_ready(sync)
            for seg in base.static_range(base.V_SEGS):
                base.iterate_bmm2_seg(sync, bufs, seg, slot, m, dt, single_p_l1=True, key_columns=576)
            base.iterate_bmm2_fixpipe(sync, bufs, m, start_output=tile == 0)
            if not last:
                other = 1 - slot
                base._mode2_stage_tile(sync, bufs, cmp, indices, None, None, resolved,
                                       weights + other * 128, first + (tile + 1) * 128,
                                       None, 0, 0, other, 0, True,
                                       host=host_cmp, host_rows=host_desc, host_ub=host_ub,
                                       host_first=first + (tile + 1) * 128, do_refill=do_refill,
                                       hot_page_stride=cmp_page_stride, hot_base=cmp_base,
                                       strided_hot=strided_hot)
            base._csa_pv_update(sync, bufs, out, lse, task, m, m // 2, 0, dt, tile == 0,
                                last, False, emit_lse=want_lse, heads=heads)
        with tla.cube():
            tla.set_flag(sync.q_l0a_free)


@tla.kernel
def csa_kernel(q: tla.Tensor, ori: tla.Tensor, cmp: tla.Tensor, indices: tla.Tensor,
               out: tla.Tensor, lse: tla.Tensor,
               host_ori: tla.Tensor, host_cmp: tla.Tensor, host_desc: tla.Tensor,
               scale: tla.Float32, rows: tla.Int32,
               tiles: tla.Int32, host_ori_address: tla.Int64, host_cmp_address: tla.Int64,
               ori_page_stride: tla.Int64, ori_base: tla.Int64,
               cmp_page_stride: tla.Int64, cmp_base: tla.Int64,
               want_lse: tla.Constexpr[bool],
               do_refill: tla.Constexpr[bool] = False,
               host_dva: tla.Constexpr[bool] = False,
               strided_hot: tla.Constexpr[bool] = False,
               heads: tla.Constexpr[int] = 64):
    dt = tla.BFloat16
    m = 16 if heads == 8 else heads
    if tla.const_expr(host_dva):
        host_ori = tla.make_tensor(
            tla.make_ptr(tla.UInt8, host_ori_address, tla.AddressSpace.gm),
            tla.make_layout(tla.make_shape(1), tla.make_stride(1)))
        host_cmp = tla.make_tensor(
            tla.make_ptr(tla.UInt8, host_cmp_address, tla.AddressSpace.gm),
            tla.make_layout(tla.make_shape(1), tla.make_stride(1)))
    bufs = base.alloc_buffers(dt, kv_pad=4, kv_raw_pad=5, stat_pad=base.VL,
                              one_ub_score=True, keep_q=True, single_p_l1=True,
                              query_columns=576-base.D_CHUNK, key_columns=576, q_rows=m)
    sync = base.declare_sync(need_fused_dequant=True, direct_kv=True)
    resolved = tla.allocate(128, tla.UInt32, tla.AddressSpace.ub, 256)
    host_ub = tla.allocate(128, tla.UInt32, tla.AddressSpace.ub, 256)
    weights = tla.allocate(256, tla.Float32, tla.AddressSpace.ub, 256)
    q_l1 = tla.make_tensor(bufs.l1_q, tla.make_layout_with_tag((m, 576-base.D_CHUNK), dt, tla.arch.zN))
    base.init_sync(sync)
    _csa_online_rows(sync, bufs, q_l1, resolved, weights, q, ori, cmp, indices,
                     out, lse, scale, rows, tiles, want_lse,
                     host_ori, host_cmp, host_desc, host_ub, do_refill,
                     ori_page_stride, ori_base, cmp_page_stride, cmp_base, strided_hot, m, heads)

@tla.kernel
def csa_fixed_kernel(q: tla.Tensor, ori: tla.Tensor, cmp: tla.Tensor, indices: tla.Tensor,
               out: tla.Tensor, lse: tla.Tensor, guard_ws: tla.Tensor,
               host_ori: tla.Tensor, host_cmp: tla.Tensor, host_desc: tla.Tensor,
               scale: tla.Float32, rows: tla.Int32,
               tiles: tla.Int32, host_ori_address: tla.Int64, host_cmp_address: tla.Int64,
               ori_page_stride: tla.Int64, ori_base: tla.Int64,
               cmp_page_stride: tla.Int64, cmp_base: tla.Int64,
               want_lse: tla.Constexpr[bool], full_prefill: tla.Constexpr[bool],
               do_refill: tla.Constexpr[bool] = False,
               host_dva: tla.Constexpr[bool] = False,
               strided_hot: tla.Constexpr[bool] = False,
               heads: tla.Constexpr[int] = 64):
    dt = tla.BFloat16
    m = 16 if heads == 8 else heads
    if tla.const_expr(host_dva):
        host_ori = tla.make_tensor(
            tla.make_ptr(tla.UInt8, host_ori_address, tla.AddressSpace.gm),
            tla.make_layout(tla.make_shape(1), tla.make_stride(1)))
        host_cmp = tla.make_tensor(
            tla.make_ptr(tla.UInt8, host_cmp_address, tla.AddressSpace.gm),
            tla.make_layout(tla.make_shape(1), tla.make_stride(1)))
    bufs = base.alloc_buffers(dt, kv_pad=4, kv_raw_pad=5, stat_pad=base.VL,
                              one_ub_score=True, keep_q=True, single_p_l1=True,
                              query_columns=576-base.D_CHUNK, key_columns=576, q_rows=m)
    sync = base.declare_sync(need_fused_dequant=True, direct_kv=True)
    resolved = tla.allocate(2176, tla.UInt32, tla.AddressSpace.ub, 256)
    weights = tla.allocate(256, tla.Float32, tla.AddressSpace.ub, 256)
    q_l1 = tla.make_tensor(bufs.l1_q, tla.make_layout_with_tag((m, 576-base.D_CHUNK), dt, tla.arch.zN))
    base.init_sync(sync)
    prob_free = tla.flag('mode2_prob_l0_free', tla.arch.CUBE, tla.arch.MTE1, id=6)
    with tla.cube():
        tla.set_flag(prob_free)
        base._set_both_aiv(sync.p_free, tla.arch.MTE1)
        for _ in base.static_range(base.KV_SLOTS):
            base._set_both_aiv(sync.kv_l1_free, tla.arch.MTE1)
    guard = tla.allocate(64, tla.Int32, tla.AddressSpace.ub, 256)
    locks = (tla.mutex('mode2_raw_right_even', id=13), tla.mutex('mode2_raw_right_odd', id=14))
    written = tla.cross_flag('mode2_range_written', mode=4)
    visible = tla.cross_flag('mode2_range_visible', mode=4)
    with tla.vector():
        guard_view = base._vector_tensor(guard, 64, 1)
        with tla.vec.func(mode='simd'):
            guard_view.store(tla.full(0, dtype=tla.Int32))
            tla.local_mem_bar(tla.params.MemType.VEC_STORE, tla.params.MemType.VEC_LOAD)
    shared = guard_ws.ptr + tla.arch.block_idx() * 16
    raw = tla.recast_ptr(bufs.ub_otmp_full, dtype=tla.UInt8)
    stride = base.KV_BLOCK // 4 * base._MODE2_UB_RECORD_BYTES
    banks = (raw, raw + stride, raw + 2 * stride, tla.recast_ptr(bufs.ub_kv0, dtype=tla.UInt8))
    for task in tla.range(tla.arch.block_idx(), rows, tla.arch.block_num()):
        stride_q = tla.arch.block_num()
        next_task = task + stride_q
        carried = task != tla.arch.block_idx()
        carry_next = next_task < rows
        slot_base = ((task-tla.arch.block_idx())//stride_q * 17) % base.KV_SLOTS
        prefix = base._mode2_query_prefix(bufs, (slot_base+2)%base.KV_SLOTS, carried, m)
        if not carried:
            base._mode2_fetch_query(sync, q_l1, prefix, q, task, m)
            base._csa_copy_descriptors(sync, indices, resolved, task*2176, 2176)
        if not carried:
            base._mode2_install_query(sync, bufs, prefix, m)
        if tla.const_expr(not full_prefill):
            base._csa_init_fixed_decode(sync, bufs, lse, m // 2, 0, False, guard)
        base._csa_stream_tiles(sync, bufs, q, q_l1, cmp, resolved, weights, out, lse, guard, scale,
            task, tiles, banks, want_lse, indices, None, None, None, None, 0, 0, 0, 0,
            carried, carry_next, next_task, slot_base, tla.Int32(0), False, locks, shared, written, prob_free, None, None,
            False, True, True, False, False, False, False, None, True, ori, full_prefill,
            host_ori, host_cmp, host_desc, do_refill,
            ori_page_stride, ori_base, cmp_page_stride, cmp_base, strided_hot, m, heads)
        if not carry_next:
            with tla.cube():
                tla.set_flag(sync.q_l0a_free)
    if tla.const_expr(do_refill):
        with tla.vector():
            tla.set_flag(sync.refill_done)
    base._store_decode_guard(guard, shared, written)
    base._wait_decode_guard(written, visible)
    flags = base._vector_tensor(tla.recast_ptr(shared, dtype=tla.Int32), 16, 1)
    # Both vector lanes publish their range checks. Replay all rows on this core
    # with online softmax if any live score exceeded the fixed-exponent bound.
    if flags[0] | flags[8] != 0:
        if tla.const_expr(do_refill):
            # The replay reads Hot, so every fused refill must have landed.
            with tla.vector():
                tla.wait_flag(sync.refill_done)
        _csa_online_rows(sync, bufs, q_l1, resolved, weights, q, ori, cmp, indices,
                         out, lse, scale, rows, tiles, want_lse,
                         m=m, heads=heads)


@tla.kernel
def csa_resolve_kernel(ot: tla.Tensor, ct: tla.Tensor, idx: tla.Tensor, desc: tla.Tensor,
                       rows: tla.Int32, ori_first_end: tla.Int32, cmp_first_end: tla.Int32,
                       ori_pages: tla.Int32, cmp_pages: tla.Int32, ow: tla.Int32, cw: tla.Int32,
                       span: tla.Int32, slots: tla.Int32, per_sequence: tla.Constexpr[bool], group_rows: tla.Constexpr[int]):
    """Resolve SWA and sparse tiles with the query sequence's independent page tables."""
    if tla.const_expr(group_rows > 0):
        lane_buf = tla.allocate(64,tla.Int32,tla.AddressSpace.ub,256)
        ot_ub = tla.allocate(8192, tla.Int32, tla.AddressSpace.ub, 256)
        ct_ub = tla.allocate(8192, tla.Int32, tla.AddressSpace.ub, 256)
        ids = tla.allocate(group_rows * 2048, tla.Int32, tla.AddressSpace.ub, 256)
        resolved = tla.allocate(group_rows * 2176, tla.UInt32, tla.AddressSpace.ub, 256)
        copied = tla.flag('desc_input_ready', tla.arch.MTE2, tla.arch.VECTOR, id=0)
        ready = tla.flag('desc_output_ready', tla.arch.VECTOR, tla.arch.MTE3, id=0)
        drained = tla.flag('desc_output_drained', tla.arch.MTE3, tla.arch.VECTOR, id=0)
        read_done = tla.flag('desc_input_free', tla.arch.VECTOR, tla.arch.MTE2, id=0)
        with tla.vector():
            ori_table = base._vector_tensor(ot_ub, ow, 1)
            cmp_table = base._vector_tensor(ct_ub, cw, 1)
            if not per_sequence:
                tla.copy(ori_table, base._vector_tensor(ot.ptr, ow, 1))
                tla.copy(cmp_table, base._vector_tensor(ct.ptr, cw, 1))
            tla.set_flag(read_done)
            tla.set_flag(drained)
            for group in tla.range(tla.arch.block_idx(), rows // group_rows, tla.arch.block_num()):
                row0 = group * group_rows
                offset = row0
                tla.wait_flag(read_done)
                if tla.const_expr(per_sequence):
                    sequence = row0 // span
                    offset = row0 % span
                    tla.copy(ori_table, base._vector_tensor(ot.ptr + sequence * ow, ow, 1))
                    tla.copy(cmp_table, base._vector_tensor(ct.ptr + sequence * cw, cw, 1))
                input_tile = base._vector_tensor(ids, group_rows * 2048, 1)
                tla.copy(input_tile, base._vector_tensor(idx.ptr + row0 * 2048, group_rows * 2048, 1))
                base._signal_pipe(copied)
                tla.wait_flag(drained)
                for part in tla.range(group_rows):
                    end = ori_first_end + offset + part
                    visible = cmp_first_end + offset + part
                    sparse = base._vector_tensor(ids + part * 2048, 2048, 1)
                    dense_out = base._vector_tensor(resolved + part * 2176, 128, 1)
                    sparse_out = base._vector_tensor(resolved + part * 2176 + 128, 2048, 1)
                    lane_view = base._vector_tensor(lane_buf,64,1)
                    with tla.vec.func(mode='simd'):
                        lanes = tla.arange(dtype=tla.Int32)
                        zero = tla.full(0, dtype=tla.Int32)
                        invalid = tla.full(-1, dtype=tla.Int32)
                        page_mask = tla.full(127, dtype=tla.Int32)
                        ori_limit = tla.full(ori_pages, dtype=tla.Int32).bitcast(tla.UInt32)
                        cmp_limit = tla.full(cmp_pages, dtype=tla.Int32).bitcast(tla.UInt32)
                        limit = tla.full(visible, dtype=tla.Int32).bitcast(tla.UInt32)
                        full = tla.create_mask(pattern=tla.mask.ALL, dtype=tla.Int32)
                        # The dispatcher guarantees all 128 dense positions are visible.
                        for j in base.static_range(128 // base.VL):
                            token = lanes + (end - 128 + j * base.VL)
                            page = tla.gather(ori_table, tla.shift_right(token, 7), mask=full)
                            valid = tla.cmp(page.bitcast(tla.UInt32), ori_limit, mode='lt')
                            row_id = tla.shift_left(page, 7) + tla.bitwise_and(token, page_mask)
                            base._vector_view(dense_out, j, base.VL).store(tla.where(valid, row_id, invalid).bitcast(tla.UInt32))
                        miss = tla.full(2048, dtype=tla.Int32)
                        first = miss
                        pos = lanes
                        for k in tla.range(2048 // base.VL):
                            token = base._vector_view(sparse, k, base.VL).load()
                            first = tla.min(first, tla.where(tla.cmp(token, invalid, mode='eq'), pos, miss))
                            pos = pos + base.VL
                        first_lane = first.reduce(tla.ReductionOp.MIN, mask=full)
                        lane_view.store(first_lane,mask=tla.update_mask(1,dtype=tla.Int32)[0])
                        tla.local_mem_bar(tla.params.MemType.VEC_STORE,tla.params.MemType.VEC_LOAD)
                        stop = lane_view.load(params=tla.params.NormalLoadParams(load_dist=tla.params.LoadDist.DIST_BRC_B32))
                        pos = lanes
                        for idx_vec in tla.range(2048 // base.VL):
                            token = base._vector_view(sparse, idx_vec, base.VL).load()
                            prefix = tla.cmp(pos, stop, mode='lt')
                            live = tla.cmp(token.bitcast(tla.UInt32), limit, mode='lt', mask=prefix)
                            page = tla.gather(cmp_table, tla.shift_right(token, 7), mask=live)
                            valid = tla.cmp(page.bitcast(tla.UInt32), cmp_limit, mode='lt', mask=live)
                            row_id = tla.shift_left(page, 7) + tla.bitwise_and(token, page_mask)
                            base._vector_view(sparse_out, idx_vec, base.VL).store(tla.where(valid, row_id, invalid).bitcast(tla.UInt32))
                            pos = pos + base.VL
                tla.set_flag(read_done)
                base._signal_pipe(ready)
                dst = tla.recast_ptr(desc.ptr + row0 * 2176, dtype=tla.UInt32)
                tla.copy(base._vector_tensor(dst, group_rows * 2176, 1), base._vector_tensor(resolved, group_rows * 2176, 1))
                tla.set_flag(drained)
            tla.wait_flag(drained)
            tla.wait_flag(read_done)
    else:
        ot_ub = tla.allocate(8192, tla.Int32, tla.AddressSpace.ub, 256)
        ct_ub = tla.allocate(8192, tla.Int32, tla.AddressSpace.ub, 256)
        ids = tla.allocate(2176, tla.Int32, tla.AddressSpace.ub, 256)
        resolved = tla.allocate(2176, tla.UInt32, tla.AddressSpace.ub, 256)
        stop = tla.allocate(64, tla.Int32, tla.AddressSpace.ub, 256)
        copied = tla.flag('desc_input_ready', tla.arch.MTE2, tla.arch.VECTOR, id=0)
        resolved_ready = tla.flag('desc_output_ready', tla.arch.VECTOR, tla.arch.MTE3, id=0)
        scalar_ready = tla.flag('desc_bound_ready', tla.arch.VECTOR, tla.arch.SCALAR, id=0)
        drained = tla.flag('desc_output_drained', tla.arch.MTE3, tla.arch.VECTOR, id=0)
        read_done = tla.flag('desc_input_free', tla.arch.VECTOR, tla.arch.MTE2, id=0)
        with tla.vector():
            if not per_sequence:
                tla.copy(base._vector_tensor(ot_ub,ow,1),base._vector_tensor(ot.ptr,ow,1))
                tla.copy(base._vector_tensor(ct_ub,cw,1),base._vector_tensor(ct.ptr,cw,1))
            for row in tla.range(tla.arch.block_idx(),rows,tla.arch.block_num()):
                offset = row
                if tla.const_expr(per_sequence):
                    sequence = row // span
                    offset = row % span
                    tla.copy(base._vector_tensor(ot_ub,ow,1),base._vector_tensor(ot.ptr+sequence*ow,ow,1))
                    tla.copy(base._vector_tensor(ct_ub,cw,1),base._vector_tensor(ct.ptr+sequence*cw,cw,1))
                end = ori_first_end + offset
                visible = cmp_first_end + offset
                tla.copy(base._vector_tensor(ids+128,slots,1),base._vector_tensor(idx.ptr+row*2048,slots,1))
                base._signal_pipe(copied)
                dense_ids = base._vector_tensor(ids,128,1)
                sparse_ids = base._vector_tensor(ids+128,slots,1)
                stop_view = base._vector_tensor(stop,64,1)
                with tla.vec.func(mode='simd'):
                    lanes = tla.arange(dtype=tla.Int32)
                    first = tla.full(slots,dtype=tla.Int32)
                    miss = tla.full(slots,dtype=tla.Int32)
                    neg = tla.full(-1,dtype=tla.Int32)
                    pos = lanes
                    for i in tla.range(slots//base.VL):
                        val = base._vector_view(sparse_ids,i,base.VL).load()
                        first = tla.min(first,tla.where(tla.cmp(val,neg,mode='eq'),pos,miss))
                        pos = pos + base.VL
                    stop_view.store(first.reduce(tla.ReductionOp.MIN, mask=tla.create_mask(pattern=tla.mask.ALL,dtype=tla.Int32)), mask=tla.update_mask(1,dtype=tla.Int32)[0])
                    for j in base.static_range(128//base.VL):
                        base._vector_view(dense_ids,j,base.VL).store(lanes+(end-128+j*base.VL))
                    tla.local_mem_bar(tla.params.MemType.VEC_STORE,tla.params.MemType.VEC_LOAD)
                base._signal_pipe(scalar_ready)
                first_stop = stop_view[0]
                count = first_stop if first_stop < visible else visible
                base._mode2_resolve_records(ids,ot_ub,resolved,None,None,end,ori_pages,128,False)
                base._mode2_resolve_records(ids+128,ct_ub,resolved+128,None,count,visible,cmp_pages,slots,False)
                base._signal_pipe(resolved_ready)
                dst=tla.recast_ptr(desc.ptr+row*(slots+128),dtype=tla.UInt32)
                tla.copy(base._vector_tensor(dst,slots+128,1),base._vector_tensor(resolved,slots+128,1))
                base._signal_pipe(drained)
                base._signal_pipe(read_done)


def _resolve_full_rows(q, ori_table, cmp_table, indices, ori_first_end, cmp_first_end, ori_pages, cmp_pages,
                       span=0, slots=2048):
    rows = len(indices)
    desc = torch.empty((rows, 128 + slots), dtype=torch.int32, device=q.device)
    tensors = (ori_table, cmp_table, indices, desc)
    scalar_args = tuple(tla.Int32(v) for v in (rows, ori_first_end, cmp_first_end, ori_pages, cmp_pages,
                ori_table.size(-1), cmp_table.size(-1), span, slots))
    blocks = 2 * base._cube_cores(q.device)
    group_rows = 0
    extent = span or rows
    if (rows >= 128 and extent >= 128 and (not span or rows % span == 0)
            and slots == 2048 and ori_first_end >= 128 and cmp_first_end >= 2048
            and ori_first_end + extent - 1 <= ori_table.size(-1) * 128
            and cmp_first_end + extent - 1 <= cmp_table.size(-1) * 128):
        group_rows = 8
        while group_rows > 1 and (extent % group_rows or rows // group_rows < blocks):
            group_rows //= 2
    key = (id(csa_resolve_kernel), str(q.device), bool(span), group_rows)
    executor, args = launch_args(base._EXECUTOR_CACHE, key, csa_resolve_kernel, tensors,
                                 scalar_args, (bool(span), group_rows), base.NPU_ARCH)
    executor(*args, block_num=min(rows // max(1, group_rows), blocks))
    return desc


def _physical_rows(tokens, live, table, pages):
    # Clamp before reading the page table, including entirely invisible rows.
    col = (tokens.clamp(0, table.numel() * 128 - 1) // 128).long()
    page = table.index_select(0, col.flatten()).view_as(tokens)
    valid = live & (page >= 0) & (page < pages)
    return torch.where(valid, page * 128 + (tokens % 128), -1)


def _host_rows_desc(tok, ori_base, ids, cmp_base, device, ori_rows, cmp_rows, nslot):
    """Vectorized Host physical rows for the ori window + cmp top-k slots."""
    ori_idx = (tok + ori_base).clamp_(0, ori_rows.numel() - 1).long()
    h_ori = ori_rows[ori_idx]
    if nslot:
        cmp_idx = (ids[:, :nslot] + cmp_base).clamp_(0, cmp_rows.numel() - 1).long()
        h_cmp = cmp_rows[cmp_idx]
    else:
        h_cmp = torch.empty((tok.shape[0], 0), dtype=torch.int32, device=device)
    return torch.cat((h_ori, h_cmp), dim=1).contiguous()


def run_csa(q, ori, ori_table, ori_lengths, offsets, cmp, cmp_table, indices,
            cmp_lengths, topk_lengths, ratio, mask, scale, want_lse,
            host_cmp_lengths=None, cmp_residual=None, fused_gather=False,
            ori_host=None, cmp_host=None,
            ori_host_row_by_token=None, cmp_host_row_by_token=None,
            force_online=False, force_general=False, host_dva=False,
            ori_host_address=None, cmp_host_address=None, host_cmp_residual=None,
            cu_ori_tensor=None, cu_cmp_tensor=None,
            ori_hot_stride=None, cmp_hot_stride=None):
    if not 1 <= int(ratio) <= 128 or mask not in (0, 3):
        raise ValueError('Expected 1 <= cmp_ratio <= 128 and cmp_mask_mode in (0,3)')
    if any(x is None for x in (cmp, cmp_table, indices, cmp_lengths)):
        raise ValueError('CSA requires cmp_kv, cmp_block_table, cmp_sparse_indices and seqused_cmp_kv')
    cmp_rdims = cmp.shape[1:]
    if cmp_hot_stride is None:
        canonical = cmp_rdims == (128, 1, 656)
    else:
        canonical = cmp_rdims == (1, 128, 656) or cmp_rdims[1:] == (1, 128, 656)
    if (cmp.dtype not in (torch.uint8, torch.float8_e4m3fn) or not canonical
            or not cmp.is_contiguous() or not 0 < len(cmp) < (1 << 25)):
        raise ValueError('Expected contiguous CMP KV [pages,128,1,656] or a strided layer pool')
    for name, value, ndim in [('cmp_block_table', cmp_table, 2), ('seqused_cmp_kv', cmp_lengths, 1),
                              ('cmp_sparse_indices', indices, None), ('cmp_topk_length', topk_lengths, None)]:
        if value is not None:
            base._check_tensor(name, value, torch.int32, ndim)
    if any(x.device != q.device for x in (cmp, cmp_table, indices, cmp_lengths)) or (
            topk_lengths is not None and topk_lengths.device != q.device):
        raise ValueError('All CSA inputs must be on the same NPU')
    total, batch = len(q), len(ori_lengths)
    if (len(cmp_table) != batch or len(cmp_lengths) != batch or not 1 <= cmp_table.size(1) <= 8192
            or tuple(indices.shape) not in ((total, 2048), (total, 1, 2048))):
        raise ValueError('Invalid CMP table, batch or Top-K shape')
    if topk_lengths is not None and tuple(topk_lengths.shape) not in ((total,), (total, 1)):
        raise ValueError('cmp_topk_length expects one length per query [T] or [T,1]')
    cmp_used = cmp_lengths.tolist() if host_cmp_lengths is None else host_cmp_lengths
    if any(x < 0 or x > cmp_table.size(1) * 128 for x in cmp_used):
        raise ValueError('CMP length outside the page table capacity')
    if fused_gather:
        if host_dva:
            if ori_host_address is None or cmp_host_address is None:
                raise ValueError('host_dva requires ori_host_address and cmp_host_address')
        else:
            for name, value in (('ori_host', ori_host), ('cmp_host', cmp_host)):
                if value is None:
                    raise ValueError(f'fused_gather requires {name}')
                if (value.dtype not in (torch.uint8, torch.float8_e4m3fn)
                        or value.shape[-1] != 656 or not value.is_contiguous()
                        or value.device != q.device):
                    raise ValueError(f'{name} must be contiguous [rows,656] on the NPU')
            ori_host = ori_host.view(torch.uint8)
            cmp_host = cmp_host.view(torch.uint8)
        for name, value, ndim in (
                ('ori_host_row_by_token', ori_host_row_by_token, 1),
                ('cmp_host_row_by_token', cmp_host_row_by_token, 1)):
            if value is None:
                raise ValueError(f'fused_gather requires {name}')
            base._check_tensor('host_row_by_token', value, torch.int32, ndim)
            if value.device != q.device:
                raise ValueError('host_row_by_token must be on the NPU')
        for value, rows in ((ori_host_row_by_token, sum(ori_lengths)),
                            (cmp_host_row_by_token, sum(cmp_used))):
            if value.numel() != rows:
                raise ValueError('host_row_by_token must cover every KV token')
    residual = [0] * batch
    if host_cmp_residual is not None:
        residual = [int(x) for x in host_cmp_residual]
    elif cmp_residual is not None:
        base._check_tensor('cmp_residual', cmp_residual, torch.int32, 1)
        if cmp_residual.numel() != batch or cmp_residual.device != q.device:
            raise ValueError('cmp_residual expects [B] int32 on the same NPU')
        residual = [int(x) for x in cmp_residual.reshape(-1).tolist()]
    if mask == 0 or int(ratio) == 1:
        residual = [0] * batch
    cu_ori = [0]
    for x in (ori_lengths.tolist() if torch.is_tensor(ori_lengths) else ori_lengths):
        cu_ori.append(cu_ori[-1] + int(x))
    cu_cmp = [0]
    for x in cmp_used:
        cu_cmp.append(cu_cmp[-1] + int(x))
    if ori_hot_stride is None:
        ori_hot_stride = (128 * 656, 0)
    if cmp_hot_stride is None:
        cmp_hot_stride = (128 * 656, 0)
    strided_hot = bool(ori_hot_stride[1] or cmp_hot_stride[1]
                       or ori_hot_stride[0] != 128 * 656 or cmp_hot_stride[0] != 128 * 656)
    cu_ori_t = cu_ori_tensor
    cu_cmp_t = cu_cmp_tensor
    if fused_gather and cu_ori_t is None:
        cu_ori_t = torch.tensor(cu_ori, dtype=torch.int32, device=q.device)
        cu_cmp_t = torch.tensor(cu_cmp, dtype=torch.int32, device=q.device)
    indices = indices.view(total, 2048)
    heads = int(q.shape[1])
    if heads not in (8, 16, 32, 64):
        raise ValueError('Expected 8/16/32/64 query heads')
    # Kernel M tracks the real head count (H=8 maps to the cube minimum M=16).
    # Set MQLS_PAD_HEADS=1 to fall back to the validated M=64 padded path.
    kernel_heads = (16 if heads == 8 else heads) if os.environ.get("MQLS_PAD_HEADS") != "1" else 64
    if heads != kernel_heads:
        q_use = q.new_zeros((total, kernel_heads, q.shape[2]))
        q_use[:, :heads].copy_(q)
    else:
        q_use = q
    out_full = q.new_empty((total, kernel_heads, 512))
    out = out_full[:, :heads]
    lse_full = (q.new_empty((1, total, kernel_heads), dtype=torch.float32)
                if want_lse else q.new_empty((0,), dtype=torch.float32))
    lse = lse_full[:, :, :heads] if want_lse else lse_full
    lanes = None
    scale = 576**-0.5 if scale is None else float(scale)
    with torch.npu.device(q.device):
        # A homogeneous decode batch fits one grid. Flatten page tables so all
        # rows can be resolved in one pass, retaining per-sequence visibility.
        span = offsets[1]
        general = bool(fused_gather or force_general)
        batched = (batch > 1 and total <= 256 and span > 0 and
                   all(v == i * span for i, v in enumerate(offsets)) and
                   len(set(ori_lengths)) == len(set(cmp_used)) == 1 and
                   batch * max(ori_table.size(1), cmp_table.size(1)) * 128 < 2**31)
        long_batch = (not general and batch > 1 and 128 <= span <= 8192 and total <= 32768 and
                      mask == 3 and ratio == 1 and topk_lengths is None and
                      all(v == i * span for i, v in enumerate(offsets)) and
                      len(set(ori_lengths)) == len(set(cmp_used)) == 1 and
                      ori_lengths[0] - span + 1 >= 128 and cmp_used[0] - span + 1 >= 2048)
        batched = batched or long_batch
        groups = [(0, total)] if batched else zip(offsets, offsets[1:])
        for b, (start, stop) in enumerate(groups):
            large = (not batched and mask == 3 and topk_lengths is None and
                     ori_lengths[b] - (stop-start) + 1 >= 128 and
                     cmp_used[b] - (stop-start) + 1 >= 2048)
            chunk = total if long_batch else (8192 if large else 1024)
            for lo in range(start, stop, chunk):
                hi = min(lo + chunk, stop)
                ori_first = ori_lengths[b] + lo - stop + 1
                cmp_first = cmp_used[b] + lo - stop + 1
                seq_span = span if batched else stop-start
                full_prefill = False
                if long_batch:
                    full_prefill = True
                    nslot = 2048
                    desc = _resolve_full_rows(q, ori_table, cmp_table, indices,
                         ori_lengths[0]-span+1, cmp_used[0]-span+1, len(ori), len(cmp), span, nslot)
                elif (not force_general and mask == 3 and ratio == 1 and topk_lengths is None
                        and 0 < seq_span <= 16
                        and ori_lengths[b] - seq_span + 1 >= 128 and cmp_used[b] >= seq_span
                        and max(ori_table.size(1), cmp_table.size(1)) <= 8192):
                    nslot = (min(2048, cmp_used[b]) + 127) // 128 * 128
                    ot = ori_table if batched else ori_table[b]
                    ct = cmp_table if batched else cmp_table[b]
                    desc = _resolve_full_rows(q, ot, ct, indices[lo:hi],
                                              ori_lengths[b]-seq_span+1, cmp_used[b]-seq_span+1,
                                              len(ori), len(cmp), seq_span, nslot)
                    if fused_gather:
                        if lanes is None:
                            lanes = torch.arange(2048, device=q.device, dtype=torch.int32)
                        if batched:
                            row = torch.arange(lo, hi, device=q.device, dtype=torch.int32)[:, None]
                            seq = row // span
                            rel = row % span - span + 1
                        else:
                            seq = None
                            rel = torch.arange(lo-stop+1, hi-stop+1, device=q.device, dtype=torch.int32)[:, None]
                        end = ori_lengths[b] + rel
                        tok = end - 128 + lanes[:128]
                        host_desc = _host_rows_desc(
                            tok, cu_ori_t[seq] if batched else cu_ori[b],
                            indices[lo:hi], cu_cmp_t[seq] if batched else cu_cmp[b],
                            q.device, ori_host_row_by_token, cmp_host_row_by_token, nslot)
                elif (not force_general and not batched and mask == 3 and ratio == 1
                        and topk_lengths is None and hi-lo >= 128
                        and ori_first >= 128 and cmp_first >= 2048
                        and max(ori_table.size(1), cmp_table.size(1)) <= 8192):
                    full_prefill = True
                    nslot = 2048
                    desc = _resolve_full_rows(q, ori_table[b], cmp_table[b], indices[lo:hi],
                                              ori_first, cmp_first, len(ori), len(cmp))
                    if fused_gather:
                        if lanes is None:
                            lanes = torch.arange(2048, device=q.device, dtype=torch.int32)
                        rel = torch.arange(lo-stop+1, hi-stop+1, device=q.device, dtype=torch.int32)[:, None]
                        tok = ori_lengths[b] + rel - 128 + lanes[:128]
                        host_desc = _host_rows_desc(
                            tok, cu_ori[b], indices[lo:hi], cu_cmp[b],
                            q.device, ori_host_row_by_token, cmp_host_row_by_token, nslot)
                else:
                    if lanes is None:
                        lanes = torch.arange(2048, device=q.device, dtype=torch.int32)
                    if batched:
                        row = torch.arange(lo, hi, device=q.device, dtype=torch.int32)[:, None]
                        seq = row // span
                        rel = row % span - span + 1
                    else:
                        rel = torch.arange(lo-stop+1, hi-stop+1, device=q.device, dtype=torch.int32)[:, None]
                    end = ori_lengths[b] + rel
                    tok = end - 128 + lanes[:128]
                    ori_tokens = tok + seq * (ori_table.size(1) * 128) if batched else tok
                    ori_pages = ori_table.view(-1) if batched else ori_table[b]
                    ori_desc = _physical_rows(ori_tokens, (tok >= 0) & (tok < end), ori_pages, len(ori))
                    cap = min(2048, max(0, cmp_used[b] + (hi-stop if mask == 3 and not batched else 0)))
                    nslot = (cap + 127) // 128 * 128
                    cmp_act = int(cmp_used[b]) * int(ratio) + (
                        int(residual[b]) if mask == 3 and int(ratio) > 1 else 0)
                    desc = ori_desc
                    if nslot:
                        ids = indices[lo:hi, :nslot]
                        if mask == 3:
                            visible = (cmp_act + rel) // int(ratio)
                        else:
                            visible = torch.full_like(rel, cmp_act // int(ratio))
                        pos = lanes[:nslot]
                        sentinel = torch.where(ids == -1, pos, nslot).amin(-1, keepdim=True)
                        live = (pos < sentinel) & (pos < visible) & (ids >= 0) & (ids < visible)
                        if topk_lengths is not None:
                            live = live & (pos < topk_lengths[lo:hi].view(-1, 1))
                        cmp_tokens = ids.clamp(0, cmp_table.size(1)*128-1) + seq * (cmp_table.size(1)*128) if batched else ids
                        cmp_pages = cmp_table.view(-1) if batched else cmp_table[b]
                        cmp_desc = _physical_rows(cmp_tokens, live, cmp_pages, len(cmp))
                        desc = torch.cat((ori_desc, cmp_desc), dim=1)
                    if fused_gather:
                        host_desc = _host_rows_desc(
                            tok, cu_ori_t[seq] if batched else cu_ori[b],
                            ids if nslot else indices[lo:hi],
                            cu_cmp_t[seq] if batched else cu_cmp[b],
                            q.device, ori_host_row_by_token, cmp_host_row_by_token, nslot)
                aux = lse_full[0, lo:hi] if want_lse else base._dummy(q.device, torch.float32)
                if fused_gather and not host_dva:
                    host_tensors = (ori_host, cmp_host, host_desc)
                elif fused_gather:
                    host_tensors = (q[lo:hi], q[lo:hi], host_desc)
                else:
                    host_tensors = (q[lo:hi], q[lo:hi], desc)
                common_tensors = (q_use[lo:hi], ori.view(torch.uint8), cmp.view(torch.uint8), desc,
                                  out_full[lo:hi], aux)
                kernel = csa_kernel if force_online else (
                    csa_fixed_kernel if nslot == 2048 else csa_kernel)
                if kernel is csa_fixed_kernel:
                    guard_ws = torch.empty((min(hi-lo, base._cube_cores(q.device)), 16), device=q.device, dtype=torch.float32)
                    tensors = common_tensors + (guard_ws,) + host_tensors
                    static_args = (bool(want_lse), full_prefill, bool(fused_gather),
                                   bool(host_dva), bool(strided_hot), int(kernel_heads))
                else:
                    tensors = common_tensors + host_tensors
                    static_args = (bool(want_lse), bool(fused_gather), bool(host_dva),
                                   bool(strided_hot), int(kernel_heads))
                key = (id(kernel), str(q.device), *static_args)
                scalar_args = (tla.Float32(scale), tla.Int32(hi-lo), tla.Int32(1+nslot//128),
                               tla.Int64(int(ori_host_address or 0)),
                               tla.Int64(int(cmp_host_address or 0)),
                               tla.Int64(int(ori_hot_stride[0])), tla.Int64(int(ori_hot_stride[1])),
                               tla.Int64(int(cmp_hot_stride[0])), tla.Int64(int(cmp_hot_stride[1])))
                executor, args = launch_args(base._EXECUTOR_CACHE, key, kernel, tensors,
                                             scalar_args, static_args, base.NPU_ARCH)
                executor(*args, block_num=min(hi-lo, base._cube_cores(q.device)))
                if want_lse:
                    # The upstream CSA golden leaves fully empty rows at its initialization value.
                    aux.masked_fill_((desc == -1).all(-1, keepdim=True), 0.0)
    return out, lse


def run_csa_prebuilt(q, ori, cmp, desc, host_desc, scale=None, want_lse=False,
                     host_dva=True, ori_host_address=None, cmp_host_address=None,
                     ori_hot_stride=None, cmp_hot_stride=None, total=None,
                     full_prefill=False):
    """Launch the fused CSA kernel on descriptors built outside this call.

    Used by the model-graph entry: `desc` (Hot rows) and `host_desc` (Host rows)
    are device tensors of fixed shape, so no host length value is read here.
    """
    if desc.dtype != torch.int32 or host_desc.dtype != torch.int32:
        raise ValueError('Prebuilt descriptors must be int32')
    if host_desc.shape != desc.shape or desc.dim() != 2:
        raise ValueError('host_desc must match desc shape')
    rows = len(q) if total is None else int(total)
    heads = int(q.shape[1])
    if heads not in (8, 16, 32, 64):
        raise ValueError('Expected 8/16/32/64 query heads')
    # Kernel M tracks the real head count (H=8 maps to the cube minimum M=16).
    # Set MQLS_PAD_HEADS=1 to fall back to the validated M=64 padded path.
    kernel_heads = (16 if heads == 8 else heads) if os.environ.get("MQLS_PAD_HEADS") != "1" else 64
    if heads != kernel_heads:
        q_use = q.new_zeros((rows, kernel_heads, q.shape[2]))
        q_use[:, :heads].copy_(q)
    else:
        q_use = q
    slots = desc.shape[1] - 128
    if (desc.shape[0] != rows or slots <= 0 or slots % 128 or slots > 2048):
        raise ValueError('Invalid prebuilt descriptor shape')
    if ori_hot_stride is None:
        ori_hot_stride = (128 * 656, 0)
    if cmp_hot_stride is None:
        cmp_hot_stride = (128 * 656, 0)
    strided_hot = bool(ori_hot_stride[1] or cmp_hot_stride[1]
                       or ori_hot_stride[0] != 128 * 656 or cmp_hot_stride[0] != 128 * 656)
    scale = 576**-0.5 if scale is None else float(scale)
    out_full = q.new_empty((rows, kernel_heads, 512))
    out = out_full[:, :heads]
    lse_full = (q.new_empty((1, rows, kernel_heads), dtype=torch.float32)
                if want_lse else q.new_empty((0,), dtype=torch.float32))
    lse = lse_full[:, :, :heads] if want_lse else lse_full
    guard_ws = torch.empty((min(rows, base._cube_cores(q.device)), 16),
                           device=q.device, dtype=torch.float32)
    dummy = q[:1].view(torch.uint8) if rows else q.new_empty((0,), dtype=torch.uint8)
    host_tensors = (dummy, dummy, host_desc)
    tensors = (q_use, ori.view(torch.uint8), cmp.view(torch.uint8), desc, out_full, lse_full,
               guard_ws) + host_tensors
    static_args = (bool(want_lse), bool(full_prefill), True, bool(host_dva),
                   bool(strided_hot), int(kernel_heads))
    key = (id(csa_fixed_kernel), str(q.device), *static_args)
    scalar_args = (tla.Float32(scale), tla.Int32(rows), tla.Int32(1 + slots // 128),
                   tla.Int64(int(ori_host_address or 0)),
                   tla.Int64(int(cmp_host_address or 0)),
                   tla.Int64(int(ori_hot_stride[0])), tla.Int64(int(ori_hot_stride[1])),
                   tla.Int64(int(cmp_hot_stride[0])), tla.Int64(int(cmp_hot_stride[1])))
    executor, args = launch_args(base._EXECUTOR_CACHE, key, csa_fixed_kernel, tensors,
                                 scalar_args, static_args, base.NPU_ARCH)
    executor(*args, block_num=min(rows, base._cube_cores(q.device)))
    if want_lse:
        lse_full[0].masked_fill_((desc == -1).all(-1, keepdim=True), 0.0)
    return out, lse
