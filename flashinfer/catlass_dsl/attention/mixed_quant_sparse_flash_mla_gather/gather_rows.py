"""656B compact row gather/refill (adapted from package-catlass-gather-qsfa).

Copies rows with ``source >= 0`` from Host GM to the Hot cache using MTE2
Host->UB followed by MTE3 UB->GM.  ``source < 0`` is a hit and is skipped.
The caller supplies a compact per-query-row plan; the plan builder lives in
the host harness, not in this kernel.
"""

from __future__ import annotations

import catlass.tla as tla

UB_ALIGNMENT = 256
MAX_BUFFERS = 4


@tla.kernel
def gather_rows_kernel(
    host: tla.Tensor,
    hot: tla.Tensor,
    source: tla.Tensor,
    destination: tla.Tensor,
    counts: tla.Tensor,
    HOST_ROWS: tla.Constexpr[int],
    HOT_ROWS: tla.Constexpr[int],
    ROW_BYTES: tla.Constexpr[int],
    HOT_BLOCK: tla.Constexpr[int],
    HOT_STRIDE_BYTES: tla.Constexpr[int],
    TOP_K: tla.Constexpr[int],
    BUFS: tla.Constexpr[int],
    BLOCKS_PER_ROW: tla.Constexpr[int],
) -> None:
    row_layout = tla.make_layout(
        tla.make_shape(1, ROW_BYTES),
        tla.make_stride(ROW_BYTES, 1),
        origin_shape=tla.make_shape(1, ROW_BYTES),
    )
    padded_row_bytes = ((ROW_BYTES + 255) // 256) * 256
    buffers = [None] * BUFS
    padded_buffers = [None] * BUFS
    mutexes = [None] * BUFS
    for bi in tla.range_constexpr(BUFS):
        ptr = tla.allocate(padded_row_bytes, tla.Int8, tla.AddressSpace.ub, UB_ALIGNMENT)
        buffers[bi] = tla.make_tensor(ptr, row_layout)
        padded_buffers[bi] = tla.make_tensor(
            ptr, tla.make_layout(tla.make_shape(padded_row_bytes), tla.make_stride(1))
        )
        mutexes[bi] = tla.mutex(resource="gather_row", id=bi)

    rows = counts.origin_shape[0]
    gid = tla.arch.block_idx()
    blocks = tla.arch.block_num()
    row_lane = gid % BLOCKS_PER_ROW
    first_row = gid // BLOCKS_PER_ROW
    row_step = blocks // BLOCKS_PER_ROW
    groups = (TOP_K + BLOCKS_PER_ROW * BUFS - 1) // (BLOCKS_PER_ROW * BUFS)
    zero = 0

    with tla.vector():
        for row in tla.range(first_row, rows, row_step):
            count = counts[row]
            if count < zero:
                count = zero
            if count > TOP_K:
                count = TOP_K
            for group in tla.range(groups):
                for bi in tla.range_constexpr(BUFS):
                    col = row_lane + (group * BUFS + bi) * BLOCKS_PER_ROW
                    if col < count:
                        src = source[row, col]
                        dst = destination[row, col]
                        if src >= zero:
                            if dst >= zero:
                                if dst < HOT_ROWS:
                                    if src < HOST_ROWS:
                                        src_offset = src.to(tla.Int64) * tla.Int64(ROW_BYTES)
                                        dst_offset = (
                                            dst.to(tla.Int64) // tla.Int64(HOT_BLOCK)
                                        ) * tla.Int64(HOT_STRIDE_BYTES) + (
                                            dst.to(tla.Int64) % tla.Int64(HOT_BLOCK)
                                        ) * tla.Int64(ROW_BYTES)
                                        gm_src = tla.make_tensor(host.ptr + src_offset, row_layout)
                                        gm_dst = tla.make_tensor(hot.ptr + dst_offset, row_layout)
                                        mutexes[bi].lock(pipe=tla.pipes.MTE2)
                                        tla.copy(buffers[bi], gm_src)
                                        mutexes[bi].unlock(pipe=tla.pipes.MTE2)
                                        mutexes[bi].lock(pipe=tla.pipes.MTE3)
                                        tla.copy(gm_dst, buffers[bi])
                                        mutexes[bi].unlock(pipe=tla.pipes.MTE3)


_COMPILED: dict[tuple[int, ...], object] = {}


def _bind_raw_u8(address: int, rows: int, row_bytes: int) -> tla.Tensor:
    ptr = tla.make_ptr(tla.Int8, int(address), tla.AddressSpace.gm)
    layout = tla.make_layout(
        tla.make_shape(rows, row_bytes),
        tla.make_stride(row_bytes, 1),
        layoutTag=tla.arch.RowMajor,
    )
    return tla.make_tensor(ptr, layout)


def _bind_tensor(buffer, shape) -> tla.Tensor:
    ptr = tla.make_ptr(
        tla.Int8 if buffer.dtype.is_floating_point is False and buffer.element_size() == 1 else tla.Int32,
        int(buffer.data_ptr()),
        tla.AddressSpace.gm,
    )
    if len(shape) == 1:
        layout = tla.make_layout(
            tla.make_shape(shape[0]), tla.make_stride(1), layoutTag=tla.arch.RowMajor
        )
    else:
        layout = tla.make_layout(
            tla.make_shape(shape[0], shape[1]),
            tla.make_stride(shape[1], 1),
            layoutTag=tla.arch.RowMajor,
        )
    return tla.make_tensor(ptr, layout)


def run(
    host_device_address: int,
    hot,
    source,
    destination,
    counts,
    *,
    host_rows: int,
    row_bytes: int,
    hot_rows: int,
    hot_block: int,
    hot_stride_bytes: int,
    hot_offset_bytes: int = 0,
    topk: int | None = None,
    block_num: int | None = None,
    buffers: int = MAX_BUFFERS,
):
    """Launch the compact gather and mutate ``hot`` in place.

    ``hot_rows`` is the number of logical rows (pages * block) for the selected
    layer; ``hot_offset_bytes`` selects a layer inside a PA_BLNBD cache.
    """
    if buffers < 1 or buffers > MAX_BUFFERS:
        raise ValueError("buffers must be in [1, %d]" % MAX_BUFFERS)
    rows, source_topk = source.shape
    topk = source_topk if topk is None else topk
    host_t = _bind_raw_u8(host_device_address, host_rows, row_bytes)
    pages = max(1, hot_rows // hot_block)
    hot_span_bytes = (pages - 1) * hot_stride_bytes + hot_block * row_bytes
    hot_t = _bind_raw_u8(hot.data_ptr() + hot_offset_bytes, 1, hot_span_bytes)
    src_t = _bind_tensor(source, tuple(source.shape))
    dst_t = _bind_tensor(destination, tuple(destination.shape))
    cnt_t = _bind_tensor(counts, tuple(counts.shape))
    if block_num is None:
        import torch

        block_num = int(torch.npu.get_device_properties(torch.npu.current_device()).vector_core_num)
    blocks_per_row = max(1, block_num // rows) if rows <= block_num else 1
    launch_blocks = min(block_num, rows * blocks_per_row)
    key = (
        host_rows, hot_rows, row_bytes, hot_block, hot_stride_bytes,
        hot_offset_bytes, rows, topk, buffers, blocks_per_row,
    )
    artifact = _COMPILED.get(key)
    if artifact is None:
        artifact = tla.compile(
            gather_rows_kernel,
            host_t,
            hot_t,
            src_t,
            dst_t,
            cnt_t,
            host_rows,
            hot_rows,
            row_bytes,
            hot_block,
            hot_stride_bytes,
            topk,
            buffers,
            blocks_per_row,
            options="--npu-arch 3510",
        )
        _COMPILED[key] = artifact
    artifact(host_t, hot_t, src_t, dst_t, cnt_t, block_num=launch_blocks)
    return hot
