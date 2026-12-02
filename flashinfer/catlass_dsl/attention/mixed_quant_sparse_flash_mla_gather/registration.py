"""flash-infer custom-kernel registration for gather + 656B QSMLA CSA.

`fused_single=True` (default) runs one CSA launch that selects Host/Hot per row
and refills Hot in place.  PA_BNBD/PA_BLNBD and `do_refill=False` fall back to
the multi-kernel gather + CSA path.  Host records may be an NPU tensor (GM
read) or a contiguous CPU tensor (ACL registered Host memory); the fused path
reads the registered address directly.
"""
from __future__ import annotations

import contextlib
import ctypes
import math
import mmap

import torch

from flashinfer.runtime.registry import register_custom_kernel
from flashinfer.runtime.schema import Backend, CapabilitySpec, CompileMode, KernelDescriptor

from . import gather_rows, plan, window

KERNEL_ID = "custom/attention/mixed_quant_sparse_flash_mla_gather/Ascend950"
_OP = "custom.mixed_quant_sparse_flash_mla_gather"
_REC = 656
_REGISTERED = False


@contextlib.contextmanager
def _host_address(tensor):
    """Yield a GM-accessible address for a Host cache tensor."""
    if tensor.device.type == "npu":
        yield int(tensor.data_ptr())
        return
    if tensor.device.type != "cpu" or not tensor.is_contiguous():
        raise ValueError("host records must be contiguous CPU or NPU tensors")
    lib = ctypes.CDLL("libascendcl.so")
    lib.aclrtHostRegister.argtypes = [
        ctypes.c_void_p, ctypes.c_uint64, ctypes.c_int, ctypes.POINTER(ctypes.c_void_p)
    ]
    lib.aclrtHostRegister.restype = ctypes.c_int
    lib.aclrtHostUnregister.argtypes = [ctypes.c_void_p]
    lib.aclrtHostUnregister.restype = ctypes.c_int
    nbytes = tensor.numel() * tensor.element_size()
    page = mmap.PAGESIZE
    allocated = math.ceil(nbytes / page) * page
    owner = torch.empty(allocated + page - 1, dtype=torch.uint8, pin_memory=True)
    offset = (-owner.data_ptr()) % page
    raw = owner[offset:offset + allocated]
    raw[:nbytes].copy_(tensor.reshape(-1))
    mapped = ctypes.c_void_p()
    status = lib.aclrtHostRegister(raw.data_ptr(), allocated, 0, ctypes.byref(mapped))
    if status or mapped.value is None:
        raise RuntimeError("aclrtHostRegister failed: %s" % status)
    try:
        yield int(mapped.value)
        torch.npu.synchronize()
    finally:
        lib.aclrtHostUnregister(raw.data_ptr())


def _block_table_2d(block_table, layout_kv, layer_id):
    if layout_kv == "PA_BLNBD" and block_table.dim() == 3:
        return block_table[:, int(layer_id)]
    return block_table


def run(
    q,
    ori_host_records,
    ori_hot_records,
    ori_block_table,
    seqused_ori_kv,
    cmp_host_records,
    cmp_hot_records,
    cmp_block_table,
    seqused_cmp_kv,
    cmp_sparse_indices,
    cu_seqlens_q=None,
    seqused_q=None,
    cu_seqlens_ori_kv=None,
    cu_seqlens_cmp_kv=None,
    cmp_topk_length=None,
    cmp_residual=None,
    cmp_ratio=1,
    cmp_mask_mode=3,
    layout_kv="PA_BSND",
    layer_id=0,
    softmax_scale=None,
    return_softmax_lse=False,
    do_refill=True,
    ori_host_row_by_token=None,
    cmp_host_row_by_token=None,
    fused_single=True,
):
    if ori_host_row_by_token is None or cmp_host_row_by_token is None:
        raise ValueError("host_row_by_token is required")
    total = q.shape[0]
    cu_q = (cu_seqlens_q if cu_seqlens_q is not None
            else torch.tensor(plan.batch_offsets(seqused=seqused_q.cpu()), dtype=torch.int32))
    cu_ori = (cu_seqlens_ori_kv if cu_seqlens_ori_kv is not None
              else torch.tensor(plan.batch_offsets(seqused=seqused_ori_kv.cpu()), dtype=torch.int32))
    cu_cmp = (cu_seqlens_cmp_kv if cu_seqlens_cmp_kv is not None
              else torch.tensor(plan.batch_offsets(seqused=seqused_cmp_kv.cpu()), dtype=torch.int32))
    residual = None
    if cmp_residual is not None:
        residual = [int(x) for x in cmp_residual.reshape(-1).tolist()]
    topk_lengths = None
    if cmp_topk_length is not None:
        topk_lengths = cmp_topk_length.reshape(-1).cpu()

    ori_bt = _block_table_2d(ori_block_table, layout_kv, layer_id).cpu()
    cmp_bt = _block_table_2d(cmp_block_table, layout_kv, layer_id).cpu()
    src_o, dst_o, cnt_o = plan.build_ori_plan(
        ori_bt, ori_host_row_by_token.cpu(), seqused_ori_kv.cpu(), cu_q.cpu(), cu_ori, total)
    src_c, dst_c, cnt_c = plan.build_cmp_plan(
        cmp_bt, cmp_host_row_by_token.cpu(), cmp_sparse_indices.cpu(), seqused_cmp_kv.cpu(),
        cu_q.cpu(), cu_cmp, total, topk=cmp_sparse_indices.shape[-1], ratio=cmp_ratio,
        residual=residual, mask=cmp_mask_mode, topk_lengths=topk_lengths)
    device = q.device
    src_o, dst_o, cnt_o = src_o.to(device), dst_o.to(device), cnt_o.to(device)
    src_c, dst_c, cnt_c = src_c.to(device), dst_c.to(device), cnt_c.to(device)

    if layout_kv == "PA_BLNBD":
        hot_stride = ori_hot_records.shape[1] * 128 * _REC
        hot_offset = int(layer_id) * 128 * _REC
    else:
        hot_stride = 128 * _REC
        hot_offset = 0
    fused = fused_single and do_refill
    if fused:
        with _host_address(ori_host_records) as ori_addr, \
                _host_address(cmp_host_records) as cmp_addr:
            out, lse = window.run(
                q, quant_mode=2, ori_kv=ori_hot_records, cmp_kv=cmp_hot_records,
                ori_block_table=ori_block_table, cmp_block_table=cmp_block_table,
                seqused_ori_kv=seqused_ori_kv, seqused_cmp_kv=seqused_cmp_kv,
                cmp_sparse_indices=cmp_sparse_indices, cmp_topk_length=cmp_topk_length,
                cu_seqlens_q=cu_seqlens_q, seqused_q=seqused_q,
                cmp_ratio=cmp_ratio, cmp_mask_mode=cmp_mask_mode, cmp_residual=cmp_residual,
                layout_kv=layout_kv, layer_id=layer_id,
                softmax_scale=softmax_scale, return_softmax_lse=return_softmax_lse,
                fused_gather=True, host_dva=True,
                ori_host_address=ori_addr, cmp_host_address=cmp_addr,
                ori_host_row_by_token=ori_host_row_by_token,
                cmp_host_row_by_token=cmp_host_row_by_token)
        return out, lse
    if do_refill:
        with _host_address(ori_host_records) as ori_addr:
            gather_rows.run(
                ori_addr, ori_hot_records, src_o, dst_o, cnt_o,
                host_rows=ori_host_records.shape[0], row_bytes=_REC,
                hot_rows=ori_hot_records.shape[0] * 128, hot_block=128,
                hot_stride_bytes=hot_stride, hot_offset_bytes=hot_offset,
                topk=src_o.shape[1])
        with _host_address(cmp_host_records) as cmp_addr:
            gather_rows.run(
                cmp_addr, cmp_hot_records, src_c, dst_c, cnt_c,
                host_rows=cmp_host_records.shape[0], row_bytes=_REC,
                hot_rows=cmp_hot_records.shape[0] * 128, hot_block=128,
                hot_stride_bytes=hot_stride, hot_offset_bytes=hot_offset,
                topk=src_c.shape[1])

    out, lse = window.run(
        q, quant_mode=2, ori_kv=ori_hot_records, cmp_kv=cmp_hot_records,
        ori_block_table=ori_block_table, cmp_block_table=cmp_block_table,
        seqused_ori_kv=seqused_ori_kv, seqused_cmp_kv=seqused_cmp_kv,
        cmp_sparse_indices=cmp_sparse_indices, cmp_topk_length=cmp_topk_length,
        cu_seqlens_q=cu_seqlens_q, seqused_q=seqused_q,
        cmp_ratio=cmp_ratio, cmp_mask_mode=cmp_mask_mode, cmp_residual=cmp_residual,
        layout_kv=layout_kv, layer_id=layer_id,
        softmax_scale=softmax_scale, return_softmax_lse=return_softmax_lse)
    return out, lse


def register():
    global _REGISTERED
    if _REGISTERED:
        return
    descriptor = KernelDescriptor(
        kernel_id=KERNEL_ID,
        op=_OP,
        backend=Backend.CUSTOM,
        capability=CapabilitySpec(
            op=_OP,
            dtypes=("bfloat16",),
            soc_models=("Ascend950",),
            physical_layouts=("ND",),
        ),
        compile_mode=CompileMode.JIT,
        runner=run,
        target_soc="Ascend950",
    )
    register_custom_kernel(descriptor)
    _REGISTERED = True


register()

__all__ = ["KERNEL_ID", "run", "register"]
