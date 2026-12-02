"""Capture-safe gather + CSA for aclgraph (plans and host lists prebuilt)."""
from __future__ import annotations

from itertools import accumulate

import torch

from . import csa, gather_rows, plan

REC = 656


def _canonical_hot(hot, name, layout_kv):
    """Return a zero-copy [pages,128,1,656] view of the Hot cache.

    PA_BNBD stores kv_n before the token axis, but kv_n == 1, so the flat
    byte order already matches PA_BSND; reshape only relabels the axes and
    keeps in-place refill visible to the caller.
    """
    if layout_kv in ("PA_BSND", "PA_BBND"):
        if hot.dim() not in (4, 5) or tuple(hot.shape[-3:]) != (128, 1, 656):
            raise ValueError(f"Expected {name} [P,128,1,656] or [B,P,128,1,656] for {layout_kv}")
    elif layout_kv == "PA_BNBD":
        if hot.dim() not in (4, 5) or tuple(hot.shape[-3:]) != (1, 128, 656):
            raise ValueError(f"Expected {name} [P,1,128,656] or [B,P,1,128,656] for PA_BNBD")
    elif layout_kv == "PA_BLNBD":
        raise ValueError(
            "StaticGatherCSA does not support PA_BLNBD yet: selecting a layer is "
            "strided, so refill cannot be written back in place. Use window.run."
        )
    else:
        raise ValueError("Expected layout_kv PA_BSND/PA_BBND/PA_BNBD")
    if not hot.is_contiguous():
        raise ValueError(f"Expected contiguous {name} Hot cache")
    return hot.reshape(-1, 128, 1, 656)


class StaticGatherCSA:
    def __init__(
        self, q, ori_host, ori_hot, ori_block_table, seqused_ori_kv,
        cmp_host, cmp_hot, cmp_block_table, seqused_cmp_kv,
        cmp_sparse_indices, ori_host_row_by_token, cmp_host_row_by_token,
        cu_seqlens_q=None, seqused_q=None, cmp_topk_length=None,
        cmp_residual=None, cmp_ratio=1, cmp_mask_mode=3,
        softmax_scale=None, return_softmax_lse=False, layout_kv="PA_BSND",
        fused_single=False, ori_host_address=None, cmp_host_address=None,
    ):
        ori_hot = _canonical_hot(ori_hot, "ori_hot", layout_kv)
        cmp_hot = _canonical_hot(cmp_hot, "cmp_hot", layout_kv)
        self.q = q
        self.ori_hot = ori_hot
        self.cmp_hot = cmp_hot
        self.ori_block_table = ori_block_table
        self.cmp_block_table = cmp_block_table
        self.indices = cmp_sparse_indices
        self.cmp_lengths = seqused_cmp_kv
        self.cmp_topk_length = cmp_topk_length
        self.cmp_residual = cmp_residual
        self.ratio = cmp_ratio
        self.mask = cmp_mask_mode
        self.scale = 576 ** -0.5 if softmax_scale is None else float(softmax_scale)
        self.want_lse = bool(return_softmax_lse)
        self.total = q.shape[0]
        self.offsets = plan.batch_offsets(cu_seqlens=cu_seqlens_q, seqused=seqused_q)
        self.ori_lengths = [int(x) for x in seqused_ori_kv.reshape(-1).tolist()]
        self.cmp_used = [int(x) for x in seqused_cmp_kv.reshape(-1).tolist()]
        cu = torch.tensor(self.offsets, dtype=torch.int32)
        cu_ori = torch.tensor([0] + list(accumulate(self.ori_lengths)), dtype=torch.int32)
        cu_cmp = torch.tensor([0] + list(accumulate(self.cmp_used)), dtype=torch.int32)
        residual = None
        if cmp_residual is not None:
            residual = [int(x) for x in cmp_residual.reshape(-1).tolist()]
        topk_lengths = cmp_topk_length.reshape(-1).cpu() if cmp_topk_length is not None else None
        src_o, dst_o, cnt_o = plan.build_ori_plan(
            ori_block_table.cpu(), ori_host_row_by_token.cpu(),
            seqused_ori_kv.cpu(), cu, cu_ori, self.total)
        src_c, dst_c, cnt_c = plan.build_cmp_plan(
            cmp_block_table.cpu(), cmp_host_row_by_token.cpu(),
            cmp_sparse_indices.cpu(), seqused_cmp_kv.cpu(), cu, cu_cmp, self.total,
            topk=cmp_sparse_indices.shape[-1], ratio=cmp_ratio, residual=residual,
            mask=cmp_mask_mode, topk_lengths=topk_lengths)
        dev = q.device
        self.src_o, self.dst_o, self.cnt_o = src_o.to(dev), dst_o.to(dev), cnt_o.to(dev)
        self.src_c, self.dst_c, self.cnt_c = src_c.to(dev), dst_c.to(dev), cnt_c.to(dev)
        self.host_ptr_o = int(ori_host.data_ptr())
        self.host_ptr_c = int(cmp_host.data_ptr())
        self.host_rows = int(ori_host.shape[0])
        self.hot_rows = int(ori_hot.shape[0]) * 128
        self.fused = bool(fused_single)
        self.ori_addr = ori_host_address
        self.cmp_addr = cmp_host_address
        self.ori_host_rows = ori_host_row_by_token
        self.cmp_host_rows = cmp_host_row_by_token
        self.residual_list = residual
        self.cu_ori_t = cu_ori.to(dev)
        self.cu_cmp_t = cu_cmp.to(dev)
        self.graph = None
        self.outputs = None

    def run(self):
        if self.fused:
            if self.ori_addr is None or self.cmp_addr is None:
                raise ValueError("fused_single requires ori_host_address and cmp_host_address")
            return csa.run_csa(
                self.q, self.ori_hot, self.ori_block_table, self.ori_lengths, self.offsets,
                self.cmp_hot, self.cmp_block_table, self.indices, self.cmp_lengths,
                self.cmp_topk_length, self.ratio, self.mask, self.scale, self.want_lse,
                host_cmp_lengths=self.cmp_used, cmp_residual=None, fused_gather=True,
                host_dva=True, ori_host_address=self.ori_addr,
                cmp_host_address=self.cmp_addr,
                ori_host_row_by_token=self.ori_host_rows,
                cmp_host_row_by_token=self.cmp_host_rows,
                host_cmp_residual=self.residual_list,
                cu_ori_tensor=self.cu_ori_t, cu_cmp_tensor=self.cu_cmp_t)
        gather_rows.run(
            self.host_ptr_o, self.ori_hot, self.src_o, self.dst_o, self.cnt_o,
            host_rows=self.host_rows, row_bytes=REC, hot_rows=self.hot_rows,
            hot_block=128, hot_stride_bytes=128 * REC, topk=self.src_o.shape[1])
        gather_rows.run(
            self.host_ptr_c, self.cmp_hot, self.src_c, self.dst_c, self.cnt_c,
            host_rows=self.host_rows, row_bytes=REC, hot_rows=self.hot_rows,
            hot_block=128, hot_stride_bytes=128 * REC, topk=self.src_c.shape[1])
        return csa.run_csa(
            self.q, self.ori_hot, self.ori_block_table, self.ori_lengths, self.offsets,
            self.cmp_hot, self.cmp_block_table, self.indices, self.cmp_lengths,
            self.cmp_topk_length, self.ratio, self.mask, self.scale, self.want_lse,
            host_cmp_lengths=self.cmp_used, cmp_residual=self.cmp_residual)

    def capture(self):
        self.run()
        torch.npu.synchronize()
        self.graph = torch.npu.NPUGraph()
        with torch.npu.graph(self.graph):
            self.outputs = self.run()
        return self

    def replay(self):
        if self.graph is None:
            raise RuntimeError("call capture() first")
        self.graph.replay()
        return self.outputs
