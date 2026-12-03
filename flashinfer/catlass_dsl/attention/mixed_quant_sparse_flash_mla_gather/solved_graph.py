"""Model-graph entry that consumes solve-supplied descriptors directly.

The fused kernel needs two packed int32 tensors per step:

  ``desc``      [T, 128 + slots]  Hot physical row per (window, top-k) slot, -1 invalid
  ``host_desc`` [T, 128 + slots]  Host row per slot, -1 = already resident (hit)

Upstream (hisparse ``resolve_residency``) already produces the sparse mapping.
This module accepts that mapping (``cmp_device`` / ``cmp_resolved`` /
``cmp_miss``) and only packs it with the 128-token window; it never re-runs the
block-table / visibility / sentinel descriptor pass inside the timed call.
"""

from __future__ import annotations

from itertools import accumulate

import torch

from .csa import run_csa_prebuilt
from .model_graph import _host_stride, _physical_rows

REC = 656
SLOTS = 2048


def _seq_rel(rows, span, cu_seqlens, device):
    """Per-query sequence index and causal position for equal-span or varlen TND."""
    if cu_seqlens is None:
        seq_i = (rows // span).to(torch.int32)
        return seq_i, seq_i.long(), rows % span - (span - 1)
    cu = torch.as_tensor(cu_seqlens, dtype=torch.int32, device=device)
    tail = cu[1:].contiguous()
    seq = torch.searchsorted(tail, rows, right=True).long()
    seq_i = seq.to(torch.int32)
    length = cu[seq + 1] - cu[seq]
    return seq_i, seq, rows - cu[seq] - (length - 1)


def _window_parts(q, ori_table, ol, ori_host_rows, span, ori_pages, cu_seqlens=None):
    device = q.device
    total = q.shape[0]
    rows = torch.arange(total, device=device, dtype=torch.int32)
    seq_i, seq, rel = _seq_rel(rows, span, cu_seqlens, device)
    olen = ol.reshape(-1).to(torch.int32)
    oend = (olen[seq] + rel).clamp_(min=0)
    lanes = torch.arange(128, device=device, dtype=torch.int32)
    tok = oend[:, None] - 128 + lanes[None, :]
    ori_tokens = tok + (seq_i * (ori_table.shape[1] * 128)).view(-1, 1)
    ori_live = (tok >= 0) & (tok < oend[:, None])
    desc_o = _physical_rows(ori_tokens, ori_live, ori_table.reshape(-1), ori_pages)
    zero = torch.zeros(1, device=device, dtype=torch.int32)
    cu_o = torch.cat((zero, torch.cumsum(olen, 0, dtype=torch.int32)))
    host_o = ori_host_rows[(cu_o[seq][:, None] + tok).clamp_(0, ori_host_rows.numel() - 1).long()]
    return desc_o, host_o


def pack_window(q, ori_table, ol, ori_host_rows, span, ori_pages, desc, host_desc,
                cu_seqlens=None):
    """Fill the 128-token causal window of preallocated ``desc``/``host_desc``.

    The window depends only on lengths, so callers may cache it and refresh only
    when a sequence length changes; the per-step cost then becomes ``pack_cmp``.
    """
    desc_o, host_o = _window_parts(q, ori_table, ol, ori_host_rows, span, ori_pages,
                                   cu_seqlens)
    desc[:, :128].copy_(desc_o)
    host_desc[:, :128].copy_(host_o)


def pack_cmp(desc, host_desc, cmp_device, cmp_resolved, cmp_miss=None, slots=SLOTS, offset=128):
    """Fill the sparse top-k columns from solve outputs (2 copies + one mask)."""
    desc_c = cmp_device[:, :slots].to(torch.int32)
    if cmp_miss is not None:
        host_c = torch.where(cmp_miss[:, :slots].bool(),
                             cmp_resolved[:, :slots].to(torch.int32),
                             torch.full_like(desc_c, -1))
    else:
        host_c = cmp_resolved[:, :slots].to(torch.int32)
    desc[:, offset:offset + slots].copy_(desc_c)
    host_desc[:, offset:offset + slots].copy_(host_c)


def pack_descriptors(q, ori_table, cmp_table, indices, ol, cl,
                     ori_host_rows, cmp_host_rows, span, ori_pages, cmp_pages=None,
                     slots=SLOTS, ratio=1, mask=3, residual=None,
                     cmp_device=None, cmp_resolved=None, cmp_miss=None,
                     cu_seqlens=None):
    """Pack ``desc`` / ``host_desc`` for the fused kernel.

    The cmp part comes from the solve outputs when provided; only the 128-token
    causal window is derived here (it is a fixed window, not sparse selection).
    Without solve outputs the cmp part is derived from ``indices`` exactly like
    :func:`model_graph.device_descriptors` (compatibility path, slower).
    """
    device = q.device
    total = q.shape[0]
    desc = torch.empty((total, 128 + slots), dtype=torch.int32, device=device)
    host_desc = torch.empty_like(desc)
    pack_window(q, ori_table, ol, ori_host_rows, span, ori_pages, desc, host_desc,
                cu_seqlens)

    if cmp_device is not None:
        pack_cmp(desc, host_desc, cmp_device, cmp_resolved, cmp_miss, slots)
        return desc, host_desc

    clen = cl.reshape(-1).to(torch.int32)
    rows = torch.arange(total, device=device, dtype=torch.int32)
    seq_i, seq, rel = _seq_rel(rows, span, cu_seqlens, device)
    ids = indices.reshape(total, -1)[:, :slots]
    pos = torch.arange(slots, device=device, dtype=torch.int32)
    sentinel = torch.where(ids == -1, pos, slots).amin(-1, keepdim=True)
    cmp_act = clen[seq] * int(ratio)
    if mask == 3 and int(ratio) > 1 and residual is not None:
        cmp_act = cmp_act + residual.reshape(-1).to(torch.int32)[seq]
    if mask == 3:
        visible = (cmp_act[:, None] + rel[:, None]) // int(ratio)
    else:
        visible = (cmp_act // int(ratio))[:, None].expand(-1, slots)
    cmp_live = ((pos[None, :] < sentinel) & (pos[None, :] < visible)
                & (ids >= 0) & (ids < visible))
    cmp_tokens = ids + (seq_i * (cmp_table.shape[1] * 128)).view(-1, 1)
    if cmp_pages is None:
        raise ValueError("cmp_pages is required when cmp descriptors are derived locally")
    desc[:, 128:].copy_(_physical_rows(cmp_tokens, cmp_live, cmp_table.reshape(-1), cmp_pages))
    zero = torch.zeros(1, device=device, dtype=torch.int32)
    cu_c = torch.cat((zero, torch.cumsum(clen, 0, dtype=torch.int32)))
    host_desc[:, 128:].copy_(
        cmp_host_rows[(cu_c[seq][:, None] + ids).clamp_(0, cmp_host_rows.numel() - 1).long()])
    return desc, host_desc


def _check(q, desc, host_desc):
    if q.dim() != 3 or q.shape[2] != 576 or q.shape[1] not in (8, 16, 32, 64) or q.dtype != torch.bfloat16:
        raise ValueError("Expected BF16 [T,8/16/32/64,576] queries")
    if desc.dtype != torch.int32 or desc.dim() != 2 or desc.shape[0] != q.shape[0]:
        raise ValueError("desc must be int32 [T,128+slots]")
    if host_desc.shape != desc.shape or host_desc.dtype != torch.int32:
        raise ValueError("host_desc must match desc")
    slots = desc.shape[1] - 128
    if slots <= 0 or slots % 128 or slots > SLOTS:
        raise ValueError("Invalid descriptor slot count")


_lib = torch.library.Library("qsmla_gather_solved", "DEF")
_lib.define(
    "attention(Tensor q, Tensor ori, Tensor cmp, Tensor desc, Tensor host_desc, "
    "int ori_addr, int cmp_addr, int o_stride, int o_base, int c_stride, int c_base, "
    "bool lse=False, bool full_prefill=False) -> (Tensor, Tensor)")


@torch.library.register_fake("qsmla_gather_solved::attention")
def _fake(q, ori, cmp, desc, host_desc, ori_addr, cmp_addr,
          o_stride, o_base, c_stride, c_base, lse=False, full_prefill=False):
    total = q.shape[0]
    heads = q.shape[1]
    return (q.new_empty((total, heads, 512)),
            q.new_empty((1, total, heads) if lse else (0,), dtype=torch.float32))


@torch.library.impl(_lib, "attention", "PrivateUse1")
def _run(q, ori, cmp, desc, host_desc, ori_addr, cmp_addr,
         o_stride, o_base, c_stride, c_base, lse=False, full_prefill=False):
    _check(q, desc, host_desc)
    return run_csa_prebuilt(
        q, ori, cmp, desc, host_desc, want_lse=lse, host_dva=True,
        ori_host_address=ori_addr, cmp_host_address=cmp_addr,
        ori_hot_stride=(o_stride, o_base), cmp_hot_stride=(c_stride, c_base),
        full_prefill=bool(full_prefill))


def attention(q, ori, cmp, desc, host_desc,
              ori_host_address, cmp_host_address,
              layout_kv="PA_BSND", layer_id=0, lse=False, full_prefill=False):
    """Launch the fused kernel on prebuilt descriptors (no descriptor pass)."""
    o_stride, o_base = _host_stride(layout_kv, ori, layer_id)
    c_stride, c_base = _host_stride(layout_kv, cmp, layer_id)
    return torch.ops.qsmla_gather_solved.attention(
        q, ori, cmp, desc, host_desc,
        int(ori_host_address), int(cmp_host_address),
        int(o_stride), int(o_base), int(c_stride), int(c_base), bool(lse),
        bool(full_prefill))


__all__ = ["attention", "pack_descriptors"]
