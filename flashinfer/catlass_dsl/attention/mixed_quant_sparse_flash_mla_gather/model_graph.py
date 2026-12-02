"""Model-graph entry for fused gather + CSA.

Descriptors are built on device from ``ol``/``cl`` so a captured graph can read
updated lengths on every replay.  The CSA kernel is unchanged; this module only
adds the device descriptor pass and a ``torch.library`` boundary for
``torch.compile(..., backend="npugraph_ex", fullgraph=True, dynamic=False)``.

Contract: equal-span TND queries, ``cmp_ratio`` as a static attribute,
``cmp_mask_mode`` 0/3, top-k 2048, Host DVA addresses fixed across replays.
"""
from __future__ import annotations

import torch

from .csa import run_csa_prebuilt

REC = 656
SLOTS = 2048


def _host_stride(layout_kv, pool, layer_id):
    if layout_kv == "PA_BLNBD":
        if pool.dim() != 5:
            raise ValueError("PA_BLNBD expects a [P,L,1,128,656] pool")
        return pool.shape[1] * 128 * REC, int(layer_id) * 128 * REC
    return 128 * REC, 0


def _physical_rows(tokens, live, table, pages):
    col = (tokens.clamp(0, table.numel() * 128 - 1) // 128).long()
    page = table.index_select(0, col.reshape(-1)).view_as(tokens)
    ok = live & (page >= 0) & (page < pages)
    return torch.where(ok, page * 128 + (tokens % 128), -1)


def device_descriptors(q, ori, cmp, ori_table, cmp_table, indices, ol, cl,
                       ori_host_rows, cmp_host_rows, span, slots=SLOTS,
                       ratio=1, mask=3, residual=None,
                       cmp_device=None, cmp_resolved=None, cmp_miss=None):
    """Build (Hot rows, Host rows) on device; shapes do not depend on length values.

    When the hisparse resolver supplies the cmp part, pass its device rows
    (`cmp_device`), host rows (`cmp_resolved`) and `cmp_miss` mask; the fused
    kernel then reads Host only where `cmp_miss` is set, matching its semantics.
    """
    device = q.device
    total = q.shape[0]
    rows = torch.arange(total, device=device, dtype=torch.int32)
    seq_i = rows // span
    seq = seq_i.long()
    rel = rows % span - span + 1
    olen = ol.reshape(-1).to(torch.int32)
    clen = cl.reshape(-1).to(torch.int32)
    oend = (olen[seq] + rel).clamp_(min=0)
    ow = ori_table.shape[1]
    cw = cmp_table.shape[1]
    lanes = torch.arange(128, device=device, dtype=torch.int32)
    tok = oend[:, None] - 128 + lanes[None, :]
    ori_tokens = tok + (seq_i * (ow * 128)).view(-1, 1)
    ori_live = (tok >= 0) & (tok < oend[:, None])
    desc_o = _physical_rows(ori_tokens, ori_live, ori_table.reshape(-1), len(ori))

    ids = indices.reshape(total, -1)[:, :slots]
    if cmp_device is not None:
        desc_c = cmp_device[:, :slots].to(torch.int32)
        if cmp_miss is not None:
            miss = (cmp_miss[:, :slots] != 0)
            host_c = torch.where(miss, cmp_resolved[:, :slots].to(torch.int32),
                                 torch.full_like(desc_c, -1))
        else:
            host_c = cmp_resolved[:, :slots].to(torch.int32)
    else:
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
        cmp_tokens = ids + (seq_i * (cw * 128)).view(-1, 1)
        desc_c = _physical_rows(cmp_tokens, cmp_live, cmp_table.reshape(-1), len(cmp))

    zero = torch.zeros(1, device=device, dtype=torch.int32)
    cu_o = torch.cat((zero, torch.cumsum(olen, 0, dtype=torch.int32)))
    host_o = ori_host_rows[(cu_o[seq][:, None] + tok).clamp_(0, ori_host_rows.numel() - 1).long()]
    if cmp_device is None:
        cu_c = torch.cat((zero, torch.cumsum(clen, 0, dtype=torch.int32)))
        host_c = cmp_host_rows[(cu_c[seq][:, None] + ids).clamp_(0, cmp_host_rows.numel() - 1).long()]
    desc = torch.cat((desc_o, desc_c), dim=1).contiguous()
    host_desc = torch.cat((host_o, host_c), dim=1).contiguous()
    return desc, host_desc


def _check(q, ori, cmp, ori_table, cmp_table, indices, ol, cl, ho, hc, residual):
    if (q.dim() != 3 or q.shape[2] != 576 or q.shape[1] not in (8, 16, 32, 64)
            or q.dtype != torch.bfloat16):
        raise ValueError("Expected BF16 [T,8/16/32/64,576] queries")
    batch = ol.numel()
    if not (1 <= batch <= 64 and q.shape[0] % batch == 0):
        raise ValueError("Expected equal-span queries with B=1..64")
    if ol.shape != (batch,) or cl.shape != (batch,):
        raise ValueError("ol/cl must be int32 [B]")
    for name, t in (("ol", ol), ("cl", cl)):
        if t.dtype != torch.int32 or t.device != q.device or not t.is_contiguous():
            raise ValueError(f"{name} must be contiguous int32 on the NPU")
    if indices.reshape(q.shape[0], -1).shape[1] < SLOTS:
        raise ValueError("Expected top-k 2048 indices")
    for pool in (ori, cmp):
        if pool.dtype not in (torch.uint8, torch.float8_e4m3fn) or not pool.is_contiguous():
            raise ValueError("Invalid packed KV pool")
    if host_shape_bad(ho) or host_shape_bad(hc):
        raise ValueError("host_row_by_token must be int32 [tokens] on the NPU")
    if residual is not None and residual.numel() != batch:
        raise ValueError("cmp_residual must be [B]")


def host_shape_bad(t):
    return t.dtype != torch.int32 or t.dim() != 1


_lib = torch.library.Library("qsmla_gather_model", "DEF")
_lib.define(
    "attention(Tensor q, Tensor ori, Tensor cmp, Tensor ot, Tensor ct, Tensor idx, "
    "Tensor ol, Tensor cl, Tensor ho, Tensor hc, int ori_addr, int cmp_addr, "
    "int o_stride, int o_base, int c_stride, int c_base, bool lse=False, "
    "int ratio=1, int mask=3, Tensor? residual=None, "
    "Tensor? cmp_device=None, Tensor? cmp_resolved=None, Tensor? cmp_miss=None) -> (Tensor, Tensor)")


@torch.library.register_fake("qsmla_gather_model::attention")
def _fake(q, ori, cmp, ot, ct, idx, ol, cl, ho, hc, ori_addr, cmp_addr,
          o_stride, o_base, c_stride, c_base, lse=False, ratio=1, mask=3, residual=None,
          cmp_device=None, cmp_resolved=None, cmp_miss=None):
    total = q.shape[0]
    heads = q.shape[1]
    return (q.new_empty((total, heads, 512)),
            q.new_empty((1, total, heads) if lse else (0,), dtype=torch.float32))


@torch.library.impl(_lib, "attention", "PrivateUse1")
def _run(q, ori, cmp, ot, ct, idx, ol, cl, ho, hc, ori_addr, cmp_addr,
         o_stride, o_base, c_stride, c_base, lse=False, ratio=1, mask=3, residual=None,
         cmp_device=None, cmp_resolved=None, cmp_miss=None):
    _check(q, ori, cmp, ot, ct, idx, ol, cl, ho, hc, residual)
    total = q.shape[0]
    span = total // ol.numel()
    if cmp_device is not None:
        if cmp_resolved is None:
            raise ValueError("cmp_device requires cmp_resolved")
        for name, t in (("cmp_device", cmp_device), ("cmp_resolved", cmp_resolved)):
            if t.dim() != 2 or t.dtype != torch.int32 or t.shape[0] != total:
                raise ValueError(f"{name} must be int32 [T, slots]")
        if cmp_miss is not None and (cmp_miss.shape != cmp_device.shape or cmp_miss.dtype not in
                                     (torch.uint8, torch.bool, torch.int32)):
            raise ValueError("cmp_miss must match cmp_device with uint8/bool/int32")
    desc, host_desc = device_descriptors(
        q, ori, cmp, ot, ct, idx, ol, cl, ho, hc, span, SLOTS, ratio, mask, residual,
        cmp_device, cmp_resolved, cmp_miss)
    return run_csa_prebuilt(
        q, ori, cmp, desc, host_desc, want_lse=lse, host_dva=True,
        ori_host_address=ori_addr, cmp_host_address=cmp_addr,
        ori_hot_stride=(o_stride, o_base), cmp_hot_stride=(c_stride, c_base))


def attention(q, ori, cmp, ori_table, cmp_table, indices, ol, cl,
              ori_host_rows, cmp_host_rows, ori_host_address, cmp_host_address,
              layout_kv="PA_BSND", layer_id=0, lse=False, ratio=1, mask=3,
              residual=None, cmp_device=None, cmp_resolved=None, cmp_miss=None):
    o_stride, o_base = _host_stride(layout_kv, ori, layer_id)
    c_stride, c_base = _host_stride(layout_kv, cmp, layer_id)
    return torch.ops.qsmla_gather_model.attention(
        q, ori, cmp, ori_table, cmp_table, indices, ol, cl,
        ori_host_rows, cmp_host_rows, int(ori_host_address), int(cmp_host_address),
        int(o_stride), int(o_base), int(c_stride), int(c_base),
        bool(lse), int(ratio), int(mask), residual,
        cmp_device, cmp_resolved, cmp_miss)


__all__ = ["attention", "device_descriptors"]
