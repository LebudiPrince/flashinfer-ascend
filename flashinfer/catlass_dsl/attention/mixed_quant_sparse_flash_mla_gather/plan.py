"""Host-side gather plans for the 656B gather + CSA multi-kernel path."""
from itertools import accumulate

import torch


def batch_offsets(cu_seqlens=None, seqused=None):
    if cu_seqlens is not None:
        return [int(x) for x in cu_seqlens.reshape(-1).tolist()]
    out = [0]
    for value in seqused.reshape(-1).tolist():
        out.append(out[-1] + int(value))
    return out


def _batch_of(offsets, t):
    for i in range(len(offsets) - 1):
        if offsets[i] <= t < offsets[i + 1]:
            return i
    return len(offsets) - 2


def build_ori_plan(block_table, host_rows, seq_ori, cu_q, cu_kv, total, ori_window=128):
    """Return CPU int32 (source, dest, counts) for the ori 128-token window."""
    source = torch.full((total, ori_window), -1, dtype=torch.int32)
    dest = torch.full((total, ori_window), -1, dtype=torch.int32)
    counts = torch.zeros(total, dtype=torch.int32)
    q_offsets = [int(x) for x in cu_q.reshape(-1).tolist()]
    for t in range(total):
        b = _batch_of(q_offsets, t)
        s1 = q_offsets[b + 1] - q_offsets[b]
        i_s1 = t - q_offsets[b]
        ori_len = int(seq_ori[b])
        end = ori_len - (s1 - i_s1) + 1
        begin = max(0, end - ori_window)
        stop = min(ori_len, end)
        tokens = range(begin, stop)
        n = len(tokens)
        base = int(cu_kv[b])
        for j, token in enumerate(tokens):
            page = int(block_table[b, token // 128])
            source[t, j] = int(host_rows[base + token])
            dest[t, j] = page * 128 + token % 128 if 0 <= page else -1
        counts[t] = n
    return source, dest, counts


def build_cmp_plan(block_table, host_rows, indices, seq_cmp, cu_q, cu_kv, total,
                   topk=2048, ratio=1, residual=None, mask=3, topk_lengths=None):
    """Return CPU int32 (source, dest, counts) for the cmp top-k."""
    source = torch.full((total, topk), -1, dtype=torch.int32)
    dest = torch.full((total, topk), -1, dtype=torch.int32)
    counts = torch.zeros(total, dtype=torch.int32)
    q_offsets = [int(x) for x in cu_q.reshape(-1).tolist()]
    flat_indices = indices.reshape(total, -1)
    for t in range(total):
        b = _batch_of(q_offsets, t)
        s1 = q_offsets[b + 1] - q_offsets[b]
        i_s1 = t - q_offsets[b]
        cmp_len = int(seq_cmp[b])
        cmp_act = cmp_len * int(ratio) + (
            int(residual[b]) if mask == 3 and int(ratio) > 1 and residual is not None else 0)
        if mask == 3:
            threshold = (cmp_act - s1 + i_s1 + 1) // int(ratio)
        else:
            threshold = cmp_act // int(ratio)
        limit = min(topk, max(0, threshold))
        if topk_lengths is not None:
            limit = min(limit, max(0, int(topk_lengths[t])))
        selected = []
        for value in flat_indices[t, :limit].tolist():
            value = int(value)
            if value == -1:
                break
            if 0 <= value < threshold:
                selected.append(value)
        base = int(cu_kv[b])
        for j, value in enumerate(selected):
            page = int(block_table[b, value // 128])
            source[t, j] = int(host_rows[base + value])
            dest[t, j] = page * 128 + value % 128 if 0 <= page else -1
        counts[t] = len(selected)
    return source, dest, counts
