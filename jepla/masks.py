"""掩码策略：I-JEPA 的"多目标块 + 稀疏上下文"在文本上的对应实现。

I-JEPA 原文：采样 M=4 个目标块（scale 0.15~0.2，长宽比 0.75~1.5），
再采样一个覆盖 85%~100% 的上下文块，并把与目标块重叠的部分从上下文中挖掉。
文本是一维的，所以"块"退化为连续 span。
"""
from __future__ import annotations

import random
from dataclasses import dataclass

import torch


@dataclass
class MaskPair:
    ctx_pos: list   # 可见位置（升序）
    tgt_pos: list   # 需要预测的位置（升序）


def sample_span_mask(seq_len: int, num_targets: int = 4,
                     target_scale=(0.15, 0.20), context_scale=(0.85, 1.0),
                     rng: random.Random | None = None) -> MaskPair:
    rng = rng or random
    if seq_len < 8:
        raise ValueError("seq_len 太小")
    in_tgt = [False] * seq_len
    for _ in range(num_targets):
        span = max(2, int(round(rng.uniform(*target_scale) * seq_len)))
        span = min(span, max(2, seq_len // 3))
        start = rng.randint(0, seq_len - span)
        for i in range(start, start + span):
            in_tgt[i] = True
    avail = [i for i in range(seq_len) if not in_tgt[i]]
    if len(avail) < 4:  # 极端情况兜底：至少留 4 个上下文位置
        for i in range(4):
            if i < seq_len:
                in_tgt[i] = False
        avail = [i for i in range(seq_len) if not in_tgt[i]]
    keep = int(round(rng.uniform(*context_scale) * seq_len))
    keep = max(4, min(keep, len(avail)))
    off = rng.randint(0, len(avail) - keep)
    ctx = avail[off:off + keep]
    tgt = [i for i in range(seq_len) if in_tgt[i]]
    return MaskPair(ctx_pos=ctx, tgt_pos=tgt)


def collate_masks(pairs: list[MaskPair], device="cpu", pad_id: int = 0):
    """把变长可见位置 pad 成张量。返回 ctx_ids 用的位置索引与 padding mask。"""
    b = len(pairs)
    max_c = max(len(p.ctx_pos) for p in pairs)
    max_t = max(len(p.tgt_pos) for p in pairs)
    ctx_pos = torch.full((b, max_c), pad_id, dtype=torch.long)
    tgt_pos = torch.full((b, max_t), pad_id, dtype=torch.long)
    ctx_mask = torch.ones(b, max_c, dtype=torch.bool)   # True = padding
    tgt_mask = torch.zeros(b, max_t, dtype=torch.bool)  # True = padding
    for i, p in enumerate(pairs):
        c, t = len(p.ctx_pos), len(p.tgt_pos)
        ctx_pos[i, :c] = torch.tensor(p.ctx_pos, dtype=torch.long)
        tgt_pos[i, :t] = torch.tensor(p.tgt_pos, dtype=torch.long)
        ctx_mask[i, :c] = False
        tgt_mask[i, :t] = False
    return ctx_pos.to(device), tgt_pos.to(device), ctx_mask.to(device), tgt_mask.to(device)
