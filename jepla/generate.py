"""输入 / 输出：编码（输入功能）、解码生成（输出功能）、潜空间能量打分。"""
from __future__ import annotations

import torch
import torch.nn.functional as F

from .tokenizer import CharTokenizer


@torch.no_grad()
def encode_text(model, tok: CharTokenizer, text: str, device="cpu"):
    ids = torch.tensor([tok.encode(text)], dtype=torch.long, device=device)
    if ids.shape[1] == 0:
        ids = torch.tensor([[tok.bos_id]], dtype=torch.long, device=device)
    ids = ids[:, -model.cfg.max_len:]
    return model.encode(ids)[0]          # (T, d)


@torch.no_grad()
def text_vector(model, tok: CharTokenizer, text: str, device="cpu"):
    """整段文本的定长向量（均值池化 + L2 归一化），用于检索/相似度。"""
    h = encode_text(model, tok, text, device)
    v = h.mean(0)
    return F.normalize(v, dim=-1)


@torch.no_grad()
def generate_ids(model, tok: CharTokenizer, prompts: list[list[int]],
                 max_new: int = 32, top_k: int = 20, temperature: float = 0.7,
                 top_p: float = 0.9, repetition_penalty: float = 1.15,
                 device="cpu", generator: torch.Generator | None = None):
    """批量生成：token 前缀 + JEPA 潜变量记忆 → 续写。

    采样：温度 + 重复惩罚 + top-k + 核采样（top-p）。小模型的复读循环用重复惩罚压得最狠。
    """
    was_training = model.training
    model.eval()
    b = len(prompts)
    maxp = max(1, max(len(p) for p in prompts))
    pad = tok.pad_id
    ids = torch.full((b, maxp), pad, dtype=torch.long, device=device)
    kpm = torch.ones(b, maxp, dtype=torch.bool, device=device)
    for i, p in enumerate(prompts):
        p = p[-(model.cfg.max_len - 1):]
        ids[i, maxp - len(p):] = torch.tensor(p, dtype=torch.long, device=device)
        kpm[i, maxp - len(p):] = False
    mem = model.encode(ids, key_padding_mask=kpm)

    seq = torch.cat([ids, torch.full((b, 1), tok.bos_id, dtype=torch.long, device=device)], dim=1)
    outs: list[list[int]] = [[] for _ in range(b)]
    finished = torch.zeros(b, dtype=torch.bool, device=device)
    vocab_limit = len(tok)          # 词表以外的 id 是未训练的空位，必须屏蔽，否则会采出非法字
    for _ in range(max_new):
        logits = model.decoder(seq, mem, memory_key_padding_mask=kpm)[:, -1, :]
        if vocab_limit < logits.shape[-1]:
            logits = logits.clone()
            logits[:, vocab_limit:] = float("-inf")
        logits = logits / max(temperature, 1e-3)
        if repetition_penalty and repetition_penalty != 1.0:
            for i in range(b):
                seen = torch.unique(seq[i])
                seen = seen[seen < logits.shape[-1]]
                logits[i, seen] = torch.where(logits[i, seen] > 0,
                                              logits[i, seen] / repetition_penalty,
                                              logits[i, seen] * repetition_penalty)
        if top_k and top_k < logits.shape[-1]:
            v, _ = torch.topk(logits, top_k, dim=-1)
            logits = logits.masked_fill(logits < v[:, [-1]], float("-inf"))
        if top_p and 0 < top_p < 1.0:
            sorted_logits, sorted_idx = torch.sort(logits, descending=True, dim=-1)
            probs = torch.softmax(sorted_logits, dim=-1).cumsum(dim=-1)
            remove = probs - torch.softmax(sorted_logits, dim=-1) > top_p
            sorted_logits = sorted_logits.masked_fill(remove, float("-inf"))
            logits = torch.full_like(logits, float("-inf")).scatter(-1, sorted_idx, sorted_logits)
        probs = torch.softmax(logits, dim=-1)
        nxt = torch.multinomial(probs, 1, generator=generator).squeeze(-1)
        nxt = torch.where(finished, torch.full_like(nxt, tok.eos_id), nxt)
        finished |= (nxt == tok.eos_id)
        seq = torch.cat([seq, nxt.unsqueeze(1)], dim=1)
        for i in range(b):
            outs[i].append(int(nxt[i]))
        if bool(finished.all()):
            break
    if was_training:
        model.train()
    return [tok.decode(o) for o in outs]


def sequence_logprob(model, tok: CharTokenizer, prompts: list[list[int]],
                     responses: list[list[int]], device="cpu"):
    """给定 prompt，计算 response 的长度归一化对数概率（用于强化学习投料）。"""
    b = len(prompts)
    maxp = max(1, max(len(p) for p in prompts))
    ids = torch.full((b, maxp), tok.pad_id, dtype=torch.long, device=device)
    kpm = torch.ones(b, maxp, dtype=torch.bool, device=device)
    for i, p in enumerate(prompts):
        p = p[-(model.cfg.max_len - 1):]
        ids[i, maxp - len(p):] = torch.tensor(p, dtype=torch.long, device=device)
        kpm[i, maxp - len(p):] = False
    mem = model.encode(ids, key_padding_mask=kpm)

    maxr = max(1, max(len(r) for r in responses))
    resp = torch.full((b, maxr), tok.pad_id, dtype=torch.long, device=device)
    rmask = torch.zeros(b, maxr, dtype=torch.bool, device=device)
    for i, r in enumerate(responses):
        resp[i, :len(r)] = torch.tensor(r, dtype=torch.long, device=device)
        rmask[i, :len(r)] = True
    dec_in = torch.cat([ids,
                        torch.full((b, 1), tok.bos_id, dtype=torch.long, device=device),
                        resp[:, :-1]], dim=1)
    logits = model.decoder(dec_in, mem, memory_key_padding_mask=kpm)[:, maxp:maxp + maxr]
    logp = F.log_softmax(logits, dim=-1)
    tok_lp = logp.gather(-1, resp.unsqueeze(-1)).squeeze(-1)
    tok_lp = tok_lp * rmask.float()
    return tok_lp.sum(-1) / rmask.sum(-1).clamp_min(1)   # 长度归一化平均对数概率


@torch.no_grad()
def jepa_energy(model, tok: CharTokenizer, context: str, candidate: str, device="cpu"):
    """JEPA 式能量：给定上下文，用预测器预测候选段潜变量，返回预测误差（越低越"合理"）。

    这是 JEPA 本体的用法——不生成、只打分，可用作奖励或重排。
    """
    ctx_ids = tok.encode(context)[-model.cfg.max_len:]
    cand_ids = tok.encode(candidate, add_eos=True)[:model.cfg.max_len]
    if not cand_ids:
        return 0.0
    ctx = torch.tensor([ctx_ids], dtype=torch.long, device=device)
    h_ctx = model.encode(ctx)
    pos = torch.arange(len(ctx_ids), len(ctx_ids) + len(cand_ids), device=device).unsqueeze(0)
    pos = pos.clamp(max=model.cfg.max_len - 1)
    pred = model.predictor(h_ctx, torch.arange(len(ctx_ids), device=device).unsqueeze(0), pos)
    full = torch.tensor([ctx_ids + cand_ids], dtype=torch.long, device=device)[:, -model.cfg.max_len:]
    s_y = model.encode_target(full)
    start = max(0, s_y.shape[1] - len(cand_ids))
    gold = s_y[:, start:start + len(cand_ids)]
    n = min(pred.shape[1], gold.shape[1])
    return float(F.mse_loss(pred[:, :n], gold[:, :n]))
