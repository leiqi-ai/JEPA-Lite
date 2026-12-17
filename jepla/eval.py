"""评估：表征质量（有效秩）、潜空间预测误差、输出头困惑度、检索命中率。

有效秩（effective rank）来自 SADL 论文的核心指标：
    把协方差特征值归一化成分布 p，erank = exp(-Σ p log p)
它能同时反映"塌缩"（秩趋近 1）和"信息冗余"。
"""
from __future__ import annotations

import math

import torch
import torch.nn.functional as F

from .data import Corpus
from .losses import excitation, latent_predict_loss, transmission
from .masks import collate_masks, sample_span_mask


def effective_rank(h: torch.Tensor) -> float:
    h = h.reshape(-1, h.shape[-1]).float()
    h = h - h.mean(0, keepdim=True)
    cov = h.t() @ h / h.shape[0]
    w = torch.linalg.eigvalsh(cov).clamp_min(0)
    w = w / w.sum().clamp_min(1e-12)
    ent = -(w * torch.log(w.clamp_min(1e-12))).sum()
    return float(torch.exp(ent))


@torch.no_grad()
def evaluate(model, corpus: Corpus, device="cpu", seq_len: int = 256,
             batch_size: int = 8, batches: int = 8):
    model.eval()
    tok = corpus.tokenizer
    preds, ers, excs, trs, ces = [], [], [], [], []
    gen = torch.Generator().manual_seed(0)
    for _ in range(batches):
        inp, tgt = corpus.batch(batch_size, seq_len, generator=gen)
        inp, tgt = inp.to(device), tgt.to(device)
        h = model.encode(inp)
        _ = model.encode_target(inp)
        ers.append(effective_rank(h))
        hf = h.reshape(-1, h.shape[-1])
        z = model.projector(h)
        excs.append(float(excitation(hf.detach(), max_samples=256)))
        trs.append(float(transmission(hf.detach(), z.detach(), max_samples=256)))

        pairs = [sample_span_mask(seq_len, 4, (0.15, 0.2), (0.85, 1.0)) for _ in range(batch_size)]
        ctx_pos, tgt_pos, kpm, tpm = collate_masks(pairs, device=device, pad_id=tok.pad_id)
        ctx_ids = torch.gather(inp, 1, ctx_pos)
        h_ctx = model.encode(ctx_ids, pos_ids=ctx_pos, key_padding_mask=kpm)
        pred = model.predictor(h_ctx, ctx_pos, tgt_pos, ctx_key_padding_mask=kpm)
        s_y = model.encode_target(inp)
        gold = torch.gather(s_y, 1, tgt_pos.unsqueeze(-1).expand(-1, -1, s_y.shape[-1]))
        preds.append(float(latent_predict_loss(pred, gold, padding_mask=tpm)))

        p_len = max(4, seq_len // 2)
        prompt, cont = inp[:, :p_len], inp[:, p_len:]
        mem = model.encode(prompt)
        dec_in = torch.cat([prompt,
                            torch.full((batch_size, 1), tok.bos_id, device=device),
                            cont[:, :-1]], 1)
        logits = model.decoder(dec_in, mem)[:, p_len:]
        ces.append(float(F.cross_entropy(logits.reshape(-1, logits.shape[-1]),
                                        cont.reshape(-1), ignore_index=tok.pad_id)))
    out = {
        "encoder_effective_rank": sum(ers) / len(ers),
        "encoder_excitation F_exc": sum(excs) / len(excs),
        "transmission F_tr": sum(trs) / len(trs),
        "latent_pred_loss": sum(preds) / len(preds),
        "readout_ce": sum(ces) / len(ces),
        "readout_ppl": math.exp(min(20.0, sum(ces) / len(ces))),
    }
    return out


def fmt(d: dict) -> str:
    return "\n".join(f"  {k:<28}{v:10.4f}" for k, v in d.items())
