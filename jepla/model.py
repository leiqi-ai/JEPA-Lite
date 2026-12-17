"""JEPA-Lite 模型：文本版联合嵌入预测架构 + 轻量输出解码器。

数据流（训练时）：
    tokens ──► [target_encoder (EMA, 无梯度)] ──► 全序列潜变量 s_y
    tokens + 掩码 ──► [context_encoder] ──► 可见部分潜变量 s_x
    (s_x, 目标位置) ──► [predictor] ──► 预测潜变量 ŝ_y  ⇐ L2/平滑L1 对齐 s_y

数据流（输入/输出）：
    输入：tokens ──► encoder ──► 潜变量（可作为向量检索、能量打分、下游特征）
    输出：潜变量 ──► decoder（因果自注意力 + 交叉注意力）──► 下一个/后续 token
"""
from __future__ import annotations

import copy
import math

import torch
import torch.nn as nn
import torch.nn.functional as F

from .config import ModelConfig


class Block(nn.Module):
    """Pre-LN Transformer 块。"""

    def __init__(self, d_model: int, n_head: int, dropout: float = 0.0, mlp_ratio: float = 4.0):
        super().__init__()
        self.ln1 = nn.LayerNorm(d_model)
        self.attn = nn.MultiheadAttention(d_model, n_head, dropout=dropout, batch_first=True)
        self.ln2 = nn.LayerNorm(d_model)
        hidden = int(d_model * mlp_ratio)
        self.mlp = nn.Sequential(nn.Linear(d_model, hidden), nn.GELU(), nn.Linear(hidden, d_model))
        self.drop = nn.Dropout(dropout)

    def forward(self, x, key_padding_mask=None, attn_mask=None):
        h = self.ln1(x)
        a, _ = self.attn(h, h, h, attn_mask=attn_mask,
                         key_padding_mask=key_padding_mask, need_weights=False)
        x = x + self.drop(a)
        x = x + self.drop(self.mlp(self.ln2(x)))
        return x


class TextEncoder(nn.Module):
    """上下文编码器 / 目标编码器共用结构。只吃"可见"token，位置用绝对位置嵌入保留。"""

    def __init__(self, cfg: ModelConfig):
        super().__init__()
        self.tok = nn.Embedding(cfg.vocab_size, cfg.d_model)
        self.pos = nn.Embedding(cfg.max_len, cfg.d_model)
        self.blocks = nn.ModuleList([
            Block(cfg.d_model, cfg.n_head, cfg.dropout) for _ in range(cfg.enc_depth)
        ])
        self.ln_f = nn.LayerNorm(cfg.d_model)
        nn.init.normal_(self.tok.weight, std=0.02)
        nn.init.normal_(self.pos.weight, std=0.02)

    def forward(self, ids: torch.Tensor, pos_ids: torch.Tensor | None = None,
                key_padding_mask: torch.Tensor | None = None):
        b, t = ids.shape
        if pos_ids is None:
            pos_ids = torch.arange(t, device=ids.device).unsqueeze(0).expand(b, t)
        x = self.tok(ids) + self.pos(pos_ids)
        for blk in self.blocks:
            x = blk(x, key_padding_mask=key_padding_mask)
        return self.ln_f(x)


class Predictor(nn.Module):
    """窄预测器：输入上下文潜变量 + 目标位置的 mask token，输出目标位置的预测潜变量。

    与 I-JEPA 一致：mask token 是共享可学习向量 + 位置嵌入；预测器自身比编码器更窄/更浅。
    """

    def __init__(self, cfg: ModelConfig):
        super().__init__()
        d, dp = cfg.d_model, cfg.d_pred
        self.in_proj = nn.Linear(d, dp)
        self.pos = nn.Embedding(cfg.max_len, dp)
        self.mask_token = nn.Parameter(torch.zeros(dp))
        nn.init.normal_(self.mask_token, std=0.02)
        self.blocks = nn.ModuleList([
            Block(dp, cfg.n_head, cfg.dropout) for _ in range(cfg.pred_depth)
        ])
        self.ln_f = nn.LayerNorm(dp)
        self.out_proj = nn.Linear(dp, d)

    def forward(self, ctx: torch.Tensor, ctx_pos: torch.Tensor,
                tgt_pos: torch.Tensor, ctx_key_padding_mask: torch.Tensor | None = None):
        b, c, _ = ctx.shape
        m = tgt_pos.shape[1]
        h_ctx = self.in_proj(ctx) + self.pos(ctx_pos)
        h_mask = self.mask_token.view(1, 1, -1).expand(b, m, -1) + self.pos(tgt_pos)
        x = torch.cat([h_ctx, h_mask], dim=1)
        kpm = None
        if ctx_key_padding_mask is not None:
            kpm = torch.cat([ctx_key_padding_mask, torch.zeros(b, m, dtype=torch.bool,
                                                               device=ctx.device)], dim=1)
        for blk in self.blocks:
            x = blk(x, key_padding_mask=kpm)
        x = self.ln_f(x[:, c:])
        return self.out_proj(x)


class Projector(nn.Module):
    """投影头（含 BatchNorm，与 I-JEPA/V-JEPA 一致）。

    注意：SADL 论文指出 BN 投影头会抹掉批次共享分量，导致"投影后正则"无法纠正编码器塌缩，
    因此本项目同时保留投影前（编码器 H）的供给约束。
    """

    def __init__(self, d_model: int, d_z: int):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(d_model, d_z),
            nn.BatchNorm1d(d_z),
            nn.GELU(),
            nn.Linear(d_z, d_z),
            nn.BatchNorm1d(d_z),
        )

    def forward(self, h: torch.Tensor) -> torch.Tensor:
        # h: (B, T, d) -> (B*T, d)
        b, t, d = h.shape
        return self.net(h.reshape(b * t, d))


class LatentDecoder(nn.Module):
    """输出头：把上下文（token 前缀 + JEPA 潜变量）解码成文本。

    结构 = 因果自注意力（吃 token 前缀）+ 对编码器潜变量的交叉注意力（吃 JEPA 记忆）。
    这是一个"读出层"（readout / actor），不是 JEPA 本体：
    JEPA 负责在潜空间预测，解码器负责把潜变量与上下文翻译成用户能读的 token。
    """

    def __init__(self, cfg: ModelConfig):
        super().__init__()
        d, dd = cfg.d_model, cfg.dec_d
        self.tok = nn.Embedding(cfg.vocab_size, dd)
        self.pos = nn.Embedding(cfg.max_len, dd)
        self.mem_proj = nn.Linear(d, dd)
        self.layers = nn.ModuleList([DecoderBlock(dd, cfg.n_head, cfg.dropout)
                                     for _ in range(cfg.dec_depth)])
        self.ln_f = nn.LayerNorm(dd)
        self.head = nn.Linear(dd, cfg.vocab_size, bias=False)
        self.head.weight = self.tok.weight  # 权重共享，省参数
        nn.init.normal_(self.tok.weight, std=0.02)
        nn.init.normal_(self.pos.weight, std=0.02)

    def forward(self, ids: torch.Tensor, memory: torch.Tensor,
                memory_key_padding_mask: torch.Tensor | None = None):
        b, t = ids.shape
        pos = torch.arange(t, device=ids.device).unsqueeze(0).expand(b, t)
        x = self.tok(ids) + self.pos(pos)
        mem = self.mem_proj(memory)
        causal = torch.triu(torch.ones(t, t, dtype=torch.bool, device=ids.device), diagonal=1)
        for layer in self.layers:
            x = layer(x, mem, causal, memory_key_padding_mask)
        return self.head(self.ln_f(x))


class DecoderBlock(nn.Module):
    def __init__(self, d_model: int, n_head: int, dropout: float = 0.0, mlp_ratio: float = 4.0):
        super().__init__()
        self.ln1 = nn.LayerNorm(d_model)
        self.self_attn = nn.MultiheadAttention(d_model, n_head, dropout=dropout, batch_first=True)
        self.ln2 = nn.LayerNorm(d_model)
        self.cross_attn = nn.MultiheadAttention(d_model, n_head, dropout=dropout, batch_first=True)
        self.ln3 = nn.LayerNorm(d_model)
        hidden = int(d_model * mlp_ratio)
        self.mlp = nn.Sequential(nn.Linear(d_model, hidden), nn.GELU(), nn.Linear(hidden, d_model))
        self.drop = nn.Dropout(dropout)

    def forward(self, x, mem, causal_mask=None, mem_kpm=None):
        h = self.ln1(x)
        a, _ = self.self_attn(h, h, h, attn_mask=causal_mask, need_weights=False)
        x = x + self.drop(a)
        h = self.ln2(x)
        a, _ = self.cross_attn(h, mem, mem, key_padding_mask=mem_kpm, need_weights=False)
        x = x + self.drop(a)
        x = x + self.drop(self.mlp(self.ln3(x)))
        return x


class TextJEPA(nn.Module):
    def __init__(self, cfg: ModelConfig):
        super().__init__()
        self.cfg = cfg
        self.encoder = TextEncoder(cfg)
        self.target_encoder = copy.deepcopy(self.encoder)
        for p in self.target_encoder.parameters():
            p.requires_grad_(False)
        self.target_encoder.eval()
        self.predictor = Predictor(cfg)
        self.projector = Projector(cfg.d_model, cfg.d_z)
        self.decoder = LatentDecoder(cfg)

    # ---------- 采样/前向 ----------
    def encode(self, ids, pos_ids=None, key_padding_mask=None):
        return self.encoder(ids, pos_ids, key_padding_mask)

    def encode_target(self, ids):
        with torch.no_grad():
            return self.target_encoder(ids)

    @torch.no_grad()
    def ema_update(self, momentum: float):
        for tp, sp in zip(self.target_encoder.parameters(), self.encoder.parameters()):
            tp.data.mul_(momentum).add_(sp.data, alpha=1.0 - momentum)
        for tb, sb in zip(self.target_encoder.buffers(), self.encoder.buffers()):
            tb.data.copy_(sb.data)

    def train(self, mode: bool = True):
        super().train(mode)
        self.target_encoder.eval()  # 目标编码器始终 eval
        return self

    # ---------- 统计 ----------
    def n_params(self) -> dict:
        def cnt(m):
            return sum(p.numel() for p in m.parameters())
        enc = cnt(self.encoder)
        total_trainable = sum(p.numel() for p in self.parameters() if p.requires_grad)
        return {
            "encoder": enc,
            "target_encoder(EMA, frozen)": cnt(self.target_encoder),
            "predictor": cnt(self.predictor),
            "projector": cnt(self.projector),
            "decoder": cnt(self.decoder),
            "trainable_total": total_trainable,
            "all_total": cnt(self),
        }

    def param_report(self) -> str:
        p = self.n_params()
        lines = [f"{k:<30}{v/1e6:8.2f} M" for k, v in p.items()]
        return "\n".join(lines)
