"""训练主循环：JEPA 自监督预训练 + 输出解码器读出训练。"""
from __future__ import annotations

import json
import math
import os
import random
import time

import torch
import torch.nn.functional as F

from .config import Config
from .data import Corpus
from .losses import latent_predict_loss, sadl_supply_loss, sigreg
from .masks import collate_masks, sample_span_mask
from .model import TextJEPA


def sanitize_grads(model):
    """把非有限的梯度清零（SADL 的对数行列式在极端批次上偶尔会算出 inf）。"""
    for p in model.parameters():
        if p.grad is not None and not torch.isfinite(p.grad).all():
            p.grad = torch.nan_to_num(p.grad, nan=0.0, posinf=0.0, neginf=0.0)


def lr_at(step: int, cfg: Config) -> float:
    t = cfg.train
    if step < t.warmup:
        return t.lr * (step + 1) / max(1, t.warmup)
    prog = (step - t.warmup) / max(1, t.steps - t.warmup)
    prog = min(1.0, prog)
    return t.min_lr + 0.5 * (t.lr - t.min_lr) * (1 + math.cos(math.pi * prog))


class Trainer:
    def __init__(self, cfg: Config, corpus: Corpus, out_dir: str, device: str | None = None):
        self.cfg = cfg
        self.corpus = corpus
        self.device = device or cfg.resolve_device()
        self.out_dir = out_dir
        self.model = TextJEPA(cfg.model).to(self.device)
        self.opt = torch.optim.AdamW(
            [p for p in self.model.parameters() if p.requires_grad],
            lr=cfg.train.lr, betas=(0.9, 0.95), weight_decay=cfg.train.weight_decay,
        )
        self.rng = random.Random(cfg.train.seed)
        self.gen = torch.Generator().manual_seed(cfg.train.seed)
        os.makedirs(out_dir, exist_ok=True)
        self.log_path = os.path.join(out_dir, "log.jsonl")

    # ---------------- 单步 ----------------
    def ssl_step(self, inp_ids, tgt_ids):
        m = self.model
        tgt = self.cfg.train
        b, t = inp_ids.shape

        # 目标潜变量：EMA 目标编码器（无梯度）
        with torch.no_grad():
            s_y = m.encode_target(inp_ids)

        # 掩码
        pairs = [sample_span_mask(t, tgt.num_targets, tgt.target_scale, tgt.context_scale, self.rng)
                 for _ in range(b)]
        ctx_pos, tgt_pos, ctx_kpm, tgt_kpm = collate_masks(pairs, device=self.device,
                                                          pad_id=self.corpus.tokenizer.pad_id)

        ctx_ids = torch.gather(inp_ids, 1, ctx_pos)
        h_ctx = m.encode(ctx_ids, pos_ids=ctx_pos, key_padding_mask=ctx_kpm)
        pred = m.predictor(h_ctx, ctx_pos, tgt_pos, ctx_key_padding_mask=ctx_kpm)

        gold = torch.gather(s_y, 1, tgt_pos.unsqueeze(-1).expand(-1, -1, s_y.shape[-1]))
        l_pred = latent_predict_loss(pred, gold, padding_mask=tgt_kpm)

        # 需求正则（SIGReg）作用在投影空间 Z
        z = m.projector(h_ctx)
        d_z = sigreg(z)
        z_flat = z.reshape(-1, z.shape[-1])

        # 供给正则（SADL）：直接约束编码器输出 H 的激发/传递能力
        h_flat = h_ctx.reshape(-1, h_ctx.shape[-1])
        valid = (~ctx_kpm).reshape(-1)      # 剔除 padding 位置，H 与 Z 用同一索引对齐
        h_valid = h_flat[valid]
        z_valid = z_flat[valid]
        s_supply, diag = sadl_supply_loss(h_valid, z_valid, d_z,
                                         reg_max_samples=tgt.reg_max_samples)

        loss = l_pred + tgt.lambda_d * d_z + tgt.lambda_s * s_supply
        return loss, {"pred": float(l_pred.detach()), "D": float(d_z.detach()), **diag}

    def readout_step(self, inp_ids, tgt_ids):
        """输出头训练：token 前缀 + JEPA 潜变量记忆 → 预测后续 token（教师强制）。

        提示长度在 [8, T/2] 内随机，让模型适应"短提示续写"（聊天时提示往往只有十几个字）。
        """
        m = self.model
        b, t = inp_ids.shape
        p = self.rng.randint(8, max(8, t // 2))
        prompt, cont = inp_ids[:, :p], inp_ids[:, p:]
        with torch.no_grad():
            mem = m.encode(prompt)                      # JEPA 记忆，不回传梯度
        dec_in = torch.cat([prompt,
                            torch.full((b, 1), self.corpus.tokenizer.bos_id, device=self.device),
                            cont[:, :-1]], dim=1)
        logits = m.decoder(dec_in, mem)[:, p:]
        ce = F.cross_entropy(logits.reshape(-1, logits.shape[-1]), cont.reshape(-1),
                             ignore_index=self.corpus.tokenizer.pad_id)
        return ce, float(ce.detach())

    # ---------------- 训练 ----------------
    def run(self, steps: int, stage: str = "both", on_step=None, start_step: int = 0):
        self.model.train()
        t = self.cfg.train
        for i in range(steps):
            step = start_step + i
            lr = lr_at(step, self.cfg)
            for g in self.opt.param_groups:
                g["lr"] = lr
            inp, tgt = self.corpus.batch(t.batch_size, t.seq_len, generator=self.gen)
            inp, tgt = inp.to(self.device), tgt.to(self.device)

            if stage == "readout":
                loss, ce = self.readout_step(inp, tgt)
                logs = {"ce": ce}
            else:
                loss, logs = self.ssl_step(inp, tgt)
                if stage == "both":
                    ce, ce_v = self.readout_step(inp, tgt)
                    loss = loss + t.lambda_ce * ce
                    logs["ce"] = ce_v

            self.opt.zero_grad(set_to_none=True)
            loss.backward()
            if not torch.isfinite(loss):
                self.opt.zero_grad(set_to_none=True)
                print(f"[跳过] step={step} 损失非有限值，已丢弃该步", flush=True)
                continue
            sanitize_grads(self.model)
            torch.nn.utils.clip_grad_norm_(
                [p for p in self.model.parameters() if p.requires_grad], t.grad_clip)
            self.opt.step()
            self.model.ema_update(t.ema)

            logs["step"] = step
            logs["loss"] = float(loss.detach())
            logs["lr"] = lr
            logs["tokens"] = (step + 1) * t.batch_size * t.seq_len
            if step % t.log_every == 0 or i == steps - 1:
                print(self._fmt(logs), flush=True)
                with open(self.log_path, "a", encoding="utf-8") as f:
                    f.write(json.dumps(logs, ensure_ascii=False) + "\n")
            if on_step is not None:
                on_step(step, logs)
            if t.save_every and (step + 1) % t.save_every == 0:
                self.save(os.path.join(self.out_dir, "last.pt"), step)
        self.save(os.path.join(self.out_dir, "last.pt"), start_step + steps - 1)
        return start_step + steps

    @staticmethod
    def _fmt(logs: dict) -> str:
        keep = {k: (f"{v:.4f}" if isinstance(v, float) else v) for k, v in logs.items()}
        return "  ".join(f"{k}={v}" for k, v in keep.items())

    # ---------------- 存取 ----------------
    def save(self, path: str, step: int | None = None):
        os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
        torch.save({
            "model": self.model.state_dict(),
            "config": self.cfg,
            "step": step,
            "tokenizer_chars": self.corpus.tokenizer.itos,
        }, path)

    def load(self, path: str, load_opt: bool = True):
        blob = torch.load(path, map_location=self.device, weights_only=False)
        self.model.load_state_dict(blob["model"], strict=False)
        if load_opt and "opt" in blob:
            self.opt.load_state_dict(blob["opt"])
        return blob
