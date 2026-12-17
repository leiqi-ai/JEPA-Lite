"""强化学习投料：把资料喂给模型并让它"学着像资料那样说话"。

流程（一轮 = 一次投料）：
  1. 摄取：读取文件 → 增量扩充词表 → 追加 token 流（ingest）
  2. 自监督复习：在新语料上继续跑 JEPA（掩码潜空间预测 + SIGReg + SADL）
  3. 采样与打分：用输出头对语料中的真实片段做自回归续写，奖励由三部分组成
        r_sem  = 生成续写与真实续写在目标编码器潜空间的余弦相似度
        r_pred = 1 - 归一化 JEPA 预测误差（潜空间能量越低越好）
        r_lex  = 字级 2-gram 精确率（廉价词面奖励）
        也可叠加外部人工评分（feedback.jsonl: {"prompt":..., "response":..., "score":0~1}）
  4. 奖励加权回归（RWR）：loss = -softmax(优势) * logπ(生成结果) + lambda_ce * CE(真实续写)
  5. EMA 更新目标编码器，保存检查点

这不是 PPO，而是离线/在线混合的奖励加权监督（RWR）——在 CPU 上稳定、无需 critic。
"""
from __future__ import annotations

import json
import os
import random

import torch
import torch.nn.functional as F

from .config import Config
from .data import Corpus, read_docs
from .generate import generate_ids, sequence_logprob, text_vector
from .train import Trainer


def append_docs(corpus: Corpus, docs: list[tuple[str, str]], vocab_size: int,
                ledger_path: str = "") -> tuple[Corpus, int, int]:
    """把新文档追加进语料。用 hash 账本去重，避免同一份资料被反复投喂。"""
    import hashlib
    ledger = {}
    if ledger_path and os.path.exists(ledger_path):
        try:
            with open(ledger_path, "r", encoding="utf-8") as f:
                ledger = json.load(f)
        except json.JSONDecodeError:
            ledger = {}
    fresh = []
    for src, text in docs:
        h = hashlib.md5(text.encode("utf-8", "ignore")).hexdigest()
        if h in ledger:
            continue
        ledger[h] = src
        fresh.append((src, text))
    docs = fresh
    tok = corpus.tokenizer
    added = tok.extend([t for _, t in docs], vocab_size=vocab_size)
    new_ids = [torch.tensor(tok.encode(t, add_eos=True), dtype=torch.long) for _, t in docs]
    if new_ids:
        corpus.ids = torch.cat([corpus.ids] + new_ids)
    if ledger_path:
        with open(ledger_path, "w", encoding="utf-8") as f:
            json.dump(ledger, f, ensure_ascii=False, indent=1)
    return corpus, added, len(docs)


def lexical_reward(gen: str, truth: str) -> float:
    def grams(s):
        s = s.replace("\n", "")
        return {s[i:i + 2] for i in range(len(s) - 1)} or {s}
    g, t = grams(gen), grams(truth)
    if not g:
        return 0.0
    return len(g & t) / max(1, len(g))


def load_feedback(path: str) -> dict:
    """人工/外部评分：{"response": ..., "score": 0~1}

    以"模型生成的那段文本"为键（不带 prompt），这样把 `feed_samples.jsonl` 里的
    样本改成带 score 的文件就能直接回灌，不用去对齐 prompt。
    """
    db = {}
    if not path or not os.path.exists(path):
        return db
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                r = json.loads(line)
            except json.JSONDecodeError:
                continue
            if "score" not in r or r["score"] is None:
                continue
            resp = (r.get("response") or r.get("gen") or "").strip()
            if resp:
                db[resp] = float(r.get("score", 0.0))
    return db


@torch.no_grad()
def corpus_mean_vec(model, corpus: Corpus, device="cpu", n: int = 64, win: int = 48):
    """语料片段的平均向量。减去它可去掉编码器输出里的"批次共享分量"，
    否则任意两段文本的余弦相似度都会接近 1（SADL 论文指出的同一现象）。"""
    ids = corpus.ids
    if len(ids) <= win:
        return torch.zeros(model.cfg.d_model, device=device)
    starts = torch.randint(0, len(ids) - win, (min(n, 256),))
    batch = torch.stack([ids[s:s + win] for s in starts]).to(device)
    h = model.encode(batch)
    return F.normalize(h.mean(1), dim=-1).mean(0)


@torch.no_grad()
def compute_rewards(trainer: Trainer, prompts_ids, truth_strs, gen_strs, feedback: dict,
                    mean_vec=None):
    m = trainer.model
    tok = trainer.corpus.tokenizer
    dev = trainer.device
    from .generate import jepa_energy

    def centered(text):
        v = text_vector(m, tok, text, dev)
        if mean_vec is not None:
            v = F.normalize(v - mean_vec, dim=-1)
        return v

    r_sem, errs_gen, errs_truth, r_lex, r_user = [], [], [], [], []
    for p_ids, truth, gen in zip(prompts_ids, truth_strs, gen_strs):
        v_truth = centered(truth)
        v_gen = centered(gen) if gen.strip() else torch.zeros_like(v_truth)
        r_sem.append(float((v_truth * v_gen).sum()))
        errs_gen.append(jepa_energy(m, tok, tok.decode(p_ids), gen or " ", dev))
        errs_truth.append(jepa_energy(m, tok, tok.decode(p_ids), truth, dev))
        r_lex.append(lexical_reward(gen, truth))
        r_user.append(feedback.get(gen.strip(), 0.0))

    # 预测能量用批内排名转成 0~1 的奖励：比绝对误差更抗饱和
    pool = errs_gen + errs_truth
    order = sorted(range(len(pool)), key=lambda i: pool[i])
    rank = {i: r / max(1, len(pool) - 1) for r, i in enumerate(order)}
    r_pred = [1.0 - rank[i] for i in range(len(errs_gen))]
    # 空输出直接给最低分
    r_pred = [p * (1.0 if g.strip() else 0.0) for p, g in zip(r_pred, gen_strs)]
    return {"sem": r_sem, "pred": r_pred, "lex": r_lex, "user": r_user}


def rwr_step(trainer: Trainer, prompts_ids, gen_ids_list, rewards: torch.Tensor,
             truth_ids_list, temperature: float = 0.5, lambda_ce: float = 0.5):
    tok = trainer.corpus.tokenizer
    dev = trainer.device
    logp = sequence_logprob(trainer.model, tok, prompts_ids, gen_ids_list, dev)
    adv = (rewards - rewards.mean()) / (rewards.std() + 1e-6)
    w = torch.softmax(adv / temperature, dim=0) * len(adv)
    w = w.detach()
    loss_rl = -(w * logp).mean()

    # 保底：真实续写的监督（防止策略漂移到语料之外）
    b = len(prompts_ids)
    maxp = max(1, max(len(p) for p in prompts_ids))
    ids = torch.full((b, maxp), tok.pad_id, dtype=torch.long, device=dev)
    kpm = torch.ones(b, maxp, dtype=torch.bool, device=dev)
    for i, p in enumerate(prompts_ids):
        ids[i, maxp - len(p):] = torch.tensor(p, dtype=torch.long, device=dev)
        kpm[i, maxp - len(p):] = False
    with torch.no_grad():
        mem = trainer.model.encode(ids, key_padding_mask=kpm)
    maxr = max(1, max(len(r) for r in truth_ids_list))
    resp = torch.full((b, maxr), tok.pad_id, dtype=torch.long, device=dev)
    rmask = torch.zeros(b, maxr, dtype=torch.bool, device=dev)
    for i, r in enumerate(truth_ids_list):
        resp[i, :len(r)] = torch.tensor(r, dtype=torch.long, device=dev)
        rmask[i, :len(r)] = True
    dec_in = torch.cat([ids,
                        torch.full((b, 1), tok.bos_id, dtype=torch.long, device=dev),
                        resp[:, :-1]], dim=1)
    logits = trainer.model.decoder(dec_in, mem, memory_key_padding_mask=kpm)[:, maxp:maxp + maxr]
    ce = F.cross_entropy(logits.reshape(-1, logits.shape[-1]), resp.reshape(-1),
                         ignore_index=tok.pad_id)
    return loss_rl + lambda_ce * ce, float(loss_rl.detach()), float(ce.detach())


def feed(cfg: Config, corpus_path: str, tok_path: str, ckpt: str, out_dir: str,
         paths: list[str] | None = None, rounds: int = 1, rl_steps: int = 30,
         ssl_steps: int = 60, feedback_path: str = "", max_new: int = 24,
         prompt_len: int = 48, truth_len: int = 24, sample_n: int = 1):
    device = cfg.resolve_device()
    corpus = Corpus.load(corpus_path)
    trainer = Trainer(cfg, corpus, out_dir, device=device)
    if ckpt and os.path.exists(ckpt):
        trainer.load(ckpt, load_opt=False)
        print(f"载入检查点 {ckpt}")

    if paths:
        docs = read_docs(paths)
        corpus, added, n_new = append_docs(corpus, docs, cfg.model.vocab_size,
                                           ledger_path=corpus_path + ".ledger.json")
        corpus.save(corpus_path)
        corpus.tokenizer.save(tok_path)
        print(f"新摄入 {n_new} 篇（去重后），新增字符 {added} 个，"
              f"语料总量 {corpus.ids.numel():,} tokens")

    feedback = load_feedback(feedback_path)
    if feedback:
        print(f"载入人工评分 {len(feedback)} 条")

    rng = random.Random(cfg.train.seed)
    mean_vec = corpus_mean_vec(trainer.model, corpus, device)
    total_ssl = 0
    for r in range(rounds):
        if ssl_steps:
            total_ssl = trainer.run(ssl_steps, stage="both", start_step=total_ssl)
        # ---- RL 轮 ----
        trainer.model.train()
        opt = trainer.opt
        for g in opt.param_groups:      # 强化学习阶段用小学习率，避免把读出层带偏
            g["lr"] = cfg.train.lr * 0.2
        rewards_acc = {"sem": [], "pred": [], "lex": [], "user": []}
        for step in range(rl_steps):
            prompts_ids, truth_strs, truth_ids, gen_strs, gen_ids = [], [], [], [], []
            for _ in range(cfg.train.batch_size):
                if len(corpus) < prompt_len + truth_len + 2:
                    break
                start = rng.randint(0, len(corpus) - prompt_len - truth_len - 2)
                p = corpus.ids[start:start + prompt_len].tolist()
                t = corpus.ids[start + prompt_len:start + prompt_len + truth_len].tolist()
                prompts_ids.append(p)
                truth_ids.append(t)
                truth_strs.append(corpus.tokenizer.decode(t))
            if not prompts_ids:
                print("语料太短，跳过强化学习轮")
                break
            gens = generate_ids(trainer.model, corpus.tokenizer, prompts_ids,
                                max_new=max_new, top_k=40, temperature=0.9, device=device)
            gen_strs = gens
            gen_ids = [corpus.tokenizer.encode(g) + [corpus.tokenizer.eos_id] for g in gens]
            rw = compute_rewards(trainer, prompts_ids, truth_strs, gen_strs, feedback, mean_vec)
            for k in rewards_acc:
                rewards_acc[k].extend(rw[k])
            # 把本轮样本写出来，人工打分的入口就在这个文件里（填 score 后当 --feedback 用）
            with open(os.path.join(out_dir, "feed_samples.jsonl"), "a", encoding="utf-8") as fs:
                for p, g, tr, s1, s2, s3 in zip(prompts_ids, gen_strs, truth_strs,
                                                rw["sem"], rw["pred"], rw["lex"]):
                    fs.write(json.dumps({
                        "round": r + 1, "step": step,
                        "prompt": corpus.tokenizer.decode(p), "gen": g, "truth": tr,
                        "r_sem": round(s1, 4), "r_pred": round(s2, 4), "r_lex": round(s3, 4),
                        "score": None,
                    }, ensure_ascii=False) + "\n")
            r_all = (0.45 * torch.tensor(rw["sem"]) + 0.35 * torch.tensor(rw["pred"])
                     + 0.20 * torch.tensor(rw["lex"]) + 0.50 * torch.tensor(rw["user"]))
            loss, l_rl, l_ce = rwr_step(trainer, prompts_ids, gen_ids, r_all, truth_ids)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            if not torch.isfinite(loss):
                opt.zero_grad(set_to_none=True)
                print(f"[跳过] rl_step={step} 损失非有限值", flush=True)
                continue
            from .train import sanitize_grads
            sanitize_grads(trainer.model)
            torch.nn.utils.clip_grad_norm_(
                [p for p in trainer.model.parameters() if p.requires_grad], cfg.train.grad_clip)
            opt.step()
            trainer.model.ema_update(cfg.train.ema)
            if step % 5 == 0 or step == rl_steps - 1:
                print(f"[轮 {r+1}/{rounds}] rl_step={step} rl={l_rl:.4f} ce={l_ce:.4f} "
                      f"r_sem={sum(rw['sem'])/len(rw['sem']):.3f} "
                      f"r_pred={sum(rw['pred'])/len(rw['pred']):.3f} "
                      f"r_lex={sum(rw['lex'])/len(rw['lex']):.3f}", flush=True)
        ck = os.path.join(out_dir, f"feed_r{r+1}.pt")
        trainer.save(ck, step=total_ssl)
        print(f"已保存 {ck}")
    trainer.save(os.path.join(out_dir, "last.pt"), step=total_ssl)
    if rewards_acc["sem"]:
        summary = {k: sum(v) / len(v) for k, v in rewards_acc.items() if v}
        print("平均奖励:", {k: round(v, 4) for k, v in summary.items()})
        with open(os.path.join(out_dir, "feed_rewards.json"), "w", encoding="utf-8") as f:
            json.dump(summary, f, ensure_ascii=False, indent=2)
    return trainer
