"""交互式命令行：输入功能 + 输出功能。

输出三条并行结果：
  ① 潜空间续写（JEPA 原生：预测未来片段的潜变量，再交由读出层翻译成文字）
  ② 语料检索（把输入编码成向量，在已投料语料里找最近邻片段）
  ③ 能量打分（给定上下文与候选续写，用 JEPA 预测误差判断"合不合理"）
"""
from __future__ import annotations

import argparse
import json
import os
import sys

import torch
import torch.nn.functional as F

from .config import Config
from .data import Corpus
from .generate import generate_ids, jepa_energy, text_vector
from .model import TextJEPA

BANNER = r"""
============================================================
  JEPA-Lite  V1.0   轻量联合嵌入预测架构（文本版）
  作者：雷麒（华友雷麒）    架构：LeCun JEPA / I-JEPA / SADL
------------------------------------------------------------
  直接输入文字 = 让模型续写 + 检索 + 打分
  /retrieve 文本   只做向量检索
  /energy 上下文 || 候选     给候选续写打分（越低越合理）
  /help  /exit
============================================================
"""


class Retriever:
    """语料片段的向量索引。

    关键细节：编码器的均值池化向量里通常有一个很强的"批次共享分量"，
    直接做余弦相似度会全部饱和到 1.0。所以这里先减去全体片段的均值向量再归一化
    （相当于做一次中心化，正是 SADL 论文里提到的共享分量问题）。
    """

    def __init__(self, corpus: Corpus, win: int = 48, stride: int = 24, max_windows: int = 4000):
        self.vecs = None
        self.mean_vec = None
        self.texts: list[str] = []
        self.win, self.stride, self.max_windows = win, stride, max_windows
        self.corpus = corpus

    def build(self, model: TextJEPA, device: str = "cpu"):
        ids = self.corpus.ids
        starts = list(range(0, max(1, len(ids) - self.win), self.stride))[: self.max_windows]
        vecs, texts = [], []
        model.eval()
        with torch.no_grad():
            for i in range(0, len(starts), 32):
                chunk = starts[i:i + 32]
                batch = torch.stack([ids[s:s + self.win] for s in chunk]).to(device)
                h = model.encode(batch)
                v = F.normalize(h.mean(1), dim=-1)
                vecs.append(v.cpu())
                texts.extend(self.corpus.tokenizer.decode(ids[s:s + self.win].tolist()) for s in chunk)
        raw = torch.cat(vecs) if vecs else torch.zeros(0, model.cfg.d_model)
        self.mean_vec = raw.mean(0) if raw.numel() else torch.zeros(model.cfg.d_model)
        self.vecs = F.normalize(raw - self.mean_vec, dim=-1)
        self.texts = texts
        return self

    def search(self, model, tok, query: str, topk: int = 3, device="cpu"):
        if self.vecs is None or self.vecs.numel() == 0:
            return []
        q = text_vector(model, tok, query, device).cpu()
        q = F.normalize(q - self.mean_vec, dim=-1)
        sim = self.vecs @ q
        k = min(topk, sim.numel())
        vals, idx = torch.topk(sim, k)
        return [(float(v), self.texts[i]) for v, i in zip(vals, idx)]

    def save(self, path: str):
        torch.save({"vecs": self.vecs, "texts": self.texts, "mean_vec": self.mean_vec,
                    "win": self.win, "stride": self.stride}, path)

    @staticmethod
    def load(path: str, corpus: Corpus):
        blob = torch.load(path, weights_only=False)
        r = Retriever(corpus, blob.get("win", 48), blob.get("stride", 24))
        r.vecs, r.texts = blob["vecs"], blob["texts"]
        r.mean_vec = blob.get("mean_vec", torch.zeros(r.vecs.shape[-1]))
        return r


def load_model(ckpt: str, cfg_path: str | None, device: str | None = None):
    # 支持两种形态：训练存档（.pt）与发布包目录（含 config.json + model.safetensors）
    if os.path.isdir(ckpt):
        from .release_io import load_release, release_cfg
        model, tok, meta = load_release(ckpt, device or "cpu")
        cfg = release_cfg(meta)
        dev = device or cfg.resolve_device()
        model.to(dev)
        return model, cfg, dev, {"release": meta, "tokenizer": tok}

    blob = torch.load(ckpt, map_location="cpu", weights_only=False)
    cfg = blob.get("config") or (Config.load(cfg_path) if cfg_path else Config())
    if cfg_path and not blob.get("config"):
        cfg = Config.load(cfg_path)
    dev = device or cfg.resolve_device()
    model = TextJEPA(cfg.model).to(dev)
    model.load_state_dict(blob["model"], strict=False)
    model.eval()
    return model, cfg, dev, blob


def main(argv=None):
    ap = argparse.ArgumentParser(description="JEPA-Lite 交互界面")
    ap.add_argument("--ckpt", default=r"D:\JEPA\checkpoints\lite\last.pt")
    ap.add_argument("--corpus", default=r"D:\JEPA\data\corpus.pt")
    ap.add_argument("--index", default=r"D:\JEPA\data\index.pt")
    ap.add_argument("--config", default=None)
    ap.add_argument("--prompt", default=None, help="单次生成模式")
    ap.add_argument("--max-new", type=int, default=32)
    ap.add_argument("--top-k", type=int, default=10)
    ap.add_argument("--temperature", type=float, default=0.55)
    ap.add_argument("--repetition-penalty", type=float, default=1.4,
                    help=">1 抑制复读；1.4 为发布档推荐值")
    args = ap.parse_args(argv)

    model, cfg, device, extra = load_model(args.ckpt, args.config)
    tok = None
    corpus = None
    if os.path.exists(args.corpus):
        corpus = Corpus.load(args.corpus)
        tok = corpus.tokenizer
    elif extra.get("tokenizer") is not None:
        tok = extra["tokenizer"]
    else:
        from .tokenizer import CharTokenizer
        tok = CharTokenizer([])
    retriever = None
    if corpus is not None and len(corpus) > 64:
        if os.path.exists(args.index):
            try:
                retriever = Retriever.load(args.index, corpus)
            except Exception:
                retriever = None
        if retriever is None:
            retriever = Retriever(corpus).build(model, device)

    def respond(text: str):
        ids = tok.encode(text)[-model.cfg.max_len:]
        if not ids:
            print("（输入为空）")
            return
        gen = generate_ids(model, tok, [ids], max_new=args.max_new, top_k=args.top_k,
                           temperature=args.temperature,
                           repetition_penalty=args.repetition_penalty, device=device)[0]
        print(f"\n[续写] {gen}")
        if retriever is not None:
            hits = retriever.search(model, tok, text, topk=2, device=device)
            for s, t in hits:
                print(f"[检索 {s:.3f}] {t[:80]}")
        e = jepa_energy(model, tok, text, gen or " ", device)
        print(f"[JEPA 能量] {e:.4f}（越低表示潜空间预测越自洽）\n")

    if args.prompt:
        respond(args.prompt)
        return

    print(BANNER)
    try:
        while True:
            line = input("你 > ").strip()
            if not line:
                continue
            if line in ("/exit", "/quit", "exit", "quit"):
                break
            if line == "/help":
                print(BANNER)
                continue
            if line.startswith("/retrieve"):
                q = line[len("/retrieve"):].strip()
                if retriever is None:
                    print("语料索引未就绪")
                    continue
                for s, t in retriever.search(model, tok, q, topk=3, device=device):
                    print(f"[{s:.3f}] {t}")
                continue
            if line.startswith("/energy"):
                body = line[len("/energy"):].strip()
                if "||" not in body:
                    print("用法：/energy 上下文 || 候选续写")
                    continue
                ctx, cand = [x.strip() for x in body.split("||", 1)]
                print(f"能量 = {jepa_energy(model, tok, ctx, cand, device):.4f}")
                continue
            respond(line)
    except (KeyboardInterrupt, EOFError):
        print("\n再见。")


if __name__ == "__main__":
    main()

