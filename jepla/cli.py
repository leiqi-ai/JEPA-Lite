"""统一命令行入口：

    python -m jepla build  --paths D:\\mydata --vocab 8192
    python -m jepla train  --config configs\\lite.json --steps 400
    python -m jepla feed   --config configs\\lite.json --paths D:\\mydata\\新资料 --rounds 2
    python -m jepla eval   --config configs\\lite.json
    python -m jepla chat   --config configs\\lite.json
    python -m jepla params --config configs\\lite.json
"""
from __future__ import annotations

import argparse
import glob
import os
import sys

import torch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def _p(*parts):
    return os.path.join(ROOT, *parts)


def cmd_build(args):
    from .data import build_corpus
    paths = args.paths
    if not paths:
        paths = [_p("data", "seed_corpus.txt"), _p("README.md"), _p("docs")]
    build_corpus(paths, args.vocab, _p("data", "tokenizer.json"), _p("data", "corpus.pt"))


def cmd_train(args):
    from .config import Config
    from .data import Corpus
    from .train import Trainer
    cfg = Config.load(args.config)
    if args.steps:
        cfg.train.steps = args.steps
    if args.batch:
        cfg.train.batch_size = args.batch
    if args.seq_len:
        cfg.train.seq_len = args.seq_len
    if args.device:
        cfg.train.device = args.device
    corpus = Corpus.load(_p("data", "corpus.pt"))
    if corpus.tokenizer.__len__() > cfg.model.vocab_size:
        print(f"注意：词表 {len(corpus.tokenizer)} 超过配置 {cfg.model.vocab_size}，请调大 vocab_size")
    out_dir = args.out or _p("checkpoints", cfg.name)
    trainer = Trainer(cfg, corpus, out_dir)
    print(f"设备：{trainer.device}")
    print(trainer.model.param_report())
    if args.resume and os.path.exists(os.path.join(out_dir, "last.pt")):
        blob = trainer.load(os.path.join(out_dir, "last.pt"))
        print(f"从 {blob.get('step')} 步继续")
    trainer.run(cfg.train.steps, stage=args.stage)
    print(f"检查点：{os.path.join(out_dir, 'last.pt')}")


def cmd_feed(args):
    from .config import Config
    from .feed import feed
    cfg = Config.load(args.config)
    if args.batch:
        cfg.train.batch_size = args.batch
    out_dir = args.out or _p("checkpoints", cfg.name)
    feed(cfg, _p("data", "corpus.pt"), _p("data", "tokenizer.json"),
         args.ckpt or os.path.join(out_dir, "last.pt"), out_dir,
         paths=args.paths, rounds=args.rounds, rl_steps=args.rl_steps,
         ssl_steps=args.ssl_steps, feedback_path=args.feedback, max_new=args.max_new)


def cmd_eval(args):
    from .chat import load_model
    from .data import Corpus
    from .eval import evaluate, fmt
    model, cfg, device, _ = load_model(args.ckpt or _p("checkpoints", "lite", "last.pt"),
                                       args.config, args.device)
    corpus = Corpus.load(_p("data", "corpus.pt"))
    res = evaluate(model, corpus, device=device, batch_size=args.batch)
    print(f"设备：{device}")
    print(fmt(res))


def cmd_params(args):
    from .config import Config
    from .model import TextJEPA
    cfg = Config.load(args.config)
    m = TextJEPA(cfg.model)
    print(f"配置 {cfg.name}：d_model={cfg.model.d_model} depth={cfg.model.enc_depth}")
    print(m.param_report())


def cmd_chat(args):
    from .chat import main as chat_main
    argv = ["--ckpt", args.ckpt or _p("checkpoints", "lite", "last.pt"),
            "--corpus", _p("data", "corpus.pt"),
            "--index", _p("data", "index.pt"),
            "--max-new", str(args.max_new)]
    if args.config:
        argv += ["--config", args.config]
    if args.prompt:
        argv += ["--prompt", args.prompt]
    chat_main(argv)


def cmd_index(args):
    from .chat import Retriever, load_model
    from .data import Corpus
    model, cfg, device, _ = load_model(args.ckpt or _p("checkpoints", "lite", "last.pt"),
                                       args.config, args.device)
    corpus = Corpus.load(_p("data", "corpus.pt"))
    r = Retriever(corpus).build(model, device)
    r.save(_p("data", "index.pt"))
    print(f"索引完成：{len(r.texts)} 个片段")


def build_parser():
    ap = argparse.ArgumentParser(prog="jepla", description="JEPA-Lite 轻量联合嵌入预测架构")
    sub = ap.add_subparsers(dest="cmd", required=True)

    b = sub.add_parser("build", help="构建语料与词表")
    b.add_argument("--paths", nargs="*", default=None)
    b.add_argument("--vocab", type=int, default=3000)
    b.set_defaults(func=cmd_build)

    t = sub.add_parser("train", help="自监督预训练")
    t.add_argument("--config", default=_p("configs", "lite.json"))
    t.add_argument("--out", default=None)
    t.add_argument("--steps", type=int, default=None)
    t.add_argument("--batch", type=int, default=None)
    t.add_argument("--seq-len", type=int, default=None)
    t.add_argument("--device", default=None)
    t.add_argument("--stage", default="both", choices=["ssl", "readout", "both"])
    t.add_argument("--resume", action="store_true")
    t.set_defaults(func=cmd_train)

    f = sub.add_parser("feed", help="投料（可含强化学习）")
    f.add_argument("--config", default=_p("configs", "lite.json"))
    f.add_argument("--paths", nargs="*", default=None, help="要投喂的文件或目录")
    f.add_argument("--ckpt", default=None)
    f.add_argument("--out", default=None)
    f.add_argument("--rounds", type=int, default=1)
    f.add_argument("--rl-steps", type=int, default=30)
    f.add_argument("--ssl-steps", type=int, default=60)
    f.add_argument("--batch", type=int, default=None)
    f.add_argument("--max-new", type=int, default=24)
    f.add_argument("--feedback", default="")
    f.set_defaults(func=cmd_feed)

    e = sub.add_parser("eval", help="评估")
    e.add_argument("--config", default=_p("configs", "lite.json"))
    e.add_argument("--ckpt", default=None)
    e.add_argument("--device", default=None)
    e.add_argument("--batch", type=int, default=8)
    e.set_defaults(func=cmd_eval)

    p = sub.add_parser("params", help="打印参数量")
    p.add_argument("--config", default=_p("configs", "lite.json"))
    p.set_defaults(func=cmd_params)

    c = sub.add_parser("chat", help="交互/单次生成")
    c.add_argument("--config", default=None)
    c.add_argument("--ckpt", default=None)
    c.add_argument("--prompt", default=None)
    c.add_argument("--max-new", type=int, default=32)
    c.set_defaults(func=cmd_chat)

    i = sub.add_parser("index", help="重建检索索引")
    i.add_argument("--config", default=_p("configs", "lite.json"))
    i.add_argument("--ckpt", default=None)
    i.add_argument("--device", default=None)
    i.set_defaults(func=cmd_index)
    return ap


def main(argv=None):
    for s in (sys.stdout, sys.stderr):
        try:
            s.reconfigure(encoding="utf-8")
        except Exception:
            pass
    torch.set_num_threads(max(1, (os.cpu_count() or 2)))
    ap = build_parser()
    args = ap.parse_args(argv)
    args.func(args)


if __name__ == "__main__":
    main()
