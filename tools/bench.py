"""速度基准：在不同配置/批次下测单步耗时，用来选适合本机的训练参数。"""
from __future__ import annotations

import os
import sys
import time

import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from jepla.config import Config          # noqa: E402
from jepla.data import Corpus            # noqa: E402
from jepla.train import Trainer          # noqa: E402


def bench(cfg_path: str, corpus_path: str, batch: int, steps: int = 5):
    cfg = Config.load(cfg_path)
    cfg.train.batch_size = batch
    corpus = Corpus.load(corpus_path)
    tr = Trainer(cfg, corpus, out_dir="runs/bench")
    tr.model.train()
    for _ in range(1):  # warmup
        tr.run(1)
    t0 = time.time()
    tr.run(steps)
    dt = (time.time() - t0) / steps
    print(f"{os.path.basename(cfg_path):12s} batch={batch:3d} seq={cfg.train.seq_len} "
          f"→ {dt:6.2f} s/step  ({dt*1000/(batch*cfg.train.seq_len):.1f} ms/token)")


if __name__ == "__main__":
    torch.set_num_threads(max(1, os.cpu_count() or 2))
    c = sys.argv[1] if len(sys.argv) > 1 else "data/corpus.pt"
    for p in ["configs/micro.json", "configs/lite.json", "configs/base.json"]:
        for b in [2, 4, 8]:
            bench(p, c, b, steps=3)
