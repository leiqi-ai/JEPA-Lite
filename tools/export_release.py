"""导出可发布的权重包（safetensors + config.json + tokenizer.json + 校验和）。

用法：
    .venv\\Scripts\\python.exe -X utf8 tools\\export_release.py --ckpt checkpoints\\lite\\last.pt --out release\\jepa-lite-v1.0
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import torch                      # noqa: E402
from safetensors.torch import save_file  # noqa: E402

from jepla import __version__     # noqa: E402
from jepla.config import Config   # noqa: E402
from jepla.model import TextJEPA  # noqa: E402


def sha256(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", default="checkpoints/lite/last.pt")
    ap.add_argument("--out", default="release/jepa-lite-v1.0")
    ap.add_argument("--tokenizer", default="data/tokenizer.json")
    args = ap.parse_args()

    os.makedirs(args.out, exist_ok=True)
    blob = torch.load(args.ckpt, map_location="cpu", weights_only=False)
    cfg: Config = blob["config"]
    # 共享权重的张量（读出层输出头与词嵌入共用）必须去掉一份，否则 safetensors 拒绝保存
    tied = ["decoder.head.weight"]
    state = {k: v.contiguous() for k, v in blob["model"].items() if k not in tied}

    # 参数量核算
    model = TextJEPA(cfg.model)
    stats = model.n_params()
    del model

    # 1) 权重
    wpath = os.path.join(args.out, "model.safetensors")
    save_file(state, wpath)

    # 2) 配置（HF 风格的自描述 JSON）
    config = {
        "architectures": ["TextJEPA"],
        "model_type": "jepa-lite",
        "name": cfg.name,
        "version": __version__,
        "license": "Apache-2.0",
        "author": "雷麒（华友雷麒）",
        "trained_steps": blob.get("step"),
        "model": cfg.model.__dict__,
        "params": stats,
        "tokenizer": "tokenizer.json",
        "tied_weights": tied,
        "notes": "文本版 JEPA：上下文/目标双编码器 + 窄预测器 + SIGReg 需求正则 + SADL 供需约束 + 读出层",
    }
    with open(os.path.join(args.out, "config.json"), "w", encoding="utf-8") as f:
        json.dump(config, f, ensure_ascii=False, indent=2)

    # 3) 词表
    if os.path.exists(args.tokenizer):
        shutil.copyfile(args.tokenizer, os.path.join(args.out, "tokenizer.json"))

    # 4) 校验和
    lines = []
    for name in sorted(os.listdir(args.out)):
        p = os.path.join(args.out, name)
        if os.path.isfile(p) and name != "SHA256SUMS.txt":
            lines.append(f"{sha256(p)}  {name}")
    with open(os.path.join(args.out, "SHA256SUMS.txt"), "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")

    total = sum(os.path.getsize(os.path.join(args.out, n))
                for n in os.listdir(args.out) if os.path.isfile(os.path.join(args.out, n)))
    print(f"已导出到 {args.out}")
    print(f"  可训练参数 {stats['trainable_total']/1e6:.2f} M ｜ 含 EMA {stats['all_total']/1e6:.2f} M")
    print(f"  包体积 {total/1048576:.1f} MB")
    for ln in lines:
        print("  " + ln[:16] + "…  " + ln.split("  ")[-1])


if __name__ == "__main__":
    main()
