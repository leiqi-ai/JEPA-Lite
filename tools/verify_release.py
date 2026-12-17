"""发布包自检：权重逐元素一致 + 同样输入生成同样文本。

用法：.venv\\Scripts\\python.exe -X utf8 tools\\verify_release.py --ckpt checkpoints\\lite\\last.pt --release release\\jepa-lite-v1.0
"""
from __future__ import annotations

import argparse
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import torch                                  # noqa: E402
from jepla.config import Config                # noqa: E402
from jepla.generate import generate_ids        # noqa: E402
from jepla.model import TextJEPA               # noqa: E402
from jepla.release_io import load_release      # noqa: E402
from jepla.tokenizer import CharTokenizer      # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", default="checkpoints/lite/last.pt")
    ap.add_argument("--release", default="release/jepa-lite-v1.0")
    ap.add_argument("--prompt", default="联合嵌入预测架构")
    args = ap.parse_args()

    blob = torch.load(args.ckpt, map_location="cpu", weights_only=False)
    cfg: Config = blob["config"]
    m1 = TextJEPA(cfg.model).eval()
    m1.load_state_dict(blob["model"])
    tok1 = CharTokenizer.load("data/tokenizer.json")

    m2, tok2, meta = load_release(args.release)

    # 1) 权重比对
    worst = 0.0
    for k, v in m1.state_dict().items():
        d = (v - m2.state_dict()[k]).abs().max().item()
        worst = max(worst, d)
    print(f"权重最大逐元素差：{worst:.3e}  -> {'一致' if worst == 0 else '不一致'}")

    # 2) 生成比对（贪心，确定性）
    ids = tok1.encode(args.prompt)
    a = generate_ids(m1, tok1, [ids], max_new=24, temperature=0.0, top_k=0)[0]
    b = generate_ids(m2, tok2, [ids], max_new=24, temperature=0.0, top_k=0)[0]
    ta, tb = a, b
    print("ckpt   :", ta)
    print("release:", tb)
    print("生成一致：", ta == tb)
    print("词表一致：", len(tok1) == len(tok2))
    print("发布元信息：step", meta.get("trained_steps"), "| 参数",
          meta["params"]["trainable_total"], "| 许可", meta.get("license"))


if __name__ == "__main__":
    main()
