"""发布包（safetensors 目录）的读写。

发布目录结构：
    jepa-lite-v1.0/
      config.json          # 结构 + 训练信息 + 参数量
      model.safetensors    # 权重（共享权重已去重）
      tokenizer.json       # 字符表
      SHA256SUMS.txt
"""
from __future__ import annotations

import json
import os

import torch

from .config import Config, ModelConfig
from .model import TextJEPA
from .tokenizer import CharTokenizer


def load_release(path: str, device: str = "cpu"):
    """读取发布目录，返回 (model, tokenizer, meta)。"""
    with open(os.path.join(path, "config.json"), "r", encoding="utf-8") as f:
        meta = json.load(f)
    mc = ModelConfig(**{k: v for k, v in meta["model"].items()
                        if k in ModelConfig.__dataclass_fields__})
    model = TextJEPA(mc)
    weights = os.path.join(path, "model.safetensors")
    if os.path.exists(weights):
        from safetensors.torch import load_file
        state = load_file(weights, device="cpu")
        missing, unexpected = model.load_state_dict(state, strict=False)
        # 共享权重在 safetensors 里被去掉了一份，这里属于预期缺失
        expected_missing = set(meta.get("tied_weights", []))
        real_missing = [m for m in missing if m not in expected_missing]
        if real_missing or unexpected:
            raise RuntimeError(f"权重不匹配：缺失 {real_missing[:5]}，多余 {unexpected[:5]}")
    model.to(device).eval()
    tok = CharTokenizer.load(os.path.join(path, "tokenizer.json"))
    return model, tok, meta


def release_cfg(meta: dict) -> Config:
    mc = ModelConfig(**{k: v for k, v in meta["model"].items()
                        if k in ModelConfig.__dataclass_fields__})
    cfg = Config(name=meta.get("name", "lite"), model=mc)
    return cfg
