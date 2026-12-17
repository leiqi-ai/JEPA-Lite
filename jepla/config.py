"""配置：纯 JSON，不依赖 yaml，方便在无网/纯净 Python 上跑。"""
from __future__ import annotations

import json
import os
from dataclasses import dataclass, field, asdict


@dataclass
class ModelConfig:
    vocab_size: int = 8192
    d_model: int = 320          # 上下文/目标编码器宽度
    enc_depth: int = 6          # 编码器层数
    n_head: int = 8
    d_pred: int = 320           # 预测器宽度（I-JEPA 里是"窄"ViT）
    pred_depth: int = 2
    d_z: int = 256              # 投影头维度（正则项作用空间）
    dec_d: int = 192            # 输出解码器宽度
    dec_depth: int = 3
    max_len: int = 512
    dropout: float = 0.0


@dataclass
class TrainConfig:
    seq_len: int = 256
    batch_size: int = 8
    lr: float = 6e-4
    min_lr: float = 6e-5
    warmup: int = 40
    steps: int = 400
    weight_decay: float = 0.05
    grad_clip: float = 1.0
    ema: float = 0.996
    lambda_d: float = 0.03      # ∑ 需求正则（SIGReg）
    lambda_s: float = 0.01      # ∑ 供给正则（SADL）
    lambda_ce: float = 0.5      # 输出解码器（readout）权重
    num_targets: int = 4
    target_scale: tuple = (0.15, 0.20)
    context_scale: tuple = (0.85, 1.0)
    reg_max_samples: int = 256  # 正则项/供需统计的最大样本数（控制 CPU 开销）
    device: str = "auto"
    seed: int = 1337
    log_every: int = 10
    save_every: int = 200
    grad_accum: int = 1


@dataclass
class Config:
    name: str = "lite"
    model: ModelConfig = field(default_factory=ModelConfig)
    train: TrainConfig = field(default_factory=TrainConfig)

    @staticmethod
    def load(path: str) -> "Config":
        with open(path, "r", encoding="utf-8") as f:
            raw = json.load(f)
        model = ModelConfig(**{k: v for k, v in raw.get("model", {}).items()
                               if k in ModelConfig.__dataclass_fields__})
        train_raw = raw.get("train", {})
        for k in ("target_scale", "context_scale"):
            if k in train_raw:
                train_raw[k] = tuple(train_raw[k])
        train = TrainConfig(**{k: v for k, v in train_raw.items()
                               if k in TrainConfig.__dataclass_fields__})
        return Config(name=raw.get("name", os.path.basename(path).split(".")[0]),
                      model=model, train=train)

    def save(self, path: str):
        os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
        with open(path, "w", encoding="utf-8") as f:
            json.dump(asdict(self), f, ensure_ascii=False, indent=2)

    def resolve_device(self) -> str:
        import torch
        d = self.train.device
        if d and d != "auto":
            return d
        if torch.cuda.is_available():
            return "cuda"
        return "cpu"
