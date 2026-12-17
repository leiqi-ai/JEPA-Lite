---
license: apache-2.0
language:
  - zh
tags:
  - jepa
  - joint-embedding-predictive-architecture
  - self-supervised-learning
  - pytorch
  - small-language-model
  - cpu
library_name: jepla
pipeline_tag: feature-extraction
---

# JEPA-Lite V1.0（权重包）

文本版联合嵌入预测架构（JEPA）的发布权重：**14.59 M 可训练参数**（含 EMA 目标编码器 23.46 M），fp32，纯 CPU 可推理。

- 代码与文档：[`JEPA-Lite` 主仓库](https://github.com/leiqi-ai/JEPA-Lite)
- 完整模型卡（指标口径、局限、适用场景）：[`MODEL_CARD.md`](https://github.com/leiqi-ai/JEPA-Lite/blob/main/MODEL_CARD.md)
- 作者：雷麒（华友雷麒）　许可：Apache-2.0

## 文件

| 文件 | 说明 |
|---|---|
| `model.safetensors` | 权重（89.5 MB，fp32，纯张量、不含可执行代码） |
| `config.json` | 结构配置 + 训练信息 + 参数量 + `tied_weights` |
| `tokenizer.json` | 字符表（1,098 个字符，按训练时顺序，**不可重排**） |
| `SHA256SUMS.txt` | 完整性校验 |

校验：

```bash
sha256sum -c SHA256SUMS.txt
```

## 用法

```bash
pip install torch safetensors
git clone https://github.com/leiqi-ai/JEPA-Lite
cd JEPA-Lite
```

**命令行**（`--ckpt` 直接指向本目录）：

```bash
python -X utf8 -m jepla.chat --ckpt path/to/jepa-lite-v1.0 --prompt "联合嵌入预测架构"
```

**Python**：

```python
from jepla.release_io import load_release
from jepla.generate import generate_ids, text_vector, jepa_energy

model, tok, meta = load_release("path/to/jepa-lite-v1.0")

# 输出：续写
out = generate_ids(model, tok, [tok.encode("世界模型")],
                   max_new=48, temperature=0.55, top_k=10, repetition_penalty=1.4)[0]
print(out)

# 输入：编码成向量（320 维，可用于检索 / 聚类）
v = text_vector(model, tok, "联合嵌入预测架构")

# 打分：JEPA 能量（越低越自洽）
print(jepa_energy(model, tok, "联合嵌入预测架构", out))
```

**只想要张量**（不装 `jepla`）：

```python
from safetensors.torch import load_file
state = load_file("model.safetensors")
# 注意：decoder.head.weight 与 tok.weight 共享，safetensors 中只存了一份
```

推荐采样参数：`temperature=0.55, top_k=10, repetition_penalty=1.4`。

## 训练与指标

| 项 | 值 |
|---|---|
| 训练数据 | 4 篇自有文本，16,548 tokens，字符表 1,098 |
| 预训练 | 300 步，batch 8 × 256，lr 6e-4，EMA 0.996（i5-7200U 上 ≈17 min） |
| 读出层 | 300 步，lr 8e-4（≈10 min） |
| 有效秩 / 维度 | **117.04 / 320** |
| F_exc / F_tr | 0.6875 / 0.5147 |
| 潜空间预测误差 | 0.2425 |
| 读出层 CE / PPL | 1.5136 / **4.54** |

指标在同一份 1.6 万 token 语料上采样（无独立验证集），只反映拟合程度，不可与其他模型横向比较。

## 生成样例（原样）

```
提示：联合嵌入预测架构
续写：的表征的片段，这不是不会到动。奖励可以学习、一个小相似。如果续写重建模型只看必须保证和整体在内
```

局部语义在线，句法破碎、偶有复读——14.6 M 参数 + 1.6 万 token 的合理表现。

## 不适用

通用对话、问答、事实性内容、高风险决策、隐私数据处理、多语言与长文（上限 512 字符）。详见主仓库 `MODEL_CARD.md` 第 8 节。

## 引用

```bibtex
@software{jepla2026,
  title  = {JEPA-Lite: A 14.6M-Parameter Text JEPA with Dual-Side Anti-Collapse Regularization},
  author = {雷麒 (Lei Qi)},
  year   = {2026},
  version= {1.0.0},
  license= {Apache-2.0}
}
```

架构来源：I-JEPA（arXiv:2301.08243）、LeJEPA / SIGReg（Balestriero & LeCun）、SADL（Sun Junhan et al., arXiv:2611.21596）、LeCun 2022 世界模型蓝图。详见 `NOTICE`。
