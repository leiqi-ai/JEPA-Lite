## JEPA-Lite v1.0.0

一个能在普通笔记本上从零训出来的文本 JEPA：**14.59 M 可训练参数**，纯 CPU，27 分钟一遍。

### 这是什么

按 LeCun 的 JEPA 蓝图、I-JEPA 的掩码与 EMA 双塔、LeJEPA 的 SIGReg、SADL 的供需几何约束（Sun Junhan et al., arXiv:2611.21596）实现的中文文本版联合嵌入预测架构。预测发生在 320 维潜空间里，不在字面上。

### 和常见做法不同的地方

防塌缩同时从两侧下手：

- **需求侧 SIGReg**（λ_D=0.03）把特征分布拉向各向同性高斯，让空间铺得开；
- **供给侧 SADL**（λ_S=0.01）直接度量"编码器真能供给多少可用方向"，只在供给不足时给梯度。

实测有效秩 **117.04 / 320**，没有塌缩。

### 三个能力

| 能力 | 说明 |
|---|---|
| 输入 | 文本 → 320 维向量，可检索、可算 JEPA 能量 |
| 输出 | 潜变量 → 文字（交叉注意力读出层，CE 1.51 / 字符级 PPL 4.54） |
| 投料 | 读你的文件 → 增量自监督 + 奖励加权强化学习（RWR），带 MD5 去重账本 |

### 诚实的部分

1.6 万 token 语料训出来的 14.6 M 模型，续写会句法破碎、偶有复读，**它不是聊天模型**。没有独立验证集，指标只反映拟合程度。这些限制写在 `MODEL_CARD.md` 第 5、8、9 节，没有藏。

### 上手

```bash
pip install torch safetensors
git clone <本仓库地址>
cd JEPA-Lite
# 下载下方 jepa-lite-v1.0.zip，解压到 release/jepa-lite-v1.0/
python -X utf8 -m jepla.chat --ckpt release/jepa-lite-v1.0 --prompt "联合嵌入预测架构"
```

### 文件与校验

| 文件 | 说明 |
|---|---|
| `jepa-lite-v1.0.zip` | 权重包 82.5 MB，解压含 `model.safetensors`（89.5 MB）、`config.json`、`tokenizer.json`、`SHA256SUMS.txt`、`LICENSE`、`NOTICE` |
| 校验 | `Get-FileHash release\jepa-lite-v1.0\model.safetensors -Algorithm SHA256` → `A9904DE937CBA6A0D2177B93285C3C717A7CB0C7239E5DE9825DB035E98CAA31` |

### 许可

Apache-2.0，代码与权重同许可，含专利授权，可商用。

开发期踩过的 10 个真实缺陷（`slogdet` 出 inf 变 NaN、检索余弦饱和到 1.000、复读、词表越界……）都记在 `CHANGELOG.md` 里，欢迎对号入座。
