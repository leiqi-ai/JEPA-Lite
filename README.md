# JEPA-Lite · 轻量文本联合嵌入预测架构

> 一台普通笔记本、纯 CPU、27 分钟，从零训出 14.59 M 参数的 JEPA 文本世界模型。
> 能编码、能续写、能检索打分，还能用强化学习投料。

**Apache-2.0** ｜ **Python 3.10+** ｜ **CPU only** ｜ **14.59 M trainable / 23.46 M total**

作者：雷麒（华友雷麒）　架构依据：LeCun 的 JEPA 蓝图 / I-JEPA / LeJEPA（SIGReg）/ SADL（孙俊涵等，arXiv:2611.21596）

```
可训练参数 14.59 M（含 EMA 目标编码器总计 23.46 M）
输入：文本 → 潜空间表示（可检索、可打分）
输出：潜变量 → 文字续写（交叉注意力读出层）
投料：读文件 → 增量训练 + 奖励加权强化学习（RWR）
```

English: JEPA-Lite is a from-scratch, CPU-trainable text implementation of the Joint-Embedding Predictive Architecture. It pairs an I-JEPA-style context/target encoder with a narrow predictor, and keeps representations alive from **both sides**: a demand-side SIGReg (LeJEPA) and a supply-side SADL geometric constraint. A small cross-attention readout turns latents into text. ~15M trainable parameters, no GPU required.

---

## 一、它到底是什么，不是什么

**是**：一个按公开论文实现、结构和损失函数都能对上公式的 JEPA 小模型。它学的是"给定上下文，预测被遮住/未来片段在潜空间里的表示"，而不是逐字背诵。

**不是**：一个能和你闲聊的通用大模型。14.6 M 参数 + 1.6 万 token 语料，只能做到"学到中文句式骨架 + 领域词汇 + 能打分 + 能检索"。想要问答能力，请先投料，再放大到 `configs/base.json` 并提高训练步数。

三条能力对应三份代码：

| 能力 | 实现 | 入口 |
|---|---|---|
| 输入（编码成向量 / 打分） | `jepla/generate.py: encode_text / text_vector / jepa_energy` | `jepla chat` |
| 输出（生成文字） | `jepla/model.py: LatentDecoder` | `jepla chat` |
| 强化学习投料 | `jepla/feed.py: feed / rwr_step` | `jepla feed` |

---

## 二、两条上手路径

> 每个命令的参数、默认值、输出含义、常见坑，都写在 **[`docs/使用手册.md`](docs/使用手册.md)**；公式与论文的逐条对照在 **[`docs/ARCHITECTURE.md`](docs/ARCHITECTURE.md)**。

### 路径 A：只想直接用（不训练，约 1 分钟）

去 Releases 下载 `jepa-lite-v1.0.zip`，解压后：

```bash
pip install torch safetensors
git clone <本仓库>
cd JEPA-Lite
python -m jepla.chat --ckpt release/jepa-lite-v1.0 --prompt "联合嵌入预测架构"
```

`--ckpt` 既接受发布包目录（`config.json` + `model.safetensors`），也接受训练存档 `last.pt`。

### 路径 B：从零训练（CPU，约 27 分钟）

```bash
# 0) 环境（Windows 用 setup_env.ps1，其他平台见 docs/使用手册.md 第 2 节）
python -m venv .venv
.venv\Scripts\python.exe -m pip install -r requirements.txt

# 1) 建语料与词表（默认吃 data\seed_corpus.txt + README + docs）
python -X utf8 -m jepla build

# 2) 自监督预训练（lite：14.59 M 可训练参数，300 步 ≈ 17 分钟）
python -X utf8 -m jepla train --config configs/lite.json --steps 300

# 2b) 单独训输出头（约 300 步 ≈ 10 分钟，可反复跑）
python -X utf8 -m jepla train --config configs/readout.json --steps 300 --stage readout --resume

# 3) 对话 / 续写 / 检索
python -X utf8 -m jepla chat

# 4) 投料（带强化学习）
python -X utf8 -m jepla feed --paths D:\我的资料 --rounds 2 --ssl-steps 60 --rl-steps 30
```

也可以双击 `训练.bat`、`对话.bat`、`投料.bat`（Windows 便捷脚本）。装成包之后 `jepla train ...` 等价于 `python -m jepla train ...`。

---

## 三、配置档位（参数量 / 本机速度）

| 配置 | d_model × 层数 | 可训练参数 | 含 EMA 总参数 | 本机单步耗时（batch 8） |
|---|---|---|---|---|
| `configs/micro.json` | 192 × 4 | 4.26 M | 6.53 M | ≈ 1.2 s（seq 192） |
| `configs/lite.json`（默认） | 320 × 6 | **14.59 M** | **23.46 M** | ≈ 3.2–3.8 s（seq 256） |
| `configs/base.json` | 384 × 8 | 30.06 M | 47.60 M | ≈ 12.8 s（seq 320） |

查看任意配置的精确参数量：

```bash
python -X utf8 -m jepla params --config configs/lite.json
```

```
encoder                           8.87 M
target_encoder(EMA, frozen)       8.87 M
predictor                         2.84 M
projector                         0.15 M
decoder                           2.73 M
trainable_total                  14.59 M
all_total                        23.46 M
```

---

## 四、模型结构

```
tokens ──► 目标编码器(EMA, 冻结) ──► s_y ┐
tokens+掩码 ──► 上下文编码器 ──► H ──► 投影头 ──► Z ──► SIGReg（需求侧）
                            └──► 预测器 ◄── 目标位置 ──► ŝ_y  ⇄ 平滑L1(s_y)
                                     └──► SADL 供需约束（供给侧，直接约束 H）
潜变量 H ──► 读出层(因果+交叉注意力) ──► 文字
```

要点：

- **掩码**：4 个连续目标片段，每段占全长 15%~20%；上下文取补集里 85%~100% 的连续窗（I-JEPA 的文本化）；
- **EMA**：`m=0.996`，每步 `θ̄ ← mθ̄ + (1−m)θ`；
- **需求正则**：SIGReg（各向同性高斯），`λ_D=0.03`；
- **供给正则**：SADL 的 `S=[log(q+ε)−log(k+ε)]₊²`，`λ_S=0.01`，只在供给不足时产生梯度；
- **读出层**：`dec_d=192`、3 层，与词嵌入共享权重；训练时潜变量不回传梯度（不破坏 JEPA 目标）。

两侧同时约束是本项目与常见"只在需求侧防塌缩"做法的差别：SIGReg 让潜空间铺满、别挤成一团；SADL 保证编码器**真的能供给**出这么多可用方向，而不是被正则硬撑。

---

## 五、评测（口径固定，可复现）

语料 4 篇 / **16,548 tokens** / 字符表 **1,098**；权重训练 299 步（预训练 300 步中的最后存档）+ 读出层 300 步。

| 指标 | 值 | 含义 |
|---|---|---|
| 编码器有效秩 / 维度 | **117.04 / 320** | 秩接近 1 即塌缩；这个数说明表征是撑开的 |
| `F_exc`（激发） | 0.6875 | SADL 供给能力，越接近 1 越好 |
| `F_tr`（传输） | 0.5147 | 方向传输效率 |
| 潜空间预测误差 | 0.2425 | JEPA 主任务（平滑 L1） |
| 读出层 CE | 1.5136 | 字符级交叉熵 |
| 读出层 PPL | 4.54 | 字符级困惑度 |

复现：`python -X utf8 -m jepla eval --config configs/lite.json`（原始输出见 `docs/最终指标.txt`，训练曲线与生成样例见 `docs/实验结果.md`）。

**这不等于通用语言能力**。字符级 PPL 4.54 只说明"在 1.6 万 token 的自有语料上，下一个字符猜得比较准"；它不适用任何公开 benchmark，也不应被拿来和其他模型横比。

---

## 六、命令详解

### build —— 建语料

```bash
python -X utf8 -m jepla build --paths D:\资料1 D:\资料2 --vocab 3000
```

支持 `.txt .md .csv .jsonl .py .html .log`，装了 `python-docx` / `pypdf` 后也支持 `.docx` / `.pdf`。文本按内容 MD5 去重；字符级词表取最高频字符（中文友好、参数省）。`--vocab` 必须 ≤ 配置里的 `model.vocab_size`（lite 4096 / micro 2048 / base 8192）。

### train —— 训练

```bash
python -X utf8 -m jepla train --config configs/lite.json --steps 400 --batch 8 --resume
```

`--stage ssl|readout|both` 分别对应"只训表征 / 只训输出头 / 一起训"。日志写 `checkpoints\<name>\log.jsonl`，检查点 `last.pt`。

### feed —— 投料（含强化学习）

```bash
python -X utf8 -m jepla feed --paths D:\新资料 --rounds 2 --ssl-steps 60 --rl-steps 30 --feedback D:\评分.jsonl
```

一轮投料 = 摄取 → 自监督复习 → 采样续写 → 算奖励 → RWR 更新 → 存 `feed_r{n}.pt`。
`--feedback` 传人工评分（每行 `{"response":"...","score":0.8}`），权重 0.5。

### eval —— 评估

```bash
python -X utf8 -m jepla eval --config configs/lite.json
```

给出有效秩、`F_exc`、`F_tr`、潜空间预测误差、读出层困惑度。**有效秩**是判断塌缩的关键：接近 1 就是塌了。

### chat —— 输入 / 输出

```
你 > 联合嵌入预测架构
[续写] 的表征的片段，这不是不会到动。奖励可以学习、一个小相似……
[检索 0.310] Sun Junhan et al. (SADL, arXiv:2611.21596) 联合嵌入预测架构是……
[JEPA 能量] 0.5134（越低表示潜空间预测越自洽）
/retrieve 关键词        /energy 上下文 || 候选        /help  /exit
```

`--prompt "..."` 单次生成；采样参数默认 `--temperature 0.55 --top-k 10 --repetition-penalty 1.4`（发布档推荐值，压低复读）。

---

## 七、目录结构

```
JEPA-Lite/
├─ jepla/                   # 源码（pip install -e . 后即 jepla 命令）
│  ├─ model.py              # 编码器 / EMA 目标编码器 / 窄预测器 / 投影头 / 读出层
│  ├─ losses.py             # 平滑L1、SIGReg、F_exc、F_tr、SADL 供需损失
│  ├─ masks.py              # I-JEPA 多目标片段掩码
│  ├─ data.py / tokenizer.py
│  ├─ train.py              # 训练循环（EMA、余弦退火、梯度裁剪、梯度净化）
│  ├─ feed.py               # 投料 + 奖励加权强化学习
│  ├─ generate.py           # 编码 / 生成 / 对数概率 / JEPA 能量
│  ├─ eval.py / chat.py     # 指标、交互界面
│  ├─ release_io.py         # 发布包（safetensors）读写
│  └─ cli.py / __main__.py
├─ configs/                 # micro / lite / base / readout
├─ data/                    # 种子语料、示例投料、corpus.pt、tokenizer.json、index.pt
├─ checkpoints/lite/        # 训练产物（不入库，见 .gitignore）
├─ release/jepa-lite-v1.0/  # 发布权重包：model.safetensors + config.json + tokenizer.json + SHA256SUMS.txt
├─ docs/
│  ├─ 使用手册.md            # 15 节全命令详解
│  ├─ ARCHITECTURE.md       # 公式与代码逐条对照
│  ├─ 实验结果.md            # 损失曲线、指标、生成样例
│  ├─ 最终指标.txt           # eval 原始输出（口径来源）
│  ├─ 开源清单.md            # 发布步骤 + 公告文案
│  └─ 发布操作手册.md         # 逐屏点击的发布流程（GitHub / HF / Gitee）
├─ tools/                   # bench.py / export_release.py / verify_release.py
├─ MODEL_CARD.md / LICENSE / NOTICE / CITATION.cff
├─ CONTRIBUTING.md / CODE_OF_CONDUCT.md / SECURITY.md / CHANGELOG.md
└─ pyproject.toml / requirements.txt / setup_env.ps1 / *.bat
```

---

## 八、已知边界（不吹牛）

1. **语料量决定上限**。1.6 万 token 只够学到"域内词汇 + 中文句式骨架"，长句语义会失稳、偶有复读。真实可用要投 10 MB 以上纯文本，并把 `steps` 提到 5000+。
2. **CPU 训练慢**。i5-7200U 上 lite 约 3.2–3.8 s/步（batch 8, seq 256）；想快换 `micro` 或换机器。老独显（如 940MX，sm_50）新版 PyTorch 不再优化，默认走 CPU。
3. **JEPA 不是聊天模型**。强项是表征、检索、能量打分；"输出"靠 2.7 M 的读出层，别和 7B 指令模型比对话。
4. **孙俊涵 2026-12-13 宣称的"攻克 JEPA"截至本项目发布没有公开论文与代码**，本项目只采用其已发表可查的 SADL（arXiv:2611.21596）与 INTACT 思路；推断部分在 `docs/ARCHITECTURE.md` 逐条标注，不冒充原作。
5. **记忆泄露风险**。语料含作者自述文本，模型可能原样吐出训练语料片段；不要喂入私密内容后再公开发布权重。

更完整的局限、偏差与适用/不适用场景见 [`MODEL_CARD.md`](MODEL_CARD.md)。

---

## 九、许可与引用

代码与权重均为 **Apache License 2.0**（含专利授权）。第三方论文与软件的致谢见 [`NOTICE`](NOTICE)。

```bibtex
@software{jepla2026,
  title  = {JEPA-Lite: A 14.6M-Parameter Text JEPA with Dual-Side Anti-Collapse Regularization},
  author = {雷麒 (Lei Qi)},
  year   = {2026},
  version= {1.0.0},
  license= {Apache-2.0},
  url    = {https://github.com/leiqi-ai/JEPA-Lite}
}
```

架构来源（请一并引用）：

- Assran et al., *I-JEPA*, CVPR 2023, arXiv:2301.08243
- Balestriero & LeCun, *LeJEPA*（SIGReg 正则）
- Sun Junhan et al., *SADL*, arXiv:2611.21596 (2026-11)
- Y. LeCun, *A Path Towards Autonomous Machine Intelligence*, 2022

欢迎 issue / PR，先读 [`CONTRIBUTING.md`](CONTRIBUTING.md)；安全问题见 [`SECURITY.md`](SECURITY.md)。
