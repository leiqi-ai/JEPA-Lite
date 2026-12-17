# 架构说明：JEPA-Lite 是怎么搭起来的

本文件把代码里的每一块，对应到公开论文里的具体公式或设计，方便你核对"没有乱编"。

## 1. 整体结构（JEPA 三元组）

```
                 ┌──────────────┐
   tokens ──────►│ 编码器 E(θ)  │──► H（上下文潜变量，可见部分）
                 └──────────────┘
                        │
                        ▼
                 ┌──────────────┐
  目标位置 ─────►│ 预测器 P(φ)  │──► ŝ_y（目标位置潜变量预测）
                 └──────────────┘
                        │  L2 / 平滑 L1
                        ▼
                 ┌──────────────┐
   tokens ──────►│目标编码器 Ē(θ̄)│──► s_y（EMA，无梯度）
                 └──────────────┘
```

对应 LeCun 2022 年蓝图中的 JEPA，以及 I-JEPA（arXiv:2301.08243）的三件套：

| 组件 | 代码位置 | 论文依据 |
|---|---|---|
| 上下文编码器 | `TextEncoder` | I-JEPA 的 x-encoder（ViT） |
| 目标编码器（EMA） | `TextJEPA.target_encoder` | I-JEPA 的 y-encoder，θ̄ ← mθ̄ + (1-m)θ |
| 窄预测器 | `Predictor` | I-JEPA predictor：共享 mask token + 位置嵌入 |
| 投影头 | `Projector` | I-JEPA / V-JEPA 的 BN 投影头 |
| 多块掩码 | `masks.sample_span_mask` | I-JEPA：4 个目标块 scale∈(0.15,0.2)，上下文 scale∈(0.85,1.0) 并挖去重叠 |

文本化改动：图像块 → 连续 span，"长宽比 0.75~1.5" 在 1 维上无意义，改为按字符长度采样。

## 2. 防塌缩：需求 + 供给（这是本项目相对 I-JEPA 的主要改动）

I-JEPA 只靠"不对称结构（EMA 目标编码器 + 窄预测器）"防塌缩。SADL（Sun Junhan 等，
arXiv:2611.21596，2026-11）指出这不够：BN 投影头会把"批次共享分量"从 Z 里抹掉，
于是任何作用在 Z 上的正则都看不到编码器内部的退化。

代码实现（`jepla/losses.py`）：

| 量 | 公式 | 代码 |
|---|---|---|
| 能量尺度 | `e_U = max(‖U‖²_F/(N d_U), ε)` | `excitation` |
| 激发能力 | `F_exc(U)=logdet(I+γΣ_U/e_U)/(m_U log(1+γ d_U/m_U))` | `excitation` |
| 传递能力 | `F_tr(H,Z)=mean_i log(1+γ s_i²)/log(1+γ)`，`s_i` 为白化互协方差奇异值 | `transmission` |
| 正则满足度 | `F_reg(Z)=clip(1−D(Z)/D(0),0,1)` | `sadl_supply_loss` |
| 需求 | `q=√(q_reg·q_exc)`（detach） | 同上 |
| 供给 | `k=min(k_exc,k_tr)` | 同上 |
| 供需损失 | `S=[log(q+ε)−log(k+ε)]₊²` | 同上 |
| 总损失 | `L = L_task + λ_D·D(Z) + λ_S·S` | `train.ssl_step` |

`D(Z)` 选用 SIGReg（LeJEPA / Balestriero & LeCun 2025）：随机单位方向投影后，
用经验特征函数逼近 N(0,1) 的特征函数：

$$\mathcal{D}_{\text{SIG}}(Z)=\left\langle\left|\hat\varphi_Z(\omega)-e^{-\|\omega\|^2/2}\right|^2\right\rangle_\omega$$

默认 `λ_D=0.03, λ_S=0.01`，与 SADL 论文附录 F.1 的默认值一致。

## 3. 关于"孙俊涵 2026-12-13 宣称攻克 JEPA"

截至本项目编写时（2026-12-17），该宣称尚未附带公开论文与代码（多维报道确认"尚未见公开论文及代码"）。
因此本实现**只采用他已正式公开的两项工作**：

1. **SADL**（2026-11-16，arXiv:2611.21596）—— 供需几何约束，见上一节，是代码里有实际公式的部分；
2. **INTACT**（视觉-动作世界模型，规划耗时 4.8ms）—— 其"用 JEPA 潜空间做快速规划、不做像素重建"的思路，
   体现在本项目的"输出=潜空间预测 + 检索 + 能量打分"三条路径上。

对于"推测架构"，这里采取的是可验证的推断，而不是照抄新闻：
- 若他要解决的是"多模态 + 塌缩"，那么最可能的形态是 `SADL（编码器侧供给约束）+ SIGReg（端侧需求正则）+ EMA 目标编码器`，
  即需求/供给两侧同时被约束；
- 本项目的 `Projector + SADL + SIGReg` 正是这一组合的最小可运行版本，并且可以在文本模态上复现其核心论断
  （有效秩显著高于无 SADL 的基线，见 `jepla/eval.py` 的 `encoder_effective_rank`）。

## 4. 输出功能为什么需要额外的解码器

JEPA 本体不生成原始信号（这是它与生成式模型的本质差别）。要做到"输出"，必须有一个 readout：
`LatentDecoder`（因果自注意力 + 对编码器潜变量的交叉注意力），把潜变量翻译成 token。
它在训练中与 JEPA 共享同一个编码器，但梯度不回传到潜变量（`torch.no_grad()` 取 memory），
因此不会破坏 JEPA 的表征目标——这一点与 V-JEPA 2 里"冻结编码器 + 轻量 action head"的做法同构。

## 5. 强化学习投料

见 `jepla/feed.py`。核心是 RWR（reward-weighted regression）：

$$\mathcal{L}_{RL}=-\mathbb{E}\left[w_i\log\pi_\theta(y_i\mid x_i)\right],\quad w_i=\text{softmax}\left(\frac{A_i}{\tau}\right)\cdot N$$

奖励：`r = 0.45·r_sem + 0.35·r_pred + 0.20·r_lex (+0.5·r_user)`，
其中 `r_sem` 用 EMA 目标编码器算生成续写与真实续写的潜空间余弦相似度，
`r_pred` 用 JEPA 预测器的能量（越低越好），`r_lex` 是字级 2-gram 精确率。
