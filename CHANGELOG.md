# 变更日志

格式参考 Keep a Changelog，版本号遵循语义化版本（主版本.次版本.修订号）。

## [Unreleased]

（暂无）

## [1.0.0] — 2026-12-17

首个公开版本。代码、配置、权重与文档一次性开源。

### 新增

- **模型**：文本版 JEPA 三件套——上下文编码器（6 层 / d=320 / 8 头 / RoPE）、EMA 目标编码器（m=0.996）、窄预测器（2 层），外加 BN 投影头与交叉注意力读出层；可训练 14.59 M，含 EMA 23.46 M。
- **防塌缩双约束**：需求侧 SIGReg（λ_D=0.03，LeJEPA）+ 供给侧 SADL 供需几何损失（λ_S=0.01，arXiv:2611.21596）。
- **掩码**：I-JEPA 式多目标片段掩码，4 段、每段 15%~20%，上下文取剩余 85%~100%。
- **CLI 六个子命令**：`build`（建语料 / 词表）、`train`（ssl / readout / both 三阶段）、`feed`（投料 + 强化学习）、`eval`（六项指标）、`params`（参数量）、`chat`（交互续写 / 检索 / 打分），另有 `index` 建检索索引。
- **投料管线**：文档摄取（MD5 去重账本）→ 自监督复习 → 采样续写 → 奖励合成（r_sem 0.45 / r_pred 0.35 / r_lex 0.20 / r_user 0.50）→ RWR 更新，支持人工评分文件回灌。
- **三档配置**：`micro` 4.26 M / 1.2 s 每步，`lite` 14.59 M / 3.2–3.8 s，`base` 30.06 M / 12.8 s（i5-7200U，batch 8）。
- **发布工具链**：`tools/export_release.py`（导出 `safetensors` + `config.json` + 校验和）、`tools/verify_release.py`（要求权重逐元素差 0 且贪心生成一致）、`jepla/release_io.py`（读取发布包；`--ckpt` 支持传目录）。
- **文档**：`README.md`、`MODEL_CARD.md`、`docs/使用手册.md`（15 节）、`docs/ARCHITECTURE.md`（公式与代码逐条对照）、`docs/实验结果.md`、`docs/开源清单.md`。
- **开源配套**：`LICENSE`（Apache-2.0）、`NOTICE`（论文致谢）、`CITATION.cff`、`CONTRIBUTING.md`、`CODE_OF_CONDUCT.md`、`SECURITY.md`、Issue / PR 模板。

### 修复（开发期踩到的真实缺陷，均已修复并保留回归路径）

- SADL 的 `F_exc` 用 `slogdet` 在极端批次产生 `inf`，参数变 `NaN`（首版第 10 步即崩）。改为先把 U 归一化到单位 RMS、再用 `log1p(γλ_i)` 的特征值形式；`transmission` 加 `nan_to_num` 与特征值下限；训练循环增加 `sanitize_grads()` 与非有限 loss 跳步。
- H 与 Z 行数不对齐导致的 `mat1 192x161 @ mat2 170x128` 维度错误。改为同一 `valid` 索引同时切分两者。
- 检索余弦相似度全部饱和在 1.000（批次共享分量过强，即 SADL 论文描述的现象）。`Retriever` 与投料奖励的 `r_sem` 改为先减去全体片段均值再归一化。
- 生成时采到空词表位（id ≥ 实际词表 1062）触发 `decode` 越界。`generate_ids` 将 `logits[:, vocab_limit:]` 置 `-inf`，`decode` 增加边界保护。
- 读出层只吃 `[BOS]` 前缀，遇短提示即超出分布。改为「token 前缀 + 交叉注意力记忆」，训练时把提示长度随机到 `[8, T/2]`，CE 由 4.7 降至 1.51。
- 人工评分需与语料原文对齐、实际不可用。改为按生成文本匹配，并每轮导出 `feed_samples.jsonl`（`score: null` 待填）。
- `build --vocab` 默认 8192 超过 `lite` 的 `vocab_size=4096`。默认改为 3000，并加越界报错。
- 投料重复摄入同一文档。增加 MD5 账本 `data/corpus.pt.ledger.json`。
- 测试期反复投料把语料污染成重复文档，指标从 119.5 掉到 59.7。改为沿用原词表重建干净语料（16,548 tokens / 1,098 字符），指标恢复并锁定为 `effrank 117.04`、`readout_ppl 4.54`。

### 已知限制（随版本发布，见 `MODEL_CARD.md`）

- 语料仅 1.6 万 token，长句续写会失稳、偶有复读；无独立验证集，指标只反映拟合程度。
- 无安全对齐、无拒答训练；不支持长上下文（512 字符上限）与多语言。
- 老独显（sm_50，如 940MX）不被新版 PyTorch 优化，默认纯 CPU 运行。
