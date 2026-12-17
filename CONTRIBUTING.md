# 参与贡献

感谢愿意花时间改进 JEPA-Lite。它是一个**小规模、可复现**的研究型项目，所以最受欢迎的贡献不是"加功能"，而是"让结果更可信、更容易复现"。

## 先看这三份文件

- [`README.md`](README.md)：能做什么、跑起来要多久
- [`MODEL_CARD.md`](MODEL_CARD.md)：指标口径与已知缺陷（提 PR 前请确认你的改动没有让这些数字失效）
- [`docs/使用手册.md`](docs/使用手册.md)：每个命令的参数与坑

## 环境准备

```bash
git clone https://github.com/leiqi-ai/JEPA-Lite.git
cd JEPA-Lite
python -m venv .venv
# Windows
.venv\Scripts\python.exe -m pip install -r requirements.txt
# macOS / Linux
source .venv/bin/activate && pip install -r requirements.txt
```

验收一次基线（约 3 分钟）：

```bash
python -X utf8 -m jepla params --config configs/lite.json
python -X utf8 -m jepla eval   --config configs/lite.json
```

`eval` 的六个数值应接近 `docs/最终指标.txt`（CPU 与线程数不同会有小波动）。

## 可以贡献什么

| 类型 | 例子 | 注意 |
|---|---|---|
| 复现报告 | 别的机器/别的 PyTorch 版本上的速度与指标 | 附 CPU 型号、内存、PyTorch 版本、完整命令 |
| 缺陷修复 | 崩溃、NaN、索引越界、Windows 路径问题 | 必须给最小复现步骤 |
| 文档纠错 | 参数默认值写错、命令跑不通 | 优先于新功能 |
| 新配置档 | 更大的 `d_model` / 更深的层数 | 附 `params` 与 `eval` 输出，说明硬件与耗时 |
| 消融实验 | 只开 SIGReg / 只开 SADL / 双开 | 结果请写进 `docs/实验结果.md` 的新小节，不要改历史数据 |
| 语料工具 | 更好的清洗、去重、分句 | 不得引入无授权语料 |

**不建议**的改动：把架构改得与论文公式对不上却不更新 `docs/ARCHITECTURE.md`；为了刷指标而调整 `eval` 的采样方式；在没有说明的情况下更换默认采样参数。

## 提交前自检

1. `python -X utf8 -m jepla params --config configs/micro.json` 能跑通（最小档，单步 1.2 s，最快的冒烟测试）；
2. 改到模型结构时，`python -X utf8 -m jepla train --config configs/micro.json --steps 2` 不报错、不出现 NaN；
3. 改到导出逻辑时，`python tools\export_release.py` 与 `python tools\verify_release.py` 都通过（后者要求"权重逐元素差 0、贪心生成文本一致"）；
4. 变更影响指标时，同步更新 `MODEL_CARD.md` 第 5 节的表与 `docs/最终指标.txt`。

## 代码风格

- Python 3.10+，仅用标准库 + `torch` / `numpy` / `safetensors`（新增依赖需在 PR 中说明理由）；
- 面向用户的中文提示、报错、日志保持中文；变量名与函数名用英文；
- 类型注解尽量补齐；不要引入格式化工具产生的全局重排（会让 diff 不可读）；
- 提交信息用祈使句：`修复 feed 在空目录时的乱码`、`新增 micro 档位消融脚本`。

## PR 流程

1. Fork → 新建分支（`fix/feed-empty-dir`、`feat/base-config`）；
2. 一个 PR 只做一件事，描述里写清：改动点、验证命令、结果对比（有数字最好）；
3. 涉及训练结果的 PR，请贴 `log.jsonl` 里对应区间的损失曲线摘要；
4. 维护者会在 7 天内回复；如果两周没有动静，欢迎在 PR 里 ping 一次。

## 许可

提交即表示你同意以 **Apache-2.0** 授权你的贡献，并且你有权这样做（不要粘贴来源不明的代码）。
