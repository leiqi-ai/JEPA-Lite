## 这个 PR 做了什么

<!-- 一句话；一个 PR 只做一件事 -->

## 类型

- [ ] 缺陷修复
- [ ] 文档纠错
- [ ] 新配置 / 新工具
- [ ] 架构或损失函数改动（需同步 `docs/ARCHITECTURE.md`）
- [ ] 其他

## 验证

```bash
# 贴出实际跑过的命令
python -X utf8 -m jepla params --config configs/micro.json
python -X utf8 -m jepla train  --config configs/micro.json --steps 2
python tools/verify_release.py
```

结果：

```
粘贴关键输出（耗时、指标、生成样例）
```

## 对指标的影响

| 指标 | 改动前 | 改动后 |
|---|---|---|
| effrank / 320 |  |  |
| F_exc |  |  |
| readout_ce |  |  |

<!-- 若未重训，请说明"未验证指标，仅验证可运行" -->

## 检查清单

- [ ] 已读 `CONTRIBUTING.md`，遵守 Apache-2.0 授权
- [ ] 未提交 `.venv/`、`checkpoints/*.pt`、`data/corpus.pt` 以外的大文件
- [ ] 影响指标的改动已同步 `MODEL_CARD.md` 与 `docs/最终指标.txt`
- [ ] 新增依赖已在 PR 描述中说明理由
- [ ] 中文提示与报错保持中文
