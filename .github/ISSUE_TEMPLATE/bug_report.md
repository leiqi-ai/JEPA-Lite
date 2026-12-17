---
name: 缺陷报告
about: 崩溃、NaN、报错、结果与文档不符
title: "[BUG] "
labels: ["bug"]
assignees: ""
---

## 发生了什么

<!-- 一句话说清现象 -->

## 复现命令

```bash
# 完整命令，含所有参数
python -X utf8 -m jepla ...
```

## 期望结果 / 实际结果

```
期望：
实际：
```

## 完整报错

```
粘贴 traceback 或控制台输出
```

## 环境

| 项 | 内容 |
|---|---|
| 系统 | Windows 11 / macOS 14 / Ubuntu 22.04 |
| Python | 3.13.x |
| PyTorch | 2.16.0+cpu |
| 配置档 | micro / lite / base / readout |
| 硬件 | CPU 型号、内存（有独显请写型号与显存） |
| 权重来源 | 自己训练 / release 发布包（写版本号） |

## 自检信息

```bash
python -X utf8 -m jepla params --config configs/lite.json
python -X utf8 -m jepla eval   --config configs/lite.json
```

```
粘贴输出
```

## 是否已尝试

- [ ] 按 `docs/使用手册.md` 对应小节排查过
- [ ] 换过 `micro` 档位复现
- [ ] 删掉 `data/corpus.pt` 重新 `build` 后复现
- [ ] 检索过已有 Issue
