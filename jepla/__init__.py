"""JEPA-Lite: 轻量级联合嵌入预测架构（文本版）

架构来源：
  * LeCun, "A Path Towards Autonomous Machine Intelligence" (2022) —— JEPA 蓝图
  * Assran et al., "I-JEPA" (arXiv:2301.08243) —— 多块掩码 + 上下文/目标编码器 + 位置条件预测器
  * Bardes et al., V-JEPA / V-JEPA 2 (2024/2025) —— 窄预测器、EMA 目标编码器
  * Balestriero & LeCun, "LeJEPA" (2025) —— SIGReg 各向同性高斯正则（本项目作为 Demand Regularizer）
  * Sun Junhan et al., "SADL: On the Demand-Supply Geometry of Representation Collapse"
    (arXiv:2611.21596, 2026-11) —— 供需几何约束，直接约束编码器供给能力
"""

__version__ = "1.0.0"
__author__ = "雷麒（华友雷麒）"
