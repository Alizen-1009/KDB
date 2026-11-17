# NVFP4 格式是什么，与 MXFP4 有何区别？

- 整理状态：已整理
- 题目出处：用户提供的 Kimi 面试回忆，第 7 题。

## 30 秒回答

NVFP4 不只是四位浮点数：主体为 E2M1，每 16 个元素共享 FP8 E4M3 block scale，再有 FP32 tensor-level global scale。用乘法反量化约定可写为 `x≈q4 × s_block × s_global`；框架也可能存量化乘数的倒数，必须按接口约定确认。MXFP4 通常是每 32 个 E2M1 使用 E8M0 scale；两者的分块、scale 精度和硬件支持不同。

## 深入解释

E2M1 有符号位、2 位指数、1 位尾数，最大有限绝对值 6，表示集合稀疏，必须处理舍入、饱和和极小值。连续数据每两数打包一字节；仅算 payload 加 block scale 时为 `4 + 8/16 = 4.5 bit/element`，加上 per-tensor scale、对齐和 padding 后略高。不同训练 recipe 对权重可能使用二维 16×16 scale block，并非所有张量都是一维 16 个元素；以具体 recipe 为准。

比较不能只看位宽：校准、动态/静态缩放、outlier、分组维度、真实格式布局、矩阵乘硬件路径及模型精度都影响效果。FP4 量化误差不保证必然小于 MXFP4。

## 关联知识

- [[../../../../wiki/concepts/混合精度训练与推理|混合精度训练与推理]]
- [[NVFP4 的 global scale 如何融入 fused MoE kernel|NVFP4 fused MoE]]

## 参考来源与待核实

- [NVIDIA Transformer Engine NVFP4 文档](https://docs.nvidia.com/deeplearning/transformer-engine/user-guide/features/low_precision_training/nvfp4/nvfp4.html)。实际 checkpoint 与 kernel 的 scale 约定、packing 和 granularity 需要逐项核实。

## 所属题单

- [[../sets/Kimi AI Infra一面|Kimi AI Infra 一面]]
