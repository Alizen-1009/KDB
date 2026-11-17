# NVFP4 的 global scale 如何融入 fused MoE kernel？

- 整理状态：已整理
- 题目出处：用户提供的 Kimi 面试回忆，第 9 题。

## 30 秒回答

先按 checkpoint 确定 scale 方向。若均用反量化乘数，输入与专家权重分别为 `X≈gX·sX·qX`、`W_e≈gW_e·sW_e·qW_e`，则每个专家的 GEMM 可先完成带 block scale 的乘加，再在该线性层的正确输出位置乘 `gX·gW_e`；per-expert 和 per-token scale 要按实际粒度广播。这样可把 global-scale 乘法与 GEMM epilogue、路由加权或后续量化融合，避免物化解量化矩阵，但不能跨非线性或不同 expert 结果错误合并。

## 深入解释

- 以矩阵 `[tokens,K]×[K,N]` 为例，每个 K block 的 `sX`、`sW` 可能不同，必须在累加对应块时应用，不能把不同 block scale 提到整个 sum 之外。若硬件原生 block-scaled MMA 接受 FP4 和 block scale，应遵守其布局及精度约束；否则可 tile 内 unpack/dequant 后做受支持的 MMA，二者速度与误差不同。
- 若 `gX` 对 token 不同、`gW` 对 expert 不同，但对该输出的 K 归约恒定，则乘积可以在该 expert 的输出 epilogue 按 token/expert 广播；如果 scale 随 K 变化则不可外提。多个 experts 的输出各自乘正确 scale 后才能路由加权求和；不能事后乘一个假设公共的 scale。
- MoE 常有 gate/up GEMM → 激活（如 SiLU）及逐元素乘 → down GEMM → routing weight → sum/combine。每个线性层恢复各自尺度后再进入非线性；不能把前层 scale 随意推过 SiLU。若中间重新量化，要计算新 scale 并处理 rounding、clamp。融合 epilogue 时还需明确 bias 在量化与缩放中的位置。
- 检查 expert id 与 scale 表索引、per-token/per-expert 粒度、dispatch 前后重排、grouped GEMM 分组、scale 布局/swizzle、对齐、mask 和空专家。全零 block/activation 的 scale 处理按实现定义，避免 0 除与 NaN。FP32 参考先解码再完整计算，逐层对齐中间结果，测试跨专家不同 scale 和极端值。
- 对比 standalone dequant+GEMM、fused dequant 与原生 FP4 GEMM：不仅看 kernel 时间，也看 HBM、寄存器、占用率、padding、精度及真实 decode token 分布。

## 关联知识

- [[NVFP4 格式是什么，与 MXFP4 有何区别|NVFP4 格式]]
- [[dequant 算子设计有哪些要点|dequant 算子]]
- [[Grouped GEMM 的 contiguous 与 masked 布局及 tile 调度有什么区别|Grouped GEMM]]

## 参考来源与待核实

- [NVIDIA Transformer Engine NVFP4 文档](https://docs.nvidia.com/deeplearning/transformer-engine/user-guide/features/low_precision_training/nvfp4/nvfp4.html)。上述融合是数学可行的工程设计，不声称某个框架版本实际实现；具体 scale 方向和 kernel contract 待逐版本验证。

## 所属题单

- [[../sets/Kimi AI Infra一面|Kimi AI Infra 一面]]
