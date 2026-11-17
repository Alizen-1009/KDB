# dequant 算子设计有哪些要点？

- 整理状态：已整理
- 题目出处：用户提供的 Kimi 面试回忆，第 8 题；是否写过属于个人经历，不能代答或虚构。

## 30 秒回答

我会先明确量化编码和 scale 约定，正确解包、恢复数值并覆盖边界；再让访存合并、向量化、复用 scale，避免把完整高精度中间矩阵写回 HBM，优先考虑和消费者 GEMM 融合。最终用高精度参考、边界测试和实际 workload profiling 验证精度及速度。

## 深入解释

- 先说清 INT4 的有符号/zero-point 与 FP4 E2M1 非线性编码不是一回事；确认高低 nibble 顺序、shape、stride、转置、每组维度、scale dtype、scale 是乘数还是倒数、零点、per-expert 元数据和 padding。不能把 FP4 nibble 直接当 int4 使用。
- 线程分工：连续字节向量化加载，bit mask/shift 或硬件转换得到多个元素，block scale 在对应 group 上广播复用，尾部 mask；合理处理对齐和非连续布局。评估查表与转换指令的寄存器成本，而不是假定一个必快。
- `x≈q4*s_block*s_global` 在 FP32 或合适精度计算；确认 subnormal、signed zero、饱和、zero scale、非整组和大值，输出转 BF16/FP16 时的舍入/溢出。参考必须复现对应实现格式，不应擅自统一 scale 倒数。
- standalone 反量化可能受 HBM 读写限制；融合在 GEMM 加载或原生 block-scaled MMA 中能省中间缓冲，但可能增加寄存器、布局转换和指令，是否更快实测。使用 CUDA events、profiler、有效带宽和端到端 MoE 测试，区分冷启动与稳定态。
- 测试穷举 16 种 nibble 值，覆盖所有边界、随机 scale、不同形状与非对齐、专家间不同 scale，并对输出、相对/绝对误差和模型质量做对照。

## 面试个人经历边界

若本人没写过，不要说写过；可答“没独立上线过，但会按上述步骤实现并验证”，再补自己真实的 kernel 经验。

## 关联知识

- [[NVFP4 格式是什么，与 MXFP4 有何区别|NVFP4 格式]]
- [[../../../../wiki/concepts/CUDA Kernel|CUDA Kernel]]

## 所属题单

- [[../sets/Kimi AI Infra一面|Kimi AI Infra 一面]]
