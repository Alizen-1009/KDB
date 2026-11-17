# Hadamard rotation 如何用于量化与 FlashAttention-3？

- 整理状态：已整理
- 题目出处：用户提供的 Kimi 面试回忆，第 10–12 题。

## 30 秒回答

Hadamard rotation 用归一化 Hadamard 和随机符号构造正交变换，把集中的异常值混合到多个通道，通常有助于低精度量化。线性层在两个操作数的归约维上配对变换，浮点数学结果不变。Attention 同样可以：FlashAttention-3 的 FP8 精度方案在量化前对 Q、K 的 head dimension 同乘随机正交矩阵 `R`，`(QR)(KR)^T=QK^T`，然后做 block quantization 和 attention；其 V 也采用 block quantization，但论文没有说对 V 同做 Hadamard。这是降低 FP8 误差的可选方法，不是所有 FA3 kernel 都默认启用。

## 数学与实现

- Hadamard 矩阵从 `H₂ = (1, 1; 1, −1)` 递归 Kronecker 构造，归一化为 `H/√d` 后正交。与随机 ±1 对角矩阵组合（次序按采用的行向量约定定义）得到正交 `R`。fast Walsh–Hadamard butterfly 只需 `O(d log d)` 加减，不必显式保存稠密矩阵；常用维度是 2 的幂，其他维度需要可用构造或额外处理，不能随意 padding 而声称完全等价。
- 当 `Y=XW`、`R R^T=I`，有 `Y=(XR)(R^T W)`。可对权重提前做对应变换，激活按需旋转；但跨 SiLU、softmax、RoPE 等非线性或位置相关操作，必须证明可交换，不能任意移动。
- Attention 中要对**同一 head 特征维**施加兼容的同一个 `R`；如 RoPE 已施加，则可对 RoPE 之后的 Q/K 配对旋转。缓存 K 时要统一缓存旋转前后约定、位置和量化尺度；不能只旋转 Q 或 K。`QK^T/√d` 的缩放、mask 和 softmax 不变，V 无需旋转即可保持完整输出在精确算术下不变。
- FA-3 论文 §3.3 的 incoherent processing 用随机正交混合降低 outlier 对量化精度的影响；Q、K、V 做 block quantization，并非“只加 Hadamard 就没有量化误差”。论文讨论与 RoPE 等操作融合以减少 overhead；其条件化性能/误差结果不能推广为固定收益。GPU 上的变换开销、额外访存、长度/head 维、decode 缓存和模型质量必须实测。
- 正交变换保范数，不保证每个输入、每个 block 的最大值或量化误差必然降低；NVFP4 的具体 recipe 可选择 Hadamard，但它不是 FP4 数据编码本身的强制字段。

## 关联知识

- [[../../../../wiki/concepts/FlashAttention|FlashAttention]]
- [[../../../../wiki/concepts/混合精度训练与推理|混合精度训练与推理]]
- [[NVFP4 格式是什么，与 MXFP4 有何区别|NVFP4 格式]]

## 参考来源与待核实

- [FlashAttention-3 论文 §3.3](https://arxiv.org/html/2407.08608)；[PyTorch 作者博客：FlashAttention-3](https://pytorch.org/blog/flashattention-3/)。具体线上 backend、版本是否实现并启用该路线需单独查看源码。

## 所属题单

- [[../sets/Kimi AI Infra一面|Kimi AI Infra 一面]]
