# 知识库操作日志

按时间记录 ingest、query、lint 等操作，帮助 LLM 与人类共同追踪知识库的演化过程。

## [2026-06-22] query | Split-KV 在现代 decode attention 中是否常见

- 读取索引页：`wiki/index.md`
- 读取概念页：`wiki/concepts/Flash Decoding.md`、`wiki/concepts/FlashAttention.md`、`wiki/concepts/Decode Context Parallel.md`
- 搜索本地资料中的 `Split-KV / Flash Decoding / KV split`
- 参考外部资料：PyTorch Flash-Decoding 博客、FlashInfer attention 文档、TensorRT-LLM GPT attention 文档
- 更新概念页：`wiki/concepts/Flash Decoding.md`
- 本次 query 澄清：`Split-KV` 已经是现代 LLM serving decode attention 后端中的常见技巧，尤其适合长上下文、小 batch、`Q length` 很短的 decode；但它不是所有 attention 的默认路径。Prefill / training 更常沿 query block、head、batch 等维度并行；decode 是否启用 Split-KV 通常取决于 backend heuristic、上下文长度、batch、head 数、cache layout、硬件和合并开销。

## [2026-06-22] query | DP Attention 概念复查

- 读取索引页：`wiki/index.md`
- 读取概念页：`wiki/concepts/DP Attention.md`、`wiki/concepts/MLA.md`、`wiki/concepts/Tensor Parallelism.md`
- 读取来源页：`wiki/sources/MLA与DP Attention面试整理.md`
- 参考官方资料：SGLang `DP, DPA and SGLang DP Router` 文档、SGLang DeepSeek V3/V3.1/R1 使用文档
- 本次 query 复用既有结论：`DP Attention / DPA` 是 attention component 级别的数据并行策略，不是把单个请求的 context 切开；它让不同 attention DP replica 处理不同请求/batch，并分别维护 KV cache。它适合 DeepSeek/MLA 等在普通 TP attention 下容易复制 latent KV cache 的模型，常与 MoE 的 [[Expert Parallelism]] 组合，用于提升多请求吞吐和可承载 batch size。

## [2026-06-22] query | PD 分离与 Chunked Prefill 对 TPOT 的作用

- 读取索引页：`wiki/index.md`
- 读取概念页：`wiki/concepts/PD分离.md`、`wiki/concepts/Chunked Prefill.md`、`wiki/concepts/Continuous Batching.md`
- 更新概念页：`wiki/concepts/PD分离.md`、`wiki/concepts/Chunked Prefill.md`
- 本次 query 澄清：PD 分离和 Chunked Prefill 都是在缓解 prefill 对 decode 的阻塞，主要保护 decode ITL / TPOT 和 tail latency，而不是减少单个 decode token 的模型计算；PD 分离靠资源池隔离，Chunked Prefill 靠调度粒度切分。二者可能把成本转移到 TTFT、prefill 吞吐、KV cache 传输、调度开销或资源利用率上。

## [2026-06-22] query | MTP 推理验证规则

- 读取索引页：`wiki/index.md`
- 读取概念页：`wiki/concepts/Speculative Decoding.md`、`wiki/concepts/Multi-Token Prediction.md`
- 更新概念页：`wiki/concepts/Speculative Decoding.md`
- 本次 query 澄清：MTP 推理中的验证由 target model 完成，而不是 MTP 自己判断；target 对 `prefix + draft` 做一次 forward，逐位置 score draft token。greedy 场景可用 argmax 一致性做连续接受；采样场景需要按 `min(1, p/q)` 的 speculative sampling 接受规则以及拒绝时的 `(p-q)_+` 替代分布，才能保持 target model 分布。runtime 形状上，verify 常把普通 decode 的 `qlen=1` 变成 `qlen=draft_len` 的 chunk decode，历史 prefix 仍来自 KV cache。

## [2026-06-22] query | DeepSeek-V3 MTP 实现口径

- 读取索引页：`wiki/index.md`
- 读取概念页：`wiki/concepts/Multi-Token Prediction.md`、`wiki/concepts/MTP Drafter.md`
- 参考外部资料：DeepSeek-V3 Technical Report、DeepSeek-V3 官方 `README_WEIGHTS.md`、NVIDIA Megatron-LM MTP 文档
- 更新概念页：`wiki/concepts/Multi-Token Prediction.md`
- 本次 query 澄清：DeepSeek-V3 的 MTP 不是简单并排多个 linear head，而是顺序 MTP module；每个 module 通过共享 embedding、projection、Transformer block、共享 output head 保留 causal chain。开源 V3 权重中 `num_nextn_predict_layers=1`，MTP 作为 `model.layers.61` 追加在 61 层主模型之后，并共享主模型 embedding 与 output head。

## [2026-06-22] query | DCP 和 Flash Decoding 区别复查

- 读取索引页：`wiki/index.md`
- 读取概念页：`wiki/concepts/Decode Context Parallel.md`、`wiki/concepts/Flash Decoding.md`、`wiki/concepts/KV Cache.md`
- 读取来源页：`wiki/sources/vllm并行策略之DCP(Decode Context Parallel).md`，并参考原始 Flash Decoding 资料片段
- 本次 query 复用既有结论：二者都沿 context/KV 维切分并用 online softmax / log-sum-exp 合并局部结果；`Flash Decoding` 更偏 decode attention kernel / split-KV 算法思路，目标是提高小 `Q`、长 `KV` 时的并行度；`DCP` 更偏多 GPU serving 并行策略，目标是在 TP group 内减少小 `num_kv_heads` 模型的 KV cache 重复，并处理 interleaved KV cache、跨 rank 通信、prefill 写 cache 等系统问题。

## [2026-06-16] query | MHA/GQA/MLA prefill 计算量对比

- 读取索引页：`wiki/index.md`
- 读取概念页：`wiki/concepts/MLA.md`、`wiki/concepts/KV Cache.md`
- 读取来源页：`wiki/sources/MLA与DP Attention面试整理.md`、`wiki/sources/斯坦福CS336 Lecture 10 - Inference systems and optimization.md`
- 更新概念页：`wiki/concepts/KV Cache.md`
- 本次 query 澄清：在输入 `[B, S, D]` 的单层 causal prefill 中，`MHA` 和 `GQA/MQA` 的 `QK^T + P @ V` 主体算术量同阶，近似 `B * D * S^2` MACs；`GQA/MQA` 主要减少 K/V 投影和 KV cache 写入/读取。`MLA` 的 absorbed latent 路径会把历史 cache 从完整 K/V 压到 `C + R` 元素，但 attention core 可能变成 `0.5 * B * S * (S + 1) * H_q * (2C + R)` MACs，因此它更像用额外或重排后的计算换更少 HBM 访问，收益尤其体现在 decode。

## [2026-06-15] query | CuTe DSL 概念补页

- 读取索引页：`wiki/index.md`
- 搜索本地资料中的 `CuTe / CuTeDSL / CUTLASS / DSL`
- 参考官方资料：NVIDIA CUTLASS CuTe DSL / Python DSL 文档与 NVIDIA 技术博客
- 创建概念页：`wiki/concepts/CuTe DSL.md`
- 更新概念页：`wiki/concepts/CODA.md`、`wiki/concepts/Triton.md`、`wiki/concepts/Torch Compile.md`
- 更新来源页：`wiki/sources/还在手写CUDA内核？CODA来了！LLM和新手也能让Transformer跑出光速.md`
- 本次 query 将 CuTe DSL 整理为 CUTLASS 4.x 中面向 GPU kernel authoring 的 Python-native 低级 DSL：它把 CuTe / CUTLASS C++ 的 layout、tensor、atom、tiled operation 等抽象搬到 Python 语法和 JIT / MLIR / `ptxas` 编译路径中；它比 Triton 更贴近 CUTLASS/CuTe 的 layout algebra 与硬件 atom 组合，不应理解为自动图优化器。

## [2026-06-12] ingest | Look Ma, No Bubbles! Designing a Low-Latency Megakernel for Llama-1B

- 读取原始资料：`raw/articles/Look Ma, No Bubbles! Designing a Low-Latency Megakernel for Llama-1B 1.md`
- 创建来源页：`wiki/sources/Look Ma, No Bubbles! Designing a Low-Latency Megakernel for Llama-1B.md`
- 创建概念页：`wiki/concepts/Megakernel.md`、`wiki/concepts/Programmatic Dependent Launch.md`
- 创建实体页：`wiki/entities/HazyResearch.md`、`wiki/entities/Megakernels.md`
- 更新概念页：`wiki/concepts/CUDA Kernel.md`、`wiki/concepts/算子融合.md`、`wiki/concepts/Tail Effect.md`、`wiki/concepts/Roofline 模型.md`、`wiki/concepts/CUDA内存层次.md`、`wiki/concepts/GPU执行模型.md`、`wiki/concepts/Profiling.md`
- 更新实体页：`wiki/entities/vLLM.md`、`wiki/entities/SGLang.md`
- 本次 ingest 将该文整理为“低延迟 batch size 1 Llama-1B decode 中 kernel 边界本身成为瓶颈”的系统案例：作者通过整模型 [[Megakernel]]、on-GPU interpreter、shared memory paging 和显式 counter 同步减少 memory pipeline bubbles；H100 `78%` memory bandwidth、相对 vLLM/SGLang `1.5x+`、B200 `<680 us` 等性能数字均保留为来源声称，需绑定硬件、dtype、prompt/generation 长度、baseline 配置和代码版本。

## [2026-06-12] query | vLLM cudagraph_mode NONE 与 enforce eager

- 读取索引页：`wiki/index.md`
- 搜索本地资料中的 `CUDA Graph / cudagraph / enforce_eager / torch.compile`
- 参考官方资料：vLLM `debug_vllm_compile` 与 `CUDA Graphs` 设计文档
- 更新实体页：`wiki/entities/vLLM.md`
- 更新概念页：`wiki/concepts/Torch Compile.md`
- 本次 query 澄清：`cudagraph_mode=NONE` 只关闭 CUDA Graphs，通常用于排查 graph capture / replay / graph memory pool 问题；`--enforce-eager` 是更强的 vLLM eager 总开关，会关闭 `torch.compile` 集成和 CUDA Graphs，因此二者在“无 CUDA Graph”这一点上相同，但在是否仍允许 compile / Inductor / vLLM compile 路径上不同。

## [2026-06-12] query | NVFP4 与 MXFP4 格式区别

- 读取索引页：`wiki/index.md`
- 搜索本地资料中的 `NVFP4 / MXFP4 / FP4 / 量化`
- 参考外部资料：NVIDIA Transformer Engine / NVIDIA Technical Blog、OCP Microscaling Formats MX v1.0、AMD ROCm MXFP4/MXFP6 说明、Triton block-scaled matmul 文档
- 更新概念页：`wiki/concepts/混合精度训练与推理.md`
- 本次 query 澄清：`MXFP4` 是 OCP microscaling FP4 格式，通常由 `FP4 E2M1` 元素加每 32 个元素共享的 `E8M0` scale 组成；`NVFP4` 是 NVIDIA Blackwell/Transformer Engine 的 FP4 recipe，由 `FP4 E2M1` 元素、每 16 个元素共享的 `FP8 E4M3` block scale 和 per-tensor `FP32` global scale 组成。二者都不是裸 4-bit float，差异主要在 block size、scale dtype、是否有 global scale、硬件/框架支持与量化误差。

## [2026-06-11] query | vLLM enforce eager 与不开 CUDA Graph 的区别

- 读取索引页：`wiki/index.md`
- 搜索本地资料中的 `CUDA Graph / eager / capture`
- 参考官方资料：vLLM engine args / serve args 文档
- 本次 query 澄清：`--enforce-eager` 是 vLLM 级别的强制 eager 执行开关，会禁用 CUDA Graph 并让模型始终走 PyTorch eager；默认 `enforce_eager=False` 时，vLLM 是 CUDA Graph 与 eager 的混合模式，能 capture 的固定路径走 graph，超过 capture 范围或不适合 capture 的动态路径回退 eager。“不开 CUDA Graph”若只是把 capture size 设小或让请求形态落到未 capture 范围，行为上会更多回退 eager，但语义上不一定等同于 `enforce_eager=True`。

## [2026-06-11] query | Mamba page size 与时序 state 的关系

- 读取索引页：`wiki/index.md`
- 搜索本地资料中的 `Mamba / hybrid / page size / state cache`
- 参考外部资料：vLLM Hybrid KV Cache Manager 设计文档、vLLM `MambaSpec` / KV cache utils 源码、PyTorch/vLLM hybrid models 博客
- 本次 query 澄清：Mamba / linear attention 的算法记忆仍是 recurrent state，不是按历史 token 存完整 KV；但 vLLM 的 cache manager 需要把 attention KV cache 与 Mamba state cache 放进统一 allocator / block table / page accounting，因此给 Mamba state 引入 `page_size_bytes`。这里的 page 是物理内存管理单位，不等同于 Mamba 算法上的 token 历史分页。

## [2026-06-11] query | TRTLLM kernel 与 FlashInfer

- 读取索引页：`wiki/index.md`
- 读取实体页：`wiki/entities/TensorRT-LLM.md`
- 读取概念页：`wiki/concepts/CUDA Kernel.md`、`wiki/concepts/算子融合.md`
- 参考官方资料：NVIDIA TensorRT-LLM 文档、FlashInfer 文档 / GitHub README、NVIDIA FlashInfer 技术博客
- 创建实体页：`wiki/entities/FlashInfer.md`
- 更新实体页：`wiki/entities/TensorRT-LLM.md`
- 本次 query 澄清：`TRTLLM kernel` 通常不是一个具体算子名，而是指 TensorRT-LLM 内部或来源于 TensorRT-LLM 的高性能推理 kernel 集合；FlashInfer 则更像可被不同 serving engine 集成的 LLM kernel 库 / generator，覆盖 attention、GEMM、MoE、sampling、通信等热点路径。

## [2026-06-11] query | Qwen3Next config 参数量估算

- 读取索引页：`wiki/index.md`
- 读取用户提供的 `Qwen3NextForCausalLM` config
- 本次 query 按 Hugging Face 风格的 per-layer MoE 参数组织估算：若 `num_experts=512` 表示每个 MoE 层各自拥有 512 个 routed experts，则该 config 总参数约 `1,579.55B`，即约 `1.58T`；其中 MoE experts 占主导，约 `1,549.46B`。每 token 激活口径下，按 `top_k=10` 加 shared expert 粗算，层内 active 参数约 `59.49B`，若连 untied embedding 与 lm_head 一并计入约 `63.56B`。该结果说明此 config 与常见 `80B-A3B` 口径不一致，需确认是否为缩放/实验 config 或 experts 是否存在跨层共享、分片元信息等额外约定。

## [2026-06-11] query | Qwen3Next chunked GDN 算子形状与优化

- 读取索引页：`wiki/index.md`
- 读取概念页：`wiki/concepts/Chunked Gated Delta Rule.md`
- 参考用户提供的 `Qwen3NextForCausalLM` config，并核对 Hugging Face Transformers / FLA 相关实现
- 更新概念页：`wiki/concepts/Chunked Gated Delta Rule.md`
- 本次 query 将 `chunked GDN` 落到 Qwen3Next shape 口径：`hidden [B,T,8192]` 经投影、causal depthwise conv 后形成 `q/k/v [B,T,128,128]`、`g/beta [B,T,128]`，`chunk_gated_delta_rule` 输出 `[B,T,128,128]`，再经 gated RMSNorm 与 `out_proj` 回到 `[B,T,8192]`；其 cache state 为 `[N,128,128,128]`，是常数长度 recurrent state，不是随上下文线性增长的 KV cache。

## [2026-06-09] query | Linear Attention 是否有 Prefix Cache

- 读取索引页：`wiki/index.md`
- 读取概念页：`wiki/concepts/Prefix Caching.md`、`wiki/concepts/KV Cache.md`、`wiki/concepts/Chunked Gated Delta Rule.md`
- 参考外部资料：`Transformers are RNNs`、`Parallelizing Linear Transformers with the Delta Rule over Sequence Length`、`Kimi Linear`
- 本次 query 澄清：线性注意力通常不需要标准 Transformer 那种逐 token 增长的 `KV Cache`；decode 路径更常缓存每层 recurrent/state 表示。若多个请求共享完全相同前缀，可以缓存该前缀结束处的 state 并作为后续 continuation 的初始状态，因此功能上有“prefix state cache”；但它不是传统 `KV prefix cache`，最长前缀匹配、分块 checkpoint、回滚与混合 attention 层的实现都依赖具体 runtime。

## [2026-06-09] query | CuTe DSL 抽象层级

- 读取索引页：`wiki/index.md`
- 搜索本地资料中的 `CuTe / CuTeDSL / CUTLASS / DSL`
- 参考官方资料：NVIDIA CUTLASS CuTe DSL / CUTLASS 4.x Python DSL 文档与 NVIDIA 技术博客
- 本次 query 澄清：CuTe DSL 是 CUTLASS 4.x 中面向 GPU kernel authoring 的 Python-native 低级 DSL，基本沿用 CuTe C++ 的 layout、tensor、atom、tiled operation 等抽象；它相对 CuTe C++ 更像“Python 语法外壳 + JIT/MLIR 编译路径”，不是像 Triton/TVM 那样明显更高层的张量程序 DSL。

## [2026-06-09] query | DCP 与 Flash Decoding 区别

- 读取索引页：`wiki/index.md`
- 读取概念页：`wiki/concepts/Decode Context Parallel.md`、`wiki/concepts/Flash Decoding.md`、`wiki/concepts/KV Cache.md`、`wiki/concepts/Tensor Parallelism.md`
- 更新概念页：`wiki/concepts/Decode Context Parallel.md`
- 本次 query 澄清：DCP 和 Flash Decoding 的共同点是都沿 context/KV 维切分并用 online softmax / log-sum-exp 合并局部结果；区别是 Flash Decoding 更偏 attention kernel / 算法思路，目标是小 `Q` decode 下增加 `KV split` 并行度，DCP 更偏多 GPU serving 并行策略，目标是在 TP group 内减少小 `num_kv_heads` 模型的 KV cache 复制，并处理 process group、interleaved KV cache、prefill 写入和跨 rank 通信。

## [2026-06-09] query | DP Attention 是否一定加速

- 读取概念页：`wiki/concepts/DP Attention.md`
- 更新概念页：`wiki/concepts/DP Attention.md`
- 本次 query 澄清：DP Attention 更偏多并发吞吐和可承载 batch size 优化，不保证单请求 latency 下降；当请求数少、batch 填不满或 router/通信/调度开销较高时，DPA 不一定加速，甚至可能让单请求变慢。

## [2026-06-09] query | DP Attention size 与请求数关系

- 读取概念页：`wiki/concepts/DP Attention.md`
- 更新概念页：`wiki/concepts/DP Attention.md`
- 本次 query 澄清：`dp attention = 8` 更准确表示有 8 个 attention data-parallel replica / 分片可承载请求流，而不是每个 decode step 固定只处理或正好处理 8 个请求。每个 replica 内部仍可 continuous batching 多个 active requests；单个长请求通常不会自动被 DPA 切成 8 份，这更接近 DCP 的问题。

## [2026-06-09] ingest | vllm并行策略之DCP(Decode Context Parallel)

- 读取原始资料：`raw/articles/vllm并行策略之DCP(Decode Context Parallel).md`
- 创建来源页：`wiki/sources/vllm并行策略之DCP(Decode Context Parallel).md`
- 创建实体页：`wiki/entities/梦初AI Infra.md`
- 更新概念页：`wiki/concepts/Decode Context Parallel.md`、`wiki/concepts/KV Cache.md`、`wiki/concepts/Tensor Parallelism.md`、`wiki/concepts/Flash Decoding.md`、`wiki/concepts/Chunked Prefill.md`、`wiki/concepts/Prefix Caching.md`、`wiki/concepts/MLA.md`
- 更新实体页：`wiki/entities/vLLM.md`
- 本次 ingest 将 vLLM DCP 整理为“复用 TP group 的 decode context/KV 分片策略”：它通过 interleaved KV cache 存储把同一请求的历史 token KV 按 `token_idx % cp_world_size` 分到不同 DCP rank，decode 时各 rank 计算 partial output 与 `lse`，再合并为全局 attention output。来源中的 CUDA backend 支持、PCP 状态、`dcp_all2all` 通信和 Chunked Prefill / Prefix Cache 兼容性均标记为版本相关待核实。

## [2026-06-09] query | DP Attention 是否能替代 DCP

- 读取索引页：`wiki/index.md`
- 读取概念页：`wiki/concepts/DP Attention.md`、`wiki/concepts/Decode Context Parallel.md`、`wiki/concepts/Tensor Parallelism.md`、`wiki/concepts/MLA.md`
- 参考官方资料：SGLang `DP, DPA and SGLang DP Router` 文档、vLLM Context Parallel Deployment 文档
- 更新概念页：`wiki/concepts/DP Attention.md`、`wiki/concepts/Decode Context Parallel.md`
- 本次 query 澄清：DP Attention 和 DCP 都能缓解普通 TP 下 attention/KV cache 组织不理想的问题，但粒度不同。DP Attention 是请求/batch 级 replica，让不同 DP attention 副本处理不同请求并维护独立 KV cache；DCP 是单请求 context 级分片，把同一个长上下文请求的历史 KV 沿 token/context 维拆到多个 GPU 上，并合并局部 softmax 统计。二者不是简单替代关系。

## [2026-06-09] query | DCP 与 TP 关系

- 读取索引页：`wiki/index.md`
- 读取概念页：`wiki/concepts/Tensor Parallelism.md`、`wiki/concepts/DP Attention.md`、`wiki/concepts/Flash Decoding.md`、`wiki/concepts/KV Cache.md`
- 参考官方资料：vLLM Context Parallel Deployment 文档
- 创建概念页：`wiki/concepts/Decode Context Parallel.md`
- 更新概念页：`wiki/concepts/Tensor Parallelism.md`、`wiki/concepts/Flash Decoding.md`、`wiki/concepts/KV Cache.md`
- 本次 query 澄清：DCP 不是替代 TP，而是在 TP 已经拉大、`KV heads` 维度切分受限时，面向 decode 阶段进一步沿 context/token 维切分 `KV Cache`。普通 TP 解决层内权重/计算切分；DCP 解决长上下文 decode 下 KV cache 重复保存和 batch size 受限问题。

## [2026-06-09] query | Flash Decoding 与 FlashAttention Split-KV 关系

- 读取索引页：`wiki/index.md`
- 读取概念页：`wiki/concepts/FlashAttention.md`、`wiki/concepts/PagedAttention.md`、`wiki/concepts/Online Softmax.md`
- 读取原始资料：`raw/articles/推理长序列利器：ChunkedPrefill&FlashDecoding原理详解.md`
- 创建概念页：`wiki/concepts/Flash Decoding.md`
- 更新概念页：`wiki/concepts/FlashAttention.md`、`wiki/concepts/PagedAttention.md`
- 本次 query 澄清：Flash Decoding 可以面试级理解为 decode 场景下的 Split-KV FlashAttention-family 思路；它把历史 `KV Cache` 沿 context 维切成多个 split 并行计算局部 attention，再用 online softmax / log-sum-exp 统计合并为精确全局输出。边界是：它不是 FlashAttention 的简单改名，也不是 speculative decoding；重点是小 `Q` decode 下增加 `KV/context` 维并行度。

## [2026-06-09] query | chunk_gated_delta_rule 中 chunk 含义

- 读取索引页：`wiki/index.md`
- 搜索本地资料中的 `chunk_gated_delta_rule / gated_delta_rule / chunk`
- 参考外部资料：vLLM `fla.ops.chunk.chunk_gated_delta_rule` API、GatedDeltaNet 论文、FLA/GatedDeltaNet 相关实现文档
- 创建概念页：`wiki/concepts/Chunked Gated Delta Rule.md`
- 本次 query 澄清：`chunk_gated_delta_rule` 里的 `chunk` 不是 RAG 文本切片，也不是 serving 层的 `Chunked Prefill`，而是算子内部沿时间/token 维切块。它把 Gated Delta Rule 的长递推链拆成块内矩阵化并行 + 块间 state 传递，主要服务 prefill/training 等长序列并行计算。

## [2026-06-09] query | MTP 层结构

- 读取索引页：`wiki/index.md`
- 读取概念页：`wiki/concepts/Multi-Token Prediction.md`、`wiki/concepts/MTP Drafter.md`
- 读取原始资料：`raw/articles/LLM提速利器：投机推理的原理与常见方案.md`、`raw/articles/RTP-LLM：阿里开源工业级 LLM 推理引擎，模型加载提速 6.3 倍、TTFT 降低 37%，吞吐量领先 vLLM 与 SGLang！.md`、`raw/articles/Gemma 4：Drafter 详解.md`
- 更新概念页：`wiki/concepts/Multi-Token Prediction.md`
- 本次 query 将 MTP 层结构拆成三种口径：最简单的共享 trunk + 多个未来 token 输出头；DeepSeek-V3 风格的顺序 MTP module，融合主模型 hidden state 与未来 token embedding 后经过轻量 block 逐步预测更远 token；Gemma 4 风格的独立小 drafter，复用 target activation / KV cache 后生成 draft token。

## [2026-06-09] query | MTP 与投机解码关系

- 读取索引页：`wiki/index.md`
- 读取概念页：`wiki/concepts/Speculative Decoding.md`、`wiki/concepts/MTP Drafter.md`
- 读取来源页：`wiki/sources/Gemma 4：Drafter 详解.md`、`wiki/sources/LLM提速利器：投机推理的原理与常见方案.md`、`wiki/sources/RTP-LLM.md`
- 创建概念页：`wiki/concepts/Multi-Token Prediction.md`
- 更新概念页：`wiki/concepts/Speculative Decoding.md`、`wiki/concepts/MTP Drafter.md`
- 本次 query 澄清：MTP 是 `Multi-Token Prediction`，可以是训练辅助目标，也可以在推理中作为候选 token 生成机制；投机解码是“候选生成 + target 验证 + 接受/回退”的执行框架。MTP 只有被用作 drafter/proposer 并交给 target model 验证时，才是投机解码的一种实现路线。

## [2026-06-09] query | EP all-to-all 与 EP/TP size 关系

- 读取索引页：`wiki/index.md`
- 读取/更新概念页：`wiki/concepts/Expert Parallelism.md`、`wiki/concepts/集合通信.md`
- 参考概念页：`wiki/concepts/MoE.md`、`wiki/concepts/Tensor Parallelism.md`、`wiki/concepts/DP Attention.md`
- 本次 query 澄清：EP 使用 all-to-all 是因为每个 rank 的 token 会根据 router 被动态发送到任意 expert 所在 rank，通信是多对多 activation dispatch / combine，而不是 TP 式 partial result all-reduce。`EP size` 和 `TP size` 切分维度不同，不要求相等；单机单副本 serving 中 `EP=TP` 常见，但在 DP/DPA、跨节点或 hybrid MoE parallel 下会分开设计。

## [2026-06-09] query | SP 下 attention 依赖如何保证

- 读取/更新概念页：`wiki/concepts/Sequence Parallelism.md`
- 本次 query 澄清：SP 将部分激活沿 token/sequence 维保存为 `[T/P,H]`，但标准 causal self-attention 不能只看本地 token shard；常见 TP+SP 实现会在 attention 或 column-parallel linear 前 all-gather 成完整 `[T,H]` / 完整 K/V 视图，做完 attention output projection 后再 reduce-scatter 回 `[T/P,H]`。真正把 attention 序列维本身分布式计算并交换 K/V block 的方案应和 Context Parallelism、Ring Attention、Ulysses 等区分。

## [2026-06-09] query | TP 中输入激活是否复制

- 更新概念页：`wiki/concepts/Tensor Parallelism.md`
- 本次 query 澄清：常见 Megatron-style TP 里，Transformer 子层边界处的 hidden activation 往往是每个 TP rank 都有完整 `[tokens, hidden]`；TP 主要切 column/row linear 权重，并让中间激活 shard 化，row-parallel 输出后再 all-reduce。若启用 Sequence Parallelism，激活更多沿 token/sequence 维切为 `[tokens_local, hidden]`，而不是所有子层统一把 hidden 维切成 `[tokens, hidden/TP]`。

## [2026-06-09] query | 大 EP / Expert Parallelism 解释

- 读取索引页：`wiki/index.md`
- 读取概念页：`wiki/concepts/MoE.md`、`wiki/concepts/Tensor Parallelism.md`、`wiki/concepts/DP Attention.md`
- 创建概念页：`wiki/concepts/Expert Parallelism.md`
- 更新概念页：`wiki/concepts/MoE.md`、`wiki/concepts/Tensor Parallelism.md`、`wiki/concepts/DP Attention.md`
- 本次 query 将口语里的“大 EP”解释为 `EP size` 开得较大的 MoE 专家并行：expert 按 expert 维度分散到很多 GPU / rank，token 根据 router 结果跨卡发送到 expert 所在设备计算；收益是分散 expert 权重与提升系统吞吐，代价是 token dispatch / all-to-all、负载不均、小 batch GEMM 和跨节点 tail effect。

## [2026-06-09] query | Qwen3.5-MoE TP8 shape

- 读取/更新概念页：`wiki/concepts/MoE.md`
- 本次 query 补充 Qwen3.5-MoE 在 `TP=8` 下的 MoE shape 账本：router 在该口径下按复制理解，输出 `[T,512]` 与 top-k `[T,10]`；routed expert 的 `gate_up_proj [512,2048,4096]` 按 intermediate 维切为每 rank `[512,256,4096]`，`down_proj [512,4096,1024]` 切为 `[512,4096,128]`；每个 expert 的本地中间激活为 `[n_e,128]`，down 后得到 `[n_e,4096]` partial，再经 TP all-reduce 合成完整 `[n_e,4096]`。

## [2026-06-09] query | Qwen3.5-MoE 计算流程与 hidden/intermediate 维度

- 读取索引页：`wiki/index.md`
- 读取概念页：`wiki/concepts/MoE.md`
- 参考官方 Hugging Face Transformers `qwen3_5_moe` 配置与建模源码
- 更新概念页：`wiki/concepts/MoE.md`
- 本次 query 将给定 `Qwen3_5MoeForConditionalGeneration` config 落到 shape 口径：文本侧 `hidden_size=4096` 是 decoder 主干宽度；`moe_intermediate_size=1024` 是每个 routed expert 的 SwiGLU 中间宽度；`num_experts=512` 且 `num_experts_per_tok=10` 表示每个 token 只路由到 10 个专家，并额外经过 shared expert。视觉侧 `hidden_size=1152`、`intermediate_size=4304` 属于 vision encoder 内部，`out_hidden_size=4096` 用于对齐文本主干。

## [2026-06-09] ingest | RTP-LLM：阿里开源工业级 LLM 推理引擎，模型加载提速 6.3 倍、TTFT 降低 37%，吞吐量领先 vLLM 与 SGLang！

- 读取原始资料：`raw/articles/RTP-LLM：阿里开源工业级 LLM 推理引擎，模型加载提速 6.3 倍、TTFT 降低 37%，吞吐量领先 vLLM 与 SGLang！.md`
- 创建来源页：`wiki/sources/RTP-LLM.md`
- 创建实体页：`wiki/entities/RTP-LLM.md`
- 创建实体页：`wiki/entities/阿里巴巴.md`
- 创建概念页：`wiki/concepts/分层 KV Cache.md`
- 更新概念页：`wiki/concepts/PD分离.md`、`wiki/concepts/KV Cache.md`、`wiki/concepts/Prefix Caching.md`、`wiki/concepts/缓存感知路由.md`、`wiki/concepts/Speculative Decoding.md`、`wiki/concepts/混合精度训练与推理.md`
- 更新实体页：`wiki/entities/vLLM.md`、`wiki/entities/SGLang.md`、`wiki/entities/Qwen VL.md`
- 本次 ingest 将 RTP-LLM 整理为生产级推理 serving 系统案例：其价值点不只是某个 kernel，而是文件顺序驱动模型加载、中心化调度、跨 worker 前缀匹配、分层 KV cache、PD 分离、模块化推测解码、KV cache 量化和多模态 EPD 解耦的组合。文中的性能数字均保留为来源声称，后续引用需补模型、硬件、并行配置、流量形态和框架版本。

## [2026-06-08] ingest | 还在手写CUDA内核？CODA来了！LLM和新手也能让Transformer跑出光速

- 读取原始资料：`raw/articles/还在手写CUDA内核？CODA来了！LLM和新手也能让Transformer跑出光速.md`
- 创建来源页：`wiki/sources/还在手写CUDA内核？CODA来了！LLM和新手也能让Transformer跑出光速.md`
- 创建概念页：`wiki/concepts/CODA.md`
- 更新概念页：`wiki/concepts/算子融合.md`、`wiki/concepts/CUDA Kernel.md`、`wiki/concepts/RMSNorm.md`、`wiki/concepts/Triton.md`、`wiki/concepts/Torch Compile.md`
- 本次 ingest 将 CODA 整理为“围绕 GEMM epilogue 的代数重写 + 融合抽象”：它不是简单把相邻 PyTorch op 拼大，而是利用 Transformer 中部分 memory-bound 小操作的代数性质，将 RMSNorm、SwiGLU、RoPE、残差、交叉熵等重写进 `GEMM + epilogue` 程序，减少中间张量 HBM 往返。文章中的 `1.6x-1.8x` backward 加速和 `5%-20%` Transformer 层前向加速均标记为待按原论文、代码仓库和 benchmark 配置核实。

## [2026-05-17] query | Engram O(1) 查表与静态记忆表理解

- 读取实体页：`wiki/entities/Engram.md`
- 读取概念页：`wiki/concepts/Conditional Memory.md`
- 更新实体页：`wiki/entities/Engram.md`
- 更新概念页：`wiki/concepts/Conditional Memory.md`
- 本次 query 将 Engram 的大规模静态记忆表补充为“以压缩后局部 `N-gram` 为 key 的超大 embedding table”理解：表项是可训练参数，训练时只更新命中的 rows；推理时通过固定 hash 计算 memory slot 并数组索引访问，因此 lookup 是 `O(1)`。同时补充它与普通 token embedding、RAG 和 KV cache 的边界。

## [2026-05-17] ingest | 陈巍：DeepSeek 开源Day（1）-FlashMLA 深入分析（收录于：DeepSeek技术详解系列）

- 读取原始资料：`raw/articles/陈巍：DeepSeek 开源Day（1）-FlashMLA 深入分析（收录于：DeepSeek技术详解系列）.md`
- 创建来源页：`wiki/sources/陈巍：DeepSeek 开源Day（1）-FlashMLA 深入分析（收录于：DeepSeek技术详解系列）.md`
- 创建概念页：`wiki/concepts/FlashMLA.md`
- 创建实体页：`wiki/entities/陈巍.md`
- 更新概念页：`wiki/concepts/MLA.md`、`wiki/concepts/KV Cache.md`、`wiki/concepts/FlashAttention.md`、`wiki/concepts/CUDA Kernel.md`
- 更新实体页：`wiki/entities/DeepSeek-AI.md`
- 本次 ingest 将 FlashMLA 整理为 DeepSeek MLA decode backend / kernel 线索：它把 latent KV cache、paged KV cache、变长序列、Split-KV 和 Hopper/SM90 kernel 优化结合起来，使 MLA 的 KV 压缩收益能在长上下文 serving 中落地。原文中的 `3000 GB/s`、`580 TFLOPS`、具体文件名和函数签名均标记为待按官方 repo 与 benchmark 核实。

## [2026-05-15] query | DP Attention 具体执行逻辑

- 读取/参考：`wiki/concepts/MLA.md`、`wiki/concepts/DP Attention.md`、`wiki/concepts/Tensor Parallelism.md`
- 参考官方文档：SGLang `DP, DPA and SGLang DP Router`
- 本次 query 将 `DP Attention` 解释为 attention component 级别的 data parallel：普通 TP 在 MLA 模型上容易让每个 TP rank 都保存同一请求的 latent KV cache；DPA 则把请求/batch 分给不同 DP attention replica，每个 replica 独立执行 prefill/decode attention 并维护自己的 KV cache，避免跨 TP rank 复制同一份 KV。对于 DeepSeek MoE 类模型，常见组合是 attention 用 DPA，MoE experts 用 EP，服务层再用 cache-aware router 做请求分发。

## [2026-05-15] query | MLA 是否等同 MQA 与 TP/DPA 关系

- 读取概念页：`wiki/concepts/MLA.md`
- 读取概念页：`wiki/concepts/Tensor Parallelism.md`
- 读取概念页：`wiki/concepts/DP Attention.md`
- 读取来源页：`wiki/sources/MLA与DP Attention面试整理.md`
- 本次 query 澄清：`MLA` 的 latent KV cache 看起来像共享 KV，但不等同于 `MQA`。`MQA` 是多个 query heads 共享同一个或少数几个实际 K/V head；`MLA` 是缓存共享的低维 `c^KV`，每个 query head 仍通过各自的 `W_UK_i / W_UV_i` 或吸收后的投影获得不同的 attention score/value 路径。多 GPU serving 中，普通 TP 可以切 Q/O/MLP 等权重，但 attention 侧如果每个 TP rank 都复制 latent KV cache 会浪费显存；因此 DeepSeek/MLA 类模型常结合 `DP Attention`，让 attention/KV cache 按 DP replica 管理，同时权重侧再与 TP/EP 等策略组合。

## [2026-05-15] query | MLA 公式与推理加速机制

- 读取索引页：`wiki/index.md`
- 读取概念页：`wiki/concepts/MLA.md`
- 读取概念页：`wiki/concepts/KV Cache.md`
- 读取概念页：`wiki/concepts/Roofline 模型.md`
- 本次 query 将 `MLA` 解释为“低维 latent KV cache + decoupled RoPE + 矩阵吸收”的组合：训练/数学上可由 latent `c^KV` 还原 content K/V，但推理中不显式缓存完整 per-head K/V，而是把 `W_UK` 吸收到 query 侧、把 `W_UV` 延后到 value 聚合之后，从而把 decode attention 的 HBM 读取从完整 K/V cache 降到 latent cache 加小型 RoPE key。该优化主要减少 memory traffic，提高 arithmetic intensity；真实性能取决于 kernel 是否高效复用 latent cache、batch/context/hardware/backend 等因素。

## [2026-05-14] ingest | vLLM皇冠上的明珠：深入浅出理解PagedAttention CUDA实现

- 读取原始资料：`raw/articles/vLLM皇冠上的明珠：深入浅出理解PagedAttention CUDA实现.md`
- 创建来源页：`wiki/sources/vLLM皇冠上的明珠：深入浅出理解PagedAttention CUDA实现.md`
- 创建实体页：`wiki/entities/方佳瑞.md`
- 更新概念页：`wiki/concepts/PagedAttention.md`
- 更新概念页：`wiki/concepts/KV Cache.md`
- 更新概念页：`wiki/concepts/FlashAttention.md`
- 更新实体页：`wiki/entities/vLLM.md`
- 本次 ingest 将该文中的 `PAv1` CUDA 并行算法视角整理入库：一个 thread block 负责一个 `sequence/head` 输出行，warp/thread group 遍历 paged KV cache 并完成 `QK -> softmax -> PV`；同时补充 K/V cache layout 差异、与 FlashAttention/FlashDecoding 的任务划分差异，以及 PAv1 长序列并行度、MQA/GQA KV 复用等版本相关待核实点。

## [2026-05-14] query | PagedAttention CUDA 计算流程

- 读取索引页：`wiki/index.md`
- 读取概念页：`wiki/concepts/PagedAttention.md`
- 读取概念页：`wiki/concepts/KV Cache.md`
- 读取来源页：`wiki/sources/PageAttention代码走读.md`
- 读取原始资料：`raw/articles/PageAttention代码走读.md`
- 读取原始资料：`raw/articles/vLLM皇冠上的明珠：深入浅出理解PagedAttention CUDA实现.md`
- 本次 query 将两篇文章合并为一条 decode kernel 流程：一个 CUDA thread block 负责一个 sequence/head 的输出行，先通过 `block_tables` 把逻辑 KV block 映射到 physical block，遍历历史 token 计算 `q · k` 并把 logits 放入 shared memory；随后在 block 内做 max/sum reduction 和 softmax；最后按 V cache layout 读取 value 并完成 `softmax(scores) @ V`，再跨 warp 合并写回 `out`。关键区分是：`CUDA thread block` 不是 `KV cache block`，`K cache` 与 `V cache` layout 不同是为了适配 QK 与 PV 两段不同的访存/并行模式。

## [2026-05-12] query | PagedAttention K/V cache layout

- 读取索引页：`wiki/index.md`
- 读取概念页：`wiki/concepts/PagedAttention.md`
- 读取原始资料：`raw/articles/PageAttention代码走读.md`
- 本次 query 聚焦 vLLM/PagedAttention 中 K cache 与 V cache 的物理布局差异：K cache 常见形状为 `[num_blocks, num_kv_heads, head_size / x, block_size, x]`，把 head_dim 按向量化宽度 `x` 分组；V cache 常见形状为 `[num_blocks, num_kv_heads, head_size, block_size]`，相当于在 block 内按 head_dim 行、token 列转置，以适配 `softmax(scores) @ V` 阶段沿 token 维的连续向量化读取。

## [2026-05-12] query | DDP 分布式训练面试考点

- 读取概念页：`wiki/concepts/数据并行.md`
- 读取概念页：`wiki/concepts/Torch Distributed.md`
- 读取概念页：`wiki/concepts/集合通信.md`
- 创建概念页：`wiki/concepts/DDP.md`
- 更新概念页：`wiki/concepts/数据并行.md`
- 更新概念页：`wiki/concepts/Torch Distributed.md`
- 更新索引页：`wiki/index.md`
- 本次 query 将 DDP 面试点整理为：`torchrun/init_process_group` 启动链路、`rank/local_rank/world_size`、`DistributedSampler`、全局 batch、autograd hook、bucket all-reduce 与通信计算重叠、`no_sync` 梯度累积、`find_unused_parameters/static_graph`、SyncBatchNorm、NCCL hang 排查和性能 profiling。

## [2026-05-12] query | 单卡 MoE 瓶颈与 grouped matmul

- 读取索引页：`wiki/index.md`
- 读取概念页：`wiki/concepts/MoE.md`
- 更新概念页：`wiki/concepts/MoE.md`
- 本次 query 补充单卡 MoE 视角：去掉跨卡 all-to-all 后，主要瓶颈转向 token dispatch/permutation、不规则 expert batch、小 GEMM launch overhead、Tensor Core 利用率和 expert 间 tail effect；`grouped matmul` 与 `batched matmul` 都位于 expert FFN 阶段，高性能 MoE 通常更适合用 grouped GEMM 处理不同 expert 的变长 `n_e`，batched matmul 更适合 padding 到固定 capacity 的实现。

## [2026-05-12] query | MoE 算子计算流程

- 读取索引页：`wiki/index.md`
- 读取既有报告：`output/reports/字节二面高压题拆解.md`
- 读取既有报告：`output/reports/面试经验.md`
- 读取既有报告：`output/reports/多卡与推理系统面试梳理.md`
- 读取原始资料：`raw/articles/Gemma 4 核心技术深度解析：PLE、Shared KV Cache 与全模态架构.md`
- 创建概念页：`wiki/concepts/MoE.md`
- 更新概念页：`wiki/concepts/CUDA Kernel.md`
- 本次 query 将 MoE 的执行路径整理为 `router projection -> softmax -> top-k routing -> capacity/load balancing -> token dispatch -> expert FFN -> weighted gather -> residual`，并补充了算子视角下的性能瓶颈：dispatch/gather、跨卡 all-to-all、expert batch 碎片化、负载不均和显存峰值。

## [2026-05-11] ingest | DeepSeekV4中RoPE设计解析

- 读取原始资料：`raw/articles/DeepSeekV4中RoPE设计解析.md`
- 创建来源页：`wiki/sources/DeepSeekV4中RoPE设计解析.md`
- 创建概念页：`wiki/concepts/CSA-HCA.md`
- 创建实体页：`wiki/entities/DeepSeek V4.md`
- 更新概念页：`wiki/concepts/RoPE.md`
- 更新概念页：`wiki/concepts/MLA.md`
- 更新概念页：`wiki/concepts/KV Cache.md`
- 更新实体页：`wiki/entities/DeepSeek-AI.md`
- 更新实体页：`wiki/entities/kaiyuan.md`
- 本次 ingest 将 DeepSeek V4 解析中的压缩 attention RoPE 设计整理为可复用条目：MLA 的 decoupled RoPE 用于解释共享 KV 下避免 V 被位置污染；CSA/HCA 中压缩 KV 倾向压缩后按块标定位置再旋转，HCA 示例采用 `128 * t` 起始位置；若 V 路径被旋转，输出 O 需要逆旋转以减少绝对位置项。`DeepSeek V4`、`CSA/HCA` 与 `C128A` 具体命名和实现细节已标记为待按源码核实。

## [2026-05-11] ingest | 彻底搞懂RoPE计算原理：从1D到3D

- 读取原始资料：`raw/articles/彻底搞懂RoPE计算原理：从1D到3D.md`
- 创建来源页：`wiki/sources/彻底搞懂RoPE计算原理：从1D到3D.md`
- 创建概念页：`wiki/concepts/M-RoPE.md`
- 创建实体页：`wiki/entities/kaiyuan.md`
- 创建实体页：`wiki/entities/Qwen VL.md`
- 更新概念页：`wiki/concepts/RoPE.md`
- 本次 ingest 将 RoPE 的二维旋转直觉、多维旋转平面拆分、`rotate_half` 工程配对、视觉 2D RoPE、Qwen VL 系列 M-RoPE 与 Interleaved-MRoPE 整理为可链接知识条目。未发现与现有 `RoPE` / `Dual RoPE` 页面直接冲突；原文代码块存在少量排版损坏，已标记为后续需按源码核实。

## [2026-05-11] query | CUDA 算子分类与设计最佳实践

- 读取概念页：`wiki/concepts/CUDA Kernel.md`
- 读取来源页：`wiki/sources/CUDA优化维度框架.md`
- 读取来源页：`wiki/sources/你一定要知道：CUDA优化六要.md`
- 更新概念页：`wiki/concepts/CUDA Kernel.md`
- 本次 query 将常见手写算子按数据依赖和性能形态整理为 `pointwise / reduction / scan / GEMM / attention / gather-scatter / stencil / sort-topk / communication-adjacent`，并补入通用设计流程：先做 shape 与数据流账本，再用 roofline 判断瓶颈，随后决定并行粒度、数据驻留、tiling、归约模板、资源占用、融合边界、profiling 与 autotune。

## [2026-05-11] query | TP forward 通信量估算

- 读取概念页：`wiki/concepts/Tensor Parallelism.md`
- 读取概念页：`wiki/concepts/集合通信.md`
- 更新概念页：`wiki/concepts/Tensor Parallelism.md`
- 本次 query 将 Megatron-style TP 推理 forward 的通信量整理为面试公式：常见 Transformer layer 每层约两次 activation all-reduce，单次逻辑 payload 为 `M * H * dtype_bytes`；ring all-reduce 每 rank 单次发送通信量约 `2 * (P - 1) / P * M * H * dtype_bytes`，每层约 `4 * (P - 1) / P * M * H * dtype_bytes`，整模型再乘层数。Decode payload 小但同步高频，prefill payload 大但更容易被计算覆盖。

## [2026-05-11] query | 算子融合是否越大越好

- 读取概念页：`wiki/concepts/算子融合.md`
- 读取概念页：`wiki/concepts/CUDA Kernel.md`
- 读取概念页：`wiki/concepts/Tiling.md`
- 读取概念页：`wiki/concepts/Occupancy.md`
- 更新概念页：`wiki/concepts/算子融合.md`
- 本次 query 将面试追问整理为“融合边界”口径：算子融合的收益主要来自减少 launch 和中间张量 HBM 往返，但过度融合可能带来寄存器/shared memory 压力、occupancy 下降、register spilling、warp divergence、编译调试复杂度，以及不同阶段共用次优 tile/线程布局的问题；应先做数据流和 roofline 账本，再决定融合范围。

## [2026-05-11] query | PD 分离下 Chunked Prefill 是否仍有价值

- 读取索引页：`wiki/index.md`
- 读取概念页：`wiki/concepts/PD分离.md`
- 读取概念页：`wiki/concepts/vLLM V1 统一调度器.md`
- 读取概念页：`wiki/concepts/Continuous Batching.md`
- 参考官方文档：vLLM `Optimization and Tuning` 与 `Disaggregated Prefilling`
- 创建概念页：`wiki/concepts/Chunked Prefill.md`
- 更新概念页：`wiki/concepts/PD分离.md`
- 更新概念页：`wiki/concepts/Continuous Batching.md`
- 更新概念页：`wiki/concepts/vLLM V1 统一调度器.md`
- 本次 query 将面试追问整理为层级区分：PD 分离是资源池/架构隔离，Chunked Prefill 是 prefill 执行粒度和调度粒度控制。严格 PD 分离会削弱 chunked prefill 对 decode ITL 的直接保护作用，但不会使其失效；prefill pool 内部的 P99 TTFT、公平性、峰值显存、KV 传输流水化，以及条件路由下的 mixed path 仍可能需要 chunked prefill。

## [2026-05-11] ingest | MLA与DP Attention面试整理

- 创建原始资料：`raw/articles/MLA与DP Attention面试整理.md`
- 创建来源页：`wiki/sources/MLA与DP Attention面试整理.md`
- 创建概念页：`wiki/concepts/MLA.md`
- 更新概念页：`wiki/concepts/KV Cache.md`
- 更新概念页：`wiki/concepts/Roofline 模型.md`
- 更新概念页：`wiki/concepts/DP Attention.md`
- 更新实体页：`wiki/entities/DeepSeek-AI.md`
- 更新实体页：`wiki/entities/SGLang.md`
- 更新索引页：`wiki/index.md`
- 本次 ingest 将对话中的 `MHA/GQA/MLA` 算术强度、MLA 计算流程、decoupled RoPE、`W_UK/W_UV` 矩阵吸收、latency 瓶颈迁移和 `DP Attention` serving 策略整理成面试专题笔记；未发现与现有 wiki 的直接冲突，真实性能边界标记为需结合具体模型、硬件和 attention backend profiling。

## [2026-05-11] query | DP Attention 与 MLA serving

- 读取索引页：`wiki/index.md`
- 参考 SGLang 官方文档：`DP, DPA and SGLang DP Router`
- 创建概念页：`wiki/concepts/DP Attention.md`
- 更新概念页：`wiki/concepts/Tensor Parallelism.md`
- 更新实体页：`wiki/entities/SGLang.md`
- 本次 query 将 `DP Attention / DPA` 整理为系统并行策略：它不改变 attention 数学，而是在多 GPU serving 中重新组织 attention/KV cache 的分布，缓解 DeepSeek/MLA 类模型在普通 TP attention 下 latent KV cache 重复、batch size 受限的问题。它与 MLA 的关系是“模型结构压缩 KV cache + 系统策略避免并行复制浪费”。

## [2026-05-11] query | MLA 与 MHA decode 算术强度

- 读取索引页：`wiki/index.md`
- 读取概念页：`wiki/concepts/KV Cache.md`
- 读取概念页：`wiki/concepts/Roofline 模型.md`
- 读取概念页：`wiki/concepts/FlashAttention.md`
- 更新概念页：`wiki/concepts/Roofline 模型.md`
- 更新概念页：`wiki/concepts/KV Cache.md`
- 本次 query 将面试问题整理为 roofline 口径：标准 `MHA` decode attention 粗略约 `1 FLOP/byte`，通常 memory-bound；`GQA/MQA` 通过 KV 复用提高 intensity；`MLA` 通过压缩 KV cache 显著减少 HBM 读流量，在实现能高效复用 latent cache 时可能转向 compute-bound。该结论为面试级估算，真实边界需结合具体模型参数、dtype、硬件 ridge point 和 kernel 实现 profiling。

## [2026-05-08] ingest | PageAttention代码走读

- 读取原始资料：`raw/articles/PageAttention代码走读.md`
- 创建来源页：`wiki/sources/PageAttention代码走读.md`
- 更新概念页：`wiki/concepts/PagedAttention.md`
- 更新概念页：`wiki/concepts/KV Cache.md`
- 更新实体页：`wiki/entities/vLLM.md`
- 更新索引页：`wiki/index.md`
- 本次 ingest 将 `PageAttention代码走读` 原文与对话校正整理为可复用笔记：补入 prefill/decode 路径差异、`logical block / physical block / block table / slot_mapping`、decode kernel 中 `query` 与 `num_generation_tokens` 的含义、softmax 维度、K/V cache layout 差异、warp/thread group 分工和 `Copy-on-Write`。原文标题使用 `PageAttention`，wiki 概念页统一使用 `PagedAttention`；版本相关函数名和 kernel 参数标记为待按具体 commit 核实

## [2026-05-07] ingest | SGLang 与 vLLM 区别截图整理

- 创建原始资料：`raw/articles/SGLang 与 vLLM 区别截图整理.md`
- 创建来源页：`wiki/sources/SGLang 与 vLLM 区别截图整理.md`
- 创建概念页：`wiki/concepts/SGLang 与 vLLM 对比.md`
- 更新实体页：`wiki/entities/SGLang.md`
- 更新实体页：`wiki/entities/vLLM.md`
- 更新概念页：`wiki/concepts/LLM Programs.md`
- 更新概念页：`wiki/concepts/RadixAttention.md`
- 更新概念页：`wiki/concepts/PagedAttention.md`
- 更新索引页：`wiki/index.md`
- 本次 ingest 将用户提供的 `SGLang vs vLLM` 截图整理为可复用对比口径：图片大方向正确，但需避免把二者简化成“vLLM=简单问答、SGLang=Agent”。补充边界包括：`vLLM` 也支持多类复杂 serving 能力，`SGLang` 也可作为 production-level serving runtime；`RadixAttention` 和 structured output 的收益均依赖任务结构、缓存命中和约束形式

## [2026-05-07] ingest | SGLang：LLM推理引擎发展新方向

- 读取原始资料：`raw/articles/SGLang：LLM推理引擎发展新方向.md`
- 创建来源页：`wiki/sources/SGLang：LLM推理引擎发展新方向.md`
- 创建概念页：`wiki/concepts/LLM Programs.md`
- 创建概念页：`wiki/concepts/RadixAttention.md`
- 创建概念页：`wiki/concepts/Constrained Decoding.md`
- 更新实体页：`wiki/entities/SGLang.md`
- 更新实体页：`wiki/entities/vLLM.md`
- 更新实体页：`wiki/entities/TensorRT-LLM.md`
- 更新概念页：`wiki/concepts/KV Cache.md`
- 更新概念页：`wiki/concepts/Prefix Caching.md`
- 更新概念页：`wiki/concepts/Speculative Decoding.md`
- 更新索引页：`wiki/index.md`
- 未发现与现有 wiki 的直接冲突；本次主要把 `SGLang` 从普通 serving engine 扩展到 `LLM Programs runtime` 视角，并补入 `RadixAttention`、压缩 FSM constrained decoding 与 API speculative execution。`SGLang V2` 性能接近或超过 `TensorRT-LLM` 的说法保留为来源声称，待官方 benchmark 或本地复现实验核实

## [2026-05-07] ingest | Gemma 4：Drafter 详解

- 复制原始图片：`raw/images/Gemma 4 Drafter 详解/`
- 创建原始资料：`raw/articles/Gemma 4：Drafter 详解.md`
- 创建来源页：`wiki/sources/Gemma 4：Drafter 详解.md`
- 创建概念页：`wiki/concepts/MTP Drafter.md`
- 更新实体页：`wiki/entities/Gemma 4.md`
- 更新概念页：`wiki/concepts/Speculative Decoding.md`
- 更新概念页：`wiki/concepts/KV Cache.md`
- 更新概念页：`wiki/concepts/Shared KV Cache.md`
- 更新概念页：`wiki/concepts/Per-Layer Embeddings.md`
- 本次 ingest 将小红书 19 张截图整理为 raw article，并把 Gemma 4 `MTP Drafter` 作为独立概念入库；核对备注指出：`最高 3x`、target activation 复用、KV cache 共享和 E2B/E4B efficient embedder 与 Google 官方文章一致，但具体数值规格仍需按模型配置核实

## [2026-05-07] ingest | vLLM v0 与 vLLM v1 调度架构差异截图整理

- 创建原始资料：`raw/articles/vLLM v0 与 vLLM v1 调度架构差异截图整理.md`
- 创建来源页：`wiki/sources/vLLM v0 与 vLLM v1 调度架构差异截图整理.md`
- 创建概念页：`wiki/concepts/vLLM V1 统一调度器.md`
- 更新实体页：`wiki/entities/vLLM.md`
- 更新概念页：`wiki/concepts/Continuous Batching.md`
- 更新概念页：`wiki/concepts/PagedAttention.md`
- 本次 ingest 将用户提供的三张截图转写为 raw article，并把 `vLLM v0/v1` 调度差异整理成可复用概念页；核对备注指出：v0 开启 chunked prefill 后也可混合 prefill/decode，v1 的 `token quota` 应理解为每步动态 token 分配，且多 GPU 能力不能简化为只支持数据并行

## [2026-05-07] query | 量化剪枝推理瓶颈Nsight与异构集群面试整理

- 读取索引页：`wiki/index.md`
- 读取概念页：`wiki/concepts/Roofline 模型.md`
- 读取概念页：`wiki/concepts/PD分离.md`
- 读取既有报告：`output/reports/算子与GPU优化、推理优化补充.md`
- 读取既有报告：`output/reports/多卡GPU监控与SM执行模型面试整理.md`
- 参考外部资料：`GPTQ / AWQ / SmoothQuant / LLM.int8 / Marlin` 论文，NVIDIA Hopper/A100 官方资料，以及 H20 公开规格报道
- 创建查询报告：`output/reports/量化剪枝推理瓶颈Nsight与异构集群面试整理.md`
- 创建来源页：`wiki/sources/量化剪枝推理瓶颈Nsight与异构集群面试整理.md`
- 本次输出围绕量化、GPTQ/AWQ、剪枝/稀疏/蒸馏、推理瓶颈 roofline、Nsight 多卡分析、Marlin、PD 分离以及 A100/H20 异构集群差异形成一份面试专题稿；H20 规格和实习 PD 分离细节标记为待用户按真实环境核实
- 追加补充：数据预加载与 Paddle Fluid Dataset 抽象、Agent 沙箱秒级启动设计、推理显存优化优先级、TTFT 优化和投机解码；`Fluid` 与沙箱 GPU 隔离细节标记为待按实际面试上下文核实

## [2026-05-07] ingest | 多卡GPU监控与SM执行模型面试整理

- 整理查询报告：`output/reports/多卡GPU监控与SM执行模型面试整理.md`
- 创建来源页：`wiki/sources/多卡GPU监控与SM执行模型面试整理.md`
- 更新概念页：`wiki/concepts/Profiling.md`
- 更新概念页：`wiki/concepts/GPU执行模型.md`
- 更新概念页：`wiki/concepts/Occupancy.md`
- 更新概念页：`wiki/concepts/Warp Divergence.md`
- 更新概念页：`wiki/concepts/混合精度训练与推理.md`
- 更新概念页：`wiki/concepts/KV Cache.md`
- 更新概念页：`wiki/concepts/Continuous Batching.md`
- 本次 ingest 将连续两轮面试问答整理为可长期保存的 Obsidian 报告，并建立到 GPU profiling、SM/warp 执行模型、混合精度推理和 KV cache 的交叉引用；未发现与现有 wiki 的直接冲突

## [2026-05-07] query | SM、线程束与 LLM 推理指标关系

- 读取索引页：`wiki/index.md`
- 读取概念页：`wiki/concepts/GPU执行模型.md`
- 读取概念页：`wiki/concepts/Occupancy.md`
- 读取概念页：`wiki/concepts/Warp Divergence.md`
- 读取概念页：`wiki/concepts/CUDA内存层次.md`
- 读取概念页：`wiki/concepts/FlashAttention.md`
- 读取概念页：`wiki/concepts/KV Cache.md`
- 更新概念页：`wiki/concepts/GPU执行模型.md`
- 更新概念页：`wiki/concepts/Occupancy.md`
- 更新概念页：`wiki/concepts/Warp Divergence.md`
- 本次 query 围绕 `SM / warp / occupancy / SM Active / SM Issue` 的区别，以及它们如何映射到 LLM prefill、decode、GEMM、FlashAttention、KV cache 和变长序列场景展开

## [2026-05-07] query | 多卡集群 GPU 指标监测与 LLM 推理退化诊断

- 读取索引页：`wiki/index.md`
- 读取日志页：`wiki/log.md`
- 读取概念页：`wiki/concepts/Profiling.md`
- 读取概念页：`wiki/concepts/GPU执行模型.md`
- 读取概念页：`wiki/concepts/混合精度训练与推理.md`
- 读取概念页：`wiki/concepts/Roofline 模型.md`
- 读取既有报告：`output/reports/算子与GPU优化、推理优化补充.md`
- 更新概念页：`wiki/concepts/Profiling.md`
- 本次 query 围绕多卡 GPU 指标监控、`nvidia-smi` 显存口径、`Tensor Active / FP32 pipe active / BF16 pipe active` 的解释，以及 LLM 推理是否因 dtype、shape、layout 不匹配退化到低效 kernel 路径展开

## [2026-05-06] ingest | CUDA内存层次与动态共享内存问答整理

- 创建原始资料：`raw/articles/CUDA内存层次与动态共享内存问答整理.md`
- 创建来源页：`wiki/sources/CUDA内存层次与动态共享内存问答整理.md`
- 创建概念页：`wiki/concepts/CUDA内存层次.md`
- 创建概念页：`wiki/concepts/动态共享内存.md`
- 更新概念页：`wiki/concepts/CUDA Kernel.md`
- 更新概念页：`wiki/concepts/GPU执行模型.md`
- 更新概念页：`wiki/concepts/Occupancy.md`
- 更新概念页：`wiki/concepts/Bank Conflict.md`
- 更新概念页：`wiki/concepts/内存合并访问.md`
- 更新索引页：`wiki/index.md`
- 未发现与现有 wiki 的直接冲突；本次主要把 CUDA kernel launch 第三个参数、`extern __shared__`、静态/动态 shared memory、CUDA memory hierarchy、SM 示意图边界和 occupancy 直觉整理为可追溯页面

## [2026-05-06] ingest | Attention Residuals

- 读取原始资料：`raw/papers/2603.15031v1.pdf`
- 参考已有相关来源页：`wiki/sources/Kimi新作《Attention Residuals》：对Transformer中残差结构的调整.md`
- 创建来源页：`wiki/sources/Attention Residuals.md`
- 更新概念页：`wiki/concepts/Attention Residuals.md`
- 更新概念页：`wiki/concepts/PreNorm Dilution.md`
- 更新概念页：`wiki/concepts/流水线并行.md`
- 更新概念页：`wiki/concepts/Scaling Laws.md`
- 更新实体页：`wiki/entities/Moonshot AI.md`
- 更新索引页：`wiki/index.md`
- 未发现与现有 wiki 的直接冲突；本次主要把 `Attention Residuals` 论文本体作为一手来源单独入库，并补入 depth-wise linear/softmax attention 视角、pseudo-query 零初始化、RMSNorm key、cross-stage caching、two-phase computation 与 scaling-law 实验边界

## [2026-04-30] ingest | LLM提速利器：投机推理的原理与常见方案

- 读取原始资料：`raw/articles/LLM提速利器：投机推理的原理与常见方案.md`
- 创建来源页：`wiki/sources/LLM提速利器：投机推理的原理与常见方案.md`
- 更新概念页：`wiki/concepts/Speculative Decoding.md`
- 更新实体页：`wiki/entities/vLLM.md`
- 未发现与现有 wiki 的直接冲突；本次主要把 `Speculative Decoding` 从“draft-target 基本定义”扩展到“方案分类 / 框架代价 / vLLM 使用面”视角

## [2026-04-29] ingest | 推理的非确定性运算及vLLMSGLang控制方式

- 读取原始资料：`raw/articles/推理的非确定性运算及vLLMSGLang控制方式.md`
- 创建来源页：`wiki/sources/推理的非确定性运算及vLLMSGLang控制方式.md`
- 创建概念页：`wiki/concepts/确定性推理.md`
- 更新概念页：`wiki/concepts/Continuous Batching.md`
- 更新实体页：`wiki/entities/vLLM.md`
- 更新实体页：`wiki/entities/SGLang.md`
- 未发现与现有 wiki 的直接冲突；本次主要补入了“推理系统为何即使固定 seed 也可能不复现”以及 `vLLM / SGLang` 在确定性推理上的工程控制方式

## [2026-04-28] ingest | CUDA优化维度框架

- 读取原始资料：`raw/articles/CUDA优化维度框架.md`
- 创建来源页：`wiki/sources/CUDA优化维度框架.md`
- 更新概念页：`wiki/concepts/内存合并访问.md`
- 更新概念页：`wiki/concepts/Bank Conflict.md`
- 更新概念页：`wiki/concepts/Occupancy.md`
- 更新概念页：`wiki/concepts/Tiling.md`
- 更新概念页：`wiki/concepts/Warp Divergence.md`
- 更新概念页：`wiki/concepts/Tail Effect.md`
- 更新概念页：`wiki/concepts/CUDA Kernel.md`
- 更新概念页：`wiki/concepts/GPU执行模型.md`
- 更新概念页：`wiki/concepts/Profiling.md`
- 未发现与现有 wiki 的直接冲突；本次主要把既有 CUDA 条目从“性能原则”进一步推进到“诊断规则 / 数值估算 / profiler 信号”视角

## [2026-04-28] query | 算子与GPU优化、推理优化补充

- 读取索引页：`wiki/index.md`
- 读取日志页：`wiki/log.md`
- 读取概念页：`wiki/concepts/CUDA Kernel.md`
- 读取概念页：`wiki/concepts/算子融合.md`
- 读取概念页：`wiki/concepts/Profiling.md`
- 读取概念页：`wiki/concepts/FlashAttention.md`
- 读取概念页：`wiki/concepts/KV Cache.md`
- 读取概念页：`wiki/concepts/Occupancy.md`
- 读取概念页：`wiki/concepts/Roofline 模型.md`
- 读取概念页：`wiki/concepts/Tiling.md`
- 读取概念页：`wiki/concepts/PagedAttention.md`
- 读取来源页：`wiki/sources/斯坦福CS336 Lecture 5 - GPUs.md`
- 读取来源页：`wiki/sources/斯坦福CS336 Lecture 6 - Benchmarking, Profiling, and Kernel Writing.md`
- 读取来源页：`wiki/sources/你一定要知道：CUDA优化六要.md`
- 读取来源页：`wiki/sources/LLM推理优化核心技术.md`
- 生成查询报告：`output/reports/算子与GPU优化、推理优化补充.md`
- 创建概念页：`wiki/concepts/混合精度训练与推理.md`
- 更新概念页：`wiki/concepts/Profiling.md`
- 更新概念页：`wiki/concepts/CUDA Kernel.md`
- 更新概念页：`wiki/concepts/算子融合.md`
- 更新概念页：`wiki/concepts/FlashAttention.md`
- 更新概念页：`wiki/concepts/KV Cache.md`
- 参考外部资料：`NVIDIA Mixed Precision / Nsight Systems / Nsight Compute 官方文档` 与 `FlashAttention` 论文链接
- 本次输出围绕 `特定 shape 调优 / 算子融合 / 混合精度 / Nsight 工具链 / KV Cache / FlashAttention` 形成了一份可面试复述、也可回链到 wiki 的专题报告；未发现与现有 wiki 的直接冲突

## [2026-04-23] ingest | Model Runner V2 A Modular and Faster Core for vLLM

- 读取原始资料：`raw/articles/Model Runner V2 A Modular and Faster Core for vLLM.md`
- 创建来源页：`wiki/sources/Model Runner V2 A Modular and Faster Core for vLLM.md`
- 创建概念页：`wiki/concepts/持久批处理.md`
- 创建实体页：`wiki/entities/vLLM Team.md`
- 更新实体页：`wiki/entities/vLLM.md`
- 更新概念页：`wiki/concepts/Continuous Batching.md`
- 未发现与现有 wiki 的直接冲突；本次主要把 `vLLM` 条目从 `PagedAttention / Continuous Batching` 扩展到执行核心重构视角，补入了 `MRV2`、`GPU-native input preparation` 和 `async-first` 这条主线

## [2026-04-23] query | 推理系统专题面试稿

- 读取索引页：`wiki/index.md`
- 读取概念页：`wiki/concepts/KV Cache.md`
- 读取概念页：`wiki/concepts/PagedAttention.md`
- 读取概念页：`wiki/concepts/Continuous Batching.md`
- 读取概念页：`wiki/concepts/Speculative Decoding.md`
- 读取实体页：`wiki/entities/TensorRT-LLM.md`
- 生成查询报告：`output/reports/推理系统专题面试稿.md`
- 更新概念页：`wiki/concepts/PagedAttention.md`
- 更新概念页：`wiki/concepts/Continuous Batching.md`
- 更新实体页：`wiki/entities/TensorRT-LLM.md`
- 本次输出围绕 `KV Cache / PagedAttention / Copy-on-Write / Batch Size / P99 延迟优化 / Speculative Decoding / TensorRT-LLM / 推理引擎调优` 形成了一份可直接复述的专题稿，并把高价值结论回填到相关页面

## [2026-04-23] query | 字节二面代码模板落地

- 基于报告：`output/reports/字节二面高压题拆解.md`
- 生成代码文件：`output/code/bytedance_pressure_round_modules.py`
- 生成测试文件：`output/code/test_bytedance_pressure_round_modules.py`
- 代码覆盖：`MHA`、`MoE`、`MLA`、`reduce`
- 运行验证：`python3 output/code/test_bytedance_pressure_round_modules.py`
- 运行验证：`python3 output/code/bytedance_pressure_round_modules.py`
- 备注：代码以“本地可运行、便于手撕复习”为目标，优先保证 shape 清晰和最小实现，而非生产级性能

## [2026-04-23] query | 字节二面高压题拆解

- 读取索引页：`wiki/index.md`
- 读取概念页：`wiki/concepts/FlashAttention.md`
- 读取概念页：`wiki/concepts/Online Softmax.md`
- 读取概念页：`wiki/concepts/CUDA Kernel.md`
- 读取概念页：`wiki/concepts/Block Reduce.md`
- 读取概念页：`wiki/concepts/Warp Shuffle Reduce.md`
- 读取概念页：`wiki/concepts/KV Cache.md`
- 读取既有报告：`output/reports/面试经验.md`
- 读取既有报告：`output/reports/大模型系统面试题全答.md`
- 生成查询报告：`output/reports/字节二面高压题拆解.md`
- 本次输出围绕 `linear attention / MoE / MHA / MLA / DeepSeek-V3 / reduce / heap sort` 给出一版高压面拆解，重点补了可手撕的最小代码模板以及 `参数量 / FLOPs / 访存` 的口算框架

## [2026-04-23] query | AI Infra面试题全答（二）

- 读取索引页：`wiki/index.md`
- 读取概念页：`wiki/concepts/数据并行.md`
- 读取概念页：`wiki/concepts/Tensor Parallelism.md`
- 读取概念页：`wiki/concepts/流水线并行.md`
- 读取概念页：`wiki/concepts/ZeRO.md`
- 读取概念页：`wiki/concepts/Torch Distributed.md`
- 读取概念页：`wiki/concepts/集合通信.md`
- 读取概念页：`wiki/concepts/KV Cache.md`
- 读取概念页：`wiki/concepts/PagedAttention.md`
- 读取概念页：`wiki/concepts/Continuous Batching.md`
- 读取概念页：`wiki/concepts/FlashAttention.md`
- 读取概念页：`wiki/concepts/Profiling.md`
- 读取实体页：`wiki/entities/NCCL.md`
- 读取实体页：`wiki/entities/vLLM.md`
- 读取实体页：`wiki/entities/SGLang.md`
- 读取实体页：`wiki/entities/TensorRT-LLM.md`
- 读取既有报告：`output/reports/大模型系统面试题全答.md`
- 读取既有报告：`output/reports/多卡与推理系统面试梳理.md`
- 生成查询报告：`output/reports/AI Infra面试题全答（二）.md`
- 本次输出补齐了更偏平台、参数服务器、调度、存储、MLOps、管理协作和行为面的题目；其中部分题采用了“可替换模板”形式，便于后续用个人真实经历替换

## [2026-04-23] query | 大模型系统面试题全答

- 读取索引页：`wiki/index.md`
- 读取概念页：`wiki/concepts/Roofline 模型.md`
- 读取概念页：`wiki/concepts/数据并行.md`
- 读取概念页：`wiki/concepts/Tensor Parallelism.md`
- 读取概念页：`wiki/concepts/流水线并行.md`
- 读取概念页：`wiki/concepts/ZeRO.md`
- 读取概念页：`wiki/concepts/Torch Distributed.md`
- 读取概念页：`wiki/concepts/集合通信.md`
- 读取概念页：`wiki/concepts/KV Cache.md`
- 读取概念页：`wiki/concepts/PagedAttention.md`
- 读取概念页：`wiki/concepts/Continuous Batching.md`
- 读取概念页：`wiki/concepts/FlashAttention.md`
- 读取概念页：`wiki/concepts/Speculative Decoding.md`
- 读取实体页：`wiki/entities/NCCL.md`
- 读取实体页：`wiki/entities/vLLM.md`
- 读取实体页：`wiki/entities/SGLang.md`
- 读取实体页：`wiki/entities/TensorRT-LLM.md`
- 读取既有报告：`output/reports/面试经验.md`
- 读取既有报告：`output/reports/多卡与推理系统面试梳理.md`
- 读取既有报告：`output/reports/大模型系统面试题地图.md`
- 生成查询报告：`output/reports/大模型系统面试题全答.md`
- 本次输出按题单顺序给出一版可面试复述的全答，覆盖概念题、系统设计题、行为题和手写题；其中量化、大规模集群和平台工程部分仍属于高层答法，后续可继续拆专题

## [2026-04-23] query | 大模型系统面试题地图

- 读取索引页：`wiki/index.md`
- 读取概念页：`wiki/concepts/Roofline 模型.md`
- 读取概念页：`wiki/concepts/数据并行.md`
- 读取概念页：`wiki/concepts/Tensor Parallelism.md`
- 读取概念页：`wiki/concepts/流水线并行.md`
- 读取概念页：`wiki/concepts/ZeRO.md`
- 读取概念页：`wiki/concepts/Torch Distributed.md`
- 读取概念页：`wiki/concepts/集合通信.md`
- 读取概念页：`wiki/concepts/KV Cache.md`
- 读取概念页：`wiki/concepts/PagedAttention.md`
- 读取概念页：`wiki/concepts/Continuous Batching.md`
- 读取概念页：`wiki/concepts/FlashAttention.md`
- 读取概念页：`wiki/concepts/Speculative Decoding.md`
- 读取实体页：`wiki/entities/NCCL.md`
- 读取实体页：`wiki/entities/vLLM.md`
- 读取实体页：`wiki/entities/SGLang.md`
- 读取实体页：`wiki/entities/TensorRT-LLM.md`
- 读取既有报告：`output/reports/面试经验.md`
- 读取既有报告：`output/reports/多卡与推理系统面试梳理.md`
- 生成查询报告：`output/reports/大模型系统面试题地图.md`
- 本次输出的目标不是逐题作答，而是把题单压缩成“硬件性能 -> 分布式训练 -> 推理系统 -> 平台工程”四层知识地图，并标出当前 wiki 的覆盖区与空白区

## [2026-04-23] ingest | 美团一面：请介绍 vLLM PageAttention

- 读取原始资料：`raw/articles/美团一面：请介绍 vLLM PageAttention.md`
- 创建来源页：`wiki/sources/美团一面：请介绍 vLLM PageAttention.md`
- 更新概念页：`wiki/concepts/PagedAttention.md`
- 更新概念页：`wiki/concepts/KV Cache.md`
- 更新实体页：`wiki/entities/vLLM.md`
- 未发现与现有 wiki 的直接冲突，本次主要把 `PagedAttention` 从“分页式 KV 管理”推进到“logical block / physical block / block table + prefill/decode 运行流程”视角

## [2026-04-23] query | 多卡与推理系统面试梳理

- 读取索引页：`wiki/index.md`
- 读取概念页：`wiki/concepts/Tensor Parallelism.md`
- 读取概念页：`wiki/concepts/集合通信.md`
- 读取概念页：`wiki/concepts/Torch Distributed.md`
- 读取概念页：`wiki/concepts/Continuous Batching.md`
- 读取概念页：`wiki/concepts/KV Cache.md`
- 读取概念页：`wiki/concepts/PD分离.md`
- 读取概念页：`wiki/concepts/Prefix Caching.md`
- 读取概念页：`wiki/concepts/缓存感知路由.md`
- 读取概念页：`wiki/concepts/PagedAttention.md`
- 读取实体页：`wiki/entities/NCCL.md`
- 读取实体页：`wiki/entities/vLLM.md`
- 读取实体页：`wiki/entities/SGLang.md`
- 读取既有报告：`output/reports/面试经验.md`
- 生成查询报告：`output/reports/多卡与推理系统面试梳理.md`
- 本次输出以面试口径为主，重点串联 `TP 通信原语 -> MoE/EP -> Continuous Batching 与 KV Cache -> 单卡 P/D 衔接 -> PD 解耦与分离 -> Prefix Caching 执行路径`
- 备注：`EP` 与 `PD 解耦 vs PD 分离` 目前仍主要是基于现有条目做的工程归纳，后续可补独立概念页或来源

## [2026-04-23] ingest | 秋招CUDA手撕题复盘（附代码）

- 读取原始资料：`raw/articles/秋招CUDA手撕题复盘（附代码）.md`
- 创建来源页：`wiki/sources/秋招CUDA手撕题复盘（附代码）.md`
- 创建概念页：`wiki/concepts/Warp Shuffle Reduce.md`
- 创建概念页：`wiki/concepts/Block Reduce.md`
- 创建概念页：`wiki/concepts/Grid-stride Loop.md`
- 创建概念页：`wiki/concepts/RMSNorm.md`
- 创建概念页：`wiki/concepts/Histogram.md`
- 更新概念页：`wiki/concepts/CUDA Kernel.md`
- 更新概念页：`wiki/concepts/Online Softmax.md`
- 更新概念页：`wiki/concepts/Tiling.md`
- 未发现与现有 wiki 的直接冲突，本次主要把 CUDA 条目从“性能优化清单”推进到“面试高频 kernel 模板”视角，补入了 `Warp Shuffle Reduce / Block Reduce / Grid-stride Loop` 这组骨架概念

## [2026-04-22] ingest | Kimi新作《Attention Residuals》：对Transformer中残差结构的调整

- 读取原始资料：`raw/articles/Kimi新作《Attention Residuals》：对Transformer中残差结构的调整.md`
- 补充原始论文：`raw/papers/2603.15031v1.pdf`
- 创建来源页：`wiki/sources/Kimi新作《Attention Residuals》：对Transformer中残差结构的调整.md`
- 创建实体页：`wiki/entities/Moonshot AI.md`
- 创建概念页：`wiki/concepts/Attention Residuals.md`
- 创建概念页：`wiki/concepts/PreNorm Dilution.md`
- 更新概念页：`wiki/concepts/流水线并行.md`
- 更新概念页：`wiki/concepts/Scaling Laws.md`
- 未发现与现有 wiki 的直接冲突，本次主要补入了 `标准残差 -> Attention Residuals -> Block AttnRes` 这条跨层聚合改造路线，以及它和 pipeline communication / scaling-law 评估的联系

## [2026-04-23] query | 面试经验

- 生成输出文档：`output/reports/面试经验.md`
- 整理主题：`SFT`、`RLHF`、`MoE 路由`、`PPO`、`大模型架构对比`
- 本次输出以面试口径为主，强调“问题 -> 结论 -> 原因 -> 权衡”的答题结构
- 后续补充：新增 `RoPE` 的五层面试追问框架，覆盖机制理解、数学直觉、实现细节、系统影响与 research tradeoff
- 后续补充：新增简历高频八股速查，覆盖 `FlashAttention`、`算子融合`、`Nsight Systems / Nsight Compute`、基础模型架构、`KV cache` 与 `per-group quantization group size`
- 后续补充：新增 `CUDA Graphs` 速查，整理其性能原理、5 个经典坑，以及 `torch.compile(mode=\"reduce-overhead\")` 作为低成本入场方式

## [2026-04-22] ingest | mHC: Manifold-Constrained Hyper-Connections

- 读取原始资料：`raw/papers/2512.24880v2.pdf`
- 创建来源页：`wiki/sources/mHC: Manifold-Constrained Hyper-Connections.md`
- 创建实体页：`wiki/entities/DeepSeek-AI.md`
- 创建概念页：`wiki/concepts/Hyper-Connections.md`
- 创建概念页：`wiki/concepts/mHC.md`
- 更新概念页：`wiki/concepts/算子融合.md`
- 更新概念页：`wiki/concepts/重计算.md`
- 更新概念页：`wiki/concepts/流水线并行.md`
- 未发现与现有 wiki 的直接冲突，本次主要补入了 `HC -> mHC` 这条宏观拓扑设计主线，以及论文里的 kernel fusion / recomputing / pipeline overlap 系统实现视角

## [2026-04-13] bootstrap | 初始化 AI Infra LLM Wiki

- 建立 `raw/`、`wiki/`、`output/`、`scripts/` 基础结构
- 增加 `AGENTS.md` 作为 schema 规则文件
- 建立 `index.md` 与 `log.md` 作为导航层

## [2026-04-13] ingest | LLM推理优化核心技术

- 读取原始资料：`raw/articles/LLM推理优化核心技术.md`
- 创建来源页：`wiki/sources/LLM推理优化核心技术.md`
- 创建实体页：`wiki/entities/vLLM.md`
- 创建实体页：`wiki/entities/SGLang.md`
- 创建实体页：`wiki/entities/Nvidia Dynamo.md`
- 创建实体页：`wiki/entities/TensorRT-LLM.md`
- 创建概念页：`wiki/concepts/KV Cache.md`
- 创建概念页：`wiki/concepts/Prefix Caching.md`
- 创建概念页：`wiki/concepts/缓存感知路由.md`
- 创建概念页：`wiki/concepts/PagedAttention.md`
- 创建概念页：`wiki/concepts/PD分离.md`
- 创建概念页：`wiki/concepts/Tensor Parallelism.md`
- 未发现直接矛盾，`PD分离` 的适用边界标记为后续待验证

## [2026-04-13] ingest | Gemma 4 核心技术深度解析：PLE、Shared KV Cache 与全模态架构

- 读取原始资料：`raw/articles/Gemma 4 核心技术深度解析：PLE、Shared KV Cache 与全模态架构.md`
- 创建来源页：`wiki/sources/Gemma 4 核心技术深度解析：PLE、Shared KV Cache 与全模态架构.md`
- 创建实体页：`wiki/entities/Gemma 4.md`
- 创建实体页：`wiki/entities/Google DeepMind.md`
- 创建实体页：`wiki/entities/特里斯丹井底之娃 往上爬.md`
- 创建概念页：`wiki/concepts/Per-Layer Embeddings.md`
- 创建概念页：`wiki/concepts/Shared KV Cache.md`
- 创建概念页：`wiki/concepts/混合注意力.md`
- 创建概念页：`wiki/concepts/Dual RoPE.md`
- 创建概念页：`wiki/concepts/Double-Wide MLP.md`
- 更新概念页：`wiki/concepts/KV Cache.md`
- 未发现直接矛盾，`Double-Wide MLP` 作为补偿机制的解释标记为后续待验证

## [2026-04-13] query | Gemma 开源代码结构导读

- 删除原始资料：`raw/articles/Google Gemma 4 深度解析：当开源AI进入「逐层嵌入平行化」时代-程序员茄子.md`
- 更新索引：`wiki/index.md`
- 运行健康检查：`scripts/lint.py`
- 生成查询报告：`output/reports/Gemma 开源代码结构导读.md`
- 本次查询以官方源码结构为主，重点核对 `google/gemma_pytorch` 与 `transformers/models/gemma4`

## [2026-04-13] ingest | 斯坦福CS336 Lecture 5 - GPUs

- 读取原始资料：`raw/articles/斯坦福CS336 Lecture 5 - GPUs.md`
- 创建来源页：`wiki/sources/斯坦福CS336 Lecture 5 - GPUs.md`
- 创建实体页：`wiki/entities/Stanford CS336.md`
- 创建概念页：`wiki/concepts/GPU执行模型.md`
- 创建概念页：`wiki/concepts/Roofline 模型.md`
- 创建概念页：`wiki/concepts/算子融合.md`
- 创建概念页：`wiki/concepts/重计算.md`
- 创建概念页：`wiki/concepts/内存合并访问.md`
- 创建概念页：`wiki/concepts/Tiling.md`
- 创建概念页：`wiki/concepts/FlashAttention.md`
- 标注说明：B 站镜像标题中的“分布式训练基础”范围比 Stanford 官方讲义 `Lecture 5 - GPUs` 更宽
- 未发现与现有 wiki 的直接冲突，后续建议补 `Lecture 7 - Parallelism basics` 与本讲组成前后衔接

## [2026-04-13] ingest | 斯坦福CS336 Lecture 6 - Benchmarking, Profiling, and Kernel Writing

- 读取原始资料：`raw/articles/斯坦福CS336 Lecture 6 - Benchmarking, Profiling, and Kernel Writing.md`
- 创建来源页：`wiki/sources/斯坦福CS336 Lecture 6 - Benchmarking, Profiling, and Kernel Writing.md`
- 创建概念页：`wiki/concepts/Benchmarking.md`
- 创建概念页：`wiki/concepts/Profiling.md`
- 创建概念页：`wiki/concepts/CUDA Kernel.md`
- 创建概念页：`wiki/concepts/Triton.md`
- 创建概念页：`wiki/concepts/torch.compile.md`
- 更新实体页：`wiki/entities/Stanford CS336.md`
- 更新概念页：`wiki/concepts/算子融合.md`
- 更新概念页：`wiki/concepts/Tiling.md`
- 未发现与现有 wiki 的直接冲突，Lecture 6 已形成对 Lecture 5 的自然延续

## [2026-04-13] ingest | 斯坦福CS336 Lecture 7 - Parallelism basics

- 读取原始资料：`raw/articles/斯坦福CS336 Lecture 7 - Parallelism basics.md`
- 创建来源页：`wiki/sources/斯坦福CS336 Lecture 7 - Parallelism basics.md`
- 创建概念页：`wiki/concepts/集合通信.md`
- 创建概念页：`wiki/concepts/数据并行.md`
- 创建概念页：`wiki/concepts/ZeRO.md`
- 创建概念页：`wiki/concepts/FSDP.md`
- 创建概念页：`wiki/concepts/流水线并行.md`
- 创建概念页：`wiki/concepts/Sequence Parallelism.md`
- 更新概念页：`wiki/concepts/Tensor Parallelism.md`
- 更新实体页：`wiki/entities/Stanford CS336.md`
- 未发现与现有 wiki 的直接冲突，Lecture 7 已把课程线推进到多机多卡训练并行

## [2026-04-13] ingest | 斯坦福CS336 Lecture 8 - Distributed communication and training code

- 读取原始资料：`raw/articles/斯坦福CS336 Lecture 8 - Distributed communication and training code.md`
- 创建来源页：`wiki/sources/斯坦福CS336 Lecture 8 - Distributed communication and training code.md`
- 创建实体页：`wiki/entities/NCCL.md`
- 创建概念页：`wiki/concepts/Torch Distributed.md`
- 更新概念页：`wiki/concepts/集合通信.md`
- 更新概念页：`wiki/concepts/数据并行.md`
- 更新概念页：`wiki/concepts/Tensor Parallelism.md`
- 更新概念页：`wiki/concepts/流水线并行.md`
- 更新实体页：`wiki/entities/Stanford CS336.md`
- 未发现与现有 wiki 的直接冲突，Lecture 8 已把并行原理推进到 `torch.distributed` 与通信骨架代码层

## [2026-04-13] ingest | 斯坦福CS336 Lecture 9 - Scaling laws basics

- 读取原始资料：`raw/articles/斯坦福CS336 Lecture 9 - Scaling laws basics.md`
- 创建来源页：`wiki/sources/斯坦福CS336 Lecture 9 - Scaling laws basics.md`
- 创建概念页：`wiki/concepts/Scaling Laws.md`
- 创建概念页：`wiki/concepts/数据缩放定律.md`
- 创建概念页：`wiki/concepts/Critical Batch Size.md`
- 创建概念页：`wiki/concepts/Chinchilla Scaling.md`
- 更新实体页：`wiki/entities/Stanford CS336.md`
- 未发现与现有 wiki 的直接冲突，Lecture 9 已把课程线从系统实现推进到模型设计与资源分配规律

## [2026-04-13] ingest | 斯坦福CS336 Lecture 10 - Inference systems and optimization

- 读取原始资料：`raw/articles/斯坦福CS336 Lecture 10 - Inference systems and optimization.md`
- 创建来源页：`wiki/sources/斯坦福CS336 Lecture 10 - Inference systems and optimization.md`
- 创建概念页：`wiki/concepts/Continuous Batching.md`
- 创建概念页：`wiki/concepts/Speculative Decoding.md`
- 更新概念页：`wiki/concepts/KV Cache.md`
- 更新概念页：`wiki/concepts/PagedAttention.md`
- 更新实体页：`wiki/entities/vLLM.md`
- 未发现与现有 wiki 的直接冲突，Lecture 10 已把课程线推进到推理系统与动态 workload 优化

## [2026-04-14] ingest | Flash Attention 详细解释推演与Pytorch代码实现

- 读取原始资料：`raw/articles/Flash Attention 详细解释推演与Pytorch代码实现.md`
- 创建来源页：`wiki/sources/Flash Attention 详细解释推演与Pytorch代码实现.md`
- 创建概念页：`wiki/concepts/Online Softmax.md`
- 更新概念页：`wiki/concepts/FlashAttention.md`
- 更新概念页：`wiki/concepts/Tiling.md`
- 未发现与现有 wiki 的直接冲突，本次主要补强了 `FlashAttention` 的 IO-aware 视角、`Online Softmax` 的状态合并逻辑，以及 `FA1/FA2` 的工作分配差异

## [2026-04-22] ingest | 十分钟读懂旋转编码（RoPE）

- 读取原始资料：`raw/articles/十分钟读懂旋转编码（RoPE）.md`
- 创建来源页：`wiki/sources/十分钟读懂旋转编码（RoPE）.md`
- 创建概念页：`wiki/concepts/RoPE.md`
- 更新概念页：`wiki/concepts/Dual RoPE.md`
- 未发现与现有 wiki 的直接冲突，本次主要补齐了通用 `RoPE` 概念锚点，并把现有 `Dual RoPE` 收束回更基础的位置编码语境

## [2026-04-22] ingest | 你一定要知道：CUDA优化六要

- 读取原始资料：`raw/articles/你一定要知道：CUDA优化六要.md`
- 创建来源页：`wiki/sources/你一定要知道：CUDA优化六要.md`
- 创建概念页：`wiki/concepts/Bank Conflict.md`
- 创建概念页：`wiki/concepts/Occupancy.md`
- 创建概念页：`wiki/concepts/Warp Divergence.md`
- 创建概念页：`wiki/concepts/Tail Effect.md`
- 更新概念页：`wiki/concepts/CUDA Kernel.md`
- 更新概念页：`wiki/concepts/GPU执行模型.md`
- 更新概念页：`wiki/concepts/内存合并访问.md`
- 更新概念页：`wiki/concepts/Tiling.md`
- 未发现与现有 wiki 的直接冲突，本次主要把 CUDA 优化经验条目整理成可复用的性能排障概念集

## [2026-04-22] ingest | Conditional Memory via Scalable Lookup: A New Axis of Sparsity for Large Language Models

- 读取原始资料：`raw/papers/2601.07372v1.pdf`
- 创建来源页：`wiki/sources/Conditional Memory via Scalable Lookup: A New Axis of Sparsity for Large Language Models.md`
- 创建实体页：`wiki/entities/Engram.md`
- 创建概念页：`wiki/concepts/Conditional Memory.md`
- 创建概念页：`wiki/concepts/Sparsity Allocation.md`
- 未发现与现有 wiki 的直接冲突，本次主要补入了 `conditional memory` / `Engram` / `Sparsity Allocation` 这一条新的稀疏建模主线

## [2026-04-22] ingest | engram_demo_v1

- 读取原始资料：`raw/code/engram_demo_v1.py`
- 创建来源页：`wiki/sources/engram_demo_v1.md`
- 更新实体页：`wiki/entities/Engram.md`
- 更新概念页：`wiki/concepts/Conditional Memory.md`
- 未发现与现有 wiki 的直接冲突，本次主要把 `Engram` 从论文摘要推进到 demo 代码实现视角

## [2026-07-08] query | MoE 通信-计算重叠与 MegaKernel 技术谱系

- 讨论 5 份资料：DeepFusionKernel、Megakernel(HazyResearch)、Ladder-Residual、NVIDIA Wide-EP、UniEP
- 创建报告：`output/reports/MoE通信-计算重叠与MegaKernel技术谱系.md`
- 沉淀概念澄清：SwiGLU vs MoE、fused_moe 融合边界、通信-计算重叠的细粒度原理、Triton-distributed、UniEP 能否用于推理
- 未新建独立概念/实体页（报告内已列出后续 ingest 建议）；相关已有页：Megakernel / MoE / Expert Parallelism / 算子融合
- 待核实：各框架 fused_moe 融合边界、UniEP/Triton-distributed 晚于知识截止的 API 细节

## [2026-07-12] query | Prefill Attention 的 CUDA 并行映射

- 读取概念页：`FlashAttention`、`GPU执行模型`、`Online Softmax`、`Tiling`、`CUDA Kernel`
- 读取来源页与原始资料：`Flash Attention 详细解释推演与Pytorch代码实现`、`Stanford CS336 Lecture 5 - GPUs`
- 使用 Dao-AILab/flash-attention 官方 CUDA 源码交叉检查典型 forward grid 的 `Q tile × batch × head` 映射
- 创建报告：`output/reports/Prefill Attention 的 CUDA 并行映射.md`
- 更新概念页：`wiki/concepts/FlashAttention.md`，补充 block/warp/thread 层级、单 block 内 `QK → online softmax → PV` 数据流、SM 驻留与 split-KV 特例
- 未发现与现有 wiki 的直接冲突；显式标注 tile size、warp 分工和 split-KV 策略依赖具体版本与硬件

## [2026-07-13] query | `cu_seqlens: [2]` 的 request 含义

- 检查当前仓库，未找到该 JSON 字段的具体上下文
- 更新报告：`output/reports/Prefill Attention 的 CUDA 并行映射.md`，补充 varlen packed batch 中 `cu_seqlens` 的解读规则
- 标准 FlashAttention-style 约定下，`cu_seqlens` 应以 `0` 开头，request 数为 `len(cu_seqlens)-1`；单个 2-token request 应为 `[0, 2]`
- 字面 `[2]` 对标准格式来说不完整；只有在某框架明确省略起始 `0` 的日志约定下，才表示 1 个长度为 2 的 request

## [2026-07-25] ingest | vLLM AFD Plugin 发布：为 MoE 推理拆分 Attention 与 FFN，实现灵活部署

- 读取原始资料：`raw/articles/vLLM AFD Plugin 发布：为 MoE 推理拆分 Attention 与 FFN，实现灵活部署.md`
- 创建来源页：`wiki/sources/vLLM AFD Plugin 发布：为 MoE 推理拆分 Attention 与 FFN，实现灵活部署.md`
- 创建概念页：`wiki/concepts/Attention-FFN 分离.md`，整理逐层数据流、hidden states 传输、与 PP/PD 的区别及与 EP/TP 的组合
- 创建实体页：`wiki/entities/vLLM AFD Plugin.md`
- 更新概念与实体页：`MoE`、`Expert Parallelism`、`Tensor Parallelism`、`流水线并行`、`PD分离`、`vLLM`、`NCCL`
- 未发现与现有 wiki 的直接冲突；benchmark 受模拟规模、强制均衡路由和裁剪模型限制

## [2026-07-25] ingest | NVIDIA 开源 NCCL Extensions：MoE EP 与跨 Mesh 权重重分片

- 读取原始资料：`raw/articles/NVIDIA 开源 NCCL Extensions：把 MoE 专家路由与跨 Mesh 权重重分片推进到 GPU 设备侧.md`
- 创建来源页：`wiki/sources/NVIDIA 开源 NCCL Extensions：把 MoE 专家路由与跨 Mesh 权重重分片推进到 GPU 设备侧.md`
- 创建实体页：`wiki/entities/NCCL Extensions.md`
- 创建概念页：`wiki/concepts/跨 Mesh 权重重分片.md`、`wiki/concepts/通信-计算重叠.md`
- 更新页面：`Expert Parallelism`、`MoE`、`集合通信`、`NCCL`，补充 nccl_ep 与 nccl_m2n 的定位和双向链接
- 讨论归纳：在线 RL 中 M2N 负责 Training -> Rollout 的策略权重同步，不负责轨迹回传或逐 token 中间状态
- 待核实：精确 API、CUDA/NCCL/硬件支持范围及 RING/DIRECT 性能以对应仓库 commit 为准

## [2026-07-25] ingest | SGLang 的 KDA/GDN 状态管理与 Prefix Cache

- 读取完整截图资料：`raw/articles/SGLang的KDA管理与Prefix Cache难题.md`（14 张正文图片）
- 创建来源页：`wiki/sources/SGLang的KDA管理与Prefix Cache难题.md`
- 创建概念页：`wiki/concepts/线性注意力递归状态.md`，区分 Conv State 与长期矩阵状态并整理 GDN 更新机制
- 创建概念页：`wiki/concepts/递归状态 Prefix Caching.md`，整理 checkpoint、共同恢复边界、重算与显存权衡
- 更新页面：`Chunked Gated Delta Rule`、`Prefix Caching`、`KV Cache`、`混合注意力`、`Speculative Decoding`、`SGLang`
- 机制归纳：GDN 的矩阵状态按 fast-weight/key-value 关联记忆解释；Conv State 为 causal depthwise convolution 保存短窗口
- 待核实：KDA 状态 S 的官方数学定义，以及 SGLang MambaPool/UnifiedRadixCache/暂存提交路径的具体源码版本

## [2026-07-25] ingest | Nvidia Rubin 架构分析预览

- 读取原始资料：`raw/articles/Nvidia Rubin架构分析预览.md`
- 创建来源页：`wiki/sources/Nvidia Rubin架构分析预览.md`
- 创建硬件实体页：`wiki/entities/NVIDIA Rubin.md`
- 更新概念页：`MoE`、`Programmatic Dependent Launch`、`GPU执行模型`、`CUDA内存层次`、`通信-计算重叠`、`算子融合`、`混合精度训练与推理`
- 重点整理 MoE 优化链：TMA runtime override、Expert 权重 L2 priority、SFU epilogue 与 counted dispatch/combine
- 未发现直接冲突；counted fabric 的 Rubin 产品叙事与 PTX 9.3 sm_100+ target 需要区分
- 待核实：PTX 9.4 最终语义、Rubin 实机性能、作者反推的频率与调度器实现

## [2026-07-25] ingest | 2026 年 MoE 架构关键变化：LatentMoE

- 读取完整截图资料：`raw/articles/2026 年MoE 架构正在发生一次关键变化.md`（9 张正文图片）
- 创建来源页：`wiki/sources/2026 年MoE 架构正在发生一次关键变化.md`
- 创建概念页：`wiki/concepts/LatentMoE.md`
- 更新页面：`MoE`、`Expert Parallelism`、`Sparsity Allocation`、`混合精度训练与推理`、`Moonshot AI`
- 讨论澄清：d 是模型主干 hidden size，ℓ 是 routed expert 潜在输入输出维度，m 是 expert intermediate size
- 机制归纳：潜在空间可按 ℓ/d 缩小 expert 权重主导项和 EP activation payload，但不等于端到端获得 d/ℓ 倍加速
- 待核实：LatentMoE 官方定义、投影共享方式、Nemotron 3 Super/Kimi K3 规格及 benchmark

## [2026-07-26] ingest | vLLM Large Scale Serving：Wide-EP、DBO 与 EPLB

- 读取原始资料：`raw/articles/vLLM Large Scale Serving DeepSeek @ 2.2k toksH200 with Wide-EP.md`
- 创建来源页：`wiki/sources/vLLM Large Scale Serving DeepSeek @ 2.2k toksH200 with Wide-EP.md`
- 创建概念页：`Wide Expert Parallelism`、`Dual Batch Overlap`、`Expert Parallel Load Balancing`
- 创建实体页：`wiki/entities/DeepEP.md`
- 更新页面：`vLLM`、`vLLM Team`、`Expert Parallelism`、`DP Attention`、`通信-计算重叠`、`PD分离`、`Attention-FFN 分离`
- Benchmark 边界：2.2k tok/s/H200 来自 CoreWeave H200/InfiniBand/ConnectX-7 社区结果和多项组合优化，完整负载参数待核实

## [2026-07-26] ingest | MegaMoE — 让 all-to-all 消失

- 读取原始资料：`raw/articles/MegaMoE — 让 all-to-all 消失.md`
- 创建来源页：`wiki/sources/MegaMoE — 让 all-to-all 消失.md`
- 创建概念页：`wiki/concepts/MegaMoE.md`
- 更新页面：`Dual Batch Overlap`、`MoE`、`Expert Parallelism`、`通信-计算重叠`、`Megakernel`、`算子融合`
- 讨论澄清：DBO 是跨两个 microbatch 的 runtime overlap；MegaMoE 是单 batch 内按 expert wave 的五阶段融合流水
- 标题校正：All-to-All 只可能从关键路径被隐藏，通信逻辑和字节量并未消失
- 待核实：DeepSeek-V4 一手报告、MegaMoE kernel 边界、wave 配置、pull/push 语义与 1.50–1.96x benchmark 条件

## [2026-07-26] ingest | vLLM x TileRT：延迟敏感型可插拔 Decode

- 读取原始资料：`raw/articles/vLLM x TileRT Specialized Decode for Latency-Critical Serving.md`
- 创建来源页：`wiki/sources/vLLM x TileRT Specialized Decode for Latency-Critical Serving.md`
- 创建实体页：`wiki/entities/TileRT.md`
- 创建概念页：`wiki/concepts/可插拔 Decode 引擎.md`
- 更新页面：`PD分离`、`vLLM`、`KV Cache`、`Speculative Decoding`、`通信-计算重叠`、`vLLM Team`
- 机制归纳：PD 分离不仅隔离资源，还允许共享 vLLM Serving/Prefill 层下组合 native 与专用 Decode backend
- 待核实：TileRT 专用 kernel 原理、跨引擎 state layout/版本兼容和完整 benchmark 条件

## [2026-07-26] ingest | vLLM PCP 与 DCP 深度解析

- 读取原始资料：`raw/articles/vllm PCP 与 DCP 深度解析.md`
- 创建来源页：`wiki/sources/vllm PCP 与 DCP 深度解析.md`
- 创建概念页：`Prefill Context Parallel`、`Ring Attention`、`DeepSpeed Ulysses`
- 更新页面：`Decode Context Parallel`、`Chunked Prefill`、`Online Softmax`、`MLA`、`通信-计算重叠`、`vLLM`
- 讨论澄清：Ring 固定本地 Q 并轮转 K/V；Ulysses 对 Q/K/V 一起 All-to-All，将 Sequence Shard 临时转为 Head Shard
- 冲突处理：DCP topology 采用既有来源的复用 TP group 口径；完整 KV AllGather 与 local attention/LSE merge 冲突时采用后者作为稳定数学机制
- 待核实：PCP 合并状态与 CLI、ag_rs/a2a 精确张量流、PCP×DCP group 构造及 GQA/MLA backend 差异

## [2026-07-27] query | vLLM CUDA Graph Piecewise 与 Full Decode Only

- 读取主题地图：`GPU 编程`；读取概念/实体页：`Torch Compile`、`vLLM`
- 核对官方源码：vLLM `compilation.py`、`cudagraph_dispatcher.py`（commit `439f336`）
- 创建报告：`output/reports/vLLM CUDA Graph Piecewise 与 Full Decode Only.md`
- 新增概念页：`wiki/concepts/CUDA Graph 执行模式.md`；更新实体页：`wiki/entities/vLLM.md`
- 待核实：具体部署版本的 attention backend、并行方式、LoRA/spec decode 组合对 full graph 的支持及实测收益

## [2026-07-28] distill | FlashKDA 优化方法与 GDN 迁移指南

- 整理当前对话为：`output/reports/FlashKDA优化方法与GDN迁移指南.md`
- 依据源码：`/Users/alizen/Dev/FlashKDA`（commit `d2ff19a`）
- 依据原始资料：`raw/papers/k3_tech_report.pdf`
- 未更新概念页；Kimi K3 原始资料尚未正式 ingest
- 待核实：GDN 轻量两阶段、fused persistent 变体及动态派发阈值需要实际 benchmark

## [2026-07-30] query | DCP 是什么

- 读取概念页：`Decode Context Parallel`、`Tensor Parallelism`、`DP Attention`
- 创建报告：`output/reports/DCP是什么.md`
- 本次 query 复用既有结论：DCP 将同一请求的历史 KV Cache 沿 context/token 维分布到多个 rank，本地计算 partial attention 后通过 LSE 缩放合并精确输出；它补充 TP 在小 KV-head、长上下文 decode 场景下的 KV Cache 重复问题。
- 待核实：具体 backend 支持、参数约束与 collective 数据流应绑定 vLLM 版本。

## [2026-07-30] query | DCP 是否需要 DP 以及 rank 拓扑

- 读取并更新概念页：`wiki/concepts/Decode Context Parallel.md`
- 更新报告：`output/reports/DCP是什么.md`
- 本次 query 澄清：DCP 不依赖 DP；vLLM 中 DCP 复用 TP group，不把 DCP size 再乘到物理卡数。粗略卡数为 DP×PP×TP，DCP=4 仅表示每个 DCP group 有 4 个 local ranks。
- 待核实：global rank 到 head×context 二维坐标的具体映射顺序依赖 vLLM 版本与 process-group 实现。

## [2026-07-30] query | 单 KV head 的 DP8 TP1 EP8 部署中 DCP 如何组织

- 读取概念页：`Decode Context Parallel`、`DP Attention`、`Wide Expert Parallelism`、`Expert Parallelism`
- 更新概念页：`wiki/concepts/Decode Context Parallel.md`
- 更新报告：`output/reports/DCP是什么.md`
- 本次 query 澄清：DP Attention=8、TP=1、EP=8 时，8 个 attention ranks 分别承载不同请求并各自保存完整单-head/latent KV；由于 TP group 只有一个成员，DCP 只能为 1。固定 8 卡若概念上改为 DPA=2、TP=4、DCP=4、EP=8，则是用请求级并行宽度换单请求 context 四路分片。
- 待核实：DPA=2、TP=4、DCP=4、EP=8 的组合支持和具体 process-group 映射依赖 vLLM 版本、模型与 backend。

## [2026-07-30] query | 8 heads、TP8、DCP4 时每个 rank 的 head 布局

- 读取并更新概念页：`wiki/concepts/Decode Context Parallel.md`
- 更新报告：`output/reports/DCP是什么.md`
- 本次 query 澄清：若是 8 个 KV heads，TP8 无 DCP 时每 rank 保存 1 head×完整 context；按 TP8/DCP4 的二维公式，每 rank 为 4 heads×1/4 context，并非 4 个完整 heads，KV 元素量不变。由于纯 TP 已无 KV 复制，vLLM 中该 DCP 配置通常无效或无意义。
- 注意：必须区分 Q heads 与 KV heads；DCP 价值和约束主要由 num_kv_heads 决定。

## [2026-07-30] query | 单 KV head 下 TP8 DCP8 EP8 是否复制

- 读取并更新概念页：`wiki/concepts/Decode Context Parallel.md`
- 更新报告：`output/reports/DCP是什么.md`
- 本次 query 澄清：1 KV head、TP8、DCP8 时，每 rank 的局部张量虽然仍含同一个逻辑 KV head，但只保存该 head 的 1/8 context，历史 KV 并未完整复制；纯 TP8、DCP1 才可能让完整单-head KV 在 8 ranks 间复制。
- 拓扑说明：同一批 8 ranks 可同时组成 TP8、DCP8、EP8，size 不相乘；若总共 8 卡则 Attention DP 通常为 1。
- 待核实：具体模型/backend 对 TP+DCP+EP 组合的支持与通信路径依赖 vLLM 版本。

## [2026-07-30] query | DCP 与 DP Attention 的切分维度类比

- 读取并复用概念页：`Decode Context Parallel`、`DP Attention`
- 本次 query 澄清：DPA 和 DCP 都可缓解 KV heads 少于 TP size 时的 KV 复制，但 DPA 沿 request/batch 维分流，每个 replica 持有完整请求 context；DCP 在同一 TP group 内把一个请求沿 context/token 维分片，并把有效 head 并行度改为 TP/DCP。
- 示例：8 卡上 DPA8/TP1/DCP1 是 8 路请求副本；DPA1/TP8/DCP8 是一个请求的 8 路 context 分片；DPA2/TP4/DCP4 是两组请求、每组四路 context 分片。

## [2026-07-30] query | PCP 是什么以及 rank 如何组织

- 读取概念页：`Prefill Context Parallel`、`Ring Attention`、`DeepSpeed Ulysses`、`Decode Context Parallel`
- 创建报告：`output/reports/PCP是什么.md`
- 本次 query 复用既有结论：PCP 在 Prefill 阶段把一个长 Prompt 的 Q/K/V token 沿 sequence 分给多个 ranks；Ring 路线固定本地 Q 并轮转 KV，Ulysses 路线通过 All-to-All 在 sequence shard 与 head shard 间转置。
- 对比结论：DPA 切请求，PCP 切 Prefill Prompt token，DCP 切 Decode 历史 KV token。
- 待核实：vLLM PCP 的合并状态、正式参数、group topology、backend 以及 PCP+DCP 联合约束。

## [2026-07-30] query | TP8 CP4 下 CP group 与 head 分配

- 读取并复用概念页：`Decode Context Parallel`、`Prefill Context Parallel`、`DeepSpeed Ulysses`、`Ring Attention`
- 本次 query 澄清：若 CP 指 vLLM DCP，TP8/DCP4 形成 2 个 head shards × 4 个 context shards；每个四-rank DCP group 负责一半 KV heads，每个 rank拥有相同 head IDs 但只保存这些 heads 的 1/4 context，只有整个 group 合起来才拥有这半数 heads 的完整 context。
- 边界：该说法不能直接泛化到 PCP；Ring 和 Ulysses 的 rank/head 布局不同，且应按 KV heads 而非笼统 attention heads 判断。

## [2026-07-30] query | TP8 PCP4 是否形成两组各一半 heads

- 读取并更新概念页：`wiki/concepts/Prefill Context Parallel.md`
- 更新报告：`output/reports/PCP是什么.md`
- 本次 query 澄清：TP8/PCP4 可以在复用同一批 8 ranks 的 Ring-style 二维 mesh 中形成 2 个 head shards×4 个 sequence shards，每个 PCP group 负责一半 heads；但若 TP 与 PCP 正交，则需要 32 ranks，每个 PCP group只对应 H/8 head shard。
- 即使二维布局相同，PCP 与 DCP 数据流仍不同：PCP 的 Q 也按 sequence 分片并需获取完整因果 KV；DCP 是短 Q 对本地历史 KV 算 partial attention 后合并。
- 待核实：vLLM PCP 的 world size、TP rank 复用方式和正式 group construction 在当前二手来源中存在冲突，需绑定版本/RFC。

## [2026-07-30] query | 核对 vLLM 官方 PCP 拓扑定义

- 核对官方仓库：vLLM `main` commit `1ad5182ba95a6f1de23b537d57b860082912b28e`（2026-07-29）
- 核对官方文档：`docs/serving/context_parallel_deployment.md`、`vllm/config/parallel.py`、`vllm/distributed/parallel_state.py`、`vllm/v1/worker/gpu/pcp_manager.py`
- 更新概念页：`wiki/concepts/Prefill Context Parallel.md`，以官方源码纠正此前未决拓扑
- 更新实体页：`wiki/entities/vLLM.md`
- 更新报告：`output/reports/PCP是什么.md`
- 官方结论：PCP 与 TP 正交并扩张 world size；world_size=PP×TP×PCP，rank layout 为 DP×PP×PCP×TP。TP8/PCP4/PP1/DP1 需要32 ranks，形成4个TP8 groups与8个PCP4 groups，不是8卡内2×4折叠。
- 实现边界：当前 MRV2 PCP 只支持 MLA；PCP 暂不支持 DP>1；PCP 开启后 DCP 只能取1、PCP或TP×PCP；官方部署文档仍标记 PCP 策略处于 active development。
- 纠正此前 query：`TP8/PCP4 可以复用8 ranks形成2×4`只是抽象算法上的可能布局，不是当前 vLLM 官方实现。

## [2026-07-30] query | vLLM PCP 是否使用 Ulysses

- 核对官方 `main@1ad5182`：`docs/serving/context_parallel_deployment.md`、`vllm/model_executor/layers/attention/pcp.py`、`vllm/v1/worker/gpu/pcp_manager.py`
- 更新概念页：`Prefill Context Parallel`、`DeepSpeed Ulysses`
- 更新来源页：`vllm PCP 与 DCP 深度解析`，标注二手来源把 Ulysses 外推为 vLLM PCP 的冲突
- 更新实体页：`vLLM`；更新报告：`output/reports/PCP是什么.md`
- 官方结论：vLLM PCP 文档只列 partial-Q/full-KV AllGather 与 partial-Q/partial-KV Ring 两条路线，没有提到 Ulysses；当前 MRV2 MLA PCP 源码可见的是 AllGather partitioned prefill latent-KV/cache inputs，Ring 仍是 active-development 方向。
- 解释：Ulysses 依赖 Q/K/V sequence-to-head All-to-All 和可切 head/KV-head 数；当前 vLLM PCP 只支持 MLA，KV-head 很少，因此 Ring/AllGather 比 Ulysses 更自然。

## [2026-07-30] query | MLA 模型常见部署方式

- 核对官方文档：vLLM Data Parallel Deployment、Expert Parallel Deployment、Context Parallel Deployment、DBO design
- 读取概念页：`MLA`、`DP Attention`、`Wide Expert Parallelism`、`Decode Context Parallel`、`Prefill Context Parallel`
- 创建报告：`output/reports/MLA模型常见部署拓扑.md`
- 更新概念页：`wiki/concepts/MLA.md`、`wiki/concepts/Wide Expert Parallelism.md`
- 官方常见路线：MLA+MoE 高并发 serving 使用 Attention DP + Wide EP；vLLM 8卡示例为 TP1/DP8/EP8。若权重或时延需要 TP，可用 DP×TP 并让 EP size=DP×TP；若单-head latent KV 在 TP 内重复，再加入不扩卡的 DCP。
- 8卡权衡示例：DP8/TP1/DCP1、DP4/TP2/DCP2、DP2/TP4/DCP4、DP1/TP8/DCP8，分别从多请求吞吐过渡到单请求长 context 容量优先。
- PCP 不是当前常规默认部署：main@1ad5182 只支持 MLA、扩张 world size、暂不支持 DP>1，适合超长 Prefill TTFT 专项评估。
- 待核实：混合 DP/TP/DCP/EP 配置的模型/backend/量化支持必须在目标 vLLM release 上启动与压测。

## [2026-07-30] query | DeepSpeed Ulysses 适用场景及与 DeepSeek MLA 的关系

- 核对官方仓库：DeepSpeed `master@5cc06170ff89812a29b25193f0a418f1a18226f0`
- 核对官方资料：DeepSpeed Ulysses 长序列训练教程、HF/ALST 教程、`ulysses_sp.py` 当前实现
- 创建报告：`output/reports/DeepSpeed Ulysses适用场景与DeepSeek关系.md`
- 更新概念页：`DeepSpeed Ulysses`、`Prefill Context Parallel`
- 名称纠正：DeepSpeed Ulysses 来自 Microsoft DeepSpeed 团队，不是 DeepSeek 提出的技术；它主要服务极长序列训练/SFT，而非 Decode serving。
- 适用边界：Q heads 必须能被 SP size 整除；当前 HF 实现允许 Hkv 与 SP 互相整除，SP>Hkv 时复制 KV heads，因此 GQA/MQA 可运行但 KV 侧收益下降。
- Ring 更适合少 KV-head/极长 context：不依赖 head 维可切分并保持 partial KV；Ulysses 更适合 head 足够、All-to-All 强、希望复用本地 FlashAttention 的训练。
- 待核实：DeepSeek 具体训练版本是否采用 Ulysses/hybrid CP，不能由 MLA 结构反推。

## [2026-07-30] query | Triton 能否运行在其它芯片

- 核对官方仓库：Triton `main@07a1b120fc47bddb859c641772b2ae0ca0ae5fae`
- 核对官方源码：`setup.py`、`python/triton/backends/compiler.py`、`python/triton/backends/__init__.py`、NVIDIA/AMD tutorial/backend tree
- 创建报告：`output/reports/Triton跨芯片支持.md`
- 更新概念页：`wiki/concepts/Triton.md`
- 官方结论：上游 Triton 当前内置 NVIDIA CUDA 与 AMD HIP/ROCm backends；backend API 和 Python entry points 支持 out-of-tree/downstream plugins，因此其它芯片可由厂商/社区适配，但不属于自动或同等成熟的上游支持。
- 可移植性边界：通用 tl.load/store/reduce/dot kernel较易迁移，但 tile、num_warps、num_stages、dtype、atomic 与 vendor-specific TMA/WGMMA/MFMA/PTX 路径需要分别调优或重写。
- CPU interpreter 仅用于调试/正确性验证，不应视为生产高性能 CPU backend。

## [2026-07-30] query | Ascend 芯片能否运行 Triton

- 核对官方项目：`triton-lang/triton-ascend@70635d0de7e80021a64c70b5e0e29cbc8b44173f`
- 核对官方资料：Triton-Ascend README、安装指南、GPU-to-Ascend migration guide
- 创建报告：`output/reports/Triton在Ascend上的支持.md`
- 更新概念页：`wiki/concepts/Triton.md`
- 官方结论：Ascend 可通过独立 Triton-Ascend 发行版运行 Triton 风格 kernel；当前正式版3.2.1，支持 Atlas A2/A3/950，依赖匹配的 CANN、TorchNPU 与 Python。
- 迁移边界：host 侧需从 CUDA 切换到 torch_npu/NPU；kernel 需按 AI Core/Vector Core、UB、32/512-byte 对齐、coreDim、tl.dot tile 与 dtype 重新验证和调优。
- 项目已适配部分 vLLM/SGLang 关键 Triton operators，但不表示任意 kernel 或完整框架可以无修改迁移。

## [2026-07-30] query | Kimi K3 为什么采用 TP8 部署

- 读取官方原始资料：`raw/papers/k3_tech_report.pdf`、MoonshotAI/Kimi-K3 README
- 核对官方 vLLM：`vllm-project/recipes@72626067` Kimi-K3 recipe、`vllm@1ad5182` K3 model/kernels
- 创建实体页：`wiki/entities/Kimi K3.md`
- 创建报告：`output/reports/Kimi K3为何采用TP8部署.md`
- 更新页面：`wiki/entities/Moonshot AI.md`、`wiki/concepts/LatentMoE.md`
- 核心结论：TP8 主要由2.8T总权重、104.2B active compute、8-GPU互联域，以及Block AttnRes/LatentMoE围绕TP collective的专用kernel共同驱动，不是因为head数本身。
- Shape依据：96 heads/8=12，hidden 7168/8=896，latent 3584/8=448，expert hidden 3072/8=384；vLLM SM100 latent-MoE tail fusion当前只支持TP8/TP16。
- 部署边界：TP8不是唯一拓扑；vLLM recipe还支持TP+EP、DP+EP、TP×DP和PD分离，并在PD示例中Prefill用TP8、Decode用TP1 DEP。
- 待核实：recipe的约1.68TB是checkpoint发布前估算；最终显存与最优拓扑需按权重、硬件、batch/context和SLO实测。当前vLLM K3 MLA不支持DCP/PCP，不能直接套TP8+DCP8。

## [2026-07-30] query | Kimi K3 是 MLA 为什么仍使用 TP8

- 读取官方规格：Kimi K3 是69层KDA+24层Gated MLA的混合模型，共96个attention heads，并非纯MLA/单head模型
- 更新实体页：`wiki/entities/Kimi K3.md`
- 更新报告：`output/reports/Kimi K3为何采用TP8部署.md`
- 本次 query 澄清：单head指Gated MLA的共享latent KV cache视角，不是Q head或全模型并行维；TP8仍分摊96个Q heads、69层KDA head states、dense/projection/LatentMoE权重与104B级active compute。
- 代价确认：当前vLLM K3的24层Gated MLA latent KV在纯TP8下会复制8份，且K3 MLA backend明确不支持DCP/PCP；这是真实局部浪费，但不是整个模型都复制。
- 修复PDF链接格式并重新通过lint。

## [2026-07-30] query | Kimi K3 权重构成以及 MoE/Attention 占比

- 读取官方资料：Kimi K3 Technical Report、MoonshotAI/Kimi-K3 README、vLLM K3 model/MLA实现与官方recipe
- 创建报告：`output/reports/Kimi K3权重构成与TP8切分.md`
- 更新实体页：`wiki/entities/Kimi K3.md`
- 结构估算：单routed expert约3×3584×3072=33.03M；896 experts×92 MoE layers约2.723T，占2.78T约97.9%。含shared experts、latent投影和router后，MoE相关约2.740T/98.6%。
- 边界：剩余约39.8B/1.4%包含Attention、embedding/LM head、vision encoder、dense首层和norm，不能全部当作Attention精确值。
- active账本：Top16 routed experts约48.6B；含shared/latent projection/router后MoE active path约66.1B/63.4%，其余Attention+dense模块约38.1B/36.6%。
- TP8切分：KDA/Q heads为12/rank；纯TP下每rank持有全部896逻辑experts的1/8 tensor shard，TP+EP下约112 experts/rank并用All-to-All。Router、部分low-rank projection和当前Gated MLA latent KV仍复制。
- 待核实：参数拆分为公开维度推导而非最终checkpoint逐tensor统计；具体weight layout依赖pure TP、EP、MegaMoE和专用fusion backend。

## [2026-08-02] query | GDN 公式与逐步计算导出

- 读取概念页：`Chunked Gated Delta Rule`、`线性注意力递归状态`
- 核对实现：FLA `naive_recurrent_gated_delta_rule`、`GatedDeltaNet` layer，以及本地Qwen3.7 GDN production reference
- 创建Obsidian Markdown：`output/reports/GDN公式与逐步计算.md`
- 更新概念页：`wiki/concepts/线性注意力递归状态.md`、`wiki/concepts/Chunked Gated Delta Rule.md`
- 公式确认：dt=softplus(a+dt_bias)，g=-exp(A_log)dt，alpha=exp(g)，beta=sigmoid(b)；S_bar=alpha S，delta_v=beta(v-k^T S_bar)，S=S_bar+k delta_v^T，o=(scale q)^T S。
- 文档包含：形状表、gate参数化、逐步递推、转置layout、二维数值例子、GVA、多head/output gate、prefill/decode、最小PyTorch参考与常见误区。
- 待核实：具体模型的output gate、Q/K normalization、negative-eigenvalue扩展、state dtype与cache layout需绑定版本。

## [2026-08-02] query | GDN 中 A_log 与 dt_bias 的含义

- 读取并更新：`output/reports/GDN公式与逐步计算.md`、`wiki/concepts/线性注意力递归状态.md`
- 本次 query 澄清：A_log[H]是每个value/state head的可学习基础衰减速率，实际A=-exp(A_log)<0；dt_bias[H]是正步长dt=softplus(a_t+dt_bias)的head-wise基线。
- 最终retention：alpha=exp(-exp(A_log)×softplus(a_t+dt_bias))。A_log越大或有效dt越大，当前旧状态衰减越强。
- 补充数值例子与SSM时间尺度直觉；注明dt_bias不是位置/attention bias。

## [2026-08-02] query | KDA 相对 GDN 的改进

- 读取官方资料：Kimi K3 Technical Report §2.1.1、Eq.1–6
- 创建概念页：`wiki/concepts/KDA.md`
- 创建报告：`output/reports/KDA相对GDN的改进.md`
- 更新概念页：`wiki/concepts/线性注意力递归状态.md`，用官方公式替换KDA待核实表述
- 核心机制：GDN用per-head scalar retention；KDA用per-head、per-key-channel vector alpha，状态更新仍是衰减→预测→Delta误差→rank-1写入。
- Kimi K3改进：g=g_min×sigmoid(exp(A)z)，g_min=-5，使16-token tile累计log-decay在(-80,0)，1/Gamma小于exp(80)，可在BF16范围内把对角/非对角tile统一为Tensor Core GEMM。
- 第二项改进：Kimi Linear低秩output gate升级为input-dependent full-rank gate sigmoid(W_g x)×RMSNorm(o)。
- 边界：KDA channel-wise gate与UT/chunk计算更复杂；具体state layout、dtype、workspace和dispatch需绑定serving backend。

## [2026-08-02] query | GDN einsum hk,hkv 到 hv 的含义

- 更新报告：`output/reports/GDN公式与逐步计算.md`，补充einsum逐轴解释、等价bmm/逐元素写法和layout边界
- 本次 query 澄清：h保留为head batch维，k因未出现在输出而求和，v保留；prediction[h,v]=sum_j k[h,j]×state[h,j,v]，等价每head的k^T S。
- 边界：einsum省去显式transpose语法但不会自动识别layout；state若为[H,V,K]必须改成`hvk`标注，物理stride和内部layout成本仍影响性能。

## [2026-08-02] query | 为什么 GDN 公式里 k_t 要写转置

- 本次 query 澄清：数学默认k_t是[d_k,1]列向量，S是[d_k,d_v]，为了收缩key维并输出[d_v]，必须写k_t^T S，即[1,d_k]×[d_k,d_v]。
- 代码中的k常为一维tensor[d_k]，一维tensor没有行列方向；einsum通过重复下标完成收缩，因此不需要物理transpose。若state使用[d_v,d_k]转置布局，则等价公式写成S k_t。

## [2026-08-02] query | 导出 KDA 输入输出与伪代码

- 读取官方公式：Kimi K3 Technical Report §2.1.1、Eq.1–6
- 创建Obsidian Markdown：`output/reports/KDA伪代码与输入输出.md`
- 更新概念页：`wiki/concepts/KDA.md`，添加伪代码报告回链
- 文档包含：层级输入输出与状态、参数形状、单token单head、batch+multi-head einsum、完整KDA层forward、逐步shape表、K-last布局、Prefill/Decode边界。
- 核心reference：state_bar=Diag(alpha)S；prediction=k^T state_bar；delta_v=beta(v-prediction)；state=state_bar+k delta_v^T；output=state^T q。
- 待核实：生产FlashKDA的融合、UT transform、state dtype、varlen slots与具体checkpoint权重布局需绑定backend版本。

## [2026-08-02] query | 导出 KDA T=1 最小 Decode 伪代码

- 创建简化文档：`output/reports/KDA最小Decode伪代码.md`
- 更新概念页：`wiki/concepts/KDA.md`，将T=1最小版作为优先入口
- 接口简化：上游预计算并传入q/k/v/alpha/beta，核心只接收`q,k:[B,H,K]`、`v:[B,H,V]`、`alpha:[B,H,K]`、`beta:[B,H]`、`state:[B,H,K,V]`，返回`output`与`new_state`。
- 边界：若传入g/b则核心前执行alpha=exp(g)、beta=sigmoid(b)；完整层的ShortConv、Conv State、RMSNorm、output gate和out_proj放在核心函数外。

## [2026-08-02] query | Kimi K3 KDA 部署与 Prefix Cache

- 读取官方资料：Kimi K3 Technical Report §5.1、§5.3、§5.4.1–5.4.2
- 交叉核对当前vLLM源码：Kimi K3 KDA cache tuple、state shape/dtype、FlashKDA Prefill、fused Decode与spec state indices
- 创建报告：`output/reports/Kimi K3的KDA部署与Prefix Cache.md`
- 更新概念/实体：`wiki/concepts/KDA.md`、`wiki/entities/Kimi K3.md`
- 核心结论：Hybrid KDA–MLA Prefix命中要求同一边界同时存在MLA KV和全部KDA group checkpoints；KDA cached snapshot只读，命中后复制到请求私有running state。
- 粒度解耦：physical page可为6144 tokens，fine hash block可为512 tokens，KDA checkpoint只保存在稀疏hash endpoints；示例匹配2800 tokens时命中B=2560。
- 部署覆盖：FlashKDA Prefill、intra-device CP、跨卡KCP、P/D不同TP transfer re-layout、Spec Decode projected-input replay、CPU write-back offload与cache-aware affinity。
- 说明性估算：按69层、H96、TP8、head_dim128、FP32 recurrent state，约51.75MiB/request/rank，解释checkpoint为何必须稀疏；该值不是报告benchmark。
- 待核实：报告未公开完整生产cache manager；Conv State与Matrix State具体page打包、cache保留策略和上游vLLM对生产方案的覆盖程度需绑定实现版本。

## [2026-08-02] query | 为什么 Kimi K3 不是统一采用 DP8 EP8 而常见 TP8

- 更新报告：`output/reports/Kimi K3为何采用TP8部署.md`
- 更新实体：`wiki/entities/Kimi K3.md`
- 核心澄清：K3不是纯MLA，而是69层96-head KDA + 24层Gated MLA；MLA压缩KV不等于Q/O投影、KDA heads、dense路径和active compute无需TP。
- 认可DP/EP边界：Attention DP8/Wide-EP8适合高并发Decode，当前PD recipe也采用Decode TP1/DEP；Prefill则采用TP8/TEP分摊单请求计算。
- 新增KDA state账本：按69层、H96、head_dim128、FP32估算，TP8约51.75MiB recurrent state/request/rank，TP1单rank承担完整数百MiB状态及读写带宽。
- 其它因素：纯DP/EP复制数十B级dense/shared路径，EP8显存余量有限，TP8命中12 local heads与LatentMoE TP8/16专用kernel。
- 注明DP8+EP8若共享同8 ranks通常world size仍为8；若DP与EP正交展开则是64，讨论拓扑时需明确。

## [2026-08-02] query | Kimi K3 技术报告后续阅读重点

- 读取K3报告目录与重点章节：§2.2–2.5、§3.2–3.4、§4.1.4、§5.1–5.4及MoonEP/LatentMoE相关段落
- 创建路线图：`output/reports/Kimi K3技术报告后续阅读重点.md`
- 更新实体：`wiki/entities/Kimi K3.md`
- 最高优先级：Stable LatentMoE公式→Quantile Balancing→MoonEP动态冗余experts→LatentMoE serving kernel，直接解释K3的TP/DP/EP账本。
- 次优先级：Deployment-Aware Post-Training与EAGLE-3/KDA Replay、KCP仿射prefix scan、AttnRes部署I/O、NoPE与1M context、3T训练内存系统、fleet cache调度。
- 边界：Benchmark/成本曲线为模型方自报；Native Vision与Agentic RL按当前Infra研究目标可后置。

## [2026-08-02] query | MoonEP 动态冗余 Expert 机制

- 读取官方资料：Kimi K3 Technical Report §5.2.1与Appendix E上界证明
- 创建报告：`output/reports/MoonEP动态冗余Expert机制.md`
- 创建实体：`wiki/entities/MoonEP.md`；更新`wiki/entities/Kimi K3.md`关联
- 核心机制：不改变Router选中的expert ID，只将热点expert复制到underloaded rank，并迁移该expert的部分token assignments；Backward将副本梯度Reduce回home expert。
- 上界：每rank预留E/R个redundant-expert slots可保证任意路由下存在perfectly balanced plan；最坏下界ceil(E(R-1)/R²)约等于E/R，故基本紧致。
- 系统收益：每rank固定S×K assignments、固定通信buffer、zero-copy permute/unpermute、静态rank shape和sync-free launch；rank内expert skew仍由workload-aware GEMM scheduler处理。
- 边界：MoonEP在报告中属于训练系统，不应直接推断在线Decode启用；E/R是容量上界而非平均复制数。

## [2026-08-02] query | MoonEP 与 EPLB 的异同

- 读取当前vLLM官方EPLB文档与默认policy源码：历史负载window、周期重排、redundant physical experts、hierarchical packing与异步迁移
- 更新报告：`output/reports/MoonEP动态冗余Expert机制.md`
- 更新实体：`wiki/entities/MoonEP.md`
- 共同点：logical expert可映射到多个physical replicas，复制hot experts并按负载调整placement，均需额外显存与权重迁移。
- 区别：vLLM EPLB按历史window周期性优化预计负载，冗余数配置且不保证下一batch严格均衡；MoonEP按当前layer/micro-batch真实routes进行assignment-level规划，保证每rank严格S×K，并有每rankE/R槽的最坏可行性上界。
- 场景边界：当前vLLM EPLB面向Serving、无Backward；K3报告中的MoonEP面向训练，需要把副本梯度Reduce回home expert。

## [2026-08-02] query | FlashKDA 与 FLA 为什么能并行

- 读取官方资料：Kimi K3 Technical Report §2.1.1、§5.1；交叉核对当前vLLM KDA FlashKDA/Triton Prefill与fused Decode路径
- 创建报告：`output/reports/FlashKDA为什么能并行.md`
- 创建实体：`wiki/entities/FlashKDA.md`；更新概念：`wiki/concepts/KDA.md`
- 核心数学：KDA递推可写为S_t=M_t S_{t-1}+B_t；仿射transition满足结合律，可做segment prefix scan。
- Chunk并行：UT transform将块内递推改写为inter-chunk项(Gamma×Q)S_in与intra-chunk lower-triangular GEMM A V_tilde。
- K3 lower-bounded decay使16-token tile的1/Gamma留在BF16范围内，对角与非对角tiles统一走Tensor Core GEMM。
- 工程边界：FlashKDA是CUTLASS专用backend，FLA是算子库；训练/Prefill走chunkwise，T=1 Decode走fused recurrent；chunk间仍有状态依赖，通过head parallel、scan和overlap降低串行占比。

## [2026-08-02] ingest | A Preview of Production-Scale Kimi K3 Support on vLLM

- 读取原始资料：`raw/articles/A Preview of Production-Scale Kimi K3 Support on vLLM.md`
- 创建来源页：`wiki/sources/A Preview of Production-Scale Kimi K3 Support on vLLM.md`
- 更新概念页：`wiki/concepts/递归状态 Prefix Caching.md`、`wiki/concepts/KDA.md`、`wiki/concepts/LatentMoE.md`、`wiki/concepts/Attention Residuals.md`
- 更新实体页：`wiki/entities/vLLM.md`、`wiki/entities/vLLM Team.md`、`wiki/entities/Kimi K3.md`、`wiki/entities/FlashKDA.md`
- 创建派生报告：`output/reports/KDA投影融合优化.md`
- 核心信息：vLLM解耦Physical Block、Scheduler Alignment与Prefix-match Unit；Hybrid Cache命中要求MLA KV、KDA Matrix/Conv State在同一num_computed_tokens边界有效，并通过Copy-on-Write恢复私有Running State。
- 投影融合校准：当前源码为Merged Q/K/V/G/F_A/Beta Input GEMM +独立Decay二级Projection；Decode融合Packed Conv、KDA、Gate与Norm，但Input/O Projection仍独立；Prefill边界需绑定Release Branch。
- 未发现机制层直接冲突；Preview中的integrated/being validated与当前commit/recipe默认开关存在版本边界，已显式标注。

## [2026-08-02] query | vLLM CUDA Graph Capture Size 为什么是两倍 max_num_seqs

- 核对官方源码：`vllm/config/vllm.py::_set_cudagraph_sizes`、`config/compilation.py`、`v1/cudagraph_dispatcher.py`，commit `1ad5182`
- 创建报告：`output/reports/vLLM CUDA Graph Capture Size为何是两倍max_num_seqs.md`
- 更新概念：`wiki/concepts/CUDA Graph 执行模式.md`
- 纠正公式：当前源码是`min(max_num_seqs×(1+num_spec_tokens)×2,512,max_num_batched_tokens)`，不是`max(512,...)`。
- 核心区分：max_num_seqs是请求数，CUDA Graph Size是扁平化num_tokens shape；Spec Decode、Prefill/Mixed中每请求可贡献多个tokens。
- 额外×2是Mixed/Piecewise默认headroom启发式；Uniform FULL Decode keys仍过滤到`max_num_seqs×uniform_decode_query_len`。
- Runtime实际token数会向上padding到最近capture size；512是控制capture时间/显存的默认cap，不是CUDA硬件限制。

## [2026-08-02] query | 长 Prefill 混入 Batch 时 CUDA Graph 是否失效

- 更新报告：`output/reports/vLLM CUDA Graph Capture Size为何是两倍max_num_seqs.md`
- 更新概念：`wiki/concepts/CUDA Graph 执行模式.md`
- 结论：当前Step的num_tokens超过max_cudagraph_capture_size时，本次Forward不Replay CUDA Graph；后续小Batch仍可重新命中。
- 模式边界：FULL_DECODE_ONLY下任何Prefill/Mixed都不用Graph；PIECEWISE/FULL_AND_PIECEWISE在Mixed Token数不超上限且backend支持时仍可用Piecewise Graph。
- 澄清：计数是本Step的新Query/Prefill Tokens，不是历史Context Length；Chunked Prefill可控制单Step token shape。

## [2026-08-02] query | KDA Decode 投影优化来自技术报告还是开源 vLLM

- 核对Kimi K3 Technical Report §5.4.2：明确融合ShortConv、Input Norm、Gating、KDA Recurrence、Output Norm，并缓存projected inputs用于Spec Replay；未明确Input Linear与Core同kernel。
- 核对vLLM commit `1ad5182`：`in_proj_qkvgfab`合并Q/K/V/G/F_A/Beta；`f_b_proj`独立；`fused_kda_decode`融合Packed Conv+KDA+Gate+Norm；`o_proj`独立。
- 更新报告：`output/reports/KDA投影融合优化.md`
- 更新概念：`wiki/concepts/KDA.md`
- 结论：技术报告明确的是Decode Recurrent Core Fusion；Merged Input Projection是开源vLLM实现层优化。官方Preview的概括性“projections and convolution”需按commit校准。

## [2026-08-06] query | 算子融合与 Torch Compile、CUDA Graph 的关系

- 读取概念页：`算子融合`、`Torch Compile`、`CUDA Graph 执行模式`、`CUDA Kernel`、`Occupancy`、`Roofline 模型`
- 创建报告：`output/reports/算子融合与Torch Compile、CUDA Graph的分层关系.md`
- 更新概念页：`wiki/concepts/算子融合.md`、`wiki/concepts/Torch Compile.md`，补充分层关系、组合顺序与动态形状/capture 约束
- 本次 query 澄清：算子融合优化 kernel 内数据流与中间 HBM 往返；`torch.compile` 是可能自动产生融合的图编译入口；CUDA Graph 优化编译后 kernel 序列的提交与重放，本身不融合 kernel。三者可叠加，但应先用 profiling 区分 memory-bound、compute-bound 与 launch-bound。

## [2026-08-06] query | 现代推理框架中的 Torch Compile 作用

- 读取概念/实体页：`Torch Compile`、`算子融合`、`CUDA Graph 执行模式`、`vLLM`、`SGLang`、`TensorRT-LLM`
- 核对官方实现：vLLM `2dfb8ba`、SGLang `04374ba`、TensorRT-LLM `aafc4eb` 的 `main` 源码与文档
- 创建报告：`output/reports/现代推理框架中的Torch Compile作用.md`
- 更新概念/实体页：`wiki/concepts/Torch Compile.md`、`wiki/entities/vLLM.md`、`wiki/entities/SGLang.md`、`wiki/entities/TensorRT-LLM.md`
- 本次 query 澄清：成熟框架的 Attention/GEMM/MoE 热点主要依赖专用 kernel，使 stock Inductor 自动生成 kernel 的边际收益缩小；但 `torch.compile` 正被用于图捕获、custom passes、轻量融合、shape specialization、编译缓存和 Piecewise CUDA Graph。vLLM V1 默认启用，SGLang/TRT-LLM 也在特定图路径中集成，因此不能概括为“很少使用、基本没作用”。
- 待核实：官方 `main` 不等同于所有 release；具体收益和默认路径需按生产 commit、本地模型与流量消融。

## [2026-08-14] ingest | Recursive Language Models: the paradigm of 2026

- 读取原始资料：`raw/articles/Recursive Language Models the paradigm of 2026.md`
- 创建来源页：`wiki/sources/Recursive Language Models the paradigm of 2026.md`
- 创建概念页：`wiki/concepts/Recursive Language Model.md`、`wiki/concepts/Context Folding.md`
- 创建实体页：`wiki/entities/Prime Intellect.md`、`wiki/entities/verifiers.md`
- 更新概念页：`wiki/concepts/LLM Programs.md`，补充 RLM 的程序化控制与上下文隔离
- 更新主题地图：`wiki/maps/推理服务.md`，补充 Context Folding → RLM 阅读路径
- 未发现与现有 wiki 的直接冲突；标题中的“2026 paradigm”、训练收益与长期 Agent 能力保留为作者判断或待验证假设

## [2026-08-14] query | Recursive Language Models 中文导读

- 读取来源页：`wiki/sources/Recursive Language Models the paradigm of 2026.md`
- 读取概念页：`wiki/concepts/Recursive Language Model.md`、`wiki/concepts/Context Folding.md`、`wiki/concepts/LLM Programs.md`
- 创建中文导读：`output/reports/Recursive Language Models 中文导读.md`
- 区分实现事实、实验观察与作者关于 RL 训练和长期 Agent 的待验证假设

## [2026-08-14] query | 高并发对单请求 E2E 延迟的影响

- 读取概念页：`wiki/concepts/Continuous Batching.md`、`wiki/concepts/Chunked Prefill.md`、`wiki/concepts/PD分离.md`、`wiki/concepts/Benchmarking.md`
- 复用既有结论：低负载区增大 batch 可能提高 GPU 利用率，单请求延迟未必立刻上升；接近或超过系统饱和点后，排队时间、每轮 batch 执行时间和 prefill/decode 干扰会使 E2E 增长，且 P99 通常先恶化

## [2026-08-17] query | Sandbox 概念、用途与使用场景

- 读取概念页：`wiki/concepts/Recursive Language Model.md`、`wiki/concepts/LLM Programs.md`
- 读取来源页：`wiki/sources/Recursive Language Models the paradigm of 2026.md`、`wiki/sources/量化剪枝推理瓶颈Nsight与异构集群面试整理.md`
- 创建概念页：`wiki/concepts/Sandbox.md`，补充隔离维度、实现层级、Agent 场景和安全边界
- 更新 RLM、LLM Programs、两份来源页与推理服务主题地图的交叉引用
- 本次 query 澄清：Sandbox 不是固定产品，也不等同于 Docker；它是按威胁模型约束文件、进程、网络、凭证、资源和生命周期的隔离执行环境

## [2026-08-17] query | MCP 服务是什么及主要用途

- 读取现有概念页：`wiki/concepts/LLM Programs.md`、`wiki/concepts/Sandbox.md`、`wiki/concepts/Recursive Language Model.md`
- 核对官方资料：MCP Introduction、Architecture、Server Primitives、Transports 与 Authorization 规范
- 创建概念页：`wiki/concepts/Model Context Protocol.md`，补充全名、Host/Client/Server 架构、Tools/Resources/Prompts、传输、安全边界和使用场景
- 更新 LLM Programs、Sandbox、RLM 与推理服务主题地图的交叉引用
- 本次 query 澄清：MCP Server 是按 Model Context Protocol 暴露能力的程序，可本地或远程运行；MCP 标准化能力连接，但不替代 API、权限系统或 Sandbox

## [2026-08-17] ingest | 并行投机解码(DFlash/DSpark)的快速理解与vLLM实测

- 读取原始资料：`raw/articles/并行投机解码(DFlashDSpark)的快速理解与vLLM实测.md`
- 创建来源页：`wiki/sources/并行投机解码(DFlashDSpark)的快速理解与vLLM实测.md`
- 创建概念页：`wiki/concepts/并行投机解码.md`、`wiki/concepts/DFlash.md`、`wiki/concepts/DSpark.md`
- 更新概念页：`Speculative Decoding`、`MTP Drafter`、`Benchmarking`、`确定性推理`
- 更新实体页：`wiki/entities/vLLM.md`、`wiki/entities/kaiyuan.md`
- 更新主题地图：`wiki/maps/投机解码.md`，补充顺序/模型内 drafter 与并行 drafter 两条阅读路线
- 未发现与现有 wiki 的直接冲突；来源 benchmark 数字绑定 Qwen3-4B/A800/文章所称 vLLM 0.26.0，实际 GPU 数、TP 配置、image digest 与完整 workload 标为待核实

## [2026-08-21] ingest | Dynamic persistent tile scheduling with Cluster Launch Control (CLC) on NVIDIA Blackwell GPUs

- 读取原始资料：`raw/articles/Dynamic persistent tile scheduling with Cluster Launch Control (CLC) on NVIDIA Blackwell GPUs.md`
- 创建来源页：`wiki/sources/Dynamic persistent tile scheduling with Cluster Launch Control (CLC) on NVIDIA Blackwell GPUs.md`
- 创建概念页：`wiki/concepts/Cluster Launch Control.md`
- 创建实体页：`wiki/entities/NVIDIA Blackwell.md`、`wiki/entities/Colfax Research.md`
- 更新概念页：`wiki/concepts/Tiling.md`、`wiki/concepts/Tail Effect.md`、`wiki/concepts/GPU执行模型.md`、`wiki/concepts/CuTe DSL.md`
- 未发现与现有 wiki 的直接冲突；记录 CLC 在均衡 workload 上不保证优于静态 persistent scheduler，且 L2 hit rate 差异根因待核实

## [2026-08-21] ingest | PAI-FA｜突破 TMEM 瓶颈：FlashAttention-4 大 Head Dimension (256) 高性能算子实现与优化

- 读取原始资料：`raw/articles/PAI-FA｜突破 TMEM 瓶颈：FlashAttention-4 大 Head Dimension (256) 高性能算子实现与优化.md`
- 创建来源页：`wiki/sources/PAI-FA｜突破 TMEM 瓶颈：FlashAttention-4 大 Head Dimension (256) 高性能算子实现与优化.md`
- 创建概念页：`wiki/concepts/Tensor Memory.md`
- 创建实体页：`wiki/entities/阿里云 PAI 团队.md`
- 更新概念页：`wiki/concepts/FlashAttention.md`、`wiki/concepts/CUDA内存层次.md`、`wiki/concepts/GPU执行模型.md`、`wiki/concepts/Tiling.md`、`wiki/concepts/重计算.md`
- 更新实体页：`wiki/entities/NVIDIA Blackwell.md`、`wiki/entities/阿里巴巴.md`
- 未发现与现有 wiki 的直接冲突；原文 L20A/L20C、FA3 baseline 与多组峰值吞吐口径不一致，并含 dKdV 变量名笔误，均已显式标记待核实

## [2026-08-21] ingest | REMINDER FF-KDA & CAKE KDA Highlights

- 读取原始资料：`raw/articles/REMINDER FF-KDA & CAKE KDA Highlights.md`，并读取 FF-KDA highlights 配图
- 创建来源页：`wiki/sources/REMINDER FF-KDA & CAKE KDA Highlights.md`
- 创建实体页：`wiki/entities/CAKE KDA.md`
- 更新概念页：`wiki/concepts/KDA.md`、`wiki/concepts/Tensor Memory.md`、`wiki/concepts/CUDA内存层次.md`、`wiki/concepts/Tiling.md`、`wiki/concepts/GPU执行模型.md`
- 更新实体页：`wiki/entities/FlashKDA.md`、`wiki/entities/FlashInfer.md`、`wiki/entities/NVIDIA Blackwell.md`
- 未发现与现有 wiki 的直接冲突；FF-KDA 身份与对应 PR、缺失 exponent-anchor 公式、32 warps/CTA 和 2.0512× benchmark 均已标记待核实

## [2026-08-21] distill | LPT 在 Causal Attention 中的调度优化

- 整理当前对话为：`output/reports/LPT在Causal Attention中的调度优化.md`
- 依据知识页与报告：`wiki/concepts/FlashAttention.md`、`wiki/concepts/Tail Effect.md`、`wiki/concepts/Cluster Launch Control.md`、`output/reports/Prefill Attention 的 CUDA 并行映射.md`
- 更新概念页：`wiki/concepts/FlashAttention.md`、`wiki/concepts/Tail Effect.md`
- 机制归纳：用可见 KV tiles 数估算 causal Q tile 成本，descending Q tile 近似固定长度 LPT，并可与 persistent/CLC scheduler 组合
- 待核实：Atrex FA4 当前 scheduler、2-CTA work-item 编码、已有动态调度能力，以及 LPT 在目标生产 shape 上的收益与 L2 locality 成本

## [2026-08-21] ingest | 译 NVIDIA’s GPUs - 从 Ampere, Hopper 到 Blackwell

- 读取原始资料：`raw/articles/译 NVIDIA’s GPUs - 从 Ampere, Hopper 到 Blackwell.md`，并检查 Pre-Ampere、A100、H100、B200 流水线示意图
- 创建来源页：`wiki/sources/译 NVIDIA’s GPUs - 从 Ampere, Hopper 到 Blackwell.md`
- 创建实体页：`wiki/entities/NVIDIA Ampere.md`、`wiki/entities/NVIDIA Hopper.md`
- 创建概念页：`wiki/concepts/Persistent Kernel.md`
- 更新实体页：`wiki/entities/NVIDIA Blackwell.md`
- 更新概念页：`wiki/concepts/GPU执行模型.md`、`wiki/concepts/CUDA内存层次.md`、`wiki/concepts/Tensor Memory.md`、`wiki/concepts/Megakernel.md`、`wiki/concepts/Tail Effect.md`、`wiki/concepts/Cluster Launch Control.md`
- 更新 GPU 编程主题地图导读，加入 Ampere→Hopper→Blackwell 与 Persistent Kernel→CLC 阅读路径
- 未发现与现有 wiki 的直接冲突；架构与 SKU 混用、double buffering、launch overhead、Hopper→Blackwell 兼容性和 TMEM write-back 简化均已显式标记待核实

## [2026-08-21] query | Hopper 架构变化与 Persistent Kernel

- 读取概念与实体页：`NVIDIA Hopper`、`Persistent Kernel`、`GPU执行模型`、`CUDA内存层次`
- 核对一手资料：NVIDIA Hopper Tuning Guide、NVIDIA Hopper Architecture In-Depth
- 创建报告：`output/reports/Hopper架构变化与Persistent Kernel.md`
- 更新实体页：`wiki/entities/NVIDIA Hopper.md`，补充 FP8 Transformer Engine、thread block cluster、DSMEM、transaction barrier、SMEM/L1、DPX、HBM/L2 与互联变化
- 更新概念页：`wiki/concepts/Persistent Kernel.md`、`wiki/concepts/GPU执行模型.md`，明确 persistent 不是 Hopper 专属，并补充 cluster-aware 资源权衡
- 待核实：具体 WGMMA shape/register 约束与 CUTLASS/FlashAttention 是否采用 persistent scheduler 必须绑定对应版本和 commit

## [2026-08-21] query | Blackwell 相对 Hopper 的新特性

- 读取实体与概念页：`NVIDIA Blackwell`、`Tensor Memory`、`Cluster Launch Control`、`Persistent Kernel`
- 核对 KernelWiki：`tcgen05-mma`、`tmem`、`2sm-cooperative`、`clc`、`nvfp4`，并参考 NVIDIA Blackwell Architecture 与 Tuning Guide
- 创建报告：`output/reports/Blackwell相对Hopper的新特性.md`
- 更新实体页：`wiki/entities/NVIDIA Blackwell.md`，补充 tcgen05/TMEM、FP4/FP6 block scaling、2-SM MMA、CLC、第二代 Transformer Engine 与系统级能力
- 明确边界：TMA、cluster、DSMEM、mbarrier、persistent kernel 在 Hopper 已存在；SM100 能力不能笼统推广到所有 Blackwell SKU
- 待核实：具体指令与资源限制需绑定 SM target、PTX/CUDA/CUTLASS 版本；所有性能数字需绑定 GPU、dtype、shape、metric、value 和 source

## [2026-08-21] query | Fused MoE NVFP4 v1-v5 优化复盘

- 分析用户提供的 Moe-Qwen3_5-Plus_prefill 优化记录，按 routing、top-k、metadata、NVFP4 epilogue、2CTA/TMA multicast 与 specialization 分类
- 交叉核对 KernelWiki：`fused-moe`、`tma`、`tmem`、`2sm-cooperative`、`nvfp4`，以及 SM103/vLLM/SGLang 上游 PR 线索
- 创建报告：`output/reports/Fused MoE NVFP4 v1-v5优化复盘.md`
- 关键修正：runtime top_k 的 warp-uniform 条件不是 lane divergence；165→161 若仍在同一寄存器分配档位不会提高 occupancy；TMEM 不保证 epilogue 对 MMA 零影响；TMA multicast 填充各 CTA 的本地 SMEM
- 未回填 wiki：实现细节和性能数字来自用户提供的内部文档，尚缺 shape、commit、测量方法与可复现证据
- 待核实：SM103 exact-target 兼容性、v0-v5 ablation、2CTA M128/M256 heuristic、determinism 与 preshuffle/layout 契约

## [2026-08-21] query | MoE 计算流程与 TP-EP 实现

- 读取概念页：`MoE`、`Tensor Parallelism`、`Expert Parallelism`、`Wide Expert Parallelism`、`MegaMoE`
- 参考 KernelWiki：`wiki/kernels/fused-moe.md`，结合前序 SM103 NVFP4 v1-v5 文档解释实现术语
- 创建报告：`output/reports/MoE计算流程与TP-EP实现.md`
- 更新概念页：`wiki/concepts/MoE.md`，补充 populate、preshuffle、epilogue 的稳定定义与报告回链
- 区分 TP：全 experts 的权重 shard + C2 partial all-reduce；EP：部分完整 experts + dispatch/combine All-to-All；并补充 EP+TP 混合路径
- 待核实：具体框架可能调整 combine 与 TP collective 顺序、物化或融合 token permutation，以及 preshuffle physical layout

## [2026-08-21] query | MoE 计算流程与 TP-EP HTML 导出

- 基于 `output/reports/MoE计算流程与TP-EP实现.md` 创建独立 HTML：`output/reports/MoE计算流程与TP-EP实现.html`
- 加入 MoE 全链路、Populate route map、Preshuffle layout、C1/C2 Epilogue、TP/EP/混合并行交互标签与对比表
- 页面无外部依赖，支持响应式布局、键盘可操作 tabs、reduced-motion 与打印样式
- 使用 Chrome headless 验证桌面/移动截图和 rendered DOM；通过 HTML anchor、ARIA contract、JavaScript 语法、wiki lint 与 git diff 检查
- 环境未配置 Chrome DevTools MCP，因此以本地 Chrome headless 与静态可访问性审计替代

## [2026-08-21] maintenance | 人读报告默认 HTML

- 读取全局 skill：`~/.pi/agent/skills/html-artifacts/SKILL.md`，采用其 format gate、单文件、自包含与浏览器验证约定
- 更新 skills：`kb-query` 与 `kb-distill` 的长篇人读报告默认输出 HTML；`kb-export` 保留 Markdown→Anki TSV 的机器输入契约
- 更新 schema/docs：`AGENTS.md`、`output/README.md`、`scripts/README.md`
- 更新索引脚本：识别 HTML 报告，同 stem 时优先 HTML，并新增 `scripts/test_update_index.py`
- 更新回链：`wiki/concepts/MoE.md` 改为指向 HTML 报告

## [2026-08-21] maintenance | 拆分 HTML Export 与 Anki Cards

- 按用户选择重新定义 `kb-export`：从 wiki/既有 output 生成 `output/exports/<标题>.html` 自包含人读 artifact
- 新增 `kb-cards`：承接原 `kb-export` 的 Markdown 卡片与 Anki TSV 工作流
- 更正上一条日志边界：Anki Markdown 契约属于 `kb-cards`，不再属于 `kb-export`
- 更新 schema/docs：`AGENTS.md`、`output/README.md`、`scripts/README.md`、`scripts/export_cards.py`
- 更新索引：增加 `output/exports/*.html` 的资源统计与《HTML 导出》区

## [2026-08-26] query | DFlash 与 DSpark 投机解码机制

- 读取概念页：`DFlash`、`DSpark`、`并行投机解码`、`Speculative Decoding`
- 读取来源页：`并行投机解码(DFlashDSpark)的快速理解与vLLM实测`
- 参考原论文：DFlash arXiv:2602.06036、DSpark arXiv:2607.05147
- 更新概念页：`wiki/concepts/DFlash.md`、`wiki/concepts/DSpark.md`，补充 single-step block diffusion、半自回归修正、STS 与 hardware-aware scheduler
- 待核实：vLLM 正式支持版本及是否完整实现 DSpark 论文 scheduler / STS 流程

## [2026-08-26] query | DFlash 与 DSpark 投机解码详解

- 读取概念页：`DFlash`、`DSpark`、`并行投机解码`、`Speculative Decoding`
- 参考原论文：DFlash arXiv:2602.06036、DSpark arXiv:2607.05147，以及 DeepSpec 官方仓库
- 创建报告：`output/reports/DFlash与DSpark投机解码详解.html`
- 更新概念页：`wiki/concepts/DFlash.md`、`wiki/concepts/DSpark.md`，增加报告回链
- 浏览器验证：Chrome Headless 桌面 1440px、窄屏 500px、交互 tab、DOM/heading、页面脚本错误与打印 PDF
- 待核实：vLLM 正式支持版本及是否完整实现 DSpark 论文 scheduler / STS 流程

## [2026-08-26] ingest | DSpark：结合半自回归生成与置信度调度的投机解码技术

- 读取原始资料：`raw/articles/DSpark：结合半自回归生成与置信度调度的投机解码技术.md`
- 创建来源页：`wiki/sources/DSpark：结合半自回归生成与置信度调度的投机解码技术.md`
- 更新概念页：`wiki/concepts/DSpark.md`、`wiki/concepts/DFlash.md`、`wiki/concepts/Speculative Decoding.md`
- 更新实体页：`wiki/entities/DeepSeek V4.md`、`wiki/entities/DeepSeek-AI.md`
- 澄清：DFlash block 内并非计算上完全独立，但不会根据本轮实际采样前缀重新条件化
- 待核实：离线 benchmark 细项、V4 生产流量配置，以及 DeepSpec 是否完整开源 STS 与硬件感知 scheduler

## [2026-08-26] query | Code w Claude London 2026 中文翻译

- 读取原始资料：`raw/articles/Code w Claude London 2026 Rethinking how we build.md`
- 创建中文阅读版：`output/reports/Code w Claude London 2026：重新思考我们的构建方式.html`
- 保留原文链接、产品状态与图片说明；未修改 raw 中疑似错误的 published 日期
- 浏览器验证：Chrome Headless 桌面 1360px、窄屏 500px、HTML 结构、关键译文章节与打印 PDF

## [2026-08-26] query | Claude Skills 完整构建指南中文翻译

- 读取介绍页：`raw/articles/A complete guide to building skills for Claude.md`
- 下载并完整读取官方 33 页 PDF：`The Complete Guide to Building Skills for Claude`
- 创建中文全文阅读版：`output/reports/Claude Skills 完整构建指南（中文翻译）.html`
- 保留全部章节、代码、YAML、表格、故障排查与资源链接；未修改 raw 中疑似错误的 published 日期
- 验证：25 个内容覆盖标记、31 个代码块、HTML 锚点/标题/本地链接、无远程依赖、桌面 1440px、窄屏 500px 与 42 页打印输出

## [2026-08-26] query | Claude Code 动态工作流 Harness 中文翻译

- 完整读取原文：`raw/articles/A harness for every task dynamic workflows in Claude Code.md`
- 创建中文全文阅读版：`output/reports/Claude Code 动态工作流：为每项任务定制 Harness（中文翻译）.html`
- 保留 8 个示例提示词、6 种工作流模式、10 类用例、限制、技巧、链接和作者署名
- 将 9 张远程图片替换为对应小节的自包含说明卡；未修改 raw 中疑似错误的 published 日期
- 验证：28 个内容覆盖标记、8 个提示词卡、9 个配图说明、HTML 锚点/标题/本地链接、无远程依赖、桌面 1440px、窄屏 500px 与 11 页打印输出

## [2026-08-26] ingest | TTT：Learning to Learn at Test Time 两篇解读

- 读取原始资料：`raw/articles/【LLM2】Standford TTT模型(Learn at Test Time).md`、`raw/articles/一文通透TTT：Learning to “Learn at Test Time”，让RNN的隐藏层变成可学习的函数，把T.md`
- 核对原论文：`Learning to (Learn at Test Time): RNNs with Expressive Hidden States`（arXiv:2407.04620）
- 创建来源页：`wiki/sources/【LLM2】Standford TTT模型(Learn at Test Time).md`、`wiki/sources/一文通透TTT：Learning to “Learn at Test Time”，让RNN的隐藏层变成可学习的函数，把T.md`
- 创建概念页：`wiki/concepts/TTT Layer.md`
- 创建实体页：`wiki/entities/TTT-LM.md`
- 更新概念页：`wiki/concepts/线性注意力递归状态.md`、`wiki/concepts/KV Cache.md`；更新 `wiki/maps/模型架构.md` 导读
- 冲突澄清：内循环是多视图重建而非 next-token prediction；模型规模为 350M 而非 250M；TTT-Linear 只在严格特例下等价 linear attention
- 待核实：最新 repo/checkpoint、训练与推理 kernel、serving 状态管理及更大规模 benchmark

## [2026-08-26] query | TTT 模型学习指南

- 读取概念页：`wiki/concepts/TTT Layer.md`、`wiki/concepts/线性注意力递归状态.md`、`wiki/concepts/KV Cache.md`
- 读取实体与来源页：`wiki/entities/TTT-LM.md` 及两篇 TTT 解读来源页
- 创建报告：`output/reports/TTT模型学习指南.html`
- 内容覆盖：状态心智模型、单 token 流程、核心公式、标量手算、内外循环、TTT-Linear/MLP、mini-batch/dual form、理论边界、benchmark、推理工程、误区与 8 道自测
- 未新增需回填的稳定结论；工程章节已显式标注为推导
- 待核实：最新 repo/checkpoint、训练与推理 kernel、runtime 状态管理和更大规模 benchmark
- 验证：静态结构与链接、无远程依赖、桌面 1440px、窄屏 500px、15 页打印输出，浏览器无脚本错误

## [2026-08-27] ingest | On the Design of Qwen3.8-Next Architecture

- 完整读取原始论文：`raw/papers/qwen3.8-Next.pdf`（28 页）
- 创建来源页：`wiki/sources/On the Design of Qwen3.8-Next Architecture：Evaluation, Efficiency, and Training Stability.md`
- 创建模型实体：`wiki/entities/Qwen3.8-Flash-Next.md`
- 创建概念页：`Qwen Sparse Attention`、`Gated Residual`、`N-gram Embedding`、`Muon Optimizer`
- 更新注意力概念：`混合注意力`、`线性注意力递归状态`、`RoPE`
- 更新模型架构概念：`Conditional Memory`、`Hyper-Connections`、`mHC`、`Attention Residuals`
- 更新训练概念：`Critical Batch Size`、`Scaling Laws`；更新实体 `阿里巴巴` 和三个主题地图导读
- 命名澄清：文件名 qwen3.8-Next、论文标题 Qwen3.8-Next Architecture、正文模型 Qwen3.8-Flash-Next；397B/17B 基线为 Qwen3.7-Plus-Base
- 未发现与现有 wiki 的直接事实冲突；保留 loss/downstream、pretraining/post-training 与 kernel/end-to-end 口径差异
- 待核实：最终绝对训练 token/FLOPs、n-gram 寻址与 host-memory 指标、Canzona 开源状态及生产 runtime 支持

## [2026-08-27] ingest | DeepSeek-V3.2-Exp: Boosting Long-Context Efficiency with DeepSeek Sparse Attention

- 完整读取原始论文：`raw/papers/DeepSeek_V3_2.pdf`（6 页）
- 创建来源页：`wiki/sources/DeepSeek-V3.2-Exp：Boosting Long-Context Efficiency with DeepSeek Sparse Attention.md`
- 创建概念页：`wiki/concepts/DeepSeek Sparse Attention.md`
- 创建模型实体：`wiki/entities/DeepSeek-V3.2-Exp.md`
- 更新概念页：`Qwen Sparse Attention`、`MLA`、`KV Cache`、`RoPE`、`Benchmarking`
- 更新实体：`DeepSeek-AI`；更新注意力机制、模型架构、性能分析主题地图导读
- 未发现直接事实冲突；明确 DSA token-level O(L²) indexer 与 QSA micro-block O(L²/r) indexer 的边界
- 评测边界：能力差异受 reasoning output length 影响；H800 服务成本图按 $2/GPU-hour 换算且短 prefill 使用 masked MHA，不估读曲线数字
- 待核实：indexer shape/FP8 细节、精确服务指标、真实流量 failure cases 与大规模生产验证

## [2026-08-27] ingest | GLM-5 系列模型架构演进：DSA、IndexShare、KDA 与 mHC

- 原样复制外部资料到 `raw/articles/glm-5-architecture-evolution.md`，SHA-256 `20872c20213a035bfa4d59c123e607cf8adac730954a9d396ae54ec30f480b4f`
- 创建来源页：`wiki/sources/glm-5-architecture-evolution.md`
- 创建概念页：`wiki/concepts/IndexShare.md`
- 创建实体页：`GLM-5 系列`、`GLM-5.3-Flash`、`Z.ai`
- 更新注意力与架构概念：`DeepSeek Sparse Attention`、`KDA`、`MLA`、`混合注意力`、`mHC`、`RoPE`、`Qwen Sparse Attention`
- 更新投机解码概念：`Multi-Token Prediction`；区分跨层 IndexShare 与 MTP iteration sharing
- 更新 `vLLM`：支持矩阵绑定 commit `94d96e2446d6`，未把通用 KDA 路径误写成 GLM-5.3-Flash 原生支持
- 更新注意力机制、模型架构、投机解码主题地图导读
- 未发现与现有 wiki 的直接事实冲突；显式记录 GLM-5.1/5.3 后训练边界、Flash 独立 Base、K-pool 与 QSA 公式边界
- 待核实：GLM-5.3 独立 config、Flash K-pool 完整公式、IndexShare 2.9× 本地复测及未来 vLLM 支持

## [2026-08-27] query | 先进大模型架构知识图谱

- 创建自包含 HTML 报告 output/reports/先进大模型架构知识图谱.html，统一比较 MLA 双模式、MSA/DSA/QSA/NSA/CSA/HCA、GDN/KDA、IndexShare、mHC、Engram、N-gram Embedding、AttnRes 与 LatentMoE。
- 按当前 DeepSeek V4 官方 Transformers 文档修正 CSA/HCA 边界：CSA 为低倍率重叠压缩后稀疏选择，HCA 为高倍率非重叠压缩后 dense 读取；旧 C128A/RoPE 解析保留为版本相关二手线索。
- 更新 CSA-HCA、DeepSeek V4、注意力机制与模型架构导航；完成桌面、500px 窄屏、17 页打印、矩阵交互、锚点、本地链接、JS 与无远程依赖验证。

## [2026-08-28] query | KCP 与 KDA Context Parallelism

- 基于 Kimi K3 Technical Report §5.1.2 解释 KCP：每个序列分段被压缩为累计 transition 与从零生成的 local state，再通过仿射 prefix scan 恢复各 rank 的精确 incoming state。
- 更新 KDA 概念页，补充一次 AllGather 的固定大小 fragments、与加法型线性注意力/softmax CP/DCP/单卡 SM-level CP 的边界。

## [2026-08-28] ingest | RLTraining Inference Mismatch

- 读取原始资料：`raw/articles/RLTraining Inference Mismatch.md`（675 行）
- 创建来源页：`wiki/sources/RLTraining Inference Mismatch.md`
- 创建概念页：`wiki/concepts/RL 训推不一致.md`
- 更新概念页：`跨 Mesh 权重重分片`、`混合精度训练与推理`、`确定性推理`
- 更新训练与 Scaling 主题地图导读；明确原文 shift/mask 示例错误、KL 配方与固定阈值均未提升为通用结论

## [2026-08-28] query | RL 训推不一致入门解释

- 基于 `RL 训推不一致` 概念页解释 Rollout 与 Trainer 对同一条件 logprob 的对齐目标，以及 importance ratio 被系统偏差扭曲的机制。
- 按根因修复、数值执行对齐、TIS/拒绝采样缓解和 MoE Router Replay 四层整理解决方法；强调无条件统一阈值不存在。

## [2026-08-28] query | RL 训推不一致入门指南

- 读取概念页：`RL 训推不一致`、`跨 Mesh 权重重分片`、`混合精度训练与推理`、`确定性推理`
- 创建自包含 HTML：`output/reports/RL训推不一致入门指南.html`，包含 RL 闭环、条件 logprob 对齐、Ratio 计算器、六类根因、TIS/R3 边界与 22 项调试清单
- 更新概念页与训练与 Scaling 主题地图，补充 HTML 回链
- 完成 1440px、500px、14 页打印、Ratio/错误输入/重置、清单进度与重置、锚点、本地链接、JS 和无远程依赖验证
- 待核实：框架配置名、rollout correction 模式和 Router Replay 支持组合需绑定 VeRL/NeMo RL 版本

## [2026-09-04] query | Qwen3.8-Next Gated Residual 中 gate 的含义

- 读取概念页：`wiki/concepts/Gated Residual.md`、实体页 `wiki/entities/Qwen3.8-Flash-Next.md` 与论文来源页
- 核对官方技术报告第 2.2 节公式（29）–（36）
- 本次 query 澄清：GR 的 gate 是由当前四路 residual state 动态生成的软乘法权重；read gate 按分支、按 channel 控制子层读取，write gate 按分支控制子层输出写回；它不是 MoE router、硬开关，也不是 GDN 内部的状态门

## [2026-09-04] query | Qwen3.8-Next 的 GR、Engram 与 N-gram 区别

- 读取概念页：`Gated Residual`、`N-gram Embedding`、`Conditional Memory`
- 读取实体页：`Qwen3.8-Flash-Next`、`Engram`
- 本次 query 澄清：GR 是四分支残差流的动态读写机制；N-gram 是连续 n 个 token 的局部模式，N-gram Embedding 是以其为键的参数查表；Engram 是 DeepSeek 提出的、以 N-gram 查表为核心并加入压缩、哈希、门控与卷积融合的具体 Conditional Memory 模块。Qwen 的 N-gram Embedding 与 Engram 属于同类方向，但论文未披露足够实现细节，不能直接等同。

## [2026-09-05] interview | 整理历史面试资料为秋招逐题题库

- 完整盘点 output/interview 下 11 份原稿，从 175 个候选问题归并为 146 道通用题和 12 个个人项目/行为提示；保留原稿原路径与全部正文。
- 创建 output/interview/README.md 与 output/interview/秋招问题汇总/README.md；新增 6 个技术专题、个人题单、原稿题目对照及 146 个问题页，更新 output/README.md 入口。
- 123 道题提炼历史短答并标为整理中，23 道题保持待整理；逐题保留原稿章节回链、同义问法和核实边界，没有新建事实来源页或补造个人经历。
- 风险标注：旧框架命名、CUDA Graph/Fluid API、未证实加速倍率、教学代码边界；纠正前向激活峰值账本和通信重叠必然节省显存的误读。未恢复已删除的两份代码，未读写 my_resume。
- 校验：11 份原稿 SHA-256 不变；候选问题映射无遗漏；新导航/问题页内部链接及章节锚点可解析。未逐题独立核验技术事实、运行代码或复测 benchmark。

## [2026-09-07] query | CUDA、ROCm、HIP 与 PTX 的层级关系

- 读取概念页：`CUDA Kernel`、`Triton`，并参考既有报告 `Triton跨芯片支持.md`
- 本次 query 澄清：CUDA 与 ROCm 更接近平台级对应，CUDA C++/Runtime 与 HIP 更接近编程接口级对应；PTX 是 NVIDIA 虚拟 ISA，AMD 工具链没有严格一一对应层，AMDGPU/GCN ISA 更接近最终 SASS，LLVM IR/AMDGPU backend 也不能简单等同 PTX。HIP API 与 CUDA API 有大量迁移映射，但不是功能、语义或性能上的一一对应。

## [2026-09-07] query | RMSNorm 计算公式

- 读取概念页：`wiki/concepts/RMSNorm.md`
- 本次 query 复用既有结论：对每个 hidden vector 沿最后一维计算 `inv_rms = rsqrt(mean(x^2) + eps)`，再执行 `y = gamma * x * inv_rms`；与 LayerNorm 不同，RMSNorm 不减均值。

## [2026-09-10] query | CUDA内存层次、GPGPU与Cache Line入门

- 创建入门报告，解释 GPU/GPGPU/CUDA 关系及 CUDA 存储空间与缓存层次。
- 更新 CUDA内存层次、内存合并访问：据 NVIDIA 官方文档区分 128B cache line、32B sector 和实际 DRAM 流量，修正旧有 line/transaction 混用。
- 示例为地址覆盖推导，不是 benchmark；具体容量与延迟依赖设备。

## [2026-09-11] maintenance | 修复 git pull 与已提交冲突标记

- 根因：本地 `wiki/index.md`、`wiki/log.md` 未提交修改会被远端覆盖；远端 merge commit `abcd54b` 还误提交了两文件中的冲突标记。
- 先以 stash 和 `.git/pi-pull-repair-20260911-093428.patch` 双重备份本地改动，再 fast-forward；保留 2026-09-07 两条本地日志和 2026-09-10 远端日志。
- 重新生成 `wiki/index.md` 与 10 个主题地图；校验无冲突标记，`scripts/lint.py` 通过，`git pull --ff-only` 返回 Already up to date。

## [2026-09-14] query | DeepSeek-V4.1-Flash 配置与技术报告深读

- 基于用户提供的 config、51 页原始技术报告和固定 revision dba1be0a40aa45a94ad051997016db3960a90277 的官方参考实现，创建 output/reports/DeepSeek-V4.1-Flash配置与技术报告深读.html。
- 覆盖 43 层配置映射、CED/CSA2、890 B/token、SWA Bounded Replay、MoE、Engram、Single-Pass mHC、DSpark、视觉与训练系统；含逐层交互、缓存计算器和自测。
- 更新 KV Cache 概念页的字节账本；区分物理 FP4 打包与参考实现 quant-dequant、候选内打分与全量打分后 mask、生产 CED/DSpark 与 minimal forward。未新建来源页或修改 raw。
- 验证桌面与 500px 窄屏、43 层交互、偶数/奇数/批量/非法输入计算、23 个链接及锚点、打印输出；浏览器无脚本错误。未部署模型或复测吞吐。

## [2026-09-14] query | QSA、CSA、HCA 与 CSA2 的 Indexer K 来源

- 核对 Qwen3.8-Next 报告第 6–7 页、DeepSeek V4 第 9–12 页及 V4 官方 Indexer 实现。
- 补充 Qwen Sparse Attention 与 CSA-HCA 概念页：QSA 独立投影并池化 index keys 后展开为 token 读取；CSA 主 KV/index K 独立压缩；HCA 无 indexer；CSA2 从 pre-RoPE 主 latent 派生 index K。

## [2026-09-17] interview | SGLang 与 CUDA 系统一面问题收录

- 新建：7 道重点问题页与 sets/SGLang与CUDA系统一面.md；更新题库入口及相关既有问题页
- 复用：SGLang 框架比较、PagedAttention、推理显存、PD 分离、量化、Roofline；个人项目深挖待用户决定是否写入 my_resume
- 待核实：面试官所说 cache 半双工/全双工的具体硬件对象；SGLang backend metadata 需绑定部署版本

## [2026-09-17] interview | SGLang 与 CUDA 系统一面收录数量更正

- 更正上一条日志：实际新建 8 道重点问题页和 1 个系列页，不是 7 道；其余复用与待核实说明不变

## [2026-09-17] interview | 近期对话与 PyTorch 图编译一面问题补录

- 新增 8 道通用问题页：PyTorch 显存分配器、torch.compile、GEMM、SGLang KV Cache、FlashAttention 1/2/3、FlashDecoding++、复读与 Lost in the Middle、推理理论上限与 SLA。
- 新增 PyTorch图编译与推理系统一面、近期对话面试问题回顾两份题单，并更新总入口与四个分类题单。
- 复用并补链既有图编译器、MHA/MLA、SGLang/vLLM、Decoder-only 页面；简历项目与大规模分布式部署经历按个人题边界仅记录，不编造答案。

## [2026-09-17] interview | 千问 C 端 AI Infra 一面问题收录

- 新增 7 道待整理问题页：SGLang HiCache、PD Router、国产 AI 加速卡对比、计算/访存密集型算子、PyTorch Dispatcher、CUDA RMSNorm、Triton Softmax；新增 sets/千问C端AI Infra一面.md。
- 复用并补链：PD 分离与配比、RadixCache、KV Cache、CUTLASS、FlashAttention-3、Roofline、Online Softmax、线性注意力、图优化。
- 个人题边界：过简历、SGLang 源码阅读与改进、CUDA 新算法算子经历只记录原问法，未编造个人答案。

## [2026-10-08] interview | Kimi AI Infra 一面问题与答案整理

- 新增 9 道问题页和 sets/Kimi AI Infra一面.md；补全既有 Online Softmax 问题页的合并公式。
- 更新题库总入口；按用户顺序收录 10 道题，答案区分通用机制和 DeepEP/DeepGEMM/vLLM 具体实现。
- 待核实：面试官所指 DeepEP 版本及 rank-major 去重的具体代码路径；性能取舍需按目标硬件和 shape 实测。

## [2026-10-08] interview | 百度 Infra 面试问题与答案收录

- 新增 5 道独立问题页与 sets/百度Infra面试.md；按用户给出的题目顺序收录。
- 更新题库总入口和 GPU与算子分类入口；短答补充 pinned memory、LDG/TMA、GEMV 与 shared memory 的适用边界。
- 待核实：具体 GPU 与 shape 下的带宽余量、TMA 收益和 GEMV 参数需实测；本轮未运行 GPU benchmark。

## [2026-10-08] interview | 秋招题库空答案与旧稿去重

- 补齐原先 28 道待整理题的短答与边界；CUDA RMSNorm 和 Triton Softmax 增加基线代码；HiCache 与国产卡仍为整理中
- 将推理系统专题面试稿第 3 至 5 题的重复答案收束到 PagedAttention 题页，保留原章节标题和链接
- 尚未逐题核实其余 125 道历史整理中题目，代码未在 GPU 上编译运行

## [2026-10-08] interview | Hopper WGMMA 与传统 MMA

- 新建：output/interview/秋招问题汇总/questions/Hopper 为什么设计 WGMMA，传统 MMA 有什么局限.md；更新 GPU与算子题单及秋招问题汇总入口。
- 待核实：具体性能收益依赖目标 GPU、dtype、shape 和实现，未运行 GPU benchmark。

## [2026-10-08] interview | 昆仑芯 AI Infra 一面题单

- 新建 sets/昆仑芯AI Infra一面.md；新增 7 道待整理通用题页：PP chunk 调度、多请求 chunk、模型特定 KV 布局、KV dtype、MTP 参数、达芬奇架构、前缀树
- 复用并补链 11 道已有问题页，更新题库 README 与推理服务、平台与工程分类入口；个人项目题与反问反馈只保留在题单
- 待确认：PP 的具体实现、3k chunk 的预算含义、DS V4、V3/V4 top-k 所指对象、KV Cache 写/读 bound 的原话；不为本批题目补造答案

## [2026-10-08] interview | 小鹏汽车端侧 AI Infra 三面问题与答案

- 新建 5 道通用技术题页与 sets/小鹏汽车端侧AI Infra三面.md，按面经顺序覆盖 PD 多副本仿真、稀疏量化、端侧异构调度、跨帧缓冲和 CUDA 第 K 大。
- 更新既有缓存感知 Router 问题页与题库、分类导航；个人项目结果与团队口述指标均保留待核实边界。
- 未运行 Orin/Thor 或 CUDA benchmark；第 K 大答案限定有限整数值域，L2 收益需实际复用与 profiling 验证。

## [2026-10-10] interview | 10月10号面试遇到的问题

- 收录 2026-10-10 面试回忆，共 5 个问题；新建 3 道问题页与 sets/10月10号面试遇到的问题.md，补充既有 Memory-bound 与 GEMM 优化两页。
- 更新秋招题库 README、GPU与算子和推理服务入口；保留 EP/TP/PP 收益条件、SIMT 优化边界及 M/N/K/block size 公式假设。
- 待核实：具体模型、GPU、框架版本、互联与 shape 下的性能收益需实测；本轮未运行 GPU benchmark。

## [2026-11-05] interview | 英伟达 AI Infra 五面面经

- 按三张截图原顺序收录 37 题：新建 31 道问题页，复用并补充 6 道已有题页；新增 sets/英伟达AI Infra五面面经.md 与编程、数学与算法分类入口。
- 补充 FlashAttention/Flash Decoding、Prefix Cache、Wide-EP 定量计算、PD 配比、MoE A2A 与 MHA/GQA/MLA 算术强度；更新题库总入口及 GPU与算子、推理服务、分布式训练导航。
- 题意待确认：排序二叉树替换规则、任务调度截图裁切和空间定义、MLA 激活大所指语义、数字字符串求和约束。公式保留假设，代码未编译且未运行 GPU benchmark；FP32 数值在前序对话以 Python struct 核对。

## [2026-11-05] query | MoE Grouped GEMM 的权重 L2 复用

- 在 MoE 概念页补充跨 M tile 权重复用、调度权衡与验证指标。
- 核对 PyTorch grouped GEMM 实现与 NVIDIA PTX 缓存提示语义。未运行 GPU benchmark。

## [2026-11-05] ingest | Hopper与Blackwell GPU算力带宽规格及Roofline估算

- 新增 GPU算力与带宽速查概念页及 NVIDIA Hopper与Blackwell GPU规格核对来源页，收录用户原表全部精度、显存、MIG与互联指标；外部一手文档直接链接，未修改 raw。
- 局部更新 Hopper、Blackwell 实体、Roofline 与混合精度概念，以及性能分析主题地图导读；补齐双向引用。
- 澄清稠密/稀疏、SXM/HGX与NVL、单卡/整机、HBM/互联和双向聚合口径；B300 FP4以整机108 PFLOPS除8为13.5 PFLOPS，单卡PDF显示14 PFLOPS舍入值。
- H800 SXM完整原厂PDF读取失败，保留用户表并显式标记待逐项核实；未运行GPU benchmark。

## [2026-11-05] interview | 英伟达高性能计算 26 题与 SDE／强化学习岗位面经

- 新建 26 道问题页、更新 8 道既有题页，新增 sets/英伟达高性能计算工程师26题.md 和 sets/SDE与强化学习岗位面经.md，更新秋招题库与分类入口。
- 保留 SDE HM 第 4 题、部分 RL 基础题、训练／推理与算法轮的题干缺失；电影选座、动态规划和贪心题的练习假设单独标注。CUDA 代码未运行 GPU 测试。

## [2026-11-05] interview | 推理并行、昇腾调优与 MLIR 面试追问

- 在 output/interview/秋招问题汇总/ 新增 14 道问题页、更新 5 道已有问题页，新增 sets/推理并行、昇腾调优与 MLIR 面试追问.md 并更新总入口。
- 待核实：950PR/950DT 官方 FP16 峰值、Decode TopK 分段和同分细节、四个 mini.* Op 的实际定义。SFT 个人配置及实测结果保留待补。

## [2026-11-05] distill | ZeRO/FSDP 通信账本与 torch.compile 编译边界

- 回填 ZeRO、FSDP、Torch Compile 三个概念页，分别补充分片通信量、前反向时序和编译边界定位。
- 复用并更新秋招题库中 ZeRO 与 FSDP、ZeRO 各阶段与 Offload、torch.compile 三道题。
- 通信量按 ring 与每卡单向发送推导；框架实际 collective 随版本和配置变化，未运行性能实测。依据为 ZeRO 论文、PyTorch、DeepSpeed 与 NVIDIA NCCL 文档。

## [2026-11-09] ingest | 谈谈 DeepInfer

- 完整读取 raw/articles/谈谈 DeepInfer.md；新增同名来源页与 DeepInfer 实体页。
- 局部更新分层 KV Cache、缓存感知路由、PD分离及 DeepSeek-AI，补齐双向引用。
- 未发现直接事实冲突；显式区分持久缓存驻留与执行期状态，保留多级缓存和集中式存储的架构取舍。
- 开源范围、财务指标、DualPath 适用版本与模型质量归因待核实；未独立核验外链或复测性能。

## [2026-11-09] ingest | 详细分析 DeepSeek-V4.1 Flash 技术报告(1)：模型结构

- 完整读取 824 行剪藏；经用户确认按可读正文及既有核对结果入库，公式和配图缺失明确保留待核实。
- 新增同名来源摘要、DeepSeek-V4.1-Flash 实体、Causal Encoder-Decoder 与 CSA2 概念页。
- 局部更新 Shared KV Cache、KV Cache、CSA-HCA、mHC、DSpark、Engram、DeepSeek-AI，补齐双向链接。
- 记录主 KV 的 MXFP4 命名与 E4M3 分组描述不一致、Engram 版本卷积差异、全局字节账本与局部运行状态边界；不把作者损失猜测和表达力论证当作已确认事实。
- 未改写 raw，未复测 GPU 性能或重新核验完整技术报告；沿用已有固定 revision 的实现边界。

## [2026-11-09] ingest | AI Infra 早报｜vLLM 让 MoE 下投影少搬一次数据

- 完整读取剪藏正文，新增同名来源摘要；未修改 raw。
- 局部更新 MoE、算子融合、vLLM、FlashInfer，补充 expert-sorted 布局与激活量化衔接案例及双向引用。
- 未发现直接事实冲突；性能 6.0%–7.6%、PR 合并及 release 功能均按来源声称记录，未独立核验 PR/release 或复测。
- 明确区分布局优化、融合与 TMA 的贡献边界，以及旧 GLM 支持矩阵与后续 PR 的版本边界；LangGraph 旁支仅保留于来源页。

## [2026-11-09] distill | MoE Sorted-A TMA 实现与 TP8 Prefill 测试核验

- 依据 vLLM PR #64760 说明、diff 与测试命令更新既有早报来源页、MoE、算子融合和 vLLM；head d5c86e9a065717f84e62af57903b9c5121725923。
- 明确 GEMM1 sorted store、独立激活量化 kernel、GEMM2 sorted-A TMA load，区分 GPU 内路径与 EP All-to-All。
- 更正初次摘要：PR 已给 TP8、输入2048、输出1、请求并发1等条件；确认 merge commit 42c043c6b0e4905d590e9cb4bf00bb644bfebb53。
- 稳定版收录、目标EP后端、完整构建环境与独立GPU性能/精度复测仍待核实；未修改raw。

## [2026-11-09] ingest | SGLang 低延迟模式：Kernel 与运行时

- 读取原始资料：`raw/articles/SGLang 低延迟模式：Kernel 与运行时.md`
- 创建来源页并更新 SGLang、PDL、Persistent Kernel、Megakernel、通信-计算重叠、CUDA Graph 执行模式与 DSpark 页面。
- 未发现与已读 wiki 页面的直接冲突；性能结果及插件支持范围须按来源条件与版本核实。

## [2026-11-09] ingest | KV Cache 研习社：LMCache、Mooncake、FlexKV 与分层缓存对比

- 读取原始资料：`raw/articles/KV Cache 研习社 · 深潜  LMCache、Mooncake、FlexKV——三条路线谁在改写 KV 的命运？.md`
- 创建来源页与 LMCache、Mooncake、FlexKV 实体页；更新分层 KV Cache、Prefix Caching、PD分离概念页
- 整理 HiCache、FlexKV 与 vLLM 卸载的定位及选型边界；工业采用规模和版本支持待一手资料核实
- 未发现与现有 wiki 的直接冲突；文章 benchmark 与组合部署论断保留待核实边界

## [2026-11-10] ingest | 李沐：我带着新模型回来了！

- 读取原始资料：`raw/articles/李沐：我带着新模型回来了！.md`
- 创建来源页：`wiki/sources/李沐：我带着新模型回来了！.md`
- 创建概念页：`wiki/concepts/全双工实时多模态交互.md`
- 创建实体页：`wiki/entities/Higgs Realtime Duplex.md`
- 未发现与现有 wiki 的直接冲突；官方资料、评测口径及产品状态待核实

## [2026-11-10] interview | 长上下文与全局缓存调度面试题

- 新建：output/interview/秋招问题汇总/sets/长上下文与全局缓存调度面试题.md 及16个问题页；更新题库 README 和3个既有问题页
- 待整理/待核实：三道个人经历题待本人提供；系统方案、版本及性能需实际验证

## [2026-11-10] interview | C++与推理系统及 CUDA 面试回顾

- 新建：6 个问题页与 1 个系列题单；更新：C++ 多态、CUDA occupancy、Marlin 题页及题库入口
- 待核实：具体框架版本、GPU 实现与性能收益需结合源码和实测

## [2026-11-10] interview | CUDA 截图系列15题

- 新建：output/interview/秋招问题汇总/sets/CUDA 截图系列15题.md；questions 中新增 batch1 decode、L2 persistence、SpMM、shared histogram、GPUDirect RDMA 共5题，更新10道复用题和2个相关题链接，更新题库 README。
- 待核实：设备版本、具体实现与性能；历史 Graph 和 Reduce 原稿仍整理中。

## [2026-11-10] ingest | Taking vLLM Apart A Practical Guide to Disaggregated Serving

- 读取原始资料：`raw/articles/Taking vLLM Apart A Practical Guide to Disaggregated Serving.md`
- 创建来源页：`wiki/sources/Taking vLLM Apart A Practical Guide to Disaggregated Serving.md`
- 更新概念页：`wiki/concepts/PD分离.md`
- 更新实体页：`wiki/entities/vLLM.md`
- 未发现与现有 wiki 的直接冲突；接口版本和修复状态待核实

## [2026-11-11] ingest | DWDP: Distributed Weight Data Parallelism for High-Performance LLM Inference on NVL72

- 读取原始资料：`raw/papers/DWDP.pdf`；核对关键图表与实验边界
- 创建来源页和 DWDP 概念页
- 更新 DP Attention、Expert Parallelism、PD分离交叉引用
- 未发现与既有相关页面直接冲突；上游实现状态待核实

## [2026-11-17] interview | Kimi 面试：AllReduce、EP、NVFP4 与 Hadamard

- 新建 5 个问题页，更新 2 个既有问题页及 Kimi 系列、题库入口
- 待核实：具体后端版本、scale 布局与实际性能；个人 dequant 经历由用户填写

## [2026-12-02] ingest | GLM 5.3 Optimizations, Part 1 Hybrid HiSparse Offloading in vLLM

- 读取原始资料：`raw/articles/GLM 5.3 Optimizations, Part 1 Hybrid HiSparse Offloading in vLLM.md`
- 创建来源页：`wiki/sources/GLM 5.3 Optimizations, Part 1 Hybrid HiSparse Offloading in vLLM.md`
- 创建概念页：`wiki/concepts/Hybrid HiSparse.md`
- 更新概念页：`wiki/concepts/分层 KV Cache.md`、`wiki/concepts/DeepSeek Sparse Attention.md`、`wiki/concepts/IndexShare.md`、`wiki/concepts/Multi-Token Prediction.md`
- 更新实体页：`wiki/entities/vLLM.md`、`wiki/entities/vLLM Team.md`、`wiki/entities/GLM-5 系列.md`，并补充 `wiki/maps/KV Cache.md` 导读
- 未发现机制层直接冲突；已按时间线衔接 `GLM-5.3` 公开部署口径与早期无独立 config 的记录，并标注远程 SVG 图表数值待核实
