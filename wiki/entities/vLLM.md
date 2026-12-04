---
type: entity
entity_type: 框架
topic: 推理服务
sources: 24
updated: 2026-06-12
---

# vLLM

## 一句话说明

面向大语言模型推理与 serving 的高吞吐开源系统，以 `PagedAttention` 和高效调度能力著称。

## 类型

- 项目 / 推理框架

## 核心信息

- 常被用作生产级 LLM serving 引擎，强调吞吐、显存利用率和多请求调度效率。
- 与 `PagedAttention` 关系非常紧密，这也是它在社区中的标志性设计之一。
- 在本文语境里，vLLM 被提到支持 `Prefix Caching`。
- 在 Stanford CS336 推理课的语境里，vLLM 代表的是“把 paging、continuous batching 和现代 attention kernel 结合起来的推理系统”。
- 新增来源进一步把它的 `PagedAttention` 讲清楚为 `logical block / physical block / block table` 的组合，这也是面试里最常见的解释路径之一。
- 新来源 `MRV2` 进一步说明，`vLLM` 的优化重点不只在 `PagedAttention`，还在于执行核心本身：包括 `persistent batching`、GPU-native input preparation、async-first scheduling 和更模块化的 `ModelState` 抽象。
- 新增来源还补入了 `vLLM` 在可复现性上的一条工程主线：除了给采样设置 `seed`，还可以通过关闭 `V1 multiprocessing`、开启 `Batch Invariance` 等方式减少调度与 kernel 路径带来的非确定性；但这通常会带来性能回退，且支持范围有限。
- 新来源补充了 `vLLM` 在 speculative decoding 上的使用面：它不仅支持小 draft model，也支持 `ngram / suffix / MTP / EAGLE` 等多类 speculative 配置，但不同版本和并行策略存在能力边界。
- DFlash/DSpark 来源进一步称其测试环境中的 vLLM `0.26.0` 可通过 `--speculative-config` 的 `method=dflash/dspark` 部署 [[../concepts/并行投机解码|并行 drafter]]；其中 DSpark 还按 confidence 与硬件 `SPS(B)` 动态选择各请求 verify length。该支持矩阵、CLI 和并行限制尚未按官方源码 commit 复核。
- 新增截图整理补足了 `vLLM v0 -> vLLM v1` 的调度架构变化：v1 以 `{request_id: num_tokens}` 形式统一 prompt/output token 的每步调度决策，更自然地支持 chunked prefill、prefix caching 和 speculative decoding；但 `token quota`、chunked prefill 默认行为和优先级调度能力都需要按具体版本核实。
- 新来源 `SGLang：LLM推理引擎发展新方向` 把 `vLLM` 放在推理框架演化史中讨论：它因 `PagedAttention`、PyTorch 生态易用性、开源社区和多硬件支持成为现象级系统，但也可能像早期 `Caffe` 一样在新使用范式和硬件压力下继续被重构。
- 新增截图整理校正了一个常见误解：`vLLM` 的抽象重心偏 serving engine，但这不等于它只能做单轮简单问答；它也在支持 prefix caching、structured output、speculative decoding、多模态等能力。
- 新增 `PageAttention代码走读` 从源码实现角度补充了 decode kernel 视角：`vLLM` 通过 `block table` 间接读取 paged KV cache，kernel 对每个 sequence/head 遍历历史 KV blocks，并在历史 token 维度完成 attention softmax。
- 新增 `vLLM皇冠上的明珠：深入浅出理解PagedAttention CUDA实现` 从 CUDA 并行算法角度补充 `PAv1`：每个 thread block 负责一个 `sequence/head` 输出行，warp/thread group 分摊 paged KV cache 的 QK 与 PV 两段计算，并指出 PAv1 与 FlashAttention/FlashDecoding 的任务切分差异。
- 新来源 `RTP-LLM` 将 `vLLM` 作为模型加载、TTFT、推测解码和多模态吞吐的对比基线；这些对比应限定在原文给出的模型、硬件、并行配置和框架版本下。
- 新来源 `vllm并行策略之DCP` 补充了 `vLLM` 的 decode context parallel 口径：DCP 复用 TP group，通过 `--decode-context-parallel-size` 在 decode 阶段沿 `seq_len` 维分片 KV cache，适合 `MLA/MQA/GQA` 这类 `num_kv_heads` 较小、纯 TP 容易复制 KV cache 的场景。
- `vLLM` 的 `--enforce-eager` 与 `cudagraph_mode=NONE` 不完全等价：前者是运行在 eager mode 的总开关，会关闭 `torch.compile` 集成和 CUDA Graphs；后者只关闭 CUDA Graphs，仍可能保留 `torch.compile` / vLLM compile 的其他路径。
- 截至官方 `main` commit `2dfb8ba`，V1 默认使用 `VLLM_COMPILE` 模式；[[../concepts/Torch Compile|Torch Compile]] 在这里不只是通用 Inductor fusion，还承担自定义 backend、编译缓存、piecewise compilation、shape specialization、custom passes 与 CUDA Graph 分区等职责。Attention 等重型路径通常作为 custom op 保留专用 kernel，因此“热点由手写 kernel 承担”不等于整个框架很少使用 compile。
- vLLM V1 的 [[../concepts/CUDA Graph 执行模式|CUDA Graph 执行模式]] 区分 workload 与 capture 粒度：`PIECEWISE` 对各类 batch 只 capture graph-safe partitions；`FULL_DECODE_ONLY` 对 uniform decode 使用 full graph，而 prefill 与 mixed batch 不使用 CUDA Graph。
- `Look Ma, No Bubbles!` 将 vLLM 作为 Llama-3.2-1B、batch size 1、BF16 低延迟 decode baseline，指出在该极窄场景中许多短 kernel 边界会限制可用 HBM 带宽；该结论不能直接外推到高并发 serving。
- 新来源 `vLLM AFD Plugin` 展示了 vLLM 的外部插件扩展面：在保留调度器、KV Cache、请求生命周期和 OpenAI 兼容接口的同时，可通过 connector 把每个 MoE 切分层的 FFN 执行移到独立服务，让 Attention 与专家容量采用不同 rank 拓扑。
- vLLM 官方 Wide-EP 来源补充了大规模 DeepSeek serving 路线：Attention DP replicas 独立维护 MLA KV Cache，experts 跨宽 EP group 分布，并用 DeepEP、DBO、EPLB 和 PD 分离处理通信、负载不均与阶段干扰。
- 该来源引用 CoreWeave H200/InfiniBand/ConnectX-7 社区 benchmark 的 `2.2k tok/s/H200`，但收益来自多项 kernel 与 runtime 优化组合，不能归因于 Wide-EP 单项。
- vLLM x TileRT 来源展示了 V1 Connector 的另一条扩展路线：stock vLLM 保留 API、调度、Prefix Cache 和 Prefill，通过 `KVConnectorBase_V1` 与 `MultiConnector` 把部分延迟敏感流量交给 TileRT Decode，同时 native Decode pool 继续服务普通流量。
- 新增 PCP/DCP 解读补充 Context Parallel 路线：DCP 面向 Decode KV context 分片；PCP 面向单个超长 Prefill 的 sequence 并行。官方 `main` commit `1ad5182` 中 PCP 是与 TP 正交、会扩张 world size 的维度：`world_size = PP × PCP × TP`，rank 顺序为 `DP × PP × PCP × TP`；当前 MRV2 实现只支持 MLA，源码采用 partial-Q/full-KV 的 PCP-group AllGather 路径。官方文档另列 partial-Q/partial-KV Ring Attention 方向，但两条策略仍标为 active development；官方仓库当前未实现/提及 Ulysses。
- Kimi K3 Preview记录了vLLM对混合KDA–MLA Cache的核心扩展：将Physical State Block、Scheduler Alignment与Prefix-match Unit解耦；MLA KV、KDA Matrix State与ShortConv State必须对同一个`num_computed_tokens`有效，命中后通过Copy-on-Write恢复为请求私有Running State。该能力属于可复用于其他Hybrid Attention模型的核心基础设施，而不是K3特例补丁。

- GLM 架构整理核对 commit `94d96e2446d6`：[[GLM-5 系列|GLM-5 / 5.1 / 5.2]] 注册为 `GlmMoeDsaForCausalLM`，CUDA 路径复用 `vllm/models/deepseek_v32/` 的 DSA 实现；通用兼容类位于 `vllm/model_executor/models/deepseek_v2.py`，其中 GLM 类是 `DeepseekV2ForCausalLM` 子类。`index_topk_freq`、`index_topk_pattern`、`index_skip_topk_offset` 的读取位置见该来源列出的 `deepseek_v32/attention.py` 与 `deepseek_v2.py`。
- 同一 commit 已有面向 Kimi K3 的 NVIDIA / AMD 通用 KDA 路径及 `third_party/flash_linear_attention` 实现，但没有找到 [[GLM-5.3-Flash]] 的 `Glm5NextForConditionalGeneration` / `glm5_next` 原生注册。因此这只能证明“已有通用 KDA”，不能证明该 commit 支持 GLM-5.3-Flash；未来版本需重新核实。

- `Taking vLLM Apart` 描述 GPU-less frontend：CPU render 将请求模板化并转为 token IDs，token-only engine 执行推理，derender 将输出恢复为响应；该切分可与 PD 分离叠加。render、engine、derender 的模型、tokenizer、模板和 parser 配置需一致。
- 原文指出流式 derender 的 reasoning/tool parser 重放可能成为 CPU 与网络瓶颈；相关实现、修复状态和 v0.31.0 起的示例接口应按实际版本核实，不能把特定 parser 的复杂度推广到所有实现。
- `GLM 5.3 Optimizations, Part 1` 介绍了 [[../concepts/Hybrid HiSparse|Hybrid HiSparse]]：vLLM 将 HiSparse 集成为构建在 Hybrid Memory Allocator（HMA）共享 block pool 上的压力驱动稀疏 KV 卸载层，仅管理 sparse-MLA KV；hot buffer 与 resident page 共处同一 KV-cache tensor，decode 侧通过单一 fused kernel 解析 top-K 并保持 CUDA Graph 可捕获。其他 cache group（含 Indexer KV）继续由原生 `OffloadingConnector`（`TieringOffloadingSpec`）独立卸载，pinned host pool 按 DP replica 分配并在本地 TP ranks 间共享。

## 相关概念

- [[../concepts/Hybrid HiSparse]]
- [[../concepts/MoE]]
- [[../concepts/算子融合]]
- [[Continuous Batching]]
- [[PagedAttention]]
- [[持久批处理]]
- [[Prefix Caching]]
- [[缓存感知路由]]
- [[确定性推理]]
- [[Speculative Decoding]]
- [[vLLM V1 统一调度器]]
- [[LLM Programs]]
- [[SGLang 与 vLLM 对比]]
- [[分层 KV Cache]]
- [[Decode Context Parallel]]
- [[Chunked Prefill]]
- [[Torch Compile]]
- [[CUDA Graph 执行模式]]
- [[Megakernel]]
- [[Attention-FFN 分离]]
- [[Wide Expert Parallelism]]
- [[Dual Batch Overlap]]
- [[Expert Parallel Load Balancing]]
- [[可插拔 Decode 引擎]]
- [[Prefill Context Parallel]]
- [[Ring Attention]]
- [[DeepSpeed Ulysses]]
- [[递归状态 Prefix Caching]]
- [[KDA]]
- [[并行投机解码]]
- [[DFlash]]
- [[DSpark]]
- [[../concepts/DeepSeek Sparse Attention]]
- [[../concepts/IndexShare]]
- [[../concepts/MLA]]

## 相关来源

- [[../sources/GLM 5.3 Optimizations, Part 1 Hybrid HiSparse Offloading in vLLM]]
- [[../sources/Taking vLLM Apart A Practical Guide to Disaggregated Serving]]

- [[../sources/AI Infra 早报｜vLLM 让 MoE 下投影少搬一次数据]]
- [[../sources/LLM推理优化核心技术]]
- [[../sources/斯坦福CS336 Lecture 10 - Inference systems and optimization]]
- [[../sources/美团一面：请介绍 vLLM PageAttention]]
- [[../sources/Model Runner V2 A Modular and Faster Core for vLLM]]
- [[../sources/推理的非确定性运算及vLLMSGLang控制方式]]
- [[../sources/LLM提速利器：投机推理的原理与常见方案]]
- [[../sources/vLLM v0 与 vLLM v1 调度架构差异截图整理]]
- [[../sources/SGLang：LLM推理引擎发展新方向]]
- [[../sources/SGLang 与 vLLM 区别截图整理]]
- [[../sources/PageAttention代码走读]]
- [[../sources/vLLM皇冠上的明珠：深入浅出理解PagedAttention CUDA实现]]
- [[../sources/RTP-LLM]]
- [[../sources/vllm并行策略之DCP(Decode Context Parallel)]]
- [[../sources/Look Ma, No Bubbles! Designing a Low-Latency Megakernel for Llama-1B]]
- [[../sources/vLLM AFD Plugin 发布：为 MoE 推理拆分 Attention 与 FFN，实现灵活部署]]
- [[../sources/vLLM Large Scale Serving DeepSeek @ 2.2k toksH200 with Wide-EP]]
- [[../sources/vLLM x TileRT Specialized Decode for Latency-Critical Serving]]
- [[../sources/vllm PCP 与 DCP 深度解析]]
- [[../sources/A Preview of Production-Scale Kimi K3 Support on vLLM]]
- [[../sources/并行投机解码(DFlashDSpark)的快速理解与vLLM实测]]
- [[../sources/glm-5-architecture-evolution]]

## 冲突与备注

- 2026-11-05 早报转述 PR #64760：针对 GLM 5.3、H200 FP8 MoE，保持 expert-sorted 中间激活并融合 SiLU/乘法/量化，声称端到端提升 6.0%–7.6%。2026-11-09 已核对 PR：merge commit `42c043c6b0e4905d590e9cb4bf00bb644bfebb53`，GPU 内 GEMM1 sorted store、独立激活量化 kernel、GEMM2 sorted-A TMA load；部署为 TP8，报告输入 2048/输出 1/请求并发 1。稳定版收录及独立复测仍待核实；不覆盖旧 commit 的 GLM 支持矩阵，不自动等同 GLM-5.3-Flash。
- 本文只点到 vLLM 的相关能力，没有展开版本差异、调度细节和具体实现限制，后续需要结合官方文档补足
- 目前 wiki 里的 vLLM 条目已经覆盖了 `PagedAttention`、`Continuous Batching`、`Prefix Caching` 三个面试高频锚点，但 `chunked prefill`、`disaggregated prefilling` 还可继续补
- `MRV2` 说明 vLLM 正在把运行时架构从“功能累加”往“模块化、GPU-native、async-first”的方向收束，但截至来源发布时它仍是实验态，并未完全替代旧 runner
- 关于 `Batch Invariance` 的支持模型、硬件条件和性能代价，目前库里仍主要来自经验文章摘要，后续宜补官方文档核实
- 关于 speculative decoding 的方法矩阵和版本限制，目前库里仍主要来自经验文章整理；若后续要写 `vLLM vs SGLang` 对比，宜再补官方文档
- 关于 `vLLM v0/v1` 调度差异，应避免把 v0 简化成“完全不能混合 prefill/decode”，也避免把 v1 说成“prefill/decode 在计算上完全相同”；更准确的边界是调度表示从阶段中心转向 token budget 中心
- 新来源对 `vLLM` 的“Caffe 类比”是作者判断，不是技术事实；可作为框架演化视角保留，但不宜直接当作性能或生命周期结论
- 对比 `SGLang` 时，应把差异落到抽象层和负载结构：`vLLM` 更偏高吞吐 serving，`SGLang` 更偏 LLM Programs runtime；不要写成能力互斥
- `PagedAttention` 的具体 kernel 名称、cache layout 和线程组织属于版本相关实现细节；长期笔记中应保留机制层结论，并在精确引用时补具体 commit
- `PAv1` 适用条件、`PAv2` 切换启发式、以及 MQA/GQA 下是否重复读取 KV cache，均可能随 vLLM 版本和 backend 改动；引用时应落到具体源码版本。
- RTP-LLM 文章中的横向比较属于来源 benchmark 声称，不宜覆盖既有 `vLLM` 条目中关于 PagedAttention、MRV2、统一调度器等机制层总结。
- DCP 来源中的 CUDA backend 支持、PCP 状态、`dcp_all2all` 通信和 Chunked Prefill / Prefix Cache 兼容性都应按具体 vLLM 版本、PR 或官方文档复核。
- `cudagraph_mode=NONE` 只表示不 capture/replay CUDA Graph；如果排查的是 `torch.compile` / Dynamo / Inductor / vLLM compile 本身的问题，应使用 `--enforce-eager` 或进一步设置 compilation mode，而不是只关 CUDA Graphs。
- `Look Ma, No Bubbles!` 中关于 vLLM H100 带宽利用率和相对 megakernel 的性能差距，均应作为来源 benchmark 声称引用，并保留 prompt 长度、生成长度、dtype、硬件和 baseline 配置。
- AFD Plugin 在来源发布时锁定 vLLM `0.19.1` 和 model runner v1，且两种角色均加载完整权重；不能把实验插件的能力外推为任意 vLLM 版本的原生支持。
- Wide-EP 来源基于 2025-12 的 vLLM 能力；CLI、DBO 阈值、EPLB 和 backend 支持应按具体版本核实。
- TileRT 集成依赖 vLLM V1 公共 Connector；跨引擎 KV/sparse index/MTP 状态格式与升级兼容需绑定版本验证。
- PCP/DCP 二手来源对 world size、`ag_rs` 数据流、PCP 上线版本和参数名存在冲突。官方 `main` commit `1ad5182` 已明确 PCP 扩张 world size、DCP 默认不扩张；但发布版本与 backend 数据流仍需绑定实际 commit。
- K3官方博客是权重发布前Preview：Non-disaggregated Serving已工作，但FlashKDA Backend Selection、PD/Offload Prefix Cache、EP与Vendor Validation仍在进行；不能把“已集成”自动写成“所有部署路径已完成生产验证”。
- DFlash/DSpark benchmark 启动命令使用 `vllm/vllm-openai:latest` 且未显式设置 `--tensor-parallel-size`；虽然正文称 vLLM `0.26.0` 和 8×A800 环境，实际 image digest、计算 GPU 数与 TP 拓扑仍待核实，吞吐结果不能视为框架通用基线。
- GLM 支持矩阵只对应 commit `94d96e2446d6`：该 commit 支持 `GlmMoeDsaForCausalLM` 路线，但未找到 `Glm5NextForConditionalGeneration` / `glm5_next` 注册；不能把后续 release、外部分支或通用 KDA kernel 的存在倒推为该 commit 原生支持 GLM-5.3-Flash。
- Hybrid HiSparse 博客评测基于 `neuralmagic/vllm` commit `e8ef1e07bd`（基线 `80cb71c9ff`），计划在 vLLM v0.30 广泛提供，当前仅支持 NVIDIA GPU；发文时启用 MTP 需将每请求 hot buffer 扩至 `(num_speculative_tokens + 2) × top-K`，相关约束和最终配置参数需按正式版本核实。
