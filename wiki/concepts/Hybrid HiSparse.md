---
type: concept
topic: KV Cache
sources: 1
updated: 2026-12-02
---

# Hybrid HiSparse

## 定义

`Hybrid HiSparse` 是 [[../entities/vLLM|vLLM]] 基于 HiSparse（`arXiv:2608.07009`）实现的**压力驱动稀疏 KV 分层卸载机制**：仅在 GPU KV 显存池吃紧时，对 sparse-[[MLA]] KV cache 按页释放冷页到 host 内存，并在 GPU 侧保留请求尾部、常驻的 Indexer KV 与按 token 索引的 LRU Hot Buffer，使并发请求无需抢占或全量回迁即可继续 decode。

## 它解决什么问题

在多轮 Agent 等长上下文、高并发 workload 中，多条长序列同时增长，固定大小的 GPU block pool 会很快耗尽。传统两类手段各有结构性局限：

| 方案 | 显存耗尽时的行为 | 核心代价与并发上限 |
| --- | --- | --- |
| **Preemption（抢占）** | 选中请求释放其 GPU KV cache，稍后重新 prefill | 每次驱逐都重新支付完整 TTFT |
| **常规 Dense Offloading** | 将 KV block 卸载至 host 内存，免去重新 prefill | Dense attention 要求运行中请求的全部 token 回到 GPU，运行态并发仍受 GPU HBM 硬限制 |
| **纯 HiSparse** | 始终把非 top-K 的 sparse-MLA KV 留在 CPU，GPU 仅保留选中 token 与 indexer KV | 即使 GPU 显存充足、低并发时也持续支付 CPU–GPU 传输开销 |
| **Hybrid HiSparse** | 无压力时全量 GPU 驻留；显存紧张时原地逐页释放冷页，仅按需经 hot buffer 取回 top-K 行 | 仅在显存受压（高并发/长上下文）时支付传输成本，打破运行态并发的 HBM 硬上限 |

## 核心机制

### 1. 页级三态驻留（Full / Mixed / No Residency）

Hybrid HiSparse 按 page 追踪驻留状态，单条请求随显存压力动态切换：

- **Full residency（全量驻留）**：所有 sparse-MLA KV 留在 GPU 上提供服务；同时已填满的 cacheable prefix page 会主动排队异步拷贝到 CPU 内存做预备。
- **Mixed residency（混合驻留）**：请求的最新 tail 页保留在 GPU（永不被驱逐），较老的页仅存 CPU，Indexer 选中的历史行保存在 GPU 的 hot buffer 中。block table 同时存放真实物理 block 与 null 占位符；同一请求的部分 top-K token 可直接读 GPU resident page，其余读 hot buffer，从而减少 CPU 重载量。
- **No residency（无驻留启动）**：新请求复用仅存在于 CPU 的 prefix 时，以 null 占位符 + hot buffer 启动，按 Indexer 实际选中的行按需拉取，只为被关注到的历史付费，而不是整段历史。

### 2. 共享 HMA Block Pool 与单一 KV-Cache Tensor

- Hot buffer 并非独立分配的内存区，而是通过 vLLM **Hybrid Memory Allocator（HMA）** 从与普通 KV 页相同的 block pool 租借的普通 block，且位于**同一个 KV-cache tensor** 内。
- 无论是 resident page 中的行还是 hot buffer 中的行，resolver 都返回统一的 HMA row ID，sparse MLA kernel 用同一套 stride 读取，无需感知数据来自 resident page 还是 hot buffer。
- 请求仅在需要时借用 hot buffer 页、不需要时归还；一条请求释放的冷页槽位可直接被另一条请求租借为新 tail 或 hot buffer。
- Hot buffer 按 **token** 索引而非按整块搬运，因此单个 hot buffer 页可容纳来自多个不同 CPU block 的热 token，覆盖更广的上下文范围。

### 3. 单核解析与 CUDA Graph 兼容

- Decode 路径通过单一 fused kernel 完成 top-K 解析：
  - **Resident 命中**：直接原地读取。
  - **Hot buffer 命中**：直接读取并刷新 LRU 条目，不产生拷贝。
  - **Miss**：直接从 pinned host memory 拷贝单行（single row）写入一个 LRU 槽位。
- 整个 decode 路径不等待 CPU 侧决策，因此保持 **CUDA Graph 可捕获**（见 [[CUDA Graph 执行模式]]）。

### 4. 异步预写与跨 TP 共享 Host Pool

- **前瞻式拷贝**：cacheable prefix page 一旦写满就排队拷贝至 host；后续若显存吃紧，该页可直接释放 GPU 槽位而不必再拷贝。即使压力先到达较新页面，排队拷贝后其 GPU 槽位也可立即复用，待传输完成后 host 副本开放用于 [[Prefix Caching]]。
- **批量提交**：在 `hisparse-glm` 分支中，所有 sparse-MLA 层的 host 拷贝在 forward pass 后合并为一次 launch，并在模型 GPU stream 上保序执行，简化同步。
- **TP 间共享 pinned host pool**：由于 [[MLA]] KV 在 TP rank 间完全相同，pinned host pool 按 DP replica 分配并在本地 TP ranks 间共享——TP rank 0 负责写入，所有 TP rank 可读，并通过 CUDA event 保证 stream 顺序。

### 5. 与 Indexer KV、IndexShare 及 vLLM 栈的组合

- **职责分离**：HiSparse 仅管理 sparse-MLA KV；其他 cache group（特别是 Indexer KV）不受 HiSparse 接管，仍使用常规前缀缓存、传输与 `OffloadingConnector`（如 `TieringOffloadingSpec`）按 block 粒度独立卸载。
- **Indexer KV 仍是运行态 HBM 下界**：虽然 sparse-MLA KV 被 hot buffer 封顶，但活跃请求的 Indexer KV 仍随上下文长度增长且必须驻留 GPU；[[../entities/GLM-5 系列|GLM-5.3]] 的 [[IndexShare]] 将其缩减至约每 4 个 sparse-MLA 层仅 1 个 indexer 层，显著放大了 Hybrid HiSparse 的并发收益。
- **PD 分离与投机解码组合**：PD 分离导入的 prefix 若 GPU 装不下可直接落到 host 端；投机解码通过共享请求 hot state 的 per-step replayable resolver plans 协作。

## 关键权衡

- **短上下文固定开销**：hot buffer 默认每请求占 `2 × top-K` 行，带来固定 GPU 显存代价。短上下文下，普通全量驻留往往能放下更多并发请求；长上下文下，Hybrid HiSparse 通过封顶 sparse-MLA 驻留量实现显著更高的并发上限。
- **Hot buffer 大小权衡**：增大 hot buffer 可提高热缓存命中率、减少 PCIe miss 拷贝，但会挤占可用于更高并发的 HBM。
- **MTP 缓冲扩容限制（实现阶段约束）**：截至 2026-09-08 博客发布时，启用 [[Multi-Token Prediction|MTP]] 要求 hot buffer 同时容纳所有验证 token，需按 `(num_speculative_tokens + 2) × top-K` 估算，从而压低可承载并发；vLLM 团队明确标注计划后续放宽该限制。
- **Host Pool 容量约束**：若 HiSparse host pool 过小，CPU 内存本身会先于 GPU 侧（Indexer KV + hot buffer）成为并发瓶颈；此外原生 Indexer offload 的 CPU 池只能扩展前缀缓存，不能减少活跃请求 Indexer 历史的 HBM 占用。
- **适用范围限制**：强依赖 sparse-MLA / top-K token 选择特性（不能直接用于全量 dense attention），且当前 vLLM 实现仅支持 NVIDIA GPU。

## 相关实体

- [[../entities/vLLM]]
- [[../entities/vLLM Team]]
- [[../entities/GLM-5 系列]]

## 相关来源

- [[../sources/GLM 5.3 Optimizations, Part 1 Hybrid HiSparse Offloading in vLLM]]

## 相关概念

- [[分层 KV Cache]]
- [[DeepSeek Sparse Attention]]
- [[IndexShare]]
- [[MLA]]
- [[PagedAttention]]
- [[Prefix Caching]]
- [[Multi-Token Prediction]]
- [[CUDA Graph 执行模式]]
- [[PD分离]]

## 研究备注

- 原文计划将 Hybrid HiSparse 合入 vLLM v0.30（博客评测基于 `neuralmagic/vllm` commit `e8ef1e07bd`），待正式版本发布后核实最终 CLI 参数与默认行为。
- 后续可结合 Part 2（PCP + DCP + Hybrid HiSparse on 16 H200s）补充 PD 分离中 Decode 池与上下文并行的组合表现。
- HiSparse 原始论文（`arXiv:2608.07009`）与 vLLM Hybrid HiSparse 设计的逐项差异仍待摄入原论文后核对。
