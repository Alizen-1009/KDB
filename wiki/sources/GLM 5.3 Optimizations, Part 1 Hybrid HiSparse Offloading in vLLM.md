---
type: source
source_kind: 文章
topic: KV Cache
updated: 2026-12-02
---

# GLM 5.3 Optimizations, Part 1 Hybrid HiSparse Offloading in vLLM

## 来源信息

- 标题：GLM 5.3 Optimizations, Part 1: Hybrid HiSparse Offloading in vLLM
- 作者：[[../entities/vLLM Team]]（实现贡献者含 Matthew Bonanni、Lucas Wilkinson、Simon Veitner [Red Hat]，Fares Obeid [Prime Intellect]，以及 Chao Lei [Ant Group]、Nicolò Lucchesi [Mistral] 协作）
- 日期：2026-09-08
- 类型：官方技术博客
- 原始文件：[[../../raw/articles/GLM 5.3 Optimizations, Part 1 Hybrid HiSparse Offloading in vLLM.md]]
- 原始链接：https://vllm.ai/blog/2026-09-08-glm53-part1-hybrid-sparse-offloading

## 2-3 条核心摘要

- 针对长上下文、多并发 Agent 负载的显存瓶颈，vLLM 将 HiSparse（`arXiv:2608.07009`）集成为压力驱动的稀疏 KV 分层卸载机制（[[../concepts/Hybrid HiSparse|Hybrid HiSparse]]）：显存充足时 sparse-MLA KV 全量驻留 GPU，避免额外传输；显存吃紧时按页释放冷页，仅在 GPU 保留请求尾部、常驻的 Indexer KV 与按 token 索引的 LRU Hot Buffer，使并发请求既不被抢占重算，也不必等全量历史回迁即可继续 decode。
- Hot Buffer 并非单独划出的缓存区，而是通过 vLLM Hybrid Memory Allocator（HMA）从同一 KV block pool 租借、位于同一 KV-cache tensor 内的普通 block，对 sparse MLA kernel 透明。单请求可在 Full / Mixed / No residency 三种页级驻留状态间迁移；decode 时单一 fused kernel 负责 top-K 解析（resident 原地读、hot 命中刷新 LRU、miss 从 pinned host 内存拷贝单行至 LRU 槽），不等待 CPU 决策，保持 CUDA Graph 可捕获。
- Hybrid HiSparse 与 vLLM 现有栈正交组合：仅接管 sparse-MLA KV，其余 cache group（特别是 Indexer KV）仍由原生 `OffloadingConnector`（`TieringOffloadingSpec`）按块独立卸载；由于 MLA KV 跨 TP rank 一致，pinned host pool 按 DP replica 分配并在本地 TP rank 间共享（TP rank 0 写、全 rank 读、CUDA event 保序）。结合 GLM-5.3 的 [[../concepts/IndexShare|IndexShare]]（约每 4 个 sparse-MLA 层仅 1 个 indexer 层），单节点 8× H200 得以首次运行 GLM-5.3 的 1M 上下文并显著提升并发。

## 值得关注的论断

- **常规 Dense Offloading 无法突破运行态并发上限**：原文指出，Preemption 会丢弃 KV 并在恢复时重新支付完整 TTFT；常规 offloading 虽保住 host 端 KV 免于重做 prefill，但 dense attention 仍要求运行中请求的全部历史 token 驻留 GPU，因此并发运行请求数仍受 GPU HBM 硬限制；Hybrid HiSparse 通过让请求在部分驻留（Mixed / No residency）下持续 decode 打破了这一上限。
- **按需卸载与异步预写降低切换抖动**：已完成的 cacheable prefix page 会在继续由 GPU 服务的同时主动排队拷贝到 CPU 内存；一旦显存紧张，已落盘至 host 的冷页可直接释放 GPU 槽位而无需二次拷贝。在 `hisparse-glm` 分支中，所有 sparse-MLA 层的拷贝在 forward pass 后合并为一次 launch，并在模型 GPU stream 上保序。
- **短上下文固定成本与 MTP 缓冲扩容约束**：Hot Buffer 默认为每请求 `2 × top-K` 行，会在 GPU 侧带来按请求计算的固定开销，因此在短上下文场景下普通全量驻留反而可能容纳更高并发；此外，发文时为了在单步验证中同时容纳所有投机 token，启用 [[../concepts/Multi-Token Prediction|MTP]] 需将 hot buffer 扩至 `(num_speculative_tokens + 2) × top-K`（作者称后续计划放松此约束）。
- **实验边界与缺失图像数据**：OpenHands 13 轮评测（首轮 `74,160` tokens，后续每轮 `753` tokens，固定输出 `220` tokens，142K admission limit，TP8、MTP3、FP8 KV cache、`max_num_batched_tokens=32768`、`max_num_seqs=256`、`gpu_memory_utilization=0.92`）在单台 8× H200 上对比 512 GiB 纯 `OffloadingConnector` 基线（commit `80cb71c9ff`）与 384 GiB HiSparse + 128 GiB `OffloadingConnector`（`neuralmagic/vllm` commit `e8ef1e07bd`，计划合入 vLLM v0.30，目前仅限 NVIDIA GPU）。本地 `raw/` 未保存远程 SVG 曲线图（`openhands-pareto-occupancy.svg`）及交互计算器结果，因此不估读具体吞吐/TPOT 数值。

## 关键概念

- [[../concepts/Hybrid HiSparse]]
- [[../concepts/分层 KV Cache]]
- [[../concepts/DeepSeek Sparse Attention]]
- [[../concepts/IndexShare]]
- [[../concepts/Multi-Token Prediction]]

## 相关实体

- [[../entities/vLLM]]
- [[../entities/vLLM Team]]
- [[../entities/GLM-5 系列]]

## 与现有 wiki 的关系

- 新建概念页：[[../concepts/Hybrid HiSparse]]
- 更新概念页：[[../concepts/分层 KV Cache]]、[[../concepts/DeepSeek Sparse Attention]]、[[../concepts/IndexShare]]、[[../concepts/Multi-Token Prediction]]
- 更新实体页：[[../entities/vLLM]]、[[../entities/vLLM Team]]、[[../entities/GLM-5 系列]]
- 冲突与口径衔接：
  - 既有 [[../entities/GLM-5 系列]]（基于 `glm-5-architecture-evolution`）记录“GLM-5.3 无独立公开文本 checkpoint config，仅依据官方说明视为与 5.2 相同 Base”；本篇 2026-09-08 的 vLLM 官方博客已直接使用 `zai-org/GLM-5.3` 启动服务，并称 GLM 5.3 的 IndexShare 为每 4 个 sparse-MLA 层 1 个 indexer 层（与 GLM-5.2 的 `index_topk_freq=4` 口径大体一致，而 GLM-5.2 精确层数为 78 层中 21 个 Full + 57 个 Shared Indexer）。两份来源按时间线与观测口径并存记录，不覆盖旧记录。
  - 未发现机制层直接冲突；Hybrid HiSparse 是对 [[../concepts/分层 KV Cache]] 在稀疏 MLA 场景下的重要范式扩展。

## 待确认

- 原文远程图表 `openhands-pareto-occupancy.svg` 中的具体 interactivity（`1000 / mean_TPOT_ms`）、单卡逻辑总吞吐与平均运行并发数曲线读数（本地 raw 未保存图像，待补充或结合 Part 2 核实）。
- vLLM v0.30 正式合入后的最终配置字段、MTP hot buffer 缩减方案（放宽 `(num_speculative_tokens + 2) × top-K` 约束）以及非 NVIDIA GPU 支持进展。
- HiSparse 论文（`arXiv:2608.07009`）本身与 vLLM Hybrid HiSparse 实现的差异细节。
