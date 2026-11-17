# TP Attention 后两种 EP 通信方案如何比较？

- 整理状态：已整理
- 题目出处：用户提供的 Kimi 面试回忆，第 4–6 题。

## 30 秒回答

复制 token 的 EP：Attention 的 O projection 后 AllReduce，所有卡获得完整 token；各卡仅算其本地专家并输出完整 token 布局的局部和，MoE 末尾 AllReduce。分片 token 的 EP：O projection 后 ReduceScatter，按 token owner 路由 dispatch 到专家，combine 回 owner；下一层 TP Attention 需要完整 token 时 AllGather。理想 ring、同一组同精度下，前者每卡发送 `4fS`，后者 `2fS+2rS/P`；但低 batch 时延更受轮次、小消息、padding、专家碎片和负载倾斜支配，不能按字节直接判输赢。

## 统一假设和语义

- `P` 张卡既是 TP 又是 EP 组，专家均匀且唯一放置；本 decode step 全组共有 `T` 个不同 token（不是每卡 T），hidden 为 `H`，每元素 `b` 字节，`S=THb`，`f=(P−1)/P`。拓扑、dtype、batch、专家均相同；对 ring 统计**每 rank 平均发送字节**，不把接收再加一次，不是每条物理链路总字节。忽略 router、scale、padding、bias、shared expert、residual/norm 等开销；这些必须在真实实现中补算。
- 两条路径都从同一个 TP O-proj 局部 partial 开始，到下一层 attention 前各卡拿到相同完整 token 结束。假设操作均可按 token 切分，residual 正好加一次，norm 在正确时机进行，路由一致；比较不是任意改 collective 即数学等价。不同 reduction 顺序会有浮点误差。
- A：O-proj **AR** → 全卡完整 token 和 router → 本地专家对选中本卡的 token 计算并加权累加，没命中的 token 填零 → MoE **AR**，得到每卡完整输出。不是所有 GPU 都计算所有专家：每个 expert assignment 正好在其 owner 计算一次，但 router、token 扫描、缓冲和全 token 布局可能重复。空专家 GPU 仍参与 collective。门控权重、bias 和 shared expert 的加入要避免重复归约。
- B：O-proj **RS** → 每卡持有约 `T/P` token → dispatch 到专家 owner → 算本地专家 → combine 回原 token owner → **AG** 以满足下一层 TP attention。`T<P` 时无 padding 的真实 token 不可能平均分，每卡是 0 或 1 个；实际 collective/backend 可能补齐或采用变长实现。若下一层接收分片输入或有不同并行布局，AG 的位置/必要性需要重新核算。

## 字节账本

令 `r` 为每个 token 需要访问的**远端目标 rank 数**的平均值；若每个 assignment 分别传输则为远端 assignment 平均数量。假设 dispatch 按目标 rank 去重、combine 先在目标 rank 聚合，同 dtype 且每个远端 rank 双向各传一个 H 向量：

| 方案 | 按全组总发送字节 | 均摊到每 rank 的发送字节 |
|---|---:|---:|
| A：AR + AR | `4(P−1)S` | `4fS` |
| B：RS + AG + dispatch/combine | `2(P−1)S + 2rS` | `2fS + 2rS/P` |

Ring 下 AR 为 `2fS`，RS 和 AG 各为 `fS`。因此 B−A = `2S(r/P−f)`：在此模型 `r≤P−1`，B 不多于 A；等号对应每个 token 访问所有远端 rank。**不是普适结论**：换算法、通信精度、容量 padding、物理多跳、跨节点级别、层边界或负载最大 rank 后都可能反转。若通信按 assignment 而非 rank 去重，`r` 可大于 `P−1`，B 甚至可更多。

若每 token 选 `k` 个不同专家，共 `E` 个，均匀随机分布在 `P` 个等大小 expert shards，源 rank 与路由独立，则精确期望 `r=(P−1)[1−C(E−E/P,k)/C(E,k)]`；独立有放回近似 `r≈(P−1)[1−(1−1/P)^k]`。若无去重，平均远端 assignment 数是 `k(1−1/P)`。同一远端 rank 的多个专家只有实现支持去重及本地聚合时才按一个向量计。

例：`P=8,T=128,H=4096,b=2,k=2`，`S=1 MiB`，用有放回近似 `r=1.640625`。A 每卡发送 `3.5 MiB`；B 的 RS+AG 是 `1.75 MiB`，A2A 平均 `0.410 MiB`，总约 `2.160 MiB`。这里是理想化单向发送均值，不能当作实测带宽或某条链路的流量。

## Decode 从 batch 1 到大 batch

1. **T=1 或 T<P**：RS 后只有少数 rank 有真实 token，dispatch/返回的参与者与热点高度离散，均摊字节会掩盖最慢 rank。原生集体通信也许需要 padding。A 的稠密短消息 collective、重复 router/扫描与 B 的路由元数据、动态 shape、启动、同步及 gather 的相对成本需实测，不能断言哪种必胜。
2. **T 增大**：更多 token 填充 rank 和 experts，通信量趋近统计期望；B 多目的地消息与 grouped GEMM 的 tile 利用率可能改善，但热点和最慢 rank 决定尾延迟。
3. **进一步增大**：B 可能减少全量复制相关带宽和每卡激活存储；A 的规则 collective 和简洁数据流可能更易调优。expert 权重读取、每 expert token 数、拓扑（NVLink/IB）、分层通信、FP8 dispatch/BF16 combine、量化误差、GPU SM 占用、overlap、Graph/padding 和容量都改变拐点。
4. 用真实路由按 `T=1,2,4,...` 测 TTFT 之外的逐层时间和 TPOT/P50/P99、tokens/s；拆出 AR/RS/AG、dispatch/combine、router、GEMM、同步等待，记录每 rank 最大/均值、有效字节、padding、带宽和 SM 使用。比较相同模型、精度、容量、拓扑和 SLA。

## 关联知识

- [[MoE 的专家并行 EP 如何工作，核心通信与系统难点是什么|EP 与通信量]]
- [[DeepEP normal 与 low-latency 模式有什么区别|DeepEP 模式]]
- [[all-reduce 与 reduce-scatter 加 all-gather 是什么关系|AllReduce 分解]]
- [[../../../../wiki/concepts/Expert Parallelism|Expert Parallelism]]

## 参考来源与待核实

- [NCCL collectives](https://docs.nvidia.com/deeplearning/nccl/user-guide/docs/usage/collectives.html)、[DeepEP 官方仓库](https://github.com/deepseek-ai/DeepEP)。上表和概率是按明确假设的推导，不是库的性能声明；具体后端的去重、容量和链路路径须按版本与 profiler 核实。

## 所属题单

- [[../sets/Kimi AI Infra一面|Kimi AI Infra 一面]]
