# all-reduce 与 reduce-scatter 加 all-gather 是什么关系？

- 整理状态：已整理
- 题目出处：既有面试原稿（见文末具体章节）

## 30 秒回答

从结果看，all-reduce 可以分解为 reduce-scatter 再 all-gather：先把各 rank 的对应分片求和并分散持有，再收集完整归约结果到每个 rank。

## 深入解释

这是语义分解，具体 collective 算法、通信量、启动次数和重叠方式取决于实现；若后续只需本地分片，可停在 reduce-scatter，省掉 all-gather。

Ring AllReduce 将张量分为 P 块，先经 P−1 轮邻居交换并归约得到各自分片，再经 P−1 轮收集完整结果；每 rank 发送约 `2(P−1)/P·S` 字节。小消息也可使用树形、递归倍增等算法，选择受拓扑、消息大小和实现影响，ring 不是唯一方式；浮点归约顺序不同可能不逐位一致。

- Kimi 面试中将这一分解用于比较 [[TP Attention 后两种 EP 通信方案如何比较|TP 后两种 EP 方案]]。

## 关联知识

- [[../../../../wiki/concepts/集合通信|集合通信]]

## 参考来源与待核实

- [NCCL collectives 文档](https://docs.nvidia.com/deeplearning/nccl/user-guide/docs/usage/collectives.html)
- [[../../多卡与推理系统面试梳理#9. 最后给一个高频追问清单|多卡与推理系统面试梳理]]


## 所属题单

- [[../sets/Kimi AI Infra一面|Kimi AI Infra 一面]]

- [[../sets/分布式训练|分布式训练]]
- [[../README|秋招问题汇总]]
