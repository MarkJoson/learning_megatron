# 04｜多维并行：每一维到底切了什么

## 总原则

并行策略的本质不是缩写，而是三个问题：切分哪个逻辑维度、本 rank 保存什么、在哪里恢复
全局语义。进程组在
[`initialize_model_parallel`](../Megatron-LM/megatron/core/parallel_state.py) 约 390 行统一构造；
配置默认 order 为 `tp-cp-ep-dp-pp`。不要把 `global_rank % N` 当作通用组映射，直接使用
`parallel_state` 的 group/rank/world-size 查询函数。

| 维度 | 主要切分对象 | 典型通信 | 主要源码 |
|---|---|---|---|
| TP | attention heads、MLP 中间维、词表维 | all-reduce / all-gather / reduce-scatter | `tensor_parallel/` |
| PP | 连续或交错的 Transformer layers | 相邻 stage send/recv 激活与梯度 | `pipeline_parallel/` |
| DP | batch；模型逻辑副本 | 梯度 all-reduce 或 reduce-scatter，参数 all-gather | `distributed/`, `optimizer/` |
| CP | sequence/context 维 | attention 所需 K/V 或部分结果的环形/P2P 通信 | `transformer/attention.py` 等 |
| EP | experts | token dispatch/combine 的 all-to-all 等 | `transformer/moe/` |

## Tensor Parallel

经典 MLP 配对是 `ColumnParallelLinear` 后接 `RowParallelLinear`：第一层把输出特征切开，使每 rank
独立计算一部分中间激活；第二层以这些分片为输入，并在需要处归约成完整 hidden 语义。Attention
则主要按 heads/query groups 切。Sequence Parallel 进一步让某些原本复制的 `[s,b,h]` 区域按
sequence 分片，以降低 activation 显存，但会改变 LayerNorm、dropout 与通信边界。

## Pipeline Parallel

PP 切 layers，而不是单个矩阵。stage 0 接 token，最后 stage 接 loss，中间 stage 只处理激活。
PP 节省每卡参数与激活，但产生 pipeline bubble；microbatch 数越多，bubble 占比通常越小。
VPP 在一个物理 PP rank 上放多个 model chunks，以更细粒度交错减少 bubble，代价是调度更复杂。

## Data Parallel 与分布式优化器

普通 DP 每 rank 计算不同数据，随后同步完整梯度。MCore DDP 把梯度写入连续 buffer 并按 bucket
重叠通信。分布式优化器进一步让 DP ranks 各自“拥有”每个 grad buffer 的连续区间：每个 rank
只更新自己的参数分片，再 all-gather 更新后的参数。这接近 ZeRO-1 的状态/主参数切分思想，但
应以本版本 `DistributedOptimizer` 的具体 buffer range 实现为准。

## Context Parallel

CP 在长序列场景切 context/sequence。与 TP 切 heads 不同，某个 query 要完成 attention 仍需要
跨 CP 分片访问足够的 K/V 信息，因此通信嵌入 attention 计算本身。阅读时关注
`TransformerConfig.cp_comm_type` 如何传入 `Attention`，而不是只看进程组创建。

## Expert Parallel

EP 切 experts。router 先为 token 选择 top-k experts，dispatcher 把 token 送到拥有目标 expert 的
rank，计算后再 combine。EP 的负载均衡是算法正确性之外的性能核心：某些 expert 过热会导致
容量溢出或所有 rank 等待最慢 rank。EP 与 TP/DP 的分组关系比简单乘积更复杂，尤其是 expert
参数和 dense 参数可能使用不同 DP 组；必须通过 `parallel_state` API 查询。

## 组合时的检查顺序

1. 校验 world size 与各并行维度的分解关系。
2. 写出每个 rank 的坐标与本地 layer/head/expert/sequence 范围。
3. 为每个切分写出恢复全局语义所需的 collective/P2P。
4. 标出通信能否与计算重叠，以及 buffer 生命周期。
5. 最后才估算显存与 bubble；否则容易漏掉复制状态和通信 workspace。

## 自测

对 `TP=2, PP=4, CP=2` 的 dense 模型，先忽略 EP，说明一个 rank 的本地模型和输入分别缩小了
哪些维度。再说明 DP size 为什么要由总 world size 和模型并行维度推导，而不应手写猜测。
