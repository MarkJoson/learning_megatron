# 05｜流水线调度与一次训练迭代

## 调度函数不是固定的

[`get_forward_backward_func`](../Megatron-LM/megatron/core/pipeline_parallel/schedules.py) 约 25 行
根据 pipeline world size 和 virtual pipeline 配置返回三种函数之一：无 PP、无交错 PP、有交错
PP。它返回函数对象，因此静态 trace 不会形成普通的“调用到某个 schedule”边；训练循环随后
调用返回值。

关键实现锚点：

- 无 PP：`forward_backward_no_pipelining`
- 有交错 PP：`forward_backward_pipelining_with_interleaving`（约 543 行）
- 无交错 PP：`forward_backward_pipelining_without_interleaving`（约 1606 行）
- 单 microbatch 前向接缝：`forward_step`（约 172 行）
- 单 microbatch 反向接缝：`backward_step`

## 无交错 1F1B

假设 PP stage 数为 `P`。一个 rank 的本地执行分三段：

1. **warmup**：先做若干 F，让激活填满后续 stage。
2. **steady state**：交替做一个 F 和一个 B，即 1F1B；同时通过 P2P 收发激活/梯度。
3. **cooldown**：没有新的 F 后，把剩余 B 排空。

不同 rank 的 warmup 数不同：越靠前的 stage，需要提前发出的 microbatches 越多。第一 stage
看起来“先做很多前向”，最后 stage 则能最早开始反向。

```text
时间 →
stage 0: F0 F1 F2 ... B0 F3 B1 ... Bn
stage 1:    F0 F1 ... B0 F2 B1 ... Bn
stage 2:       F0 B0 F1 B1 F2 B2 ...
```

上图仅表达依赖，不代表源码的精确通信合并顺序。实际实现会使用 `send_forward_recv_backward`、
`send_backward_recv_forward` 等组合操作降低等待。

## `forward_step_func` 契约

调度器本身不懂 GPT batch 和 loss。它要求调用方提供
`forward_step_func(data_iterator, model)`，返回：

1. 模型输出；
2. 一个 reduction/loss 函数。

最后 PP stage 才执行 loss 函数。`forward_step` 支持“loss + 日志”“loss + token 数 + 日志”以及
推理时的任意输出三类返回方式。按 token 归一化时，必须理解 loss 是在 microbatch、DP 和 token
哪个层级求和或平均，避免重复除法。

## 梯度同步为何要延后

同一个 global batch 的多个 microbatch 梯度需要累加。若每个 B 后都立即做 DP all-reduce，会产生
过多通信并可能破坏期望的累加。schedule 在适当区间进入 DDP `no_sync`/禁用 grad sync，仅在
最后需要时恢复；buffer bucket ready 后再与剩余计算重叠通信。

在无交错实现约 1652/1659 行可看到局部 `disable_grad_sync`、`enable_grad_sync` 包装器；有交错
实现也有对应逻辑。它们体现了时序层与状态层的接缝。

## 交错调度

VPP 把每个物理 stage 的 layers 再分成多个 model chunks。同一 rank 在时间上切换 chunk，使
pipeline 的有效分段更细，减少 bubble。阅读约 543 行的交错实现时，重点追踪三个索引：

- `virtual_microbatch_id`
- `model_chunk_id`
- 当前 PP rank 的 forward/backward 方向

不要试图一次记住所有分支。先用小例子 `P=2, chunks=2, microbatches=4` 手工列时序，再对照
`get_model_chunk_id`、`forward_step_helper`、`backward_step_helper`。

## 自测

1. 为什么 `get_forward_backward_func` 到具体 schedule 的静态 call path 可能为空？
2. microbatch 数增加通常怎样影响 bubble 与 activation 生命周期？
3. 为什么 DP grad sync 需要由 pipeline schedule 知道“最后一个反向”的时机？
