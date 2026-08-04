# 07｜梯度缓冲、同步与分布式优化器

## 从 `param.grad` 到 `main_grad`

MCore 的 DDP 不以“反向结束后遍历所有参数再归约”为唯一模式。构造
[`DistributedDataParallel`](../Megatron-LM/megatron/core/distributed/distributed_data_parallel.py)
（类约 19 行）时，会按参数/梯度 dtype 等条件分组，建立连续的 parameter and gradient buffer，
并注册 autograd hook。梯度到达时累加进参数关联的 `main_grad` 视图，bucket 就绪后可提前发起
通信，从而让通信与剩余反向计算重叠。

连续 buffer 的价值：

- 减少大量小 collective；
- 用 bucket 调整通信粒度；
- 为 reduce-scatter 和分布式优化器提供稳定分片区间；
- 方便对齐和复用内存。

`no_sync`（约 386 行）、`finish_grad_sync`（约 432 行）、`zero_grad_buffer`（约 449 行）是理解
microbatch 累加、等待通信与迭代清理的三个关键方法。

## `finalize_model_grads` 做什么

[`finalize_model_grads`](../Megatron-LM/megatron/core/distributed/finalize_model_grads.py) 约 212 行是
一次迭代梯度同步的收口。它不只是普通 DDP all-reduce 的别名；还要处理一些跨组或特殊复制参数
的同步，例如 pipeline 两端共享 embedding、sequence parallel layernorm 相关梯度，以及按 token
数量进行 loss/gradient 缩放等版本相关逻辑。

调试梯度不一致时，应区分：

1. autograd 是否产生了本地梯度；
2. 梯度是否正确累加到 main buffer；
3. bucket collective 是否发起并完成；
4. 特殊参数是否由 finalize 路径额外同步；
5. optimizer 是否读取了正确的本地分片。

## 分布式优化器的所有权模型

[`DistributedOptimizer`](../Megatron-LM/megatron/core/optimizer/distrib_optimizer.py) 约 89 行继承
`MixedPrecisionOptimizer`。它把每个 padded grad buffer 在 DP ranks 间等分；一个参数可能横跨
分片边界，因此源码不是简单的“某 rank 拥有某几个完整参数”，而是维护四类 range：

- 参数在全局 grad buffer 中的范围；
- 参数在 bucket 中的范围；
- 与当前 DP rank 本地 shard 相交的范围；
- 该相交部分在参数自身内部的范围。

这正是 `_build_model_gbuf_param_range_map`（约 96 行）注释描述的模型。每个 DP rank 对自己拥有
的分片做 optimizer update；更新后的参数分片再通过 all-gather 恢复各模型副本运行下一次前向
所需的参数视图。

## 混合精度状态

训练参数、main parameter、gradient 和 optimizer state 可能使用不同 dtype。常见路径是低精度
模型参数参与前后向，FP32 main params 和 moments 保证更新稳定，再把结果复制/聚合回模型参数。
排查 NaN 或 checkpoint 大小时，必须逐一列出这些状态，而不能只看 `model.parameters()`。

## 性能旋钮的因果关系

- `overlap_grad_reduce`：反向中重叠 DP 梯度通信，需要合理 bucket 和 hook 时序。
- `overlap_param_gather`：把下一步需要的参数 all-gather 与计算重叠，需要预取顺序正确。
- `bucket_size`：太小受 latency 限制，太大则推迟首个通信并增加峰值生命周期。
- `grad_reduce_in_fp32`：增加通信量，但可能改善数值稳定性。

只看总 step time 不足以判断这些选项。应分别测计算、collective、暴露通信时间和峰值显存。

## 自测

1. 为什么一个参数可能只由某 DP rank 更新其中一段？
2. `finish_grad_sync` 与 `finalize_model_grads` 为什么不是同一个层次？
3. 增大 bucket 一定会提高吞吐吗？写出两种相反影响。
