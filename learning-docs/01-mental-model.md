# 01｜先建立一次训练迭代的心智模型

不要先把 Megatron Core 想成一堆并行算子。更稳定的理解方式是把一次训练迭代分成五层：

```text
样本层      indexed dataset → GPTDataset → microbatches
模型层      embedding → N × TransformerLayer → output/loss
拓扑层      global ranks → TP / PP / DP / CP / EP process groups
时序层      warmup → steady 1F1B → cooldown
状态层      main_grad → reduce-scatter/all-reduce → optimizer step → checkpoint
```

这五层通过少量“接缝”连接：

- `forward_step_func(data_iterator, model)` 把应用训练循环接到 pipeline schedule。
- `set_input_tensor` 把上一个 pipeline stage 收到的激活接到当前模型分段。
- `grad_sync_func`、`finalize_model_grads_func` 把反向传播接到分布式梯度同步。
- `sharded_state_dict` 把模型/优化器的本地分片接到分布式 checkpoint。

## 一次迭代的主线

1. 数据层从 token 文档构造固定长度的 `(tokens, labels, loss_mask, position_ids, attention_mask)`。
2. 训练入口通过 `get_forward_backward_func()` 按 PP/VPP 配置选择调度算法。
3. 调度器把 global batch 拆成 microbatches；每个 microbatch 调用用户的 `forward_step_func`。
4. `GPTModel.forward` 执行 embedding、decoder block 和输出投影；最后一个 PP stage 计算 loss。
5. 反向传播把梯度写入连续的 `main_grad` buffer，并按 bucket 发起 DP 通信。
6. `finalize_model_grads` 完成未被普通 DDP 覆盖的同步与 token 数归一化。
7. `DistributedOptimizer` 让每个 DP rank 更新其拥有的参数分片，再按需 all-gather 参数。
8. 保存时，各模块用 `sharded_state_dict` 描述“逻辑全局张量”和“本 rank 分片”的关系。

## 三个坐标系

阅读日志或源码时始终写清楚三个坐标系：

- **模型坐标**：layer、head、hidden、sequence、expert。
- **并行坐标**：tp_rank、pp_rank、dp_rank、cp_rank、ep_rank。
- **时间坐标**：iteration、microbatch、forward/backward、warmup/steady/cooldown。

很多误解来自混用坐标。例如“第 3 层”可能是全局 layer 3，也可能是当前 PP rank 的本地第三层；
“batch size”可能是 micro、global 或当前 DP rank 的 local batch。

## 源码锚点

- [`parallel_state.initialize_model_parallel`](../Megatron-LM/megatron/core/parallel_state.py)（约 390 行）：拓扑入口。
- [`pipeline_parallel.get_forward_backward_func`](../Megatron-LM/megatron/core/pipeline_parallel/schedules.py)（约 25 行）：时序分派入口。
- [`GPTModel.forward`](../Megatron-LM/megatron/core/models/gpt/gpt_model.py)（约 187 行）：模型主入口。
- [`finalize_model_grads`](../Megatron-LM/megatron/core/distributed/finalize_model_grads.py)（约 212 行）：梯度同步收口。

## 自测

尝试不看上文，画出五层结构，并在每两个相邻层之间写出一个源码“接缝”符号。若画不出来，
不要继续钻 Attention 内核，先把主线补齐。
