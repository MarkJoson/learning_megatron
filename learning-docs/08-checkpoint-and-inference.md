# 08｜分布式 Checkpoint 与推理路径

## Checkpoint：保存逻辑张量，而不是 rank 文件偶然布局

模型并行训练中，本 rank 的 state dict 只是全局模型的一组分片。MCore 让模块通过
`sharded_state_dict` 返回带分片元数据的对象，再由
[`dist_checkpointing.serialization.save`](../Megatron-LM/megatron/core/dist_checkpointing/serialization.py)
（约 288 行）选择保存策略；加载入口 `load` 在同文件约 56 行。

核心抽象是区分：

- **common state**：所有 rank 一致或只需保存一次的普通状态；
- **sharded state**：带全局 shape、offset、轴语义等元数据的 tensor/object；
- **strategy**：把抽象分片映射到具体存储后端和并行 I/O；
- **strictness/validation**：检查缺失、额外键和分片覆盖完整性。

这样做的目标之一，是让保存拓扑与加载拓扑不必完全相同。是否真正支持某种 resharding 仍取决于
该版本的张量元数据和策略能力，不能假定任意 TP/PP/EP 变化都自动可用。

## 阅读保存路径

```text
GPTModel.sharded_state_dict
  → TransformerBlock / TransformerLayer / TP modules 递归产生分片描述
  → dist_checkpointing.serialization.save
  → common strategy + sharded strategy
  → 同步或 AsyncRequest 完成持久化
```

加载不是“先构造一个普通全量 dict”。调用方提供目标模型期望的 sharded state dict，加载策略根据
目标分片取回对应区域，再由模块加载。阅读 checkpoint bug 时同时对照“保存时逻辑键”和“加载时
目标键”，不要只比较文件名。

## 推理：训练模型之外还有请求状态机

[`MCoreEngine`](../Megatron-LM/megatron/core/inference/engines/mcore_engine.py) 约 15 行提供
`generate`（约 40 行）与 `run_engine`（约 84 行）。
[`Scheduler`](../Megatron-LM/megatron/core/inference/scheduler.py) 维护 waiting、active、completed
三个请求池；生成控制器负责 tokenization、模型 forward、采样和请求状态更新。

简化循环：

```text
prompts → tokenize → Scheduler.add_request
  → active batch
  → context/prefill forward
  → decode one or more steps（复用 KV cache）
  → sample token + 更新每个请求状态
  → completed responses
```

Attention 基类在 `inference_params` 存在时为每层维护 key/value memory。训练 activation
checkpoint 是“反向时重算以节省激活”，KV cache 是“解码时复用历史 K/V 避免重复计算”，二者
目的、生命周期和正确性约束完全不同。

## 从训练 checkpoint 到推理的检查表

1. 模型 config/spec 与权重键是否一致。
2. TP/PP 拓扑变化是否由 checkpoint strategy 正确 reshard。
3. tied embedding/output weights 是否维持共享语义。
4. tokenizer、词表 padding、special token 是否一致。
5. `parallel_output` 与采样前 logits gather 位置是否匹配。
6. KV cache 的 batch/sequence offset 是否随请求调度正确更新。

## 自测

1. 为什么分布式 checkpoint 的输入通常是“目标模型期望的分片描述”？
2. async save 返回后，什么时候才可以认为 checkpoint 可安全使用？
3. prefill 与 decode 对 attention 计算量和 KV cache 读写有什么不同？
