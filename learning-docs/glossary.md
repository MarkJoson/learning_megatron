# 术语表

| 术语 | 本课程中的含义 |
|---|---|
| MCore | `megatron/core` 的模块化实现主线，不等同于 `megatron/legacy` |
| TP | Tensor Parallelism，切 attention heads、MLP/词表等张量维度 |
| PP | Pipeline Parallelism，切 Transformer layers，并以 P2P 连接 stage |
| VPP | Virtual Pipeline Parallelism，一个物理 PP rank 上放多个交错 model chunks |
| DP | Data Parallelism，不同 rank 处理不同数据并同步训练状态 |
| CP | Context Parallelism，切 sequence/context 并在 attention 内通信 |
| EP | Expert Parallelism，切 MoE experts 并 dispatch/combine tokens |
| SP | Sequence Parallelism，在 TP 组内进一步切某些 sequence 维 activation |
| microbatch | 一次局部前后向处理的最小 batch 单位 |
| global batch | 一次 optimizer update 逻辑消费的总样本数 |
| 1F1B | pipeline steady state 中一个 forward 与一个 backward 交替 |
| bubble | pipeline stage 因依赖尚未满足而空闲的时间 |
| ModuleSpec | 描述模块类及其子模块的运行时组装规格 |
| BDA | Bias-Dropout-Add，常作为融合的 residual 接缝 |
| main_grad | MCore DDP 用于累加和通信的连续梯度 buffer 视图 |
| grad bucket | 将多个参数梯度合并后执行 collective 的通信单元 |
| reduce-scatter | 归约后让每个 rank 仅持有结果的一段 |
| all-gather | 汇集各 rank 分片，让每个参与 rank 得到完整逻辑结果 |
| sharded state dict | 带全局 shape/offset 等分片元数据的模型或优化器状态描述 |
| resharding | 保存拓扑与加载拓扑不同时重新映射逻辑张量分片 |
| activation recompute | 前向少存激活、反向重算以节省训练显存 |
| KV cache | 自回归推理解码时缓存历史 key/value，避免重复 attention 投影 |
| prefill | 推理时一次处理已有 prompt/context 的阶段 |
| decode | 在 KV cache 基础上逐步生成新 token 的阶段 |
