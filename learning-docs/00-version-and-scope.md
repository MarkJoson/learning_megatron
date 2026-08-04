# 00｜版本、边界与地图

## 本课程固定的对象

- 上游仓库：NVIDIA/Megatron-LM
- 标签：`core_v0.10.0`
- commit：`7ee599a25ca15f042c1087176b73ebddb0566d02`
- 主阅读范围：`megatron/core/`

先固定版本非常重要。Megatron Core 的配置字段、Transformer Engine 集成、流水线调度与
checkpoint 格式都在快速演进；把新版本文档套到 v0.10 源码上，常会得到“概念正确、符号不存在”
的结果。

## MCore 与 legacy 的边界

本课程所说的 MCore 是 `megatron/core` 下以 `TransformerConfig`、`ModuleSpec`、
`GPTModel`、`TransformerBlock` 为中心的实现。`megatron/legacy` 是另一条实现路径，能够帮助
理解历史兼容，但不应混在一条前向调用链中。

一个实用判断方法：看到 `megatron.core.models.gpt.GPTModel` 与
`megatron.core.transformer` 是 MCore 主线；看到 `megatron.legacy.model.GPTModel` 则先停下，
确认调用方是否明确选择了 legacy。

## `megatron/core` 的功能地图

| 子目录/文件 | 职责 | 首个入口 |
|---|---|---|
| `models/gpt/` | GPT embedding、decoder、output/loss | `GPTModel` |
| `transformer/` | block、layer、attention、MLP、spec | `TransformerBlock` |
| `tensor_parallel/` | 张量切分线性层、映射与随机数状态 | `ColumnParallelLinear` / `RowParallelLinear` |
| `pipeline_parallel/` | microbatch 前后向时序与 P2P | `get_forward_backward_func` |
| `parallel_state.py` | 构造并查询多维进程组 | `initialize_model_parallel` |
| `distributed/` | DDP 梯度缓冲、归约与最终同步 | `DistributedDataParallel` |
| `optimizer/` | 混合精度与分布式优化器 | `DistributedOptimizer` |
| `datasets/` | indexed dataset、样本索引与 GPT batch | `GPTDataset` |
| `dist_checkpointing/` | 分片 state dict 的保存与加载 | `serialization.save/load` |
| `inference/` | 请求调度、生成控制器与引擎 | `MCoreEngine` |

## 环境边界

当前工作区完成源码、图索引和文档工具配置，但没有安装 Megatron 的 CUDA/Transformer Engine
训练依赖，也没有宣称能直接启动多 GPU 训练。学习文档中的 CPU 实验主要验证配置、索引与静态
结构；涉及 NCCL、融合核、FP8、实际吞吐的实验标为可选 GPU 实验。

## 自测

1. 为什么只写“Megatron v0.10”还不够精确？
2. `GPTModel` 搜索结果出现两个定义时，如何判断应该读哪一个？
3. `parallel_state.py` 与 `pipeline_parallel/schedules.py` 分别控制“拓扑”和“时序”的哪一部分？
