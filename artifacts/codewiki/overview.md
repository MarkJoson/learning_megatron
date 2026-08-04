# Megatron Core 仓库概览

## 1. 仓库目的

`megatron/core` 是 Megatron-LM 的模块化分布式训练核心。它面向大规模 Transformer、GPT 与 MoE 模型，提供：

- TP、PP、DP、CP、SP、EP/ETP 等并行拓扑和通信组管理；
- Transformer、GPT、MoE 与 Transformer Engine 的可插拔模型实现；
- microbatch 与流水线前向/反向调度；
- 连续梯度缓冲区、DDP、混合精度和分布式优化器；
- GPT 数据集、索引存储、推理 KV cache 与 packed sequence；
- 支持跨并行拓扑恢复的分布式检查点。

本文以 Megatron Core v0.10 为基线，范围限定在 `megatron/core`，不包含 `legacy` 实现。

## 2. 核心目录结构

```text
megatron/core/
├── model_parallel_config.py       # 并行、精度与通信策略
├── parallel_state.py              # rank 拓扑和进程组
├── enums.py                       # ModelType 等公共枚举
├── inference_params.py            # 推理 offset 与 KV cache
├── packed_seq_params.py           # THD packed-sequence 元数据
├── num_microbatches_calculator.py # global batch → microbatch 数量
├── datasets/                      # IndexedDataset 与 GPT 数据管线
├── tensor_parallel/               # TP linear、映射、CE、RNG
├── transformer/
│   ├── attention.py               # Self/Cross Attention
│   ├── mlp.py                     # Dense MLP
│   ├── transformer_layer.py       # 单层 Transformer 编排
│   ├── transformer_block.py       # stage-local layer stack
│   └── moe/                       # Router、dispatcher 与 experts
├── fusions/                       # 激活、softmax、norm、CE 融合
├── extensions/
│   └── transformer_engine.py      # Transformer Engine 适配层
├── models/
│   ├── common/                    # embedding、RoPE、LanguageModule
│   └── gpt/                       # GPTModel
├── distributed/                   # DDP 与参数/梯度连续缓冲区
├── optimizer/                     # 混合精度和分布式优化器
├── optimizer_param_scheduler.py   # LR/weight-decay 调度
└── dist_checkpointing/            # sharded save/load 与 resharding
```

## 3. 端到端架构

```mermaid
flowchart TB
    Raw["原始语料"] --> Index["IndexedDataset<br/>.bin + .idx"]
    Index --> GPTData["GPTDataset / BlendedDataset<br/>tokens · labels · masks"]
    GPTData --> Micro["Microbatch Calculator<br/>G = m × D × M"]
    Micro --> Schedule["Pipeline Schedule<br/>无 PP / 1F1B / Interleaved 1F1B"]

    Config["ModelParallelConfig<br/>TransformerConfig"] --> Schedule
    Config --> Model
    State["parallel_state / RankGenerator<br/>TP · PP · DP · CP · EP groups"] --> Schedule
    State --> Model

    Schedule --> Model["GPTModel<br/>Embedding · RoPE · TransformerBlock · LM Head"]
    Model --> Core["Transformer Core<br/>Attention · MLP · Layer · Block"]
    Core --> TP["Tensor Parallel<br/>Column/Row Linear · mappings · vocab CE"]
    Core --> MoE["Mixture of Experts<br/>Router · Dispatch · Experts"]
    Core --> TE["Transformer Engine<br/>FP8 · fused attention · CP"]
    Core --> Fusion["Fused Operations<br/>Activation · Softmax · Norm · CE"]

    Model --> DDP["MCore DDP<br/>main_grad · buckets · AR/RS"]
    DDP --> Opt["Optimizer<br/>FP32 master state · DistOpt · param AG"]
    Opt --> Model

    Model --> Ckpt["Distributed Checkpointing"]
    Opt --> Ckpt
```

### 并行执行关系

```mermaid
flowchart LR
    Batch["Global batch"] --> DP["DP<br/>不同样本副本"]
    DP --> PP["PP<br/>按层划分 stage"]
    PP --> TP["TP / SP<br/>按 hidden、vocab、sequence 切分"]
    TP --> CP["CP<br/>按上下文切分 attention"]
    CP --> EP["EP / ETP<br/>按 expert 与 expert 权重切分"]

    Runtime["parallel_state"] --> DP
    Runtime --> PP
    Runtime --> TP
    Runtime --> CP
    Runtime --> EP
```

各并行维度职责如下：

- **DP**：复制模型 shard，聚合梯度或切分 optimizer state。
- **PP**：将层分配到不同 stage，通过 P2P 传递 activation 与 gradient。
- **TP/SP**：切分 linear、vocab 或 token 轴，通过 AR、AG、RS 保持数学等价。
- **CP**：切分长上下文，并在 attention 中交换 K/V。
- **EP/ETP**：分配 experts，并在 token dispatch 和 expert GEMM 中通信。

## 4. 一次训练迭代

```mermaid
sequenceDiagram
    participant D as Dataset
    participant S as Pipeline Schedule
    participant M as GPT / Transformer
    participant P as TP/CP/EP Collectives
    participant R as DDP
    participant O as Optimizer
    participant C as Checkpoint

    D->>S: M 个 microbatches
    loop 每个 microbatch
        S->>M: stage-local forward
        M->>P: TP/CP/EP 通信
        S->>S: PP activation P2P
        S->>M: backward
        M->>R: param.grad → main_grad
    end
    R->>R: bucket AR 或 RS
    S->>R: finalize_model_grads
    R->>O: 已同步梯度或本地梯度 shard
    O->>O: unscale、clip、参数更新
    O->>R: DistOpt 参数 all-gather
    opt 保存检查点
        M->>C: model sharded state
        O->>C: optimizer sharded state
    end
```

## 5. 核心模块文档

| 模块 | 主要源码 | 文档 |
|---|---|---|
| 并行运行时配置 | `model_parallel_config.py`、`parallel_state.py` | [并行运行时配置](parallel_runtime_configuration.md) |
| 模型执行参数 | `inference_params.py`、`packed_seq_params.py` | [模型执行参数](model_execution_parameters.md) |
| Microbatch 调度 | `num_microbatches_calculator.py` | [Microbatch 调度](microbatch_scheduling.md) |
| IndexedDataset 存储 | `datasets/indexed_dataset.py` | [IndexedDataset 存储层](indexed_dataset_storage.md) |
| GPT 数据管线 | `datasets/` | [GPT 数据集流水线](gpt_dataset_pipeline.md) |
| Tensor Parallel | `tensor_parallel/` | [张量并行原语](tensor_parallel_primitives.md) |
| Transformer Core | `transformer/` | [Transformer Core](transformer_core.md) |
| Mixture of Experts | `transformer/moe/` | [混合专家](mixture_of_experts.md) |
| 融合算子 | `fusions/` | [融合 Transformer 操作](fused_transformer_operations.md) |
| Transformer Engine | `extensions/transformer_engine.py` | [Transformer Engine 集成](transformer_engine_integration.md) |
| GPT 模型 | `models/common/`、`models/gpt/` | [GPT 语言模型](gpt_language_model.md) |
| 分布式数据并行 | `distributed/` | [分布式数据并行](distributed_data_parallel.md) |
| 优化器 | `optimizer/`、`optimizer_param_scheduler.py` | [优化与参数更新](optimization.md) |
| 分布式检查点 | `dist_checkpointing/` | [分布式检查点](distributed_checkpointing.md) |

### 深入阅读

- Transformer 组合：[配置与可插拔组装](transformer_core_configuration_and_composition.md)、[Attention 与 MLP](transformer_core_attention_and_mlp.md)、[Layer 与 Block](transformer_core_layer_and_block.md)
- MoE：[路由与辅助损失](mixture_of_experts_routing.md)、[Token 调度](mixture_of_experts_token_dispatch.md)、[专家计算](mixture_of_experts_expert_compute.md)
- 优化器：[优化器核心](optimization_optimizer_core.md)、[分布式优化器](optimization_distributed_optimizer.md)、[分片](optimization_distributed_optimizer_sharding.md)、[缓冲区与通信](optimization_distributed_optimizer_buffers.md)

## 6. 建议阅读顺序

1. [并行运行时配置](parallel_runtime_configuration.md)：理解 rank、进程组和并行维度。
2. [Microbatch 调度](microbatch_scheduling.md)：理解一个 optimizer step 如何进入流水线。
3. [张量并行原语](tensor_parallel_primitives.md)：理解 linear、layout 与 collective。
4. [Transformer Core](transformer_core.md)：理解模型组件的装配与 stage-local forward。
5. [GPT 语言模型](gpt_language_model.md)：串联 embedding、decoder、head 与 loss。
6. [分布式数据并行](distributed_data_parallel.md)和[优化与参数更新](optimization.md)：跟踪梯度与参数更新。
7. [分布式检查点](distributed_checkpointing.md)：理解 shard identity、保存、加载和 resharding。
8. 按需深入 [MoE](mixture_of_experts.md)、[Transformer Engine](transformer_engine_integration.md)和[数据集流水线](gpt_dataset_pipeline.md)。