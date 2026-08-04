# Transformer Core：Layer 与 Block（Megatron Core v0.10 主线）

`transformer_core_layer_and_block` 是 MCore Transformer 的编排层：`TransformerLayer` 固定单层的 norm → attention → residual/BDA → MLP 数据流，`TransformerBlock` 则只构建并执行当前 pipeline stage、当前 virtual pipeline chunk 所拥有的层。它不重新实现 attention、MLP 或 pipeline P2P，而是把这些能力组合到一个稳定的 `[s,b,h] -> [s,b,h]` 契约中。

本文以 **Megatron Core v0.10** 为基线，范围严格限定为：

- `megatron/core/transformer/transformer_layer.py`
- `megatron/core/transformer/transformer_block.py`

本文不采用 `megatron/legacy` 中的同名实现。Attention/MLP 内部、`ModuleSpec` 构造机制、并行组初始化和 GPT 外壳分别见 [Attention 与 MLP](transformer_core_attention_and_mlp.md)、[配置与组合](transformer_core_configuration_and_composition.md)、[并行运行时配置](parallel_runtime_configuration.md) 和 [GPT 语言模型](gpt_language_model.md)。

## 1. 设计动机

### 1.1 用稳定骨架隔离快速变化的实现

大模型训练中的 norm、attention backend、MLP/MoE、BDA fusion 和 checkpoint key 布局会随模型与硬件变化。如果单层直接依赖具体实现，每增加一种 TE kernel、MoE 层或归一化方式，都要复制整段 residual 控制流。

MCore 因而把结构拆成三层：

1. `TransformerLayerSubmodules` 声明 9 个可替换插槽；
2. `TransformerLayer` 只固定三段 residual/BDA 的顺序和张量协议；
3. `TransformerBlock` 把 layer spec 展开为当前 PP/VP rank 的本地层栈，并管理重计算、FP8、CPU offload、CUDA graph 与最终 norm。

具体实现由 `ModuleSpec` 和 `build_module()` 注入。同一份层骨架可以装配本地 MCore、Transformer Engine、Dense MLP、`MoELayer`，或 encoder-decoder 的 cross-attention。

### 1.2 把 stage-local 计算与全局流水线调度分开

`TransformerBlock.forward()` 是“一次 microbatch 在本 stage/model chunk 上的前向”，不是完整模型前向，更不是 pipeline schedule。它不负责：

- PP activation/gradient 的 `send`、`recv`、`isend` 或 `irecv`；
- warmup、1F1B steady state 与 cooldown；
- microbatch 数量和 global batch ramp-up；
- DP 梯度归约或 optimizer step。

这些边界使 block 可以在无 PP、普通 PP 和 interleaved PP 中复用。调度器只需通过 `set_input_tensor()` 注入上游 activation，再调用同一个 `forward()`。microbatch 的计算规则见 [Microbatch Scheduling](microbatch_scheduling.md)，梯度同步边界见 [Distributed Data Parallel](distributed_data_parallel.md)。

### 1.3 同时服务性能特性与 checkpoint 稳定性

Block 是多种执行上下文的汇合点：

- SP 需要可重放的 CUDA RNG；
- full activation recompute 需要按层或按块建立 checkpoint 边界；
- FP8 需要 recipe 与 AMAX reduction group；
- CPU offload 需要逐层上下文和异步提交；
- pipeline 中多个在途 microbatch 需要每层多张 CUDA graph；
- distributed checkpoint 需要把本地 `ModuleList` 索引映射回全局 layer 位置。

这些功能都围绕同一层序执行，但不应侵入 attention/MLP 算法本身。

## 2. 系统位置与总体架构

```mermaid
flowchart TB
    Data["tokens / embedding 或上游 PP activation"]
    Sched["pipeline schedule<br/>microbatch + P2P + 1F1B"]
    GPT["GPTModel / 其他 MCore 模型"]
    Config["TransformerConfig"]
    Spec["ModuleSpec / *Submodules"]
    Block["TransformerBlock<br/>当前 PP × VP chunk"]
    Layers["ModuleList<br/>N_local × TransformerLayer"]
    Layer["TransformerLayer<br/>norm + attention + BDA + MLP"]
    Attn["Self/Cross Attention"]
    FFN["Dense MLP 或 MoELayer"]
    Runtime["parallel_state<br/>PP / VP / TP / CP / AMAX groups"]
    Exec["InferenceParams / PackedSeqParams"]
    CKPT["ShardedStateDict<br/>全局 layer 布局"]

    Data --> Sched --> GPT --> Block
    Sched -->|"set_input_tensor()"| Block
    Config --> Block
    Spec --> Block
    Block --> Layers --> Layer
    Layer --> Attn
    Layer --> FFN
    Runtime --> Block
    Runtime --> Layer
    Exec --> Block
    Block --> CKPT
```

### 2.1 直接依赖与所有权

| 依赖 | 本模块如何使用 | 详细文档 |
|---|---|---|
| `TransformerConfig` | 层数、hidden size、dropout、PP/VP、recompute、FP8、offload、CUDA graph 等策略 | [配置与组合](transformer_core_configuration_and_composition.md) |
| `ModuleSpec` / `build_module()` | 将 layer/block 插槽递归实例化 | [配置与组合](transformer_core_configuration_and_composition.md) |
| `parallel_state` | 查询 PP/VP rank、decoder pipeline 起点、TP group 与 AMAX group | [并行运行时配置](parallel_runtime_configuration.md) |
| Attention / MLP | 完成子层计算、TP/CP 通信、KV cache 与 packed sequence 处理 | [Attention 与 MLP](transformer_core_attention_and_mlp.md) |
| tensor-parallel runtime | SP RNG tracker、activation checkpoint，以及被子模块调用的 TP collectives | [Tensor Parallel Primitives](tensor_parallel_primitives.md) |
| Transformer Engine | TE norm、FP8 autocast/checkpoint、CPU offload、外部 CUDA graph | [Transformer Engine Integration](transformer_engine_integration.md) |
| `InferenceParams` / `PackedSeqParams` | 透传增量推理状态与 THD packed sequence 元数据 | [模型执行参数](model_execution_parameters.md) |
| MoE | 作为 `mlp` 插槽的替代实现；routing/dispatch/EP 通信不在本模块 | [Mixture of Experts](mixture_of_experts.md) |
| GPT model | 创建并调用 decoder block，生成 RoPE，连接 embedding/output head | [GPT 语言模型](gpt_language_model.md) |

### 2.2 关键调用关系

CodeGraph 中 `GPTModel.forward()` 到 `TransformerBlock.forward()` 的静态路径会在 `self.decoder(...)` 处断开，因为 decoder 是构造期注入的可调用 module；运行时关系如下：

```mermaid
sequenceDiagram
    participant G as GPTModel.forward
    participant B as TransformerBlock.forward
    participant L as TransformerLayer.forward
    participant A as Attention
    participant M as MLP / MoELayer

    G->>B: self.decoder(hidden_states, mask, RoPE, inference/packed params)
    loop 当前 PP/VP chunk 的每个本地 layer
        B->>L: layer(hidden_states, context, ...)
        L->>A: self_attention(...)
        A-->>L: output_with_bias
        L->>A: cross_attention(...)（可选）
        A-->>L: output_with_bias / context
        L->>M: mlp(pre_mlp_norm_output)
        M-->>L: output_with_bias
        L-->>B: hidden_states, context
    end
    B-->>G: stage-local hidden_states
```

## 3. 文件与入口符号

| 文件 | 入口符号 | 职责 |
|---|---|---|
| `transformer_layer.py` | `BaseTransformerLayer` | layer-like 实现的类型标记；使 block 能识别并 fan-out 一个 layer spec |
| 同上 | `TransformerLayerSubmodules` | 声明 norm、attention、BDA、MLP 及 checkpoint key 映射插槽 |
| 同上 | `TransformerLayer.__init__()` | 计算全局层号并实例化 9 个插槽 |
| 同上 | `TransformerLayer.forward()` | 单层前向主入口；执行三段 residual/BDA |
| 同上 | `TransformerLayer._get_layer_offset()` | 将 PP/VP rank 映射为本 chunk 的全局 layer offset |
| 同上 | `TransformerLayer.sharded_state_dict()` | 递归生成 layer shard，并应用 spec 提供的 key 前缀映射 |
| 同上 | `TransformerLayer.__call__()` | 有 `CudaGraphManager` 时路由到 manager，否则走标准 PyTorch module 调用 |
| `transformer_block.py` | `get_num_layers_to_build()` | 计算当前 PP/VP rank 应实例化的本地层数 |
| 同上 | `TransformerBlockSubmodules` | 声明 `layer_specs` 与可选最终 `layer_norm` |
| 同上 | `_get_block_submodules()` | 接受 block spec 或 layer spec，并规范化为 block submodules |
| 同上 | `TransformerBlock.__init__()` | 创建本地层栈和 FP8/offload/CUDA graph 状态 |
| 同上 | `TransformerBlock.forward()` | stage-local block 前向入口 |
| 同上 | `TransformerBlock._checkpointed_forward()` | full activation recompute 路径 |
| 同上 | `TransformerBlock.set_input_tensor()` | 接收 pipeline scheduler 注入的上游 activation |
| 同上 | `TransformerBlock.sharded_state_dict()` | 将本地 layer key 编码为全局 PP layer 布局 |

建议把 `BaseTransformerLayer` 理解为协议标记而不是抽象算法基类：它没有抽象 `forward()`；真正接口仍由 block 调用点和 `ModuleSpec` 构造参数共同约束。

## 4. 从 `ModuleSpec` 到本地层栈

### 4.1 `_get_block_submodules()` 的三条分支

```mermaid
flowchart TD
    In["spec"] --> Kind{"spec 类型"}
    Kind -->|"TransformerBlockSubmodules"| Direct["直接使用"]
    Kind -->|"ModuleSpec: module 是 TransformerBlock 子类"| Nested["使用 spec.submodules"]
    Kind -->|"ModuleSpec: module 是 BaseTransformerLayer 子类"| Count["get_num_layers_to_build(config)"]
    Count --> Fan["layer_specs = [spec] × N_local"]
    Fan --> Norm["layer_norm = LayerNormImpl"]
    Kind -->|"其他"| Error["抛出 specialize 异常"]
```

`LayerNormImpl` 按导入能力选择：优先 `TENorm`，否则尝试 Apex `FusedLayerNorm`，最后回退 `WrappedTorchNorm`。这只是默认 final norm；layer 内各 norm 仍由 `TransformerLayerSubmodules` 决定。

`[spec] * N_local` 重复的是不可执行的 spec 引用，不是同一个 `torch.nn.Module` 实例。`_build_layers()` 会对每个位置分别调用 `build_module()`，因此参数不会被意外共享。

### 4.2 Block 和 Layer 的递归构造

```text
TransformerBlock.__init__
  ├─ _get_block_submodules(config, spec)
  ├─ get_cpu_offload_context(...)
  └─ _build_layers()
       ├─ build_module(layer_spec, config, layer_number=i+1)
       │    └─ TransformerLayer.__init__
       │         ├─ build_module(input_layernorm, ...)
       │         ├─ build_module(self_attention, ...)
       │         ├─ build_module(self_attn_bda)
       │         ├─ build_module(pre_cross_attn_layernorm, ...)
       │         ├─ build_module(cross_attention, ...)
       │         ├─ build_module(cross_attn_bda, config=config)
       │         ├─ build_module(pre_mlp_layernorm, ...)
       │         ├─ build_module(mlp, config=config)
       │         └─ build_module(mlp_bda)
       └─ 按 post_process/post_layer_norm 决定 final_layernorm
```

自定义 spec 必须匹配调用点的构造签名。尤其注意：只有 `cross_attn_bda` 构造时显式收到 `config`；`self_attn_bda` 和 `mlp_bda` 没有这个参数。不要假设三个 BDA 插槽的构造器完全相同。

### 4.3 `TransformerLayerSubmodules` 的 9 个插槽

| 顺序 | 插槽 | 调用角色 | 默认值 |
|---:|---|---|---|
| 1 | `input_layernorm` | self-attention 前 norm | `IdentityOp` |
| 2 | `self_attention` | self-attention | `IdentityOp` |
| 3 | `self_attn_bda` | self-attention 后 bias-dropout-add 工厂 | `IdentityFuncOp` |
| 4 | `pre_cross_attn_layernorm` | cross-attention 前 norm | `IdentityOp` |
| 5 | `cross_attention` | cross-attention 或占位 | `IdentityOp` |
| 6 | `cross_attn_bda` | cross-attention 后 BDA 工厂 | `IdentityFuncOp` |
| 7 | `pre_mlp_layernorm` | MLP/MoE 前 norm | `IdentityOp` |
| 8 | `mlp` | Dense `MLP`、`MoELayer` 或兼容模块 | `IdentityOp` |
| 9 | `mlp_bda` | MLP 后 BDA 工厂 | `IdentityFuncOp` |

这些默认值主要提供签名兼容和组合占位，并不等价于一个有训练意义的完整 Transformer 配置。生产 spec 应显式提供 attention、MLP 和正确的 BDA 实现。

`sharded_state_dict_keys_map` 不参与前向；它允许不同 backend 将物理子模块名重映射到稳定的逻辑 checkpoint key。

## 5. 张量契约与单层数据流

### 5.1 形状记号

| 记号 | 含义 |
|---|---|
| `S` | 当前 rank 输入的 sequence 长度；未启用 SP/CP 分片时通常等于全局序列长度 |
| `S_q`, `S_kv` | attention query 与 key/value 长度 |
| `B` | 当前 microbatch size，不是 global batch size |
| `H` | `config.hidden_size` |
| `N_h` | attention head 数；head/shard 细节由 attention backend 管理 |
| `T` | tensor-model-parallel world size |
| `P` | pipeline-model-parallel world size |
| `V` | virtual-pipeline-model-parallel world size |

核心接口：

| 参数/返回 | 典型形状 | 说明 |
|---|---|---|
| `hidden_states` | `[S,B,H]` | sequence-major；每层输出保持同形 |
| `attention_mask` | 可广播到 `[B,N_h,S_q,S_kv]`；常见为 `[1,1,S,S]` | 精确 shape 与 mask backend 见 Attention 文档 |
| `context` | 通常 `[S_kv,B,H]` 或 `None` | encoder-decoder cross-attention 的 K/V 来源 |
| `context_mask` | 可广播到 cross-attention score shape | 只传给 `cross_attention` |
| `rotary_pos_emb` / `rotary_pos_cos/sin` | backend 约定 | 原样透传到 self-attention；不要在 block 中重复切分 |
| `attention_bias` | 可广播到 `[B,N_h,S_q,S_kv]` | 传给 self-attention；full recompute 时通过 closure 捕获 |
| `inference_params` | Python 状态对象 | 管理 KV cache；不进入 full recompute 和 CUDA graph replay 输入 |
| `packed_seq_params` | Python 元数据对象 | 描述 THD packed sequence；CUDA graph replay 要求为空 |
| layer 常规返回 | `([S,B,H], context)` | graph 特殊路径除外 |
| block 返回 | `[S,B,H]` | 始终只返回 block 输出 hidden states |

启用 sequence parallel 后，`S` 可能是 TP group 上的局部 sequence shard；启用 context parallel 后，attention backend 还可能持有 CP-local sequence 片段。本模块不发起相应的 all-gather/reduce-scatter，也不应把局部 `S` 误写为全局 sequence 长度。精确分片与 collective 见 [Tensor Parallel Primitives](tensor_parallel_primitives.md) 和 [Transformer Engine Integration](transformer_engine_integration.md)。

### 5.2 三次 residual/BDA

```mermaid
flowchart TB
    H0["H0: hidden_states [S,B,H]"] --> R0["residual0 = H0"]
    H0 --> LN1["input_layernorm"]
    LN1 --> SA["self_attention"]
    SA --> SAO["attention_output_with_bias"]
    SAO --> BDA1["self_attn_bda(training, fusion)<br/>(output_with_bias, residual0, dropout)"]
    R0 --> BDA1
    BDA1 --> H1["H1 [S,B,H]"]

    H1 --> R1["residual1 = H1"]
    H1 --> LN2["pre_cross_attn_layernorm"]
    LN2 --> CA["cross_attention<br/>K/V = context"]
    CA --> CAO["output_with_bias；可能携带新 context"]
    CAO --> BDA2["cross_attn_bda(training, fusion)<br/>(output_with_bias, residual1, dropout)"]
    R1 --> BDA2
    BDA2 --> H2["H2 [S,B,H]"]

    H2 --> R2["residual2 = H2"]
    H2 --> LN3["pre_mlp_layernorm"]
    LN3 --> MLP["MLP 或 MoELayer"]
    MLP --> MO["mlp_output_with_bias"]
    MO --> BDA3["mlp_bda(training, fusion)<br/>(output_with_bias, residual2, dropout)"]
    R2 --> BDA3
    BDA3 --> Viewless["make_viewless_tensor(keep_graph=True)"]
    Viewless --> Out["output [S,B,H]"]
```

每次 residual 都在对应 norm **之前**保存。attention/MLP 常返回 `(output, bias)`，BDA 则采用两段式协议：

```python
bda_func = bda_module(self.training, self.config.bias_dropout_fusion)
hidden_states = bda_func(output_with_bias, residual, self.hidden_dropout)
```

因此 BDA spec 不是普通的“一次调用三参数 module”。`bias_dropout_add_exec_handler` 在 v0.10 固定为 `torch.enable_grad`，三段 BDA 都在显式启用 autograd 的上下文中执行。

cross-attention 返回 dict 且包含 `"context"` 时，layer 会更新局部 `context`。自定义 cross-attention 与 BDA 必须对返回类型达成一致；仅添加 `context` key 而让下游 BDA 无法消费整个返回对象，会在第二段 residual 处失败。

### 5.3 viewless tensor 的必要性

BDA/JIT 和 TE norm 可能生成 view tensor。MCore 的 tensor-parallel checkpoint 与 pipeline output deallocation 对 view 有额外限制，因此：

- 每个 `TransformerLayer` 末尾用 `make_viewless_tensor(..., keep_graph=True)`；
- `TransformerBlock` 入口再次规范化上游 activation；
- final norm 后再次生成 viewless tensor。

这些调用不改变数值和 `[S,B,H]` 形状；删除它们前必须覆盖 microbatch size `B=1`、PP P2P 输入、activation checkpoint、TE norm 和 output deallocation 测试。

### 5.4 常规返回与 CUDA graph 特例

常规 `TransformerLayer.forward()` 返回 `(output, context)`，block 的逐层循环依赖这个 tuple。只有 `config.external_cuda_graph and training` 时，layer 为满足 graph 仅接受 Tensor 输出的限制而只返回 `output`。

因此 `external_cuda_graph` 必须与 block 的 graph capture/replay 生命周期配套使用；若打开该选项却仍进入普通的 `hidden_states, context = layer(...)` 分支，会破坏返回值协议。

## 6. 层数分配、层号与 PP/VP 拓扑

### 6.1 两个函数必须保持一致

- `get_num_layers_to_build(config)` 决定当前 block **构建几层**；
- `TransformerLayer._get_layer_offset(config)` 决定这些本地层在全局模型中 **从哪一层开始编号**。

Block 以 stage-local 的 `i+1` 构造 layer，layer 再计算：

```text
self.layer_number = local_layer_number + global_chunk_offset
```

`self.layer_number` 是 1-based；checkpoint 中使用的 `global_layer_offset = self.layer_number - 1` 是 0-based。修改层分配时如果只改其中一个函数，会导致实际计算层与 checkpoint layer key 不一致。

### 6.2 均匀 Pipeline Parallel

令总层数为 `L=config.num_layers`，PP 大小为 `P`。未配置非均匀首末 stage 且未启用 VP 时：

```text
N_local = L / P
offset(pp_rank) = pp_rank × N_local
```

每个物理 stage 持有连续层。例如 `L=8, P=2`：

```mermaid
flowchart LR
    P0["PP rank 0<br/>global layers 1..4"] -->|"activation P2P"| P1["PP rank 1<br/>global layers 5..8"]
```

配置必须保证整除。层数函数使用整数除法；不能依赖它自动处理余数。

### 6.3 Interleaved / Virtual Pipeline Parallel

令 VP 大小为 `V`：

```text
layers_per_pipeline_rank = L / P
N_local                  = layers_per_pipeline_rank / V
total_virtual_chunks     = L / V
offset(pp_rank, vp_rank) = vp_rank × total_virtual_chunks
                           + pp_rank × N_local
```

例：`L=8, P=2, V=2`，每个 block/chunk 构建两层：

```mermaid
flowchart TB
    subgraph VP0["virtual rank 0"]
        P0V0["PP0: layers 1,2"]
        P1V0["PP1: layers 3,4"]
    end
    subgraph VP1["virtual rank 1"]
        P0V1["PP0: layers 5,6"]
        P1V1["PP1: layers 7,8"]
    end
    P0V0 --> P1V0 --> P0V1 --> P1V1
```

箭头表示逻辑全局层序，不表示实际 microbatch 时序。interleaved scheduler 会在同一物理 PP rank 的多个 model chunk 之间切换，以缩短 pipeline bubble。

### 6.4 非均匀首末 stage

当 `first_pipeline_num_layers=F` 和/或 `last_pipeline_num_layers=T_last` 时：

1. 明确禁止同时使用 VP；
2. 从 `L` 中扣除显式分给首/末 stage 的层；
3. 剩余层平均分配给 middle stages，并断言可整除；
4. `_get_layer_offset()` 使用相同的 `F`、`T_last` 和 middle-stage 编号计算全局起点。

若两端都指定且确实存在 middle stage（`P>2`），middle stage 层数为：

```text
M = (L - F - T_last) / (P - 2)
```

首 stage offset 为 `0`，第一个 middle stage offset 为 `F`，末 stage offset 为 `L-T_last`。

### 6.5 Encoder/Decoder pipeline 与 per-layer 参数

当当前 rank 不在 encoder 内，且 `pipeline_model_parallel_decoder_start` 已设置时，layer offset 会先把物理 PP rank 减去 decoder 起点，使 decoder 层在 decoder pipeline 内编号。

还要区分三种层号使用方式：

- attention 构造器收到 block 传入的 stage-local `layer_number`；
- `TransformerLayer.self.layer_number` 是加过 PP/VP offset 的全局 1-based 层号；
- 若 `mlp` 实现提供 `set_layer_number()`，它收到的是全局层号。

v0.10 中，当 `config.cp_comm_type` 是 list 时，代码直接以 `self.layer_number` 索引。由于该值为 1-based，自定义 per-layer 列表、首末层和非零 PP offset 必须做显式边界测试；不要默认 Python 的 0-based 配置列表会自动对齐。

## 7. `TransformerBlock.forward()` 执行过程

```mermaid
flowchart TD
    Start["forward(hidden_states, ...)"] --> Pre{"pre_process?"}
    Pre -->|"否"| Inject["hidden_states = self.input_tensor"]
    Pre -->|"是"| Keep["使用调用参数"]
    Inject --> View["make_viewless_tensor(requires_grad=True)"]
    Keep --> View
    View --> RNG{"sequence_parallel?"}
    RNG -->|"是"| Fork["CUDA RNG tracker.fork()"]
    RNG -->|"否"| NoRNG["nullcontext"]
    Fork --> FP8{"config.fp8?"}
    NoRNG --> FP8
    FP8 -->|"是"| FP8Ctx["TEDelayedScaling + fp8_autocast"]
    FP8 -->|"否"| NoFP8["nullcontext"]
    FP8Ctx --> Recompute{"training 且 full recompute?"}
    NoFP8 --> Recompute
    Recompute -->|"是"| CKPT["_checkpointed_forward"]
    Recompute -->|"否"| Loop["逐层 direct 或 CUDA graph replay"]
    Loop --> Offload["每层 offload context<br/>可选 async commit/prefetch"]
    CKPT --> Final{"final_layernorm 存在?"}
    Offload --> Final
    Final -->|"是"| LN["final_layernorm + viewless"]
    Final -->|"否"| Return["return hidden_states"]
    LN --> Return
```

### 7.1 `pre_process` / `post_process`

- `pre_process=True`：使用调用者给出的 `hidden_states`，通常对应持有 embedding 的模型分片；
- `pre_process=False`：忽略调用参数，使用调度器此前经 `set_input_tensor()` 写入的 activation；
- `post_process and post_layer_norm` 且 spec 提供 `layer_norm`：构造并执行 `final_layernorm`，通常只发生在模型末端分片。

`set_input_tensor()` 只保存引用，不做 P2P、不转换 dtype、不推进 microbatch。调用顺序由外部 schedule 保证。

### 7.2 Sequence Parallel RNG

`config.sequence_parallel=True` 时，整个 block 层执行位于 `tensor_parallel.get_cuda_rng_tracker().fork()` 中。这样 dropout 在 TP/SP rank、activation recompute 与重复执行之间使用可追踪的 CUDA RNG state。

插槽实现若绕过 tracker 使用不受控的默认 CUDA RNG，可能导致 TP rank dropout 不一致或 recompute backward 数值不匹配。

### 7.3 FP8 上下文与 AMAX group

Block 只接受 `config.fp8` 的 `"e4m3"` 和 `"hybrid"` 两种值，并构造 `TEDelayedScaling`：

```text
override_linear_precision = (False, False, not config.fp8_wgrad)
```

模型并行已初始化时，AMAX group 通过以下接口取得：

```python
parallel_state.get_amax_reduction_group(
    with_context_parallel=True,
    tp_only_amax_red=config.tp_only_amax_red,
)
```

随后本地所有层在 `transformer_engine.pytorch.fp8_autocast()` 中执行。Block 不直接调用 AMAX collective；实际 `all_reduce(MAX)` 由 TE 使用上述 group 完成。FP8 recipe、cache 和版本适配见 [Transformer Engine Integration](transformer_engine_integration.md)。

### 7.4 CPU offload

TE 可用时，构造器从 `get_cpu_offload_context()` 得到：

- `offload_context`：包围每个普通 layer forward；
- `group_prefetch_offload_commit_async`：在启用 grad 和 CPU offload 时于层后提交/prefetch。

TE 不可用却设置 `cpu_offloading=True` 会立即断言失败。Layer 级 `CudaGraphManager` 又明确禁止 CPU offload 与 CUDA graph 同时使用；配置组合应在构造期测试，而不是运行数个 microbatch 后才发现状态冲突。

## 8. Activation Recompute

### 8.1 Full 与 selective 的职责边界

- `recompute_granularity == "full"`：训练时由 `TransformerBlock._checkpointed_forward()` checkpoint 完整 layer 或 layer chunk；
- `recompute_granularity == "selective"`：block 走普通层循环，core attention 的选择性重计算由 attention 实现负责；见 [Attention 与 MLP](transformer_core_attention_and_mlp.md)。

构造器还记录 `self.checkpoint_core_attention = (recompute_granularity == "selective")`。在本文件的 v0.10 前向中，该字段不改变 block 分支；selective 的实际 checkpoint 边界仍由 attention/config 消费，不能把它误认为 block 已经 checkpoint 了整层。

### 8.2 Full recompute 流程

```mermaid
flowchart TD
    In["hidden_states"] --> Method{"recompute_method"}
    Method -->|"uniform"| Uniform["每 recompute_num_layers 层<br/>组成连续 checkpoint chunk"]
    Method -->|"block"| Block["前 K 个可重计算层逐层 checkpoint<br/>其余层直接 forward"]
    Method -->|"其他"| Err["ValueError"]
    Uniform --> Handler{"FP8?"}
    Block --> Handler
    Handler -->|"是"| TE["te_checkpoint<br/>RNG tracker + TP group"]
    Handler -->|"否"| TP["tensor_parallel.checkpoint"]
    TE --> Out["最终仅返回 hidden_states"]
    TP --> Out
```

`uniform` 从本地 layer 0 开始，以 `recompute_num_layers` 为步长。v0.10 直接使用 `end=start+recompute_num_layers`，没有对末尾做 `min()`；配置与测试应保证本地层数和 chunk 大小兼容。

`block` 对一段单层建立 checkpoint。FP8 且当前 `hidden_states.requires_grad=False` 时，会前移 `recompute_skip_num_layers`，避开 re-entrant autograd 没有梯度输入的层，再从后续层开始 checkpoint。

Full recompute 的 layer 调用有以下边界：

- `inference_params` 固定为 `None`，因此它不是 KV-cache 推理路径；
- 只显式传递 `rotary_pos_emb`，不传 `rotary_pos_cos/sin`；
- `attention_bias` 与 `packed_seq_params` 由 closure 捕获；
- chunk 内部传递并更新 `context`，但 `_checkpointed_forward()` 最终只返回 `hidden_states`。

扩展 precomputed RoPE、可训练 attention bias 或 cross-attention context 语义时，必须比较 direct 与 full-recompute 的 forward/backward 等价性，不能只测试普通层循环。

### 8.3 `distribute_saved_activations`

FP8 和非 FP8 checkpoint handler 都接收 `config.distribute_saved_activations`。在非 FP8 的 MCore checkpoint 中，该选项只把第一个参数 `hidden_states` 展平后按 TP 大小保存等长 shard，要求 `hidden_states.numel()` 可被 `T` 整除；backward 重算前用 TP `all_gather` 恢复完整 tensor 和原 shape。TE checkpoint 接收相同策略与显式 TP group，具体实现由 TE 负责。block 本身只选择 handler；RNG 保存/恢复和 checkpoint collective 详见 [Tensor Parallel Primitives](tensor_parallel_primitives.md)。

## 9. CUDA Graph：两条相关路径

### 9.1 Layer 内部 `CudaGraphManager`

`TransformerLayer.__init__()` 在 `enable_cuda_graph` 且构造时处于 training 模式时创建 `CudaGraphManager`，并断言：

- `cpu_offloading=False`；
- `recompute_granularity is None`。

之后 `TransformerLayer.__call__()` 优先交给 manager；没有 manager 时回到标准 `torch.nn.Module.__call__()` 路径。

### 9.2 Block 外部 graph 字典

`TransformerBlock.cuda_graphs` 按本地 layer 编号保存 graph list：

```text
cuda_graphs[layer_index][microbatch_graph_index]
microbatch_graph_index = current_microbatch % len(cuda_graphs[layer_index])
```

一层需要多张 graph，是因为 pipeline warmup/steady 阶段会让多个 microbatch 的 forward graph 同时存活，随后才分别进入 backward。训练脚本必须在首次训练 step 前完整填充 graph，并维护 `current_microbatch`；block 自己不会递增该字段。

普通逐层循环在调用每层前还会设置 `layer.use_cudagraph = True`。这是 block 与可捕获 layer/backend 的运行时握手属性，不代表只要属性为真就已经完成 capture；是否 replay 仍由 `cuda_graphs` 是否非空以及 `self.training` 决定。

Replay 路径的限制：

- `inference_params` 和 `packed_seq_params` 必须为空；
- graph 输出限制为单个 `hidden_states` Tensor；
- `get_cuda_graph_optional_args()` 总会传 `is_first_microbatch`；
- 对 TE 版本判断为新路径时，`attention_mask`、`context`、`context_mask`、`rotary_pos_emb` 必须均为空；旧路径才把它们作为 keyword Tensor 传入；
- `attention_bias` 虽在 helper 签名中出现，但 v0.10 不把它加入 `optional_inputs`。

只填充部分 layer、让某层 graph list 为空、保留默认 `current_microbatch=-1`，或让不同 microbatch shape 动态变化，都会破坏 replay 假设。

## 10. 进程组与通信原语

这两个文件的设计原则是：**查询拓扑并选择上下文，但把数据面 collective 留给边界模块**。它们没有直接调用 `torch.distributed` collective。

| 并行域 / group | Layer/Block 的直接行为 | 实际通信原语与所有者 |
|---|---|---|
| PP group / 相邻 PP rank | 查询 PP rank/world size，计算层数与 offset；暴露 `set_input_tensor()` | activation 与 gradient 的 P2P `send/recv`、`isend/irecv` 或批量 P2P 由 pipeline schedule 执行 |
| VP rank | 决定当前 model chunk 的层数和全局 offset | VP 不创建新的跨进程 collective；scheduler 在同一物理 stage 的 model chunks 间切换 |
| TP group | full FP8 checkpoint 把 TP group 交给 TE；SP 时 fork TP RNG tracker | attention/MLP linear 的 `all_reduce`、`all_gather`、`reduce_scatter` 及 checkpoint activation 重组由 TP/TE 实现 |
| CP group | layer 把 per-layer `cp_comm_type` 传给 attention；FP8 请求含 CP 的 AMAX 域 | attention backend 执行 ring P2P、all-gather、all-to-all 或分层组合 |
| FP8 AMAX group | 调用 `get_amax_reduction_group(with_context_parallel=True, ...)` | TE 执行 AMAX `all_reduce(MAX)` |
| EP / expert-TP group | layer 仅把 `mlp` 插槽实例化为 MoE 并传递 layer number | token `all_gather/all_to_all` 与 expert TP collective 由 MoE routing/dispatcher/expert 实现 |
| DP / expert-DP group | 本模块不查询、不归约参数梯度 | DDP 执行 gradient `all_reduce/reduce_scatter`，distributed optimizer 执行 parameter `all_gather` |

组的 rank 坐标、创建顺序和 accessor 见 [并行运行时配置](parallel_runtime_configuration.md)；TP autograd collective 对偶见 [Tensor Parallel Primitives](tensor_parallel_primitives.md)；MoE 的 EP 数据流见 [Mixture of Experts](mixture_of_experts.md)。

## 11. Pipeline 与 microbatch 时序

### 11.1 非 interleaved 1F1B

```mermaid
sequenceDiagram
    participant Prev as 上一 PP stage
    participant S as Pipeline scheduler
    participant B as 本地 TransformerBlock
    participant Next as 下一 PP stage

    Note over Prev,Next: warmup：填充流水线，可能连续执行多个 FWD
    Prev-->>S: recv activation(mb0)
    S->>B: set_input_tensor(act0)
    S->>B: forward(mb0)
    B-->>S: stage output(mb0)
    S-->>Next: send activation(mb0)

    Note over Prev,Next: steady：一个新 FWD 与一个旧 BWD 交错
    S->>B: forward(mb_j)
    B-->>S: output(mb_j)
    S->>B: autograd backward(mb_k)

    Note over Prev,Next: cooldown：不再接收新 FWD，排空剩余 BWD
```

对非首 stage，schedule 必须在每次 forward 前注入正确 microbatch 的 input tensor。对 CUDA graph replay，还必须同步设置 `current_microbatch`，使每层选择与该 microbatch 对应的 graph。

### 11.2 Interleaved 1F1B

启用 VP 后，一个物理 PP rank 持有多个 `TransformerBlock` model chunk。调度单位从单纯的 `microbatch` 变为 `(virtual_microbatch, model_chunk)`：

```text
recv activation
  -> 选择当前 vp_rank / model chunk
  -> chunk.set_input_tensor(...)
  -> chunk.forward(...)
  -> 根据 schedule 发送到下一个逻辑 chunk 或物理 stage
  -> 在合适时机执行对应旧 microbatch/chunk 的 backward
```

Block 只知道当前 `parallel_state` 中的 VP rank，并据此构造/编号层；它不知道全局调度队列，也不会自行切换 VP rank。

### 11.3 与 DDP 和 optimizer 的先后关系

单个 layer/block backward 只产生本 rank 的参数梯度。多个 microbatch 的梯度先本地累加，DDP 再按 schedule 回调启动或完成 DP collective，最后 optimizer 消费同步后的梯度。Block forward 中的 TP/CP/EP 通信与 block backward 中的对应 autograd collective，不能与 iteration 末尾的 DP 梯度归约混为一谈。

## 12. Distributed Checkpoint 语义

### 12.1 Layer key 映射

`TransformerLayer.sharded_state_dict()` 先调用 `MegatronModule` 的递归实现，再对 `TransformerLayerSubmodules.sharded_state_dict_keys_map` 的源/目标 key 加上调用前缀，最后执行 `apply_prefix_mapping()`。

这允许不同实现保留相同逻辑 checkpoint schema。例如本地 MCore 与 TE 的物理子模块层级不同，但可映射为一致的 attention/MLP key。修改映射时必须测试跨 backend 保存/加载，而不只是本地 `state_dict()`。

### 12.2 Block 将本地索引恢复为全局 layer 位置

对每个本地 layer：

```text
offset              = TransformerLayer._get_layer_offset(config)
global_layer_offset = layer.layer_number - 1
state_dict_prefix   = "layers.{global_layer_offset - offset}."
```

`state_dict_prefix` 对应本地 `ModuleList` 索引。随后有两种全局编码：

| layer 布局 | 逻辑 key | PP layer 维的表达 |
|---|---|---|
| homogeneous | 统一使用 `layers.` 前缀 | 每个 tensor 添加 `(axis=0, global_layer_offset, num_layers)` sharded offset |
| non-homogeneous | 使用 `layers.{global_layer_offset}.` | 不添加统一 layer-axis offset；全局层号直接编码在 key 中 |

以下情况会启用 non-homogeneous 语义：metadata 中 `non_homogeneous_layers=True`；`moe_layer_freq` 是 list；或整数频率大于 1。这样 Dense/MoE 不同层不会被错误当成同构 tensor 的 PP shard。

```mermaid
flowchart LR
    Local["本地 ModuleList key<br/>layers.local_idx.*"] --> Number["layer.layer_number -> global offset"]
    Number --> Homo{"homogeneous?"}
    Homo -->|"是"| HKey["逻辑 key: layers.*<br/>附加 PP layer-axis offset"]
    Homo -->|"否"| NKey["逻辑 key: layers.global_idx.*<br/>不附加 layer-axis offset"]
    HKey --> Store["ShardedStateDict"]
    NKey --> Store
    Final["final_layernorm 等非 layers 子模块"] -->|"sharded_state_dict_default"| Store
```

Block 断言入口 `sharded_offsets` 为空，因为它自己拥有 PP layer 维的编码责任。`final_layernorm` 等 `self.layers` 之外的子模块通过 `sharded_state_dict_default()` 加入。

## 13. 常见易错点与排障

### 13.1 结构与返回协议

1. **把 `BaseTransformerLayer` 当成完整 ABC**：它只是 fan-out 类型标记，没有强制抽象方法；错误会在构造或运行时暴露。
2. **BDA 只调用一次**：正确协议是先用 `(training, fusion)` 取得函数，再传 `(output_with_bias, residual, dropout)`。
3. **把默认 `Identity*` 当成可训练默认层**：它们只是占位，不能替代完整 spec。
4. **忽略 `external_cuda_graph` 的单 Tensor 返回**：普通 block 循环期待 tuple；graph 配置和调用路径必须成套。
5. **自定义 cross-attention 返回 dict，但 BDA 不支持**：context 更新与 residual 输出协议必须一起设计。

### 13.2 层号与流水线

1. **混淆四种编号**：构造器的 local 1-based `layer_number`、`self.layer_number`、0-based `global_layer_offset`、本地 `ModuleList` index 含义不同。
2. **只修改层数，不修改 offset**：会让计算层与 checkpoint layer 错位。
3. **非均匀 PP 与 VP 同时开启**：v0.10 明确断言不支持。
4. **误以为 block 执行 PP P2P**：P2P 属于 schedule；block 只提供 `set_input_tensor()`。
5. **忘记外部维护 `current_microbatch`**：会选错 CUDA graph，默认 `-1` 还会通过 Python 负索引选中最后一张 graph。
6. **直接用 0-based list 配 `cp_comm_type`**：v0.10 以 1-based `self.layer_number` 索引，必须单独验证。

### 13.3 重计算、RNG 与性能路径

1. **uniform chunk 越过本地层尾部**：配置要保证 `recompute_num_layers` 与本地层数兼容。
2. **full recompute 用于 inference**：该路径强制 `inference_params=None`，不支持 KV-cache 生命周期。
3. **只在 direct 路径测试新 RoPE 参数**：full recompute 不传 `rotary_pos_cos/sin`。
4. **自定义 dropout 绕过 RNG tracker**：会破坏 SP rank 对齐和 recompute 重放。
5. **CPU offload 在 TE 缺失时静默降级**：实际行为是构造期断言，不会回退。
6. **部分填充 `cuda_graphs`**：只要字典非空，block 就进入 replay 分支；每个本地层都必须有有效 graph list。

### 13.4 张量与 checkpoint

1. **把 `[S,B,H]` 的 `S` 一律当成全局序列长度**：SP/CP 下它可能是局部分片。
2. **移除 viewless 转换**：错误往往只在 `B=1`、TE norm、checkpoint 或 pipeline deallocation 时出现。
3. **只测试单 PP rank 的 checkpoint**：layer offset、homogeneous PP sharding 和异构层 key 错误需要跨 PP/TP reshard 才能发现。
4. **修改物理子模块名却不更新 `sharded_state_dict_keys_map`**：会造成 backend 之间 key 不兼容。

## 14. 贡献与验证指南

### 14.1 新增 layer-like 实现

若新 layer 要由单个 `ModuleSpec` 在 block 中自动复制：

1. 继承 `BaseTransformerLayer`；
2. 构造器至少接受调用点传入的 `config` 与 `layer_number`；
3. 常规 forward 接受 block 传入的可选参数，返回 `(hidden_states, context)`；
4. 保持主输出 `[S,B,H]` 与 residual 所需 dtype/device 一致；
5. 实现兼容的 `sharded_state_dict()` 和全局 `layer_number` 属性；
6. 若改变 graph 返回协议，必须同时修改 block replay/capture 路径。

如果新结构不是同构 layer fan-out，应直接提供 `TransformerBlockSubmodules(layer_specs=[...])`，不要伪装成单一 layer spec。

### 14.2 修改单层插槽

评审时检查：

- 构造参数是否与三个 BDA、norm、attention、MLP 调用点完全匹配；
- attention/MLP 的 `(output, bias)` 所有权是否由 BDA 恰好消费一次；
- training/eval、dropout 和 fusion 的选择是否仍在 BDA 边界；
- self-attention、cross-attention 和 MLP 之后的 residual 快照是否保持不变；
- Dense、MoE、TE 与 identity 占位 spec 是否至少能完成构造测试；
- checkpoint key 映射是否保持已有 checkpoint 可加载。

### 14.3 修改 PP/VP 分层

最小测试矩阵应覆盖：

| 维度 | 建议用例 |
|---|---|
| PP | `P=1`、均匀 `P>1`、只指定首 stage、只指定末 stage、首末都指定 |
| VP | `V=None`、`V>1`，并验证每个 `(pp_rank,vp_rank)` 的层集合 |
| 模型类型 | decoder-only、encoder/decoder 分离 pipeline |
| 层号 | local 1-based、global 1-based、checkpoint 0-based 三者同时断言 |
| checkpoint | homogeneous、Dense/MoE non-homogeneous、改变 PP/TP 后加载 |

对每个组合同时验证 `get_num_layers_to_build()`、`_get_layer_offset()`、实际 `ModuleList` 长度和 `sharded_state_dict` key。

### 14.4 执行路径测试矩阵

- direct forward/backward；
- full-uniform 与 full-block recompute 的数值/梯度等价性；
- selective attention recompute 与 direct 路径；
- FP8 `e4m3`、`hybrid` 和首层 `requires_grad=False`；
- SP RNG 重放；
- CPU offload 开/关与 TE 缺失的早失败；
- 多 microbatch、多 layer CUDA graph capture/replay；
- `pre_process=False` 的 input injection 和 `post_process=True` 的 final norm；
- inference/packed sequence 仅走支持它们的 direct 路径；
- `B=1` 的 viewless 与 pipeline output deallocation。

性能变更除吞吐外还应记录 activation 峰值、recompute 开销、P2P bubble、graph capture 数量与 CPU offload 传输重叠，避免用单一 kernel 时间判断整个 block 的收益。

## 15. 建议阅读顺序

1. 先读 `TransformerLayerSubmodules` 和 `TransformerBlockSubmodules`，建立两个层级的插槽边界。
2. 读 `_get_block_submodules()` 与 `_build_layers()`，理解一个 layer spec 如何展开为本地 `ModuleList`。
3. 逐行读 `TransformerLayer.forward()`，标出三次 residual、三次 BDA 和 viewless 输出。
4. 对照 [Attention 与 MLP](transformer_core_attention_and_mlp.md) 下钻 self-attention、cross-attention 和 MLP 的形状与 TP/CP 通信。
5. 手算一组 PP/VP 参数，再读 `get_num_layers_to_build()` 与 `_get_layer_offset()`。
6. 读 `TransformerBlock.forward()`，依次跟踪 input injection、RNG、FP8、recompute/direct、offload、final norm。
7. 读 `_checkpointed_forward()`，比较 `uniform`、`block` 与 direct 路径的参数差异。
8. 读 CUDA graph 两条路径，并把 `current_microbatch` 放回 pipeline warmup/1F1B 时序理解。
9. 最后读两个 `sharded_state_dict()`，把本地 layer index 与全局 PP checkpoint 布局对应起来。
10. 向上沿 [GPT 语言模型](gpt_language_model.md) 查看 decoder 调用，向外沿 [并行运行时配置](parallel_runtime_configuration.md) 和 [Distributed Data Parallel](distributed_data_parallel.md) 查看 schedule、进程组与梯度生命周期。

## 16. 相关文档

- [Transformer Core 总览](transformer_core.md)：整个 Transformer 子系统的边界与导航。
- [Transformer Core 配置与组合](transformer_core_configuration_and_composition.md)：`TransformerConfig`、`ModuleSpec`、`build_module()`、norm 与 identity 插槽。
- [Transformer Core Attention 与 MLP](transformer_core_attention_and_mlp.md)：QKV、RoPE、KV cache、packed sequence、TP linear 与 MLP/GLU。
- [并行运行时配置](parallel_runtime_configuration.md)：TP/PP/VP/CP/DP/EP group、rank 与 world-size 语义。
- [Tensor Parallel Primitives](tensor_parallel_primitives.md)：TP/SP mappings、collective 的 autograd 对偶、RNG tracker 与 checkpoint primitive。
- [Transformer Engine Integration](transformer_engine_integration.md)：TE norm/attention/linear、FP8、CP、CPU offload 与 CUDA graph 适配。
- [模型执行参数](model_execution_parameters.md)：`InferenceParams`、KV cache 生命周期与 `PackedSeqParams`。
- [Microbatch Scheduling](microbatch_scheduling.md)：microbatch 数量与 global batch ramp-up；pipeline 执行器消费这些值。
- [GPT 语言模型](gpt_language_model.md)：embedding/RoPE 如何进入 decoder block，以及 PP 首尾 stage 的职责。
- [Mixture of Experts](mixture_of_experts.md)：MLP 插槽替换为 `MoELayer` 后的 routing、dispatch 和 expert collective。
- [Distributed Data Parallel](distributed_data_parallel.md)：block backward 之后的梯度 bucket、归约与 pipeline overlap。
- [Fused Transformer Operations](fused_transformer_operations.md)：BDA 及其他融合算子的 kernel 边界。
