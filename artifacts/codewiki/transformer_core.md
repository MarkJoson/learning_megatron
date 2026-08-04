# Transformer Core（Megatron Core v0.10）

`transformer_core` 是 Megatron Core（MCore）中“单层 Transformer 如何被描述、实例化并在当前 pipeline stage 上执行”的核心模块。它不负责 token 化、训练循环或 pipeline `send/recv`；它提供 `TransformerConfig`、`ModuleSpec`、attention、MLP、`TransformerLayer` 与 `TransformerBlock`，让 GPT 等模型外壳可以在不改变主执行骨架的前提下选择原生 PyTorch/TP、Transformer Engine（TE）或 MoE 实现。

本文以源码标签 **`core_v0.10.0`** 为基线，只讨论 `megatron/core/transformer` 主线中的以下文件，不混入 `megatron/legacy`：

- `transformer_config.py`、`spec_utils.py`、`module.py`、`enums.py`
- `identity_op.py`、`torch_norm.py`
- `attention.py`、`dot_product_attention.py`
- `mlp.py`、`transformer_layer.py`、`transformer_block.py`

MoE、TE wrapper、fused kernel、TP primitive 与 GPT 模型外壳在各自文档中说明；本文只描述它们与 Transformer Core 的接口边界。

## 1. 设计动机

### 1.1 把结构骨架与算子实现解耦

训练同一个逻辑 Transformer 时，QKV/FC linear 可以来自 MCore TP 层或 TE，core attention 可以是本地 `DotProductAttention` 或 `TEDotProductAttention`，MLP 位置也可以换成 `MoELayer`。如果在 layer 中硬编码具体类，模型定义会随精度、并行方式和后端组合快速分叉。

MCore 使用两层描述解决这一问题：

- `TransformerConfig` 声明跨组件共享的结构、精度、并行和优化约束；
- `ModuleSpec` 与各 `*Submodules` dataclass 声明“每个插槽用什么实现以及如何继续递归组装”。

所以 `TransformerLayer.forward()` 维持稳定的 norm → attention → residual → MLP → residual 骨架，而具体 linear、norm、attention 和 MLP 在构造期注入。

### 1.2 让分布式语义停留在正确层次

Transformer Core 消费并行运行时，却不重新创建拓扑：

- TP rank/world size 决定本地 attention head、query group、QKV/FFN 分片；collective 由注入的 TP linear 或 TE wrapper 发起；
- CP 通信只发生在支持 CP 的 attention backend 内；本地 `DotProductAttention` 明确要求 `context_parallel_size == 1`；
- PP 决定当前 rank 构建哪些 layer、全局层号和 final norm；P2P 与 1F1B 时序由 pipeline schedule 负责；
- DP 不参与 layer forward 的显式通信，参数梯度同步交给 DDP；只有 `SelfAttention.run_realtime_tests()` 的测试路径会显式跨 DP/TP group `all_gather` 检查 Q/K norm 参数。

### 1.3 同一骨架覆盖训练、重算和推理

该模块在相同组件树上叠加多种执行策略：

- selective recompute 只 checkpoint core attention；full recompute 在 `TransformerBlock` 中按 uniform/block 策略 checkpoint layer；
- FP8 在 block 外层建立 TE autocast/amax reduction 上下文；
- CUDA graph 可以按 layer、microbatch 捕获和回放；
- 推理通过 `InferenceParams` 为每层维护 KV cache，prefill 后切换到增量 decode；
- packed sequence 通过 `PackedSeqParams` 把布局切成 THD，但仅受支持的 attention backend 可使用。

这些模式共享同一 forward API，代价是配置组合必须在 `TransformerConfig.__post_init__()` 和 backend 构造时尽早校验。

## 2. 系统位置与总体架构

```mermaid
flowchart TB
    Data["dataset / microbatch<br/>tokens, masks, labels"]
    Sched["pipeline schedule<br/>warmup · 1F1B · cooldown"]
    GPT["GPTModel<br/>embedding · RoPE · LM head"]
    Cfg["TransformerConfig<br/>结构 + 并行 + 精度策略"]
    Spec["ModuleSpec / *Submodules<br/>构造期依赖注入"]
    Block["TransformerBlock<br/>stage-local layer stack"]
    Layer["TransformerLayer<br/>norm · attention · BDA · MLP"]
    Attn["Self/Cross Attention<br/>QKV · RoPE · KV cache"]
    Core["DotProductAttention<br/>或 TEDotProductAttention"]
    MLP["MLP 或 MoELayer"]
    TP["TP linear / mappings<br/>AG · RS · AR"]
    State["parallel_state<br/>TP · PP · CP · DP groups"]
    TE["Transformer Engine<br/>FP8 · CP · fused kernels"]
    DDP["DistributedDataParallel"]
    Ckpt["distributed checkpointing"]

    Data --> Sched --> GPT
    GPT -->|dynamic module call| Block
    Cfg --> Block
    Spec -.->|build_module| Block
    Block -->|ModuleList / runtime dispatch| Layer
    Layer --> Attn --> Core
    Layer --> MLP
    TP --> Attn
    TP --> MLP
    State --> Block
    State --> TP
    State --> TE
    TE -.->|spec replacement| Core
    TE -.->|spec replacement| TP
    Block --> DDP
    Block --> Ckpt
```

图中的虚线是构造期替换关系。源码调用图在 `GPTModel.decoder(...)`、`layer(...)`、`self_attention(...)` 等位置经过 `nn.Module.__call__` 和 `ModuleSpec` 动态分派，因此不应把某个具体 backend 当成静态必经路径。

### 2.1 模块边界

本模块负责：

- 集中配置默认值、结构约束和不兼容组合；
- 把 module spec 递归实例化为 stage-local 组件树；
- 维护 `[sequence, batch, hidden]` 主布局及 attention/MLP 局部布局；
- 编排 layer/block 内 forward、residual、dropout、重算、FP8、CPU offload 与 CUDA graph；
- 维护每层 KV cache 视图与增量 decode mask；
- 把 PP layer offset、TP shard 与 checkpoint key 映射表达为 `ShardedStateDict`。

本模块不负责：

- GPT embedding、RoPE 生成、logits 与 language-model loss；见 [GPT 语言模型](gpt_language_model.md)；
- TP linear/autograd collective 的底层实现；见 [张量并行原语](tensor_parallel_primitives.md)；
- pipeline P2P、microbatch warmup/steady/cooldown；microbatch 数量见 [微批调度](microbatch_scheduling.md)，具体 schedule 属于 pipeline runtime；
- MoE routing、token dispatch 和 expert GEMM；见 [混合专家](mixture_of_experts.md)；
- TE attention、FP8 recipe 与 CP kernel 适配；见 [Transformer Engine 集成](transformer_engine_integration.md)；
- DDP bucket 与梯度归约；见 [分布式数据并行](distributed_data_parallel.md)。

## 3. 已生成的子模块文档（最终文件名）

以下三个文件名均来自 `generate_sub_module_documentation` 的最终报告；本 wiki 使用平铺目录，链接不包含源码目录层级。

| 子模块文档 | 源文件 | 关注点 |
|---|---|---|
| [配置、基础模块与可插拔组装](transformer_core_configuration_and_composition.md) | `transformer_config.py`、`spec_utils.py`、`module.py`、`enums.py`、`identity_op.py`、`torch_norm.py` | 配置校验与派生值、`ModuleSpec` 递归构造、PP 精度边界、norm/identity 插槽、checkpoint 基类 |
| [Attention 与 MLP](transformer_core_attention_and_mlp.md) | `attention.py`、`dot_product_attention.py`、`mlp.py` | MHA/GQA 与 TP-local 形状、RoPE、KV cache、prefill/decode、packed sequence、fusion、GLU 与 selective recompute |
| [TransformerLayer 与 TransformerBlock](transformer_core_layer_and_block.md) | `transformer_layer.py`、`transformer_block.py` | 9 插槽与 BDA residual、PP/VP 层分配、full recompute、FP8/CUDA graph/offload 与 sharded checkpoint |

## 4. 核心组件与入口符号

| 文件 | 入口符号 | 高层职责 |
|---|---|---|
| `transformer_config.py` | `TransformerConfig` | 在 `ModelParallelConfig` 上增加 layer/head/FFN、attention、fusion、recompute、FP8、MoE 与 CP 策略，并完成默认值和组合校验 |
| `spec_utils.py` | `ModuleSpec`、`build_module()` | 表达 module class/import path、构造参数与递归 submodules；统一实例化并增强异常上下文 |
| `module.py` | `MegatronModule`、`Float16Module` | 保存 config，提供 sharded state 基础递归；在 PP 首尾进行 FP32↔FP16/BF16 I/O 转换 |
| `enums.py` | `AttnType`、`AttnMaskType` | 定义 self/cross attention 和 padding/causal/no-mask 等 mask 语义 |
| `identity_op.py` | `IdentityOp`、`IdentityFuncOp` | 为可省略的 norm/cross-attention/BDA 插槽提供签名兼容占位符 |
| `torch_norm.py` | `WrappedTorchNorm` | 无 TE/Apex 时选择 PyTorch `LayerNorm`/`RMSNorm`，并拒绝不支持的 SP/persistent 等选项 |
| `attention.py` | `Attention`、`SelfAttention`、`CrossAttention` | 构造 Q/K/V、应用 RoPE、维护 KV cache、调用 core attention 和输出 projection |
| `dot_product_attention.py` | `DotProductAttention` | 本地 scaled dot-product attention、mask/softmax/dropout 和 context 聚合 |
| `mlp.py` | `MLP` | TP FC1 → activation/GLU → FC2，并为 gated 权重提供 checkpoint 拆分/合并工厂 |
| `transformer_layer.py` | `TransformerLayer` | 编排 norm、self/cross attention、BDA residual 与 MLP，并计算全局 layer number |
| `transformer_block.py` | `TransformerBlock`、`get_num_layers_to_build()` | 按 PP/VP 角色构建 layer 栈，编排重算/FP8/offload/CUDA graph/final norm |

## 5. 端到端数据流与张量契约

### 5.1 统一记号

| 符号 | 含义 |
|---|---|
| `S_q`, `S_k` | 当前 attention 的 query/key sequence length |
| `B` | 当前 microbatch size |
| `H` | `hidden_size` |
| `F` | `ffn_hidden_size` |
| `T` | tensor model parallel world size |
| `C` | context parallel world size |
| `P` / `V_p` | physical / virtual pipeline parallel size |
| `N_h` | 全局 query head 数 `num_attention_heads` |
| `N_g` | 全局 query group 数 `num_query_groups` |
| `D` | 每个 Q/K/V head 宽度 `kv_channels` |

主线 hidden state 是 sequence-major：

```text
hidden_states : [S_q, B, H]
layer output  : [S_q, B, H]
```

开启 SP 后，layer 边界常见本地 token 轴为 `S_q/T`；具体 all-gather/reduce-scatter 发生在注入的 TP/TE linear 内，不由 `TransformerLayer.forward()` 直接调用。

### 5.2 单层 forward

```mermaid
flowchart LR
    X["hidden_states<br/>[S,B,H]"]
    N1["input norm"]
    SA["SelfAttention<br/>[S,B,H] -> output,bias"]
    B1["bias + dropout + residual"]
    N2["pre-cross norm"]
    CA["CrossAttention 或 Identity"]
    B2["bias + dropout + residual"]
    N3["pre-MLP norm"]
    FF["MLP 或 MoE<br/>[S,B,H] -> output,bias"]
    B3["bias + dropout + residual"]
    O["viewless output<br/>[S,B,H]"]

    X --> N1 --> SA --> B1 --> N2 --> CA --> B2 --> N3 --> FF --> B3 --> O
    X -. residual .-> B1
    B1 -. residual .-> B2
    B2 -. residual .-> B3
```

`IdentityOp`/`IdentityFuncOp` 让 decoder-only layer 可以省略 cross-attention 而不增加主 forward 分支。attention/MLP 返回 `(output, bias)`，BDA 插槽负责在训练标志与 fusion 配置下完成 bias、dropout、residual add。

### 5.3 Attention 局部形状

```text
SelfAttention input                    [S_q, B, H]
local Q                               [S_q, B, N_h/T, D]
local K/V                             [S_k, B, N_g/T, D]
attention scores                      [B, N_h/T, S_q, S_k]
local context before output linear    [S_q, B, H/T]
Attention output                      [S_q, B, H]
```

GQA 中 `N_g < N_h`，本地 `DotProductAttention` 在计算前用 `repeat_interleave` 让 K/V 的 head 视图匹配 query head 数。packed THD 路径去掉 dummy batch 维，形状变为 `[N_token, heads/T, D]`，但本地 `DotProductAttention` 不支持 packed input，必须使用 TE backend。

### 5.4 MLP 局部形状

```text
input                                  [S, B, H]
FC1 local output, non-gated            [S, B, F/T]
FC1 local output, gated                [S, B, 2F/T]
activation / GLU output                [S, B, F/T]
FC2 output                             [S, B, H]
```

典型 spec 使用 column-parallel FC1 和 row-parallel FC2：FC1 保留输出 shard，FC2 接受 parallel input 并在输出路径完成所需归约。通信原语和 backward 对偶见 [张量并行原语](tensor_parallel_primitives.md)。

## 6. 进程组与通信职责

| 并行域 | Transformer Core 中的用途 | 典型通信原语 | 谁实际发起 |
|---|---|---|---|
| TP group | 切 QKV/FC、head/query group 与 SP token 轴 | `all_gather`、`reduce_scatter`、`all_reduce` | MCore TP linear/mappings 或 TE linear |
| CP group | 扩展 attention 可见的 K/V 上下文 | P2P ring、`all_gather`、`all_to_all`、分层 A2A+P2P | `TEDotProductAttention`；本地 DPA 不支持 CP |
| PP group | 分配 layer、传递 stage activation/gradient | P2P `send/recv` | pipeline schedule；block 只提供 `set_input_tensor()` |
| DP group | 同步复制参数的梯度 | bucket `all_reduce` 或 `reduce_scatter` | MCore DDP，不在 layer forward 内 |
| amax reduction group | FP8 amax 同步，可覆盖 TP+CP 或仅 TP 域 | `all_reduce`（由 TE 内部执行） | `TransformerBlock` 选择 group，TE FP8 runtime 执行 |

进程组必须由 `parallel_state.initialize_model_parallel()` 预先建立，详见 [并行运行时配置](parallel_runtime_configuration.md)。`TransformerConfig` 中的并行 size 与运行时 group 必须一致；配置对象本身不会创建 process group。

## 7. Pipeline stage 与微批时序

`TransformerBlock.forward()` 是一次 **stage-local、microbatch-local** 前向，不是完整 iteration。非首 stage 的 activation 由 schedule 接收后通过 `set_input_tensor()` 注入；block 不直接调用 PP 通信。

```mermaid
sequenceDiagram
    participant Sch as Pipeline schedule
    participant Prev as PP prev stage
    participant Blk as TransformerBlock
    participant L as Local layers
    participant Next as PP next stage

    Sch->>Prev: recv/send 编排（warmup）
    Prev-->>Sch: activation for microbatch m
    Sch->>Blk: set_input_tensor(activation)
    Sch->>Blk: forward(m), current_microbatch=m
    loop 本 stage 的 layer / virtual chunk
        Blk->>L: norm → attention → BDA → MLP → BDA
        L-->>Blk: [S,B,H]
    end
    Blk-->>Sch: stage-local output
    Sch->>Next: P2P send activation
    Note over Sch,Next: steady 1F1B 中，其他 microbatch 的 backward 可交错
```

虚拟 pipeline 启用时，每个 physical stage 构建多个 model chunk；`get_num_layers_to_build()` 决定当前 chunk 的层数，`TransformerLayer._get_layer_offset()` 把 local index 映射到全局层号。首/末 stage 非均匀分层不能与 interleaved schedule 同时使用。

FP8 下，pipeline schedule 应在首个 microbatch 调用 `MegatronModule.set_is_first_microbatch()`，让 TE 更新 FP8 parameter cache。CUDA graph 还需要为同一 layer 准备多个 microbatch graph，回放索引由 `current_microbatch` 选择。

## 8. 执行模式概览

| 模式 | 配置/入口 | 执行位置 | 关键限制 |
|---|---|---|---|
| selective recompute | `recompute_granularity='selective'` | `Attention._checkpointed_attention_forward()` | 只重算 core attention；`recompute_num_layers` 必须为 `None` |
| full uniform recompute | `full + uniform` | `TransformerBlock._checkpointed_forward()` | 按 `recompute_num_layers` 个 layer 分块；配置需与本 stage 层数相容 |
| full block recompute | `full + block` | 同上 | 仅重算指定数量的逐层输入，FP8 无输入 grad 时会跳过前部 layer |
| FP8 | `fp8='e4m3'/'hybrid'` | block 的 TE `fp8_autocast` | 需要 TE；与 flash decode 不兼容；MoE 受 TE 版本约束 |
| CPU offload | `cpu_offloading=True` | block/layer 外围 TE offload context | 不支持 PP，也不能和 activation recompute 并用 |
| CUDA graph | `enable_cuda_graph` 或 external graph | layer manager / block replay | 不支持任意 Python 对象输入；与 offload/recompute 组合受限 |
| inference KV cache | `InferenceParams` | `Attention._adjust_key_value_for_inference()` | 调用方必须推进 sequence/batch offset；cache 按全局 layer number 隔离 |
| flash decode | `flash_decode=True` | flash-attn KV-cache kernel | 要求预计算 cos/sin；不支持 FP8；prefill 与 decode 分支不同 |

详细实现与陷阱分别见三个子模块文档。

## 9. 跨模块依赖

| 依赖模块 | 接口关系 | 文档 |
|---|---|---|
| parallel runtime | 提供 TP/PP/CP/DP/amax process group、rank 与 world size | [并行运行时配置](parallel_runtime_configuration.md) |
| execution parameters | 提供 KV cache offset/capacity 与 THD packed 元数据 | [模型执行参数](model_execution_parameters.md) |
| tensor parallel | 提供 column/row linear、collective mapping、RNG tracker 与 checkpoint | [张量并行原语](tensor_parallel_primitives.md) |
| fused ops | 提供 fused softmax、LayerNorm、bias-GELU/GEGLU/SwiGLU 与 BDA 路径 | [融合 Transformer 操作](fused_transformer_operations.md) |
| TE integration | 可替换 norm/linear/core attention，并承载 FP8、CP、packed 与 sliding window | [Transformer Engine 集成](transformer_engine_integration.md) |
| MoE | 通过 layer 的 `mlp` spec 替换 dense `MLP` | [混合专家](mixture_of_experts.md) |
| GPT model | 创建 `TransformerBlock`，生成 RoPE，透传 inference/packed 参数 | [GPT 语言模型](gpt_language_model.md) |
| DDP | 消费参数与 `main_grad`，在 microbatch 边界同步梯度 | [分布式数据并行](distributed_data_parallel.md) |
| distributed checkpointing | 消费 `ShardedStateDict`、PP offsets 与 `ShardedTensorFactory` | `distributed_checkpointing.md`（独立模块文档） |

## 10. 贡献指南与易错点

### 10.1 维护稳定接口

- 新 backend 优先通过 `ModuleSpec` 和对应 `*Submodules` 注入，不要在 `TransformerLayer.forward()` 增加按具体类名判断的分支。
- attention/MLP 插槽必须保持 `(output, bias)` 协议；BDA 插槽是“返回 callable 的 callable”，`IdentityFuncOp` 正是为这个签名存在。
- 任何 shape 改动都要同时检查 unpacked `sbhd`、packed `thd`、GQA、SP、prefill 与 decode。
- 改 `layer_number` 时同时检查 PP/VP offset、QK layer scaling、KV cache key、MoE logging 与 checkpoint global layer key。

### 10.2 配置与后端能力要同时校验

- `num_attention_heads` 和 `num_query_groups` 都必须可被 TP size 整除；GQA 的每组 query head 数还应为整数。
- `WrappedTorchNorm` 不支持 sequence parallel、persistent/memory-efficient norm 或 zero-centered gamma；这些配置需要 Apex/TE 实现。
- CP、sliding-window attention、packed sequence 和 attention bias 不能落到本地 `DotProductAttention`。
- `bias_activation_fusion` 只覆盖受支持的 GELU/GEGLU/SwiGLU 组合；改变 activation 时不要默默走错误 fused kernel。
- full recompute、CPU offload、CUDA graph、FP8 与 flash decode 存在互斥或版本条件，新增开关必须进入 `__post_init__()` 的组合测试。

### 10.3 分布式与流水线陷阱

- 不要在 layer 内创建 process group；所有 rank 必须在初始化阶段按一致顺序建组。
- 不要把 `TransformerBlock.forward()` 误写成完整 pipeline 时序。它既不推进 microbatch，也不发送 activation。
- `pre_process=False` 时，传给 `forward()` 的 `hidden_states` 会被 `self.input_tensor` 替换；schedule 必须先调用 `set_input_tensor()`。
- 非均匀首/末 PP 层数与 VP interleaving 不兼容；修改 layer allocation 时要用小型拓扑表验证全局层号无重叠、无空洞。
- dropout RNG 的 fork 取决于 SP；activation checkpoint 必须同时恢复默认 CUDA RNG 与 model-parallel tracker，否则重算结果不确定。

### 10.4 Checkpoint 兼容性

- `MegatronModule.sharded_state_dict()` 会递归调用子模块的 sharded 实现；新 module 若有非标准 shard 轴，应显式覆盖。
- gated FC1 的逻辑 W/V 两半在保存时作为独立 shard 表达，加载时再拼接；不能把物理 local tensor 的一次切分误当成完整全局布局。
- homogeneous layer 可用 PP offset 表达共享 key；非 homogeneous/MoE pattern 使用全局 layer key。改变 spec 或 `moe_layer_freq` 时必须检查跨 PP reshard。

## 11. 建议阅读顺序

1. 先读 `TransformerConfig.__post_init__()`，理解所有组件共享的不变量；
2. 读 `ModuleSpec`、`build_module()` 和各 `*Submodules`，理解动态组装边；
3. 读 `SelfAttention.get_query_key_value_tensors()` 与 `DotProductAttention.forward()`，手工跟踪 Q/K/V 和 score 形状；
4. 读 `MLP.forward()`，对照 column/row-parallel linear 的通信位置；
5. 读 `TransformerLayer.forward()`，确认三个 residual/BDA 边界；
6. 读 `get_num_layers_to_build()`、`_get_layer_offset()` 与 `TransformerBlock.forward()`，加入 PP/VP、recompute 和 FP8 时序；
7. 最后读 `sharded_state_dict()`、KV cache 和 CUDA graph 分支；
8. 再沿 [GPT 语言模型](gpt_language_model.md) 向上看模型入口，沿 [张量并行原语](tensor_parallel_primitives.md) 与 [Transformer Engine 集成](transformer_engine_integration.md) 向下看通信与 kernel。
