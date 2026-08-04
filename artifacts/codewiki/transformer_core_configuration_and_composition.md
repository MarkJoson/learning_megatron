# Transformer Core：配置与装配（Megatron Core v0.10 主线）

`transformer_core_configuration_and_composition` 是 MCore Transformer 的控制面：`TransformerConfig` 把模型结构、并行拓扑、精度与优化策略收敛为一组可校验的契约，`ModuleSpec` / `build_module()` 再把这些契约落实为可替换的 norm、attention、MLP、BDA 和后端实现；`MegatronModule`、`Float16Module` 则提供 checkpoint、FP8 微批标记和 pipeline 精度边界。

本模块本身不实现 attention、GEMM，也不直接发起 TP/CP/EP/DP collective。它决定“应该构造什么、哪些组合合法、在哪个流水线边界转换 dtype”，实际数据面由 [Transformer Core 总览](transformer_core.md)、[张量并行原语](tensor_parallel_primitives.md)、[Transformer Engine 集成](transformer_engine_integration.md)、[Mixture of Experts](mixture_of_experts.md) 和 [分布式数据并行](distributed_data_parallel.md) 中的组件执行。

本文以 **Megatron Core v0.10** 的 `megatron/core/transformer` 主线为基线，只讨论：

- `transformer/transformer_config.py`
- `transformer/spec_utils.py`
- `transformer/module.py`
- `transformer/enums.py`
- `transformer/identity_op.py`
- `transformer/torch_norm.py`

不引用或混入 `megatron/legacy` 的同名类。

## 1. 设计动机与模块边界

### 1.1 为什么配置必须是可执行契约

Transformer 的字段并非互相独立。例如：

- `num_attention_heads` 和 `num_query_groups` 必须能按 TP world size 切分；
- expert parallel 只有在启用 MoE 时才有意义；
- full activation recompute、sequence parallel、CPU offload 之间存在互斥关系；
- FP8 MoE、grouped GEMM、fused RoPE 依赖特定 Transformer Engine 能力；
- PP 首末 stage、virtual pipeline chunk 和非均匀层划分共同决定本 rank 构造哪些 layer；
- CP 的通信实现可能逐层变化，因而配置既可以是单个字符串，也可以是长度为 `num_layers` 的列表。

如果只把这些值当作松散字典，错误往往要等到多 rank 构造、第一次 collective 或反向传播才暴露，既难定位又可能表现为 hang。`TransformerConfig.__post_init__()` 的设计目的就是在模型构造前完成默认值归一化、整除检查、功能互斥和版本门控，让各 rank 尽量以相同方式早失败。

需要注意：它不是完整的全系统验证器。部分约束由父类 `ModelParallelConfig`、模型 spec、具体 backend 或 pipeline schedule 检查。并行拓扑和父类字段详见 [并行运行时配置](parallel_runtime_configuration.md)。

### 1.2 为什么组合关系要用 `ModuleSpec` 表达

同一个 `TransformerLayer` 可能需要以下任意组合：

- 本地 MCore linear + 本地 `DotProductAttention`；
- Transformer Engine fused norm/linear + `TEDotProductAttention`；
- dense `MLP` 或 `MoELayer`；
- 真实 cross-attention 或恒等占位；
- fused BDA 函数工厂或 `IdentityFuncOp`；
- `LayerNorm`、`RMSNorm`、Apex/TE norm 或纯 PyTorch norm。

把具体类写死在 layer 中会让后端选择、模型结构和 checkpoint 布局互相耦合。`ModuleSpec(module, params, submodules)` 把“实现类型”“静态构造参数”和“嵌套插槽”变成数据，`build_module()` 在构造期解析它；上层只依赖共同构造协议和 forward 协议。

### 1.3 为什么精度转换只放在 pipeline 边界

PP 中间 stage 接收到的 activation 已经是 pipeline 通信 dtype。如果每个 stage 都把输入从 FP32 转一次、输出再转回 FP32，会增加 cast 和带宽，还会破坏相邻 stage 的一致性。因此 `Float16Module` 的规则是：

- 仅 pipeline 逻辑第一 stage：把位置参数中的 FP32 tensor 递归转换为 FP16/BF16；未启用 VPP 时就是物理 PP rank 0，启用 VPP 时还要求 virtual rank 0；
- 中间 stage：直接消费上游传来的低精度 activation；
- 仅 pipeline 逻辑最后一 stage：把低精度输出递归转回 FP32，供 loss/指标消费；启用 VPP 时还要求处于最后一个 virtual rank。

这只是模型边界 dtype 适配，不等同于 optimizer master weight、loss scaling 或 autocast。后两者分别属于优化器和 schedule 的职责。

## 2. 系统位置与依赖架构

```mermaid
flowchart TB
    User["训练脚本 / 模型提供者"]
    MPC["ModelParallelConfig<br/>TP · PP · CP · EP · dtype"]
    TC["TransformerConfig<br/>结构 · 融合 · 重算 · FP8 · MoE"]
    MLA["MLATransformerConfig<br/>MLA / YaRN 参数"]
    Spec["ModuleSpec<br/>module · params · submodules"]
    Build["get_module / build_module<br/>解析与实例化"]
    Base["MegatronModule<br/>config · sharded checkpoint · FP8 标记"]
    F16["Float16Module<br/>PP 边界 dtype"]
    Enum["AttnType / AttnMaskType"]
    Optional["IdentityOp / IdentityFuncOp<br/>WrappedTorchNorm"]

    Model["GPTModel / 其他模型外壳"]
    Block["TransformerBlock<br/>stage-local layer 栈"]
    Layer["TransformerLayer"]
    Attn["Attention 实现"]
    FFN["MLP / MoELayer"]
    Backend["MCore TP / TE / fused backend"]
    State["parallel_state<br/>已创建的 process groups"]
    Sched["pipeline schedule<br/>microbatch 时序与 P2P"]
    CKPT["distributed checkpoint consumer"]

    MPC --> TC --> MLA
    User --> TC
    User --> Spec --> Build
    TC --> Build
    Build --> Block --> Layer
    Build --> Attn
    Build --> FFN
    Build --> Optional
    Enum --> Attn
    Backend --> Build
    Base --> Block
    Base --> Layer
    Base --> Model
    F16 --> Model
    State --> F16
    State --> Backend
    Sched --> F16
    Base --> CKPT
```

依赖方向有两个重要不变量：

1. `parallel_state` 先创建 TP/PP/CP/EP/DP 等 process group，配置和构造出来的模块只消费它们；本模块不创建新 topology。
2. 模型或 layer spec 选择 backend，backend 不应反向修改 `TransformerConfig` 的结构语义。运行期私有缓存（例如 CPU offload context）是少数明确标注的例外。

## 3. 入口符号与建议阅读顺序

### 3.1 入口符号

| 文件 | 入口符号 | 核心职责 | 主要消费者 |
|---|---|---|---|
| `transformer_config.py` | `TransformerConfig` | 继承并行配置；派生维度、初始化器并验证跨字段约束 | 模型 spec、`TransformerBlock`、Attention/MLP、TE、MoE |
| `transformer_config.py` | `MLATransformerConfig` | 增加 MLA 低秩投影与 YaRN RoPE 参数 | MLA 模型和 attention 实现 |
| `spec_utils.py` | `ModuleSpec` | 声明类/函数或动态 import 路径、静态参数和嵌套 submodules | GPT/模型 layer spec、block/layer 构造 |
| `spec_utils.py` | `get_module()` | 只解析并返回类/函数，不实例化 | 需要检查 spec 类型的构造辅助代码 |
| `spec_utils.py` | `build_module()` | 解析 spec、注入参数并实例化模块；函数则原样返回 | `TransformerBlock`、`TransformerLayer`、Attention、MLP、模型外壳 |
| `module.py` | `MegatronModule` | MCore module 基类、默认 state dict、递归 sharded state dict、FP8 首微批标记 | Transformer、模型、DDP 与多种 head |
| `module.py` | `Float16Module` | 包装完整模型并实施首/末 PP stage 的 dtype 契约 | pipeline schedule / 训练入口 |
| `module.py` | `fp32_to_float16()`、`float16_to_fp32()` | 递归处理 tuple/list 中的 tensor dtype | `Float16Module.forward()` |
| `enums.py` | `AttnType`、`AttnMaskType` | 用稳定枚举传递 attention 与 mask 语义 | Self/Cross Attention、TE attention、mask/softmax 路径 |
| `identity_op.py` | `IdentityOp` | 保持 tensor 不变的模块占位 | 可选 norm/cross-attention 等插槽 |
| `identity_op.py` | `IdentityFuncOp` | 返回恒等函数，模拟 BDA 这类运行时函数工厂 | 可选 BDA 插槽 |
| `torch_norm.py` | `WrappedTorchNorm` | 按 config 构造 PyTorch `LayerNorm` 或 `RMSNorm` | 不使用 Apex/TE 且不开 SP 的 layer spec |

`enums.py` 还定义了供 pipeline schedule 使用的 `ModelType`；其调度语义见 [微批调度](microbatch_scheduling.md)，本文不把它当作 attention 组合接口展开。

### 3.2 建议阅读顺序

1. 先读 `ModelParallelConfig` 及 process-group 语义：[并行运行时配置](parallel_runtime_configuration.md)。
2. 再读 `TransformerConfig.__post_init__()`，理解一个配置何时成为可构造契约。
3. 读 `ModuleSpec` 与 `build_module()`，然后沿 [Transformer Core 总览](transformer_core.md) 中 `TransformerBlock._build_layers() -> TransformerLayer.__init__()` 观察 spec 如何展开。
4. 读 `IdentityOp`、`IdentityFuncOp`、`WrappedTorchNorm`，理解可选插槽如何保持统一调用形态。
5. 读 `MegatronModule.sharded_state_dict()` 和 `Float16Module.forward()`，把 checkpoint 与 PP dtype 边界补齐。
6. 最后根据选用 backend 转向 [张量并行原语](tensor_parallel_primitives.md)、[Transformer Engine 集成](transformer_engine_integration.md) 或 [Mixture of Experts](mixture_of_experts.md)。

## 4. `TransformerConfig`：从策略到可构造不变量

### 4.1 配置继承与控制面

```mermaid
classDiagram
    class ModelParallelConfig {
      +tensor_model_parallel_size: int
      +pipeline_model_parallel_size: int
      +context_parallel_size: int
      +expert_model_parallel_size: int
      +expert_tensor_parallel_size: int
      +sequence_parallel: bool
      +fp16: bool
      +bf16: bool
      +pipeline_dtype
      +__post_init__()
    }
    class TransformerConfig {
      +num_layers: int
      +hidden_size: int
      +num_attention_heads: int
      +num_query_groups: int
      +ffn_hidden_size: int
      +kv_channels: int
      +recompute_granularity: str
      +fp8: str
      +num_moe_experts: int
      +cp_comm_type: str or list
      +__post_init__()
    }
    class MLATransformerConfig {
      +multi_latent_attention: bool
      +q_lora_rank: int
      +kv_lora_rank: int
      +qk_head_dim: int
      +qk_pos_emb_head_dim: int
      +v_head_dim: int
      +YaRN parameters
    }
    ModelParallelConfig <|-- TransformerConfig
    TransformerConfig <|-- MLATransformerConfig
```

`TransformerConfig.__post_init__()` 首先调用 `ModelParallelConfig.__post_init__()`。因此 TP/PP/SP、pipeline dtype、overlap 等基础约束先归一化，再检查 Transformer、MoE、FP8 与 CP 组合。所有 rank 应以相同配置构造；dataclass 本身不会广播配置，也不会检测不同 rank 的 Python 对象是否一致。

### 4.2 统一记号、张量形状与派生默认值

| 符号 | 含义 |
|---|---|
| `L` | `num_layers`，全模型 Transformer layer 数 |
| `H` | `hidden_size` |
| `F` | `ffn_hidden_size`，未提供时为 `4H` |
| `N_h` | `num_attention_heads`，全局 query head 数 |
| `N_g` | `num_query_groups`；未提供时等于 `N_h`，即 MHA |
| `D` | `kv_channels`；未提供时为 `H // N_h` |
| `T` | `tensor_model_parallel_size` |
| `P` | `pipeline_model_parallel_size` |
| `V` | `virtual_pipeline_model_parallel_size` |
| `C` | `context_parallel_size` |
| `E` | `expert_model_parallel_size` |
| `ET` | `expert_tensor_parallel_size` |
| `S` | 完整 sequence length |
| `S_c` | 当前 CP rank 持有的序列长度，常见固定长度布局下约为 `S/C` |
| `S_l` | 开启 SP 后当前 TP rank 的本地序列长度，常见布局下约为 `S/(C·T)` |
| `B` | micro-batch size |

普通 Transformer layer 的层间逻辑契约是：

```text
hidden_states: [S_c, B, H] -> TransformerLayer -> [S_c, B, H]

开启 sequence parallel 时，TP rank 内部常持有：
hidden_states_local: [S_l, B, H]
```

Self-attention 在单个 TP rank 上的典型投影形状是：

```text
Q: [S_c, B, N_h/T, D]
K: [S_c, B, N_g/T, D]
V: [S_c, B, N_g/T, D]
attention scores: [B, N_h/T, S_q, S_k]
context shard: [S_c, B, H/T]
output after row-parallel reduction: [S_c, B, H]
```

因此本类显式验证 `N_h % T == 0` 和 `N_g % T == 0`。它没有在这里显式验证 `H % N_h == 0`；依赖默认 `D = H // N_h` 的调用方必须自行保证模型定义合理，否则整数除法可能悄悄截断预期 head dimension。

构造后还会派生：

```text
ffn_hidden_size          ??= 4 * hidden_size
kv_channels              ??= hidden_size // num_attention_heads
num_query_groups         ??= num_attention_heads
moe_ffn_hidden_size      ??= ffn_hidden_size
init_method              ??= Normal(mean=0, std=init_method_std)
output_layer_init_method ??= Normal(mean=0, std=init_method_std / sqrt(2 * num_layers))
```

dataclass 中的 `0`/`None` 默认值主要用于声明 schema，不代表“零参数配置”可直接运行。实际构造至少应提供正的 `num_layers`、`hidden_size` 和 `num_attention_heads`。

### 4.3 配置字段分组

#### 模型结构与数值语义

| 字段组 | 关键字段 | 实现影响 |
|---|---|---|
| 层与 PP 划分 | `num_layers`、`first_pipeline_num_layers`、`last_pipeline_num_layers` | 决定 block 在各 PP rank 构造的 layer 数和全局 layer offset；非均匀首末 stage 的实际分层见 [Transformer Core 总览](transformer_core.md) |
| hidden/head | `hidden_size`、`num_attention_heads`、`num_query_groups`、`kv_channels` | 定义 Q/K/V 和输出投影形状；`N_g=N_h` 为 MHA，`N_g<N_h` 为 GQA/MQA |
| MLP | `ffn_hidden_size`、`gated_linear_unit`、`activation_func` | 定义 FC1/FC2 宽度；gated 路径通常让 FC1 物理输出再乘 2 后分支相乘 |
| dropout/residual | `hidden_dropout`、`attention_dropout`、`fp32_residual_connection`、`apply_residual_connection_post_layernorm` | 控制 attention probability dropout、BDA dropout 与 residual dtype/位置 |
| norm | `normalization`、`layernorm_epsilon`、`layernorm_zero_centered_gamma`、`qk_layernorm` | 选择 LayerNorm/RMSNorm、epsilon、zero-centered gamma 和可选 Q/K norm |
| bias | `add_bias_linear`、`add_qkv_bias` | 全 linear bias 或仅 QKV bias；与 fused activation 的可用组合相关 |
| attention 变体 | `rotary_interleaved`、`window_size`、`multi_latent_attention` | 控制 RoPE 配对方式、滑窗范围和 MLA 路径 |
| loss | `calculate_per_token_loss` | 按真实非 padding token 数归一化，而非假定全局 batch 全为有效 token |

源码中 `normalization` 的注解写成了 `bool`，默认值和所有消费者实际都把它当作字符串（`"LayerNorm"` / `"RMSNorm"`）。扩展代码应遵循运行时字符串契约，不要根据该注解传入布尔值。

#### 混合精度、融合与执行优化

| 字段 | 约束或作用 |
|---|---|
| `fp16` / `bf16` | 二者互斥；由父配置继承，`Float16Module` 要求恰有一种为真 |
| `apply_query_key_layer_scaling` | 开启时强制 `attention_softmax_in_fp32=True` |
| `attention_softmax_in_fp32` | mask 与 softmax 使用 FP32，提高稳定性 |
| `bias_activation_fusion` | 只允许 `F.gelu` 或 `F.silu`；非 gated GELU fusion 还要求 linear bias |
| `masked_softmax_fusion` | 选择 fused masked softmax 路径；具体 kernel 见 [融合 Transformer 操作](fused_transformer_operations.md) |
| `persist_layer_norm` / `memory_efficient_layer_norm` | 选择 Apex/TE 的特定 norm kernel；纯 PyTorch wrapper 明确拒绝 |
| `bias_dropout_fusion` | 选择 BDA fused 实现；实际 callable 由 spec 注入 |
| `apply_rope_fusion` | 与 `rotary_interleaved` 互斥，并要求 TE/Apex fused RoPE 可用 |
| `activation_func_fp8_input_store` | 仅支持 `F.silu + gated_linear_unit=True` 的 SwiGLU |
| `enable_cuda_graph` / `external_cuda_graph` | 选择 MCore 管理或用户提供的 CUDA Graph；捕获和按微批重放在 block/layer 层完成 |
| `flash_decode` | 推理优化；当前与 `fp8` 互斥 |

#### Activation recompute 与 CPU offload

| 配置 | 合法组合与粒度 |
|---|---|
| `recompute_granularity=None` | 不重算，保留 activation |
| `recompute_granularity="selective"` | 只 checkpoint 内存密集的 core attention；`recompute_num_layers` 必须为 `None` |
| `recompute_granularity="full"` | checkpoint 整层或层块；`recompute_method` 必须为 `uniform` 或 `block`，且需要 `recompute_num_layers` |
| `recompute_method="uniform"` | 每 `recompute_num_layers` 层形成一个均匀 checkpoint 单元 |
| `recompute_method="block"` | 当前 PP stage 的前若干层重算，其余层保留 activation |
| `distribute_saved_activations=True` | 把保存的输入 activation 分布到模型并行域；不能与 `sequence_parallel` 同时启用 |
| `cpu_offloading=True` | offload 层数必须满足 `0 <= cpu_offloading_num_layers < L`；不能与 PP 或 activation recompute 同时启用 |

`TransformerConfig` 只声明与校验粒度，真正 checkpoint 范围、RNG 恢复和 forward 重放由 block、attention 与 backend 实现，详见 [Transformer Core 总览](transformer_core.md) 和 [Transformer Engine 集成](transformer_engine_integration.md)。

#### FP8

| 字段 | 含义 |
|---|---|
| `fp8` | `"e4m3"` 或 `"hybrid"`；`None` 表示关闭 |
| `fp8_margin`、`fp8_amax_history_len`、`fp8_amax_compute_algo` | 控制 delayed scaling 的 amax 历史与 scale 计算 |
| `fp8_interval` | TE 1.8 起废弃并忽略，保留用于配置兼容 |
| `fp8_wgrad` | 为假时用更高精度计算 weight gradient |
| `fp8_dot_product_attention`、`fp8_multi_head_attention` | 选择 FP8 attention/MHA 实现 |
| `tp_only_amax_red` | 把 amax reduction 限制到 TP 或 TP+CP 域，而非更大的默认域 |
| `disable_parameter_transpose_cache` | 禁止跨迭代缓存参数转置 |

`set_is_first_microbatch()` 会在一个 iteration 的首微批把支持该属性的 TE 子模块标为 `True`，使其刷新 FP8 参数缓存。MoE+FP8 要求 TE 至少为 `1.7.0.dev0`，FP8 grouped GEMM 要求至少 `1.11.0`；版本细节见 [Transformer Engine 集成](transformer_engine_integration.md)。

#### MoE

| 主题 | 字段 | 关键约束 |
|---|---|---|
| 启用与布局 | `num_moe_experts`、`moe_layer_freq`、`moe_ffn_hidden_size` | `num_moe_experts` 非 `None` 时用 MoE 替代选定 dense MLP；必须大于 0 |
| expert 并行 | 继承的 `expert_model_parallel_size`、`expert_tensor_parallel_size` | `E>1` 时必须启用 MoE；`alltoall_seq` 要求 dense TP 与 expert TP 相同 |
| 路由 | `moe_router_topk`、`moe_router_pre_softmax`、`moe_router_load_balancing_type` | 定义 top-k 与 softmax 顺序；负载均衡可为 `aux_loss`、`sinkhorn` 或 `none` |
| loss | `moe_aux_loss_coeff`、`moe_z_loss_coeff`、`moe_per_layer_logging` | 控制辅助 loss、z-loss 与逐层记录 |
| dispatcher | `moe_token_dispatcher_type` | `allgather`、`alltoall` 或实现支持的 `alltoall_seq`；具体通信见 [MoE Token Dispatch](mixture_of_experts_token_dispatch.md) |
| capacity/drop | `moe_expert_capacity_factor`、`moe_pad_expert_input_to_capacity`、`moe_token_drop_policy` | capacity 只适用于 all-to-all 类 dispatcher；padding 依赖 capacity factor |
| expert kernel | `moe_grouped_gemm`、`moe_layer_recompute` | grouped GEMM 合并本地小 GEMM；可单独 checkpoint MoE layer |
| shared expert | `moe_shared_expert_intermediate_size`、`moe_shared_expert_overlap` | 宽度必须大于 0；shared expert overlap 只支持 `alltoall` dispatcher |

路由、token permutation、EP collective 与 expert GEMM 不在本模块中，分别见 [MoE Routing](mixture_of_experts_routing.md)、[MoE Token Dispatch](mixture_of_experts_token_dispatch.md) 和 [MoE 专家计算](mixture_of_experts_expert_compute.md)。

#### Context Parallel

`cp_comm_type` 把 CP attention 的通信算法作为配置传给逐层 attention：

| 值 | 数据布局与通信语义 | 重叠特性 |
|---|---|---|
| `"p2p"` | CP ring 中按 chunk 交换 K/V；反向对应交换梯度或局部结果 | P2P 可异步并与 attention compute 重叠 |
| `"all_gather"` | 在 attention 前 all-gather 完整 K/V 序列 | 当前契约为同步，不能与计算重叠 |
| `"a2a"` | Ulysses 风格：sequence 与 head shard 之间 all-to-all 转置布局 | 取决于 backend 实现 |
| `"a2a+p2p"` | 低层 CP 子组做 all-to-all，高层 CP 子组做 ring P2P | 面向 NVLink + IB 等分层拓扑 |

字符串表示所有 layer 使用同一算法；列表表示每层一个算法，长度必须等于全局 `num_layers`。v0.10 的 `__post_init__()` 只检查类型/长度，不检查字符串是否属于上述集合，也不检查分层 CP group 是否已按算法要求创建；backend 构造和集成测试必须补上这些验证。

### 4.4 `__post_init__()` 流程

```mermaid
flowchart TD
    New["构造 TransformerConfig"] --> Parent["ModelParallelConfig.__post_init__"]
    Parent --> MP{"fp16 与 bf16 同时为真?"}
    MP -->|是| E1["ValueError"]
    MP -->|否| Heads{"N_h % T == 0?"}
    Heads -->|否| E2["ValueError"]
    Heads -->|是| Defaults["派生 F、D、N_g"]
    Defaults --> Groups{"N_g % T == 0?"}
    Groups -->|否| E3["ValueError"]
    Groups -->|是| Numeric["QK scaling => FP32 softmax"]
    Numeric --> MoE["验证 expert、dispatcher、capacity、shared expert、TE 版本"]
    MoE --> Offload["验证 CPU offload 与层数 / PP / recompute"]
    Offload --> Recompute["验证 selective/full、uniform/block、SP、VPP"]
    Recompute --> Fusion["验证 activation / RoPE fusion 与 MLA"]
    Fusion --> Init["补齐 init_method 与 output_layer_init_method"]
    Init --> Runtime["验证 flash decode、variable seq、CP 类型/长度"]
    Runtime --> Ready["可供 spec 与模型构造使用"]
```

关键约束可按失败域归纳：

| 失败域 | 代表性条件 |
|---|---|
| TP 形状 | `N_h` 或 `N_g` 不能被 `T` 整除 |
| 精度 | `fp16 && bf16`；`flash_decode && fp8` |
| EP/MoE | `E>1` 却未设置 expert 数；expert 数小于等于 0；不兼容的 dispatcher/capacity/balancing 组合 |
| offload | offload 层数越界；同时启用 PP 或 activation recompute |
| recompute | 非法粒度/方法；full 缺少层数；selective 却设置层数；distributed saved activation 与 SP 冲突 |
| fusion | 不支持的 activation；fused RoPE 与 interleaved RoPE；MLA 与 interleaved RoPE |
| 外部能力 | fused RoPE 不可用；MoE FP8 或 grouped GEMM 的 TE 版本过低 |
| variable sequence | `allgather` / `alltoall_seq` dispatcher 与 variable sequence 冲突 |
| CP | 逐层列表长度不等于 `L`，或既不是字符串也不是列表 |

贡献新字段时应把“能在构造前确定”的错误放入 `__post_init__()`；依赖实际 process group、设备能力或动态 shape 的检查应放在最近的 backend 构造/forward 边界，并给出 rank、shape 和配置值。

### 4.5 `MLATransformerConfig`

`MLATransformerConfig` 默认启用 `multi_latent_attention=True`，并把 norm 默认改为 `RMSNorm`。其低秩和 head 维参数是：

| 字段 | 默认值 | 含义 |
|---|---:|---|
| `q_lora_rank` | `512` | Q 的低秩表示宽度 |
| `kv_lora_rank` | `512` | K/V 共享低秩表示宽度 |
| `qk_head_dim` | `128` | Q/K 的非位置部分 head dimension |
| `qk_pos_emb_head_dim` | `64` | Q/K 的 RoPE 部分 head dimension |
| `v_head_dim` | `128` | V head dimension |
| `rotary_base` | `10000` | RoPE base |
| `rotary_scaling_factor` | `40` | 长上下文缩放系数 |
| `max_position_embeddings` | `163840` | 原模型最大位置长度 |
| `beta_fast` / `beta_slow` | `32` / `1` | YaRN 频率修正参数 |
| `mscale` / `mscale_all_dim` | `0.707` / `0.707` | YaRN attention magnitude scaling |

MLA 中：

```text
Q/K 总 head dimension = qk_head_dim + qk_pos_emb_head_dim
V head dimension       = v_head_dim
```

这不再满足普通 attention 默认假设“Q/K/V head dimension 都等于 `kv_channels`”。因此只设置 `multi_latent_attention=True` 而仍注入普通 `SelfAttention` spec 不足以得到 MLA；模型必须同时选择消费这些字段的 MLA attention 实现。`rotary_interleaved=True` 会被配置层拒绝。

## 5. `ModuleSpec` 与动态组合

### 5.1 数据模型

```python
ModuleSpec(
    module=SomeModule,  # 或 ("package.path", "SomeModule")，也可为 Python function
    params={...},       # spec 固有构造参数
    submodules=...,     # 传给目标构造器的嵌套插槽对象
)
```

三个字段分别解决不同问题：

- `module`：实现身份，可以是已 import 的 class/function，或 `(base_path, name)` 动态 import 元组；
- `params`：模型 spec 固化的参数，例如 attention 类型、mask 类型、是否 skip bias add；
- `submodules`：目标类的嵌套组合，常是 `TransformerLayerSubmodules`、`SelfAttentionSubmodules`、`MLPSubmodules` 等 dataclass。

`ModuleSpec` 只描述构造，不保存已初始化 `nn.Module`，也不拥有 runtime state。

### 5.2 解析与构造流程

```mermaid
flowchart TD
    Input["spec_or_module"] --> Fn{"直接是 Python FunctionType?"}
    Fn -->|是| ReturnFn["原样返回函数"]
    Fn -->|否| SpecFn{"ModuleSpec.module 是函数?"}
    SpecFn -->|是| ReturnFn
    SpecFn -->|否| Direct{"直接是 class，或 spec.module 是 class?"}
    Direct -->|是| Class["取得 module class"]
    Direct -->|否| Import["import_module((base_path, name))"]
    Import --> ImportedFn{"导入结果是函数?"}
    ImportedFn -->|是| ReturnFn
    ImportedFn -->|否| Class
    Class --> Subs{"spec.submodules 非 None?"}
    Subs -->|是| Inject["kwargs['submodules'] = spec.submodules"]
    Subs -->|否| Call
    Inject --> Call["module(*args, **spec.params, **kwargs)"]
    Call --> Instance["返回实例；异常追加 module 名称"]
```

`get_module()` 只执行上图“取得类/函数”的部分，不实例化。它的 `additional_kwargs` 参数在 v0.10 实现中未使用，不应依赖它做注入。

### 5.3 构造期关键调用关系

```mermaid
sequenceDiagram
    participant Model as GPT/模型 spec 提供者
    participant Block as TransformerBlock
    participant Builder as build_module
    participant Layer as TransformerLayer
    participant Child as Norm/Attention/MLP/BDA

    Model->>Block: TransformerConfig + layer ModuleSpec
    Block->>Block: _get_block_submodules / 计算本 PP rank 层数
    loop 每个 stage-local layer
        Block->>Builder: build_module(layer_spec, config, layer_number)
        Builder->>Layer: __init__(config, submodules, layer_number, ...)
        Layer->>Builder: build_module(input_layernorm, config, H, eps)
        Builder-->>Layer: norm instance
        Layer->>Builder: build_module(self_attention, config, layer_number)
        Builder-->>Layer: attention instance
        Layer->>Builder: build_module(BDA spec)
        Builder-->>Layer: callable / function factory
        Layer->>Builder: build_module(MLP或MoE spec, config)
        Builder-->>Layer: FFN instance
        Layer-->>Block: assembled layer
    end
```

`TransformerBlock` 接到一个 `BaseTransformerLayer` 的 spec 时，会把同一个 spec 引用 fan-out 为当前 stage 需要的层数；每次 `build_module()` 都创建独立 module 实例和参数，不意味着 layer 间共享权重。

### 5.4 参数合并语义

最终调用形式是：

```python
module(*args, **spec.params, **kwargs)
```

这里不存在“调用点 kwargs 覆盖 `spec.params`”的优先级。两个字典出现同名 key 时，Python 会报重复 keyword 的 `TypeError`。因此：

- 放在 `params` 中的值应是 spec 固有且不会由构造点再次提供的参数；
- `config`、`layer_number`、`hidden_size`、`eps` 等由调用点掌握的上下文通常放在 `kwargs`；
- `submodules` 由 `build_module()` 写入 `kwargs`，不要同时再放进 `params`；
- 新 backend 要与现有调用点构造签名兼容，或通过薄 adapter 吸收差异。

示例：

```python
layer_spec = ModuleSpec(
    module=TransformerLayer,
    submodules=TransformerLayerSubmodules(
        input_layernorm=WrappedTorchNorm,
        self_attention=ModuleSpec(
            module=SelfAttention,
            params={"attn_mask_type": AttnMaskType.causal},
            submodules=SelfAttentionSubmodules(...),
        ),
        self_attn_bda=IdentityFuncOp,
        # 其他插槽省略
    ),
)

layer = build_module(
    layer_spec,
    config=config,
    layer_number=1,
)
```

上例用于说明组合方式，不是完整可运行 GPT spec。完整模型装配见 [GPT 语言模型](gpt_language_model.md)。

## 6. `MegatronModule`：基础生命周期与 checkpoint

### 6.1 基类契约

`MegatronModule` 只在 `torch.nn.Module` 上增加少量 MCore 约定：

```text
__init__(config)             -> 保存统一 TransformerConfig
state_dict_for_save_checkpoint() -> 默认转发 state_dict()
sharded_state_dict()         -> 把本模块和子模块递归转换为 ShardedStateDict
set_is_first_microbatch()    -> 通知支持该属性的 TE 子模块刷新 FP8 参数缓存
```

它不会自动实现 `set_input_tensor()`；需要接收 PP activation 的 block/model 应自行实现。也不会注册 process group 或启动通信。

### 6.2 Sharded state dict 数据流

```mermaid
flowchart TD
    Call["root.sharded_state_dict(prefix, sharded_offsets, metadata)"]
    Own["_save_to_state_dict<br/>只取当前模块直接参数/缓冲区"]
    Wrap["make_sharded_tensors_for_checkpoint<br/>附加 prefix 与已有 PP offsets"]
    Children["遍历 named_children()"]
    Recurse["sharded_state_dict_default(child, child_prefix, offsets, metadata)"]
    Merge["合并为 ShardedStateDict"]
    Save["上层 distributed checkpoint strategy 消费"]

    Call --> Own --> Wrap --> Merge
    Call --> Children --> Recurse --> Merge --> Save
```

`sharded_offsets` 表示上层已经施加的切分，例如 PP 导致的全局 layer offset。基类不会推断 TP/EP 切分轴；具有特殊 shard 布局的子类必须覆盖 `sharded_state_dict()`。默认实现的递归使用 `sharded_state_dict_default()`，因而子模块若提供专用实现会被优先调用。

`state_dict_for_save_checkpoint()` 是兼容入口；新分布式 checkpoint 路径应优先保持 `sharded_state_dict()` 的全局 key、offset 和 replica 语义稳定。

### 6.3 FP8 首微批标记

第一次调用 `set_is_first_microbatch()` 时，基类遍历 `self.modules()`，缓存所有具有 `is_first_microbatch` 属性的子模块；后续只遍历缓存列表。仅当 `config.fp8 is not None` 时生效。

```text
iteration 开始
  -> schedule/model 调用 set_is_first_microbatch()
  -> TE linear.is_first_microbatch = True
  -> 首微批 forward 更新/使用 FP8 参数缓存
  -> 后续微批由 TE 模块维护自身标记
```

运行时新挂载的 TE 子模块不会自动进入已经建立的缓存。若确需动态替换子模块，应删除 `modules_with_is_first_microbatch` 让下次调用重新扫描，或在替换逻辑中显式维护缓存；常规训练应在第一次 forward 前完成模型装配。

## 7. `Float16Module`：流水线精度边界

### 7.1 构造与 forward

构造时 wrapper 会对整个内部 module 调用 `.half()` 或 `.bfloat16()`，并保存对应输入转换函数。forward 调用 `parallel_state.is_pipeline_first_stage()` / `is_pipeline_last_stage()` 的默认语义：除了物理 PP rank，还会在启用 VPP 时检查当前 virtual rank。

```mermaid
sequenceDiagram
    participant Data as 数据迭代器 / FP32 输入
    participant P0 as PP first stage
    participant P1 as PP middle stage(s)
    participant PN as PP last stage
    participant Loss as loss / metrics

    Data->>P0: FP32 positional inputs
    Note over P0: fp32_to_float16()<br/>[S,B,H] shape 不变
    P0->>P0: wrapped module forward (FP16/BF16)
    P0-->>P1: P2P activation，低精度<br/>通信由外部 schedule 发起
    Note over P1: 不重复 cast
    P1->>P1: wrapped module forward
    P1-->>PN: P2P activation，低精度
    PN->>PN: wrapped module forward
    Note over PN: float16_to_fp32()<br/>shape 不变
    PN-->>Loss: FP32 outputs
```

当 `P=1` 且未启用 VPP 时，同一个调用点同时是 first 和 last stage，因此输入先降精度、模型执行、输出再升回 FP32。启用 VPP 时，输入转换发生在第一个 virtual chunk，输出转换发生在最后一个 virtual chunk。

### 7.2 转换范围

转换 helper：

- 递归遍历 tuple/list，并保留 tuple/list 容器类型；
- 识别 `Parameter` / `Variable` 时使用其 `.data` 做类型判断；
- 只转换具体 FP32/FP16/BF16 tensor 类型；整数、布尔 tensor 和其他对象保持不变；
- 不递归字典；
- `Float16Module.forward()` 只把 `*inputs` 交给转换 helper，`**kwargs` 不会转换。

因此需要转换的浮点输入应通过位置参数传入，或由调用方保证 keyword tensor 已经是模型 dtype。不要把这个 wrapper 当作任意嵌套 pytree 的通用 cast 工具。

### 7.3 Checkpoint 与 PP 输入代理

`set_input_tensor()` 直接转发给内部 module，允许 schedule 把 `recv` 得到的 activation 写入真实模型。`state_dict()`、`state_dict_for_save_checkpoint()`、`sharded_state_dict()` 和 `load_state_dict()` 也全部转发，从而避免 wrapper 额外引入 `module.` checkpoint key 层级。

## 8. 枚举、占位实现与纯 PyTorch Norm

### 8.1 `AttnType` 与 `AttnMaskType`

| 枚举 | 值 | 使用语义 |
|---|---|---|
| `AttnType.self_attn` | `1` | Q/K/V 来自同一 hidden state |
| `AttnType.cross_attn` | `2` | Q 来自 decoder hidden state，K/V 来自 context |
| `AttnMaskType.padding` | `1` | 屏蔽 padding token；mask 常可广播到 `[B, N_h/T, S_q, S_k]` |
| `AttnMaskType.causal` | `2` | 自回归上三角屏蔽 |
| `AttnMaskType.no_mask` | `3` | 不传逻辑 mask；仅 TE 路径使用 |
| `AttnMaskType.padding_causal` | `4` | padding + causal；用于 THD/packed attention |
| `AttnMaskType.arbitrary` | `5` | 用户提供任意 mask 语义 |

枚举描述语义，不创建 mask，也不保证具体 shape。普通 attention mask 常为 `[B,1,S_q,S_k]` 或可广播等价形状；THD packed attention 主要通过 `cu_seqlens_q/kv` 描述序列边界，详见 [模型执行参数](model_execution_parameters.md) 和 [Transformer Engine 集成](transformer_engine_integration.md)。

不要把 `transformer/enums.py` 的值与 legacy 同名枚举混用；它们是不同 Python 类型，即使成员名称相同也不保证比较相等。

### 8.2 `IdentityOp`

```text
IdentityOp.forward(x, *args, **kwargs) -> x
```

输出与输入是同一对象，shape、dtype、device 和 autograd 关系不变；额外参数被忽略。它适合替代“module 接收 tensor 并返回 tensor”的可选插槽。

### 8.3 `IdentityFuncOp`

```text
factory = IdentityFuncOp()
fn = factory(*runtime_options)  # 返回绑定的 IdentityOp.forward
y = fn(x, *extra)               # y is x
```

它模拟 BDA 的两阶段协议：先根据 `training`、fusion 开关等运行时条件取得函数，再对 `(output_with_bias, residual, dropout)` 调用。若把 `IdentityFuncOp(...args)` 的返回值直接当 tensor 使用，得到的其实是 bound method。

### 8.4 `WrappedTorchNorm`

`WrappedTorchNorm.__new__()` 不返回 wrapper 自身，而是直接返回：

```text
config.normalization == "LayerNorm" -> torch.nn.LayerNorm([H], eps)
config.normalization == "RMSNorm"   -> torch.nn.RMSNorm([H], eps)
```

输入输出 shape 均为 `[..., H]`，常见是 `[S_c,B,H] -> [S_c,B,H]`。RMSNorm 要求 PyTorch `>= 2.4.0a0`。纯 PyTorch 路径明确拒绝：

- `layernorm_zero_centered_gamma=True`；
- `persist_layer_norm=True`；
- `sequence_parallel=True`；
- `memory_efficient_layer_norm=True`。

传给 `__new__()` 的 `normalization`、`persist_layer_norm`、`zero_centered_gamma` 形参在 v0.10 中并不决定行为；实现读取的是 `config.*`。此外，因为实际返回对象是 PyTorch norm，`isinstance(obj, WrappedTorchNorm)` 为假；调用方应依赖 module 协议而不是 wrapper 类型身份。需要 SP、zero-centered gamma 或 fused kernel 时应选择 TE/Apex norm，见 [Transformer Engine 集成](transformer_engine_integration.md) 与 [融合 Transformer 操作](fused_transformer_operations.md)。

## 9. 进程组、通信原语与配置消费

### 9.1 本模块是否直接通信

本模块的直接通信调用数是 **0**。它与并行运行时的直接交互只有：

- `Float16Module.forward()` 查询 `parallel_state.is_pipeline_first_stage()` / `is_pipeline_last_stage()`；
- 配置字段被下游模块读取，以选择 process group 和 collective；
- `sharded_offsets` 把 PP 等上层切分元数据传给 checkpoint 表达。

process group 的创建、rank 坐标与生命周期见 [并行运行时配置](parallel_runtime_configuration.md)。

### 9.2 配置到数据面通信的映射

| 并行域 | 典型 process group | 本模块中的控制字段/边界 | 下游通信原语 | 执行模块 |
|---|---|---|---|---|
| TP | tensor model parallel group | `tensor_model_parallel_size`、`sequence_parallel`、TP overlap 字段 | `all_reduce`、`all_gather`、`reduce_scatter`、部分 `all_to_all` mapping | [张量并行原语](tensor_parallel_primitives.md) / [TE 集成](transformer_engine_integration.md) |
| SP | 同一 TP group | `sequence_parallel` | 沿 sequence 维 `all_gather` / `reduce_scatter` | TP linear 与 autograd mapping |
| PP | pipeline model parallel group / 相邻 rank | `pipeline_model_parallel_size`、首末 layer 数、`Float16Module` dtype 边界 | `send/recv`、`isend/irecv`、`batch_isend_irecv` 或 ring exchange | pipeline schedule；时序见 [微批调度](microbatch_scheduling.md) |
| CP | context parallel group，可能含分层子组 | `context_parallel_size`、`cp_comm_type` | ring P2P、`all_gather`、`all_to_all` 或分层组合 | attention backend / [TE 集成](transformer_engine_integration.md) |
| EP | expert model parallel group | `expert_model_parallel_size`、dispatcher/capacity 字段 | token `all_gather` / `all_to_all` | [MoE Token Dispatch](mixture_of_experts_token_dispatch.md) |
| expert TP | expert tensor parallel group | `expert_tensor_parallel_size`、`alltoall_seq` 约束 | expert linear 的 `all_gather` / `reduce_scatter` / reduction | [MoE 专家计算](mixture_of_experts_expert_compute.md) |
| DP | data parallel / data-modulo-expert group | 父配置同步 hooks；本子类主要被动继承 | gradient `all_reduce` 或 `reduce_scatter`，parameter `all_gather` | [分布式数据并行](distributed_data_parallel.md) |
| FP8 amax | TP、TP+CP 或更大 amax reduction group | `fp8*`、`tp_only_amax_red` | amax `all_reduce(MAX)` | [TE 集成](transformer_engine_integration.md) |

“配置中出现某种通信类型”不表示构造 `TransformerConfig` 时会执行 collective。所有 rank 必须先对 topology 和字段值达成一致，再进入会发起 collective 的模块；否则最坏结果不是 Python 异常，而是不同 rank 走入不同 collective 导致 hang。

## 10. 组件交互与运行时数据流

### 10.1 构造期与执行期分离

```mermaid
flowchart LR
    subgraph Construction["构造期：Python 控制面"]
        Cfg["TransformerConfig.__post_init__"] --> Valid["默认值 + 约束已确定"]
        Valid --> Spec["模型生成 ModuleSpec 树"]
        Spec --> Build["build_module 递归实例化"]
        Build --> Graph["stage-local nn.Module 图"]
    end

    subgraph Runtime["执行期：tensor 数据面"]
        MB["microbatch"] --> CastIn["first PP stage 可选 cast"]
        CastIn --> Block["TransformerBlock / layers"]
        Block --> Local["norm · attention · MLP"]
        Local --> Comm["backend 内 TP/SP/CP/EP collective"]
        Comm --> CastOut["last PP stage 转 FP32"]
        CastOut --> Loss["loss / metrics"]
    end

    Graph --> Block
```

构造期可以动态 import 和选择类型；执行期不再读取 `ModuleSpec` 来做每 token 分派，而是调用已经构造好的子模块。不要在 forward 热路径重复 `build_module()`。

### 10.2 Pipeline microbatch 时序

本模块不决定 GPipe、1F1B 或 interleaved 1F1B 的调度顺序，但它必须与这些顺序保持以下接口：

```mermaid
sequenceDiagram
    participant Sch as Pipeline schedule
    participant M0 as Model chunk / stage 0
    participant M1 as Model chunk / stage 1
    participant DDP as DDP / optimizer hooks

    Note over Sch,M1: warmup：先填充 pipeline
    Sch->>M0: set_is_first_microbatch() then FWD mb0
    M0-->>M1: send activation mb0 (low precision)
    Sch->>M0: FWD mb1
    M0-->>M1: send activation mb1

    Note over Sch,M1: steady 1F1B：forward/backward 交替
    Sch->>M1: FWD mb0
    M1-->>Sch: FP32 final output / loss
    Sch->>M1: BWD mb0
    M1-->>M0: send activation grad mb0
    Sch->>M0: BWD mb0
    Note over DDP: 非最终微批通常 no_sync<br/>bucket 同步由外部 hook 控制

    Note over Sch,M1: cooldown：排空剩余 backward
    Sch->>M1: BWD remaining microbatches
    M1-->>M0: remaining activation grads
    Sch->>DDP: finalize_model_grads / optimizer step
```

关键时序点：

- `set_is_first_microbatch()` 是 iteration/模型 chunk 级通知，不应对每个 microbatch 都无条件调用；
- `Float16Module` 使用 `parallel_state` 的默认逻辑 first/last 判定：物理 PP rank 与当前 virtual pipeline rank 都参与边界 cast 判断；
- 每个微批 shape 通常是 `[S_c,B,H]`，其中 `B` 是 micro-batch size；global batch 由 microbatch 数、DP world size 和可能的 ramp-up 策略共同形成，详见 [微批调度](microbatch_scheduling.md)；
- PP P2P 的 dtype 必须与 `pipeline_dtype` 和 wrapped model 输出一致；本 wrapper 不在 `send/recv` 前协商 dtype 或 shape；
- variable sequence 会使不同微批的 `S` 变化，shape 交换和 buffer 分配由 schedule 负责。

## 11. 易错点

### 11.1 配置

1. **把 schema 默认值当作可运行配置**：`L/H/N_h=0` 只是 dataclass 默认；必须由模型提供有效正值。
2. **只检查 head 对 TP 的整除**：配置检查 `N_h % T` 和 `N_g % T`，但不会替模型检查所有维度关系，尤其是 `H % N_h`。
3. **不同 rank 配置不一致**：Python 构造可能都成功，但下游 collective 分支不同会 hang。配置生成应是确定性的并在通信前完成。
4. **误解 `normalization` 注解**：v0.10 运行时要求字符串，不是布尔值。
5. **把 `cp_comm_type` 列表当作 stage-local 列表**：长度契约是全局 `num_layers`；还要验证全局 layer 编号到列表索引的映射，尤其是非均匀 PP 与 VPP。
6. **只开 feature flag 不换实现**：例如 `multi_latent_attention=True`、FP8 attention 或 CP 通信都需要相应 backend/spec 消费字段。
7. **把废弃字段当作有效优化**：如 `fp8_interval` 仍存在但已被新 TE 忽略。

### 11.2 `ModuleSpec`

1. **重复 keyword**：`spec.params` 与调用点 `kwargs` 同名会报错，不会覆盖。
2. **传已初始化 `nn.Module`**：v0.10 的 `build_module()` 没有把 module instance 作为合法快捷路径；应传 class/spec，或明确扩展 builder 并补齐 checkpoint/参数注册测试。
3. **任意 callable 不等于函数**：只对 `types.FunctionType` 特判；`functools.partial`、带 `__call__` 的对象不会走函数原样返回路径。
4. **动态 import 失败后错误延迟**：`import_module()` 捕获 `ImportError`、打印信息并返回 `None`，后续实例化可能产生二次异常。生产 spec 更适合直接使用已 import class，或在构造测试中显式断言解析结果。
5. **假设 `additional_kwargs` 有效**：`get_module()` 的该参数当前未使用。
6. **修改构造签名只测试一种 backend**：同一插槽可能由本地 MCore、TE、MoE 和 Identity 实现共同占用。

### 11.3 基类、精度与占位模块

1. **keyword tensor 未 cast**：`Float16Module` 只转换位置参数。
2. **字典嵌套未 cast**：helper 只递归 tuple/list。
3. **把低精度 wrapper 当作完整 mixed-precision 系统**：它不负责 loss scaling、FP32 master params、autocast 或 optimizer state。
4. **错误判断 norm 类型**：`WrappedTorchNorm` 返回真实 PyTorch module，不能用 `isinstance(obj, WrappedTorchNorm)`。
5. **在 SP 下使用 `WrappedTorchNorm`**：会在构造时 assert；应选择支持 SP 的实现。
6. **把 `IdentityFuncOp` 当 `IdentityOp` 调用**：前者第一次 forward 返回函数，第二次才接收 tensor。
7. **动态增删 TE 子模块后沿用 FP8 缓存列表**：`modules_with_is_first_microbatch` 只在首次调用时扫描。
8. **自定义 shard 未覆盖默认实现**：若参数沿 TP/EP 或自定义轴切分，默认 `MegatronModule.sharded_state_dict()` 不知道该轴语义。

## 12. 贡献与扩展指南

### 12.1 新增配置字段

- 明确字段属于父级并行策略、Transformer 结构，还是某一 backend 私有能力；只在多个消费者共享时提升到 `TransformerConfig`。
- 给出类型、默认值、单位、合法集合、与其他字段的互斥/依赖关系。
- 在 `__post_init__()` 中先归一化默认值，再做跨字段验证；错误消息包含字段名和实际值。
- 若字段改变 tensor shape，文档和测试必须写明 global/local shape、切分轴和整除条件。
- 若字段改变 collective，写明 process group、通信原语、forward/backward 对称性和是否异步/可重叠。
- 对外部库功能做版本门控，不要仅依赖 import 成功。
- 检查 dataclass 继承顺序，确保父类归一化在子类校验之前完成。

### 12.2 新增可替换子模块

- 优先提供与现有插槽相同的构造签名；差异较大时增加 adapter，不要把 backend 判断散落到 `TransformerLayer.forward()`。
- 明确 forward 输入/输出 shape、dtype、是否返回 `(output, bias)`、是否返回函数工厂。
- 若需要嵌套实现，定义相应 `*Submodules` dataclass 并通过 `ModuleSpec.submodules` 注入。
- 不在模块构造器里私自创建 TP/CP/EP process group；消费 `parallel_state` 已有 group。
- 为 checkpoint 提供稳定 global key 和切分轴；必要时覆盖 `sharded_state_dict()`。
- 函数型插槽使用真正的 Python function，或扩展 builder 对 callable 的契约并测试序列化/trace 行为。

### 12.3 最小验证矩阵

| 维度 | 至少覆盖 |
|---|---|
| 精度 | FP32 基线；FP16；BF16；使用 TE 时增加 FP8 首/后续微批 |
| TP/SP | `T=1`；`T>1, SP=False`；`T>1, SP=True` |
| PP | `P=1`；`P>1` 的 first/middle/last dtype；有 VPP 时检查 layer offset |
| Attention | MHA；GQA；causal/padding；若支持则 THD packed/CP |
| FFN | dense GELU；gated SiLU；若相关则 MoE dispatcher/backend |
| recompute | None；selective；full-uniform 或 full-block |
| norm | LayerNorm；RMSNorm；pure Torch 与 TE/Apex 能力不匹配时的早失败 |
| spec | 直接 class；`ModuleSpec` class；动态 import；function；重复 keyword 错误路径 |
| checkpoint | 普通 state dict；sharded state dict；PP offset；自定义 TP/EP shard round trip |

多 rank 测试应为 collective 设置超时，并在断言中输出 global rank、TP/PP/CP/EP 坐标、local shape 与 dtype，以便区分配置错误和通信 hang。

## 13. 关键调用关系速查

```text
训练/模型入口
  -> TransformerConfig(...)
     -> ModelParallelConfig.__post_init__()
     -> TransformerConfig.__post_init__()
  -> 模型生成 ModuleSpec 树
  -> TransformerBlock(config, spec)
     -> _get_block_submodules()
     -> build_module(layer_spec, config, layer_number)
        -> TransformerLayer.__init__()
           -> build_module(norm spec)
           -> build_module(attention spec)
           -> build_module(BDA function spec)
           -> build_module(MLP/MoE spec)

pipeline schedule
  -> Float16Module.set_input_tensor() -> wrapped model
  -> MegatronModule.set_is_first_microbatch() -> TE 子模块 FP8 cache 标记
  -> Float16Module.forward()
     -> first PP stage: fp32_to_float16(*inputs)
     -> wrapped model -> TransformerBlock -> TransformerLayer(s)
     -> last PP stage: float16_to_fp32(outputs)

checkpoint 入口
  -> Float16Module.sharded_state_dict() -> wrapped model
  -> MegatronModule.sharded_state_dict()
     -> 当前模块参数转 ShardedTensor
     -> sharded_state_dict_default() 递归子模块
```

## 14. 相关文档

- [Transformer Core 总览](transformer_core.md)：完整 Layer/Block、Attention/MLP 数据流、重算与推理路径。
- [并行运行时配置](parallel_runtime_configuration.md)：`ModelParallelConfig`、rank 坐标、process group 与 PP/TP/CP/EP 基础约束。
- [张量并行原语](tensor_parallel_primitives.md)：TP/SP linear、autograd mapping、collective 与局部张量形状。
- [Transformer Engine 集成](transformer_engine_integration.md)：TE norm/linear/attention、FP8、CP、RNG 与版本适配。
- [模型执行参数](model_execution_parameters.md)：KV cache 与 `PackedSeqParams` 的 THD 元数据。
- [微批调度](microbatch_scheduling.md)：global batch、microbatch 数与 ramp-up；pipeline schedule 对这些值的消费边界。
- [GPT 语言模型](gpt_language_model.md)：从模型外壳生成并消费 Transformer spec 的实例。
- [Mixture of Experts](mixture_of_experts.md)、[MoE Routing](mixture_of_experts_routing.md)、[MoE Token Dispatch](mixture_of_experts_token_dispatch.md)、[MoE 专家计算](mixture_of_experts_expert_compute.md)：MoE 配置对应的数据面实现。
- [融合 Transformer 操作](fused_transformer_operations.md)：bias-activation、softmax、norm 等本地融合实现。
- [分布式数据并行](distributed_data_parallel.md)：梯度 bucket、all-reduce/reduce-scatter 与 overlap。
