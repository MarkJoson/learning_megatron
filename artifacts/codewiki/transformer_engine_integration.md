# Transformer Engine 集成（Megatron Core v0.10）

`transformer_engine_integration` 是 Megatron Core（MCore）与 NVIDIA Transformer Engine（TE）之间的适配层。它不重新实现 Transformer，而是把 TE 的 fused norm、tensor-parallel linear、fused attention、GroupedLinear、FP8 recipe、CUDA RNG tracker、activation checkpoint 与 CPU offload API，转换成 MCore `ModuleSpec`、并行状态、张量布局和分布式 checkpoint 所要求的统一契约。

本文以源码标签 **`core_v0.10.0`** 为基线，只讨论 `megatron/core/extensions/transformer_engine.py` 及其在 `megatron/core` 中的主线调用关系；不引用或混入 `megatron/legacy`。文中的“版本”若无特别说明，指运行时安装的 Transformer Engine 版本，而不是 MCore 版本。

## 1. 设计动机与模块边界

MCore 已经有原生 `ColumnParallelLinear`、`RowParallelLinear`、`DotProductAttention`、RNG tracker 和 activation checkpoint。仍然需要本模块，原因不是 API 名称不同这么简单，而是 TE 与 MCore 在以下系统契约上存在差异：

1. **装配方式不同**：MCore 通过 `ModuleSpec` 注入实现，并要求 local 与 TE 后端具有相同构造签名和 `(output, bias)` 返回协议。
2. **并行状态所有权不同**：TP、CP、EP、expert-TP 和 expert-DP group 由 MCore `parallel_state` 创建；TE 只能消费这些 group，不能另建一套 rank 拓扑。
3. **张量布局不同**：MCore 主路径使用 `sbhd`，fused RoPE 可切到 `bshd`，packed sequence 使用 `thd`；TE 版本之间支持的元数据字段也不同。
4. **通信职责会切换**：普通 dense linear 让 TE 执行 TP collective；expert linear 在 EP 或 expert-TP 生效时关闭 TE 内建并行通信，由 MoE dispatcher 显式完成布局交换。
5. **FP8 是跨层状态**：recipe、amax reduction group、RNG、权重转置缓存、activation recompute 和 checkpoint `_extra_state` 必须在微批与流水线时序中保持一致。
6. **TE API 持续演进**：同一个 MCore v0.10 适配文件兼容多个 TE 版本，构造参数、mask 传递、CP 通信、GroupedLinear 和 CPU offload 签名都存在版本分支。

因此，本模块的核心职责可以概括为：

```text
MCore 逻辑契约
  + MCore ProcessGroup / rank 坐标
  + MCore 张量与 checkpoint 布局
  + 运行时 TE 版本能力
              |
              v
      可被 ModuleSpec 替换的 TE 模块
```

本模块负责 TE 适配，但不负责：

- 创建 TP/CP/EP/DP/PP 进程组；参见 [并行运行时配置](parallel_runtime_configuration.md)。
- 编排 pipeline `send`/`recv`、warmup、1F1B 或 cooldown；参见 [微批调度](microbatch_scheduling.md)。
- 实现 MoE 路由和 token permutation；参见 [Mixture of Experts](mixture_of_experts.md) 与 [MoE Token Dispatch](mixture_of_experts_token_dispatch.md)。
- 实现 MCore 本地 TP 算子；参见 [张量并行原语](tensor_parallel_primitives.md)。
- 实现非 TE 的 Apex/JIT fusion；参见 [融合 Transformer 操作](fused_transformer_operations.md)。

## 2. 系统位置与总体架构

```mermaid
flowchart TB
    CFG["ModelParallelConfig / TransformerConfig<br/>精度、TP/SP/CP/EP、overlap、FP8"]
    STATE["parallel_state<br/>TP / CP / ETP / EP / EDP / amax groups"]
    SPEC["ModuleSpec<br/>选择 local 或 TE 后端"]
    PARAMS["PackedSeqParams<br/>THD 元数据"]

    ADAPTER["extensions/transformer_engine.py<br/>MCore ↔ TE 适配层"]
    NORM["TENorm"]
    LINEAR["TELinear 家族<br/>Column / Row / LayerNormLinear"]
    ATTN["TEDotProductAttention"]
    GROUPED["TEGroupedLinear 家族"]
    RUNTIME["TEDelayedScaling / TE RNG<br/>checkpoint / CPU offload / fused RoPE"]

    TE["Transformer Engine<br/>CUDA kernels、UserBuffer、FP8 runtime"]
    TRANS["TransformerLayer / TransformerBlock"]
    MOE["MoELayer / TEGroupedMLP"]
    PIPE["Pipeline schedules<br/>微批与重算"]
    CKPT["Distributed checkpointing"]

    CFG --> ADAPTER
    STATE --> ADAPTER
    PARAMS --> ADAPTER
    SPEC --> NORM
    SPEC --> LINEAR
    SPEC --> ATTN
    SPEC --> GROUPED
    ADAPTER --> TE
    NORM --> TRANS
    LINEAR --> TRANS
    ATTN --> TRANS
    GROUPED --> MOE
    RUNTIME --> TRANS
    PIPE --> TRANS
    LINEAR --> CKPT
    GROUPED --> CKPT
```

依赖方向必须保持单向：`parallel_state` 先初始化并行域，模型 spec 再构造 TE wrapper；wrapper 可以在 group 尚未初始化时把 `None` 传给 TE，但之后必须由集成方设置相应 group。不要让本文件反向创建或重排 MCore 的 rank topology。

## 3. 入口符号与建议阅读顺序

### 3.1 入口符号

| 类别 | 入口符号 | MCore 侧职责 |
|---|---|---|
| 公共 helper | `_get_extra_te_kwargs()`、`condition_init_method()` | 统一 `params_dtype`、device 与“是否执行初始化”语义 |
| Norm | `TENorm` | 根据 `config.normalization` 构造 TE `LayerNorm` 或 `RMSNorm` |
| Linear 基类 | `TELinear` | 统一 TE `Linear` 的 TP group、bias 返回、expert 通信、RNG、overlap 和微批缓存语义 |
| Dense TP linear | `TEColumnParallelLinear`、`TERowParallelLinear` | 对齐 MCore column/row-parallel 构造协议和 checkpoint 切分轴 |
| Fused norm+linear | `TELayerNormColumnParallelLinear` | 把 LayerNorm/RMSNorm 与 column-parallel projection 合成一个 TE 模块 |
| Attention | `TEDotProductAttention` | 对齐 `sbhd`/`bshd`/`thd`、GQA、CP、mask、attention bias 与 sliding window |
| Grouped expert linear | `TEGroupedLinear`、`TEColumnParallelGroupedLinear`、`TERowParallelGroupedLinear` | 执行多个 expert GEMM，并转换 FP8 `_extra_state` 的 checkpoint 布局 |
| FP8 recipe | `TEDelayedScaling` | 从 MCore config 构造 TE delayed-scaling recipe |
| RNG | `TECudaRNGStatesTracker` | 让 TE tracker 与 MCore tracker API 可互换 |
| Recompute | `te_checkpoint()` | 适配 TE 1.5 前后的 checkpoint 参数顺序 |
| 可选扩展 | `SplitAlongDim`、`get_cpu_offload_context()`、`fused_apply_rotary_pos_emb()`、`fused_apply_rotary_pos_emb_thd()`、`Fp8Padding`、`Fp8Unpadding` | 对可选 TE 能力做 import-time feature detection；不可用时为 `None` 或不导出 |

`TENorm` 值得特别注意：它通过 `__new__()` 直接返回 `te.pytorch.LayerNorm` 或 `te.pytorch.RMSNorm` 实例，本身不是包住另一个 module 的常规 `nn.Module` 容器。依赖具体类型的代码应检查实际返回对象或能力，不应假定 `isinstance(module, TENorm)` 为真。

### 3.2 关键调用关系

```text
GPT / T5 / BERT / ViT / Mamba 等 MCore layer spec
  -> ModuleSpec
     -> TransformerLayer
        -> SelfAttention
           -> TELayerNormColumnParallelLinear   # norm + QKV
           -> TEDotProductAttention             # QK^T / mask / softmax / dropout / PV
           -> TERowParallelLinear               # output projection
        -> MLP
           -> TELayerNormColumnParallelLinear   # norm + FC1
           -> TERowParallelLinear               # FC2

MoELayer
  -> TEGroupedMLP
     -> TEColumnParallelGroupedLinear
     -> activation
     -> TERowParallelGroupedLinear

TransformerBlock.forward
  -> TEDelayedScaling -> te.pytorch.fp8_autocast
  -> te_checkpoint                         # FP8 + full activation recompute
  -> get_cpu_offload_context               # 可选

pipeline_parallel.schedules.forward_step
  -> MegatronModule.set_is_first_microbatch
     -> 各 TE linear 的 is_first_microbatch = True
```

### 3.3 建议阅读顺序

1. 先读 [并行运行时配置](parallel_runtime_configuration.md)，明确 TP、CP、EP、expert-TP 和 amax group 的 rank 坐标。
2. 读 `extensions/transformer_engine.py::_get_extra_te_kwargs()`、`TENorm` 和 `TELinear`，理解适配层的公共约束。
3. 读 `TEColumnParallelLinear`、`TERowParallelLinear`，并与 [张量并行原语](tensor_parallel_primitives.md) 的原生 linear 对照。
4. 读 GPT `get_gpt_layer_with_transformer_engine_spec()`，观察 fused norm+linear 如何替代独立 norm 插槽。
5. 沿 `SelfAttention.forward()` 进入 `TEDotProductAttention.forward()`，再读 [模型执行参数](model_execution_parameters.md) 中的 `PackedSeqParams`。
6. 沿 `MoELayer -> TEGroupedMLP` 进入 grouped wrappers，并结合 [MoE 专家计算](mixture_of_experts_expert_compute.md) 理解 token 分段。
7. 最后读 `TransformerBlock.forward()`、`MegatronModule.set_is_first_microbatch()` 和 pipeline schedule，把 FP8、RNG、recompute、CPU offload 放回微批时序。

## 4. 统一记号、张量布局与进程组

### 4.1 记号

| 符号 | 含义 |
|---|---|
| `T` | 普通 tensor model parallel world size |
| `C` | context parallel world size |
| `E` | expert model parallel world size |
| `ET` | expert tensor parallel world size |
| `D` | data parallel world size |
| `S` | 完整上下文的 sequence length |
| `S_c` | 当前 CP rank 的 query 序列长度，通常为 `S/C` |
| `S_l` | 开启 SP 时 linear 输入的本地 token 长度，通常为 `S/(C*T)` |
| `B` | micro-batch size |
| `H` | `hidden_size` |
| `F` | dense 或 expert 的 `ffn_hidden_size` |
| `G` | GLU 宽度因子；gated 时为 2，否则为 1 |
| `N_h` | 全局 query attention head 数 |
| `N_g` | 全局 query group 数；MHA 时 `N_g=N_h`，GQA/MQA 时更小 |
| `D_qk`、`D_v` | 每个 Q/K head 与 V head 的 channel 数 |
| `N` | dispatcher 送到当前 rank 所有本地专家的 token 行数 |
| `E_l` | 当前 EP rank 的本地 expert 数，也就是 grouped linear 的 `num_gemms` |

Transformer hidden state 默认是 sequence-major：

```text
hidden_states : [S_c, B, H]        # SP 关闭
hidden_states : [S_l, B, H]        # SP 开启，S_l = S_c/T
linear weight : [H_out, H_in]      # PyTorch 存储约定
```

Attention 支持三种布局：

| `qkv_format` | Q 形状 | K/V 形状 | 场景 |
|---|---|---|---|
| `sbhd` | `[S_c,B,N_h/T,D_qk]` | `[S_c,B,N_g/T,D_qk 或 D_v]` | 默认 unpacked 路径 |
| `bshd` | `[B,S_c,N_h/T,D_qk]` | `[B,S_c,N_g/T,D_qk 或 D_v]` | fused RoPE 且 TE 版本满足条件；wrapper 内部转置 |
| `thd` | `[N_token,N_h/T,D_qk]` | `[N_token,N_g/T,D_qk 或 D_v]` | packed sequence；batch 维被压掉，序列边界由 `cu_seqlens_*` 描述 |

对 packed input，`N_token` 是 pack 中实际存储的 token 行数，不等于 `max_seqlen * batch`。`cu_seqlens_q/kv` 是长度为 `num_sequences+1` 的累计边界；可选 padded 版本把每条序列内部 padding 计入偏移。

上表用 self-attention 的 `S_c` 简写。cross-attention 中 Q 的第一维是 `S_q`，K/V 的第一维是 `S_kv`，两者不要求相等；输出始终保留 query 一侧的 token 轴。

### 4.2 进程组与通信所有权

| 进程组 | wrapper 获取方式 | 使用者 | 通信原语或用途 |
|---|---|---|---|
| 普通 TP | `get_tensor_model_parallel_group/rank/world_size()` | dense linear、DPA、checkpoint | linear 的 AG/RS/AR；attention head 分片；保存 activation 的 TP 分发 |
| CP | `get_context_parallel_group()` + global ranks | `TEDotProductAttention` | `p2p`、`all_gather`、`a2a` 或组合；由 TE attention kernel 编排 |
| 分层 CP | `get_hierarchical_context_parallel_groups()` | `cp_comm_type="a2a+p2p"` | 内层 A2A 与外层 P2P 的层次化通信 |
| expert-TP | `get_expert_tensor_parallel_group/rank/world_size()` | `is_expert=True` linear/grouped linear | 只决定权重分片；需要显式 expert 通信时 wrapper 不让 TE 发 collective |
| EP | `get_expert_model_parallel_rank/world_size()` | grouped checkpoint | 计算全局 expert 索引和 expert shard offset；token A2A 在 dispatcher 中 |
| expert-DP | `get_expert_data_parallel_rank()` | grouped checkpoint / DDP | 设置 expert shard 的 replica id；梯度归约见 [分布式数据并行](distributed_data_parallel.md) |
| FP8 amax | `get_amax_reduction_group(with_context_parallel=True, ...)` | `fp8_autocast` | TE 内部对 amax 做 reduction；默认覆盖 TP×DP×CP，`tp_only_amax_red=True` 时为 TP×CP |

该文件本身不调用 pipeline P2P，也不执行普通 DP 梯度 collective。`param.allreduce` 只是向 MCore DDP 声明参数应进入普通 DP 还是 expert-DP 归约域。

Linear 与 DPA 构造时使用 `check_initialized=False` 取 group，因此“先构造模型、后初始化并行状态”的流程可能把 `None` 传给 TE。采用这种延迟初始化时，集成方必须在 group 就绪后调用 TE 模块提供的 `set_tensor_parallel_group()`，DPA 还要设置 context-parallel group；否则 `T=1/C=1` 可能看似正常，多 rank 才会出现错误。world-size/rank 缓存也必须与最终 group 一致。

## 5. ModuleSpec 装配：为什么 fused 模块能透明替换

GPT TE spec 的 dense layer 典型装配如下：

```mermaid
flowchart LR
    X["hidden<br/>SP off [S_c,B,H]<br/>SP on [S_l,B,H]"]
    QKV["TELayerNormColumnParallelLinear<br/>Norm + QKV column linear"]
    Q["Q [S_c,B,N_h/T,D]"]
    K["K [S_c,B,N_g/T,D]"]
    V["V [S_c,B,N_g/T,D_v]"]
    DPA["TEDotProductAttention<br/>可选 CP 通信"]
    CTX["context [S_c,B,N_h/T,D_v]<br/>随后展平 local head 维"]
    PROJ["TERowParallelLinear<br/>output projection"]
    R1["residual + dropout"]
    FC1["TELayerNormColumnParallelLinear<br/>Norm + FC1"]
    ACT["activation<br/>[S_c,B,F/T]"]
    FC2["TERowParallelLinear"]
    Y["output<br/>SP off [S_c,B,H]<br/>SP on [S_l,B,H]"]

    X --> QKV
    QKV --> Q --> DPA
    QKV --> K --> DPA
    QKV --> V --> DPA
    DPA --> CTX --> PROJ --> R1 --> FC1 --> ACT --> FC2 --> Y
```

这里没有单独的 input LayerNorm 和 dense pre-MLP LayerNorm：它们分别融合进 QKV 与 FC1。MoE 路径不能使用 `TELayerNormColumnParallelLinear` 作为 expert linear，所以 TE GPT spec 在进入 MoE 前使用独立 `TENorm`，expert 内部使用普通或 grouped column/row wrapper。

接口透明性依赖三个约定：

- column wrapper 接受 `gather_output`，但只允许 `False`；上游始终消费 local feature shard。
- row wrapper 接受 `input_is_parallel`，但只允许 `True`；上游必须已经给出 input-feature shard。
- 所有 linear forward 都稳定返回 `(output, output_bias)`，即使 TE 原生 API 在不同 `return_bias` 配置下返回 Tensor 或 tuple。

如果新增 spec，必须保持这些签名与 local implementation 一致；不能因为 TE 当前忽略某个参数就从 wrapper 签名中删除它。

## 6. Norm 与 Linear 家族

### 6.1 公共初始化语义

`_get_extra_te_kwargs(config)` 总是传递 `params_dtype`。TE `>=0.12.0` 时还显式传递 device：

```text
use_cpu_initialization=True  -> device='cpu'
否则                         -> device=torch.cuda.current_device()
```

`condition_init_method(config, init_method)` 在 `perform_initialization=False` 时返回 no-op，避免构造阶段写权重。这对“先建空参数、再从 checkpoint 恢复”的流程很重要。

CPU 初始化路径不依赖 TE 自己复现 MCore 分片：column wrapper 使用 `_initialize_affine_weight_cpu(..., partition_dim=0)`，row wrapper 使用 `partition_dim=1`，并按普通 TP 或 expert-TP rank 选取 local shard。贡献者修改初始化代码时必须同时验证 GPU 初始化、CPU 初始化和 `perform_initialization=False` 三条路径。

### 6.2 `TENorm`

| 配置 | 实际 TE module | 输入/输出 | 关键参数 |
|---|---|---|---|
| `normalization="LayerNorm"` | `te.pytorch.LayerNorm` | `[...,H] -> [...,H]` | `eps`、`sequence_parallel`、`zero_centered_gamma` |
| `normalization="RMSNorm"` | `te.pytorch.RMSNorm` | `[...,H] -> [...,H]` | 要求 TE `>=0.11` 且存在该符号 |

Norm 不发起 TP collective；`sequence_parallel=True` 告诉运行时参数/梯度具有 SP 复制语义。`TransformerBlock` 在 final norm 后额外调用 `make_viewless_tensor()`，因为 `TENorm` 可能返回 view，而 pipeline schedule 的 output pseudo-deallocation 要求 viewless tensor。

### 6.3 `TELinear` 的 bias 契约

TE 在 `bias=False, return_bias=True` 时会返回零长度 tensor；MCore 希望得到 `None`。wrapper 因此定义：

```text
te_return_bias = skip_bias_add and bias

te_return_bias=True  -> 直接返回 TE 的 (output, bias)
te_return_bias=False -> 返回 (TE_output, None)
```

当 `bias=True, skip_bias_add=False` 时 bias 已由 TE 加进 output；返回的第二项仍为 `None`。上游 fused bias-dropout-add 或 bias-activation 只能在 `skip_bias_add=True` 时期待独立 bias。

### 6.4 Column/Row 分片与 collective

设 `X:[M,H_in]`，其中 `M` 可代表 `[S_c,B]` 展平后的 token 轴。

**Column parallel：**

```text
W_r : [H_out/T, H_in]
Y_r = X W_r^T + b_r : [M,H_out/T]
```

**Row parallel：**

```text
X_r : [M,H_in/T]
W_r : [H_out,H_in/T]
partial_r = X_r W_r^T : [M,H_out]
Y = sum_r(partial_r) + b : [M,H_out]
```

普通 dense 路径把 `parallel_mode`、TP group 和 `tp_size=T` 交给 TE。其通信语义与 MCore local linear 相同：

| 模块 | SP 关闭 | SP 开启 |
|---|---|---|
| Column forward | 无 collective，输入在 TP ranks 复制 | TP `AllGather` 第一维：`[S_l,B,H] -> [S_c,B,H]`，再做 local GEMM |
| Column backward dgrad | TP `AllReduce(SUM)` | TP `ReduceScatter` 第一维：`[S_c,B,H] -> [S_l,B,H]` |
| Row forward | TP `AllReduce(SUM)` partial outputs | TP `ReduceScatter` 第一维：`[S_c,B,H] -> [S_l,B,H]` |
| Row backward | local dgrad；输入梯度保持 feature shard | 语义上与 forward 的 sequence layout 对偶，必要的 gather 由 TE 编排 |

collective 的具体 kernel、stream 和 UserBuffer 切片由 TE 实现；本文表格描述 MCore 可观察到的布局与归约语义。普通路径可通过 `tp_comm_overlap` 让 AG/RS 与 GEMM 重叠。

构造阶段还要求所有分片维可整除：column 的 `H_out % T == 0`，row 的 `H_in % T == 0`；attention 进一步要求 `N_h % T == 0` 且 `N_g % T == 0`。这些约束通常由 MCore `divide()` 尽早暴露，不应通过 padding 参数权重来掩盖。

### 6.5 Expert 路径的通信切换

```text
explicit_expert_comm = is_expert and (ET > 1 or E > 1)
```

为真时：

- column wrapper 先把 `output_size` 除以 `ET`；row wrapper 先把 `input_size` 除以 `ET`；
- 再把 `parallel_mode=None`、`tp_size=1`、`tp_group=None` 传给 TE；
- TE 只执行 local GEMM，不做 TP/ETP collective；
- token dispatcher 和 expert compute 外层负责 ET/EP 布局变换与结果归并。

这避免 TE linear 与 MoE dispatcher 对同一 token 重复 AllGather/ReduceScatter/AllToAll。其完整时序见 [MoE Token Dispatch](mixture_of_experts_token_dispatch.md)。若 `is_expert=True` 且 `E>1`，`TELinear`/`TEGroupedLinear` 基类会设置 `param.allreduce=False`，使 DDP 使用 expert-DP 域归约该参数。

一个需要单独测试的 v0.10 边界是 expert bias + CPU 初始化：column/row wrapper 在基类设置属性后会替换 bias 参数，而新 bias 被显式标为 `allreduce=True`。因此不能只根据 weight 或 GPU 初始化路径推断 expert bias 的 DDP bucket；若启用这一组合，应核对期望的归约域和 checkpoint 恢复结果。

### 6.6 通信重叠与 UserBuffer 名称

`tp_comm_buffer_name` 由上游按逻辑位置传入，常见值为 `qkv`、`proj`、`fc1`、`fc2`。TE `>1.0.0` 且开启 overlap 时必须提供该名称，作为 UserBuffer 配置键。

- 普通 `TELinear` 在 TE `>=1.5.0` 使用 `ub_overlap_ag`、`ub_overlap_rs` 等新参数；`TELayerNormColumnParallelLinear` 的对应分支是严格 `>1.5.0`。较老版本使用 split/atomic flags。
- `TELayerNormColumnParallelLinear` 还传递 `ub_bulk_wgrad`、`ub_bulk_dgrad`，新版本可配置 `ub_overlap_rs_dgrad`。
- `tp_comm_overlap_disable_qkv` 和 `tp_comm_overlap_disable_fc1` 可按 buffer 名关闭相应 AG/RS-dgrad overlap。
- expert linear 会关闭 wrapper 显式设置的 AG/RS overlap 标志，因为通信由 MoE 外层处理。

buffer 名不是装饰性字符串：配置文件中的 UserBuffer 条目与 layer 传入名称必须匹配，否则会在构造期断言或在运行期使用错误的 overlap 配置。

### 6.7 `TELayerNormColumnParallelLinear`

该类继承 TE `LayerNormLinear`，执行：

```text
X -> LayerNorm/RMSNorm -> column-parallel GEMM -> local output shard
```

它固定 `parallel_mode="column"`、`return_layernorm_output=False`，并保留 MCore `(output,bias)` 协议。限制如下：

- `gather_output=True` 不支持；
- `is_expert=True` 不支持；
- `skip_weight_param_allocation=True` 不支持；
- TE `<0.11.0` 只能使用 `LayerNorm`；
- CPU 初始化时 linear weight/bias 由 MCore 按 axis 0 手工切分，norm 参数保持复制。

### 6.8 参数与 checkpoint 切分轴

| wrapper | weight local shape | weight checkpoint axis | bias |
|---|---|---:|---|
| `TEColumnParallelLinear` | `[H_out/T,H_in]` 或 expert `[H_out/ET,H_in]` | 0 | `[H_out/T]`，axis 0 分片 |
| `TERowParallelLinear` | `[H_out,H_in/T]` 或 expert `[H_out,H_in/ET]` | 1 | `[H_out]`，复制 |
| `TELayerNormColumnParallelLinear` | `[H_out/T,H_in]` | 0 | linear bias axis 0；norm 参数复制 |

`skip_weight_param_allocation` 在全部 TE linear wrapper 中均不受支持。依赖运行时外部 weight 参数的调用方必须选择 MCore local linear，不能静默传入外部分配权重。

## 7. `TEDotProductAttention`

### 7.1 构造期能力协商

构造函数把 MCore 的全局结构参数传给 TE：`num_attention_heads`、`kv_channels`、`num_gqa_groups`、`tp_size`、TP group、dropout、mask type 和 layer number。重要约束包括：

- GQA 要求 TE `>=0.11.0`；旧版本只允许 `num_query_groups == num_attention_heads`。
- `apply_query_key_layer_scaling` 必须与环境变量 `NVTE_APPLY_QK_LAYER_SCALING` 完全一致，因为该 TE 行为不能通过构造参数控制。
- `deterministic_mode=True` 时必须设置 `NVTE_ALLOW_NONDETERMINISTIC_ALGO=0`。
- sliding-window attention 要求 TE `>=1.2.0`。
- 不同 `k_channels`、`v_channels` 以及显式 `softmax_scale` 只在 TE `>=1.10.0` 传递。
- CP 只有在 `config.context_parallel_size>1` 时启用；仅仅存在一个 CP group 不会误开 CP。

### 7.2 Forward 数据流

```mermaid
flowchart TD
    IN["MCore Q/K/V<br/>默认 sbhd"]
    PACK{"PackedSeqParams?"}
    ROPE{"fused RoPE 且<br/>TE > 0.13?"}
    BSHD["transpose + contiguous<br/>sbhd -> bshd"]
    THD["使用 thd 与 cu_seqlens<br/>移除旧 TE 不支持的字段"]
    MASK["规范化 mask type<br/>可选 post-scale attention bias"]
    CP["TE DotProductAttention<br/>QKᵀ -> scale -> mask -> softmax<br/>-> dropout -> P·V<br/>可选 CP 通信"]
    FIX["若 bshd: transpose 回 sbhd"]
    OUT["core_attn_out<br/>[S_c,B,N_h/T,D_v] 或 [N_token,N_h/T,D_v]"]

    IN --> PACK
    PACK -- "是，qkv_format=thd" --> THD --> MASK
    PACK -- "否" --> ROPE
    ROPE -- "是" --> BSHD --> MASK
    ROPE -- "否" --> MASK
    MASK --> CP --> FIX --> OUT
```

默认 `self.qkv_format='sbhd'`。因为 `config.apply_rope_fusion` 可能在构造后才改变，wrapper 在每次 forward 重新判断是否切换为 `bshd`。一旦传入 `PackedSeqParams`，`dataclasses.asdict()` 会连同值为 `None` 的字段一起展开；因此 packed 调用方应显式把 `qkv_format` 设为 `thd`，不能依赖 `None` 自动回退到 `sbhd`。

`bshd` 路径会把 Q/K/V 从 `[S_c,B,h,D]` 转为 `[B,S_c,h,D]` 并 contiguous。`B=1` 时 shape 相同的 K/V 可能因构造方式不同而 stride 不同；wrapper 用 `as_strided()` 统一 V 与 K 的 stride，以通过 TE 的布局检查。输出随后转回 MCore 的 sequence-major 布局。

### 7.3 CP 通信与局部形状

开启 CP 后，每个 CP rank 只持有 `S_c=S/C` 个 query token，但注意力必须覆盖完整的 `S` 个 key/value token。TE 根据 `cp_comm_type` 在 CP group 内移动 K/V 或重排 query/head：

| `cp_comm_type` | 语义 | 最低版本/约束 |
|---|---|---|
| `None` 或 `"p2p"` | ring P2P 交换 K/V chunk，边通信边累积 attention | CP 本身要求 TE `>=1.0`; TE `>=1.10` 时 `None` 映射为 `p2p` |
| `"all_gather"` | AllGather K/V 后计算本地 query | adapter 从 TE `>=1.10.0` 才显式传递该字段；该通信不能与 attention compute 重叠 |
| `"a2a"` | AllToAll 在 sequence 与 head 维之间重排 | adapter 从 TE `>=1.10.0` 才显式传递该字段 |
| `"a2a+p2p"` | 分层 CP：内层 A2A、外层 P2P | TE `>=1.12.0`，并传入 hierarchical CP groups |

`TransformerConfig.cp_comm_type` 也可以是长度等于 `num_layers` 的列表；`TransformerLayer` 按 layer number 选出当前层的通信类型再传给 DPA。TE `<1.10.0` 时 adapter 不传该字段，因此不能依赖非默认 CP 策略。

```mermaid
flowchart LR
    Q0["CP rank c 的 Q<br/>[S/C,B,N_h/T,D]"]
    KV0["本地 K/V chunk<br/>[S/C,B,N_g/T,D]"]
    COMM["CP collective<br/>P2P / AG / A2A"]
    FULL["逻辑上覆盖全部 K/V<br/>sequence S"]
    ATT["为本地 Q 计算 attention"]
    O["本地输出<br/>[S/C,B,N_h/T,D_v]"]

    Q0 --> ATT
    KV0 --> COMM --> FULL --> ATT --> O
```

wrapper 不改变输出的 CP 分片归属：每个 rank 仍输出自己的 query chunk。若同时开启 SP，QKV column linear 在 TP group 内先把 `[S/(C*T),B,H]` AllGather 为 `S/C`，DPA 完成 CP attention 后，row projection 再沿 TP group ReduceScatter 回 `[S/(C*T),B,H]`。TP 与 CP 是两条独立通信轴。

第一个启用 CP 的 `TEDotProductAttention` 会创建类级 `cp_stream`；同一进程内后续 attention 层复用该 CUDA stream，让 TE 在专用 stream 上编排 CP 通信。它是进程本地执行资源，不是 ProcessGroup，也不应由每层重复创建。

### 7.4 Mask、attention bias 与 packed sequence

- 新版 TE 支持 forward 时传 `attn_mask_type`；旧版只使用构造期 mask。
- `thd` + TE `>=1.7.0` 的 cuDNN Flash Attention 要求 padding 类 mask，因此 wrapper 将 `causal -> padding_causal`、`no_mask -> padding`。这不等价于声明数据一定含 padding，而是满足 kernel API。
- `attention_bias` 要求 TE `>=1.2.0`，以 `core_attention_bias_type='post_scale_bias'` 传入；其形状必须可广播到 `[B,N_h/T,S_q,S_k]`。
- TE `<1.3.0` 不接受 `max_seqlen_q/kv`，wrapper 会删除这些字段。
- TE `<1.10.0` 不接受完整支持所需的 `cu_seqlens_q_padded/cu_seqlens_kv_padded`，wrapper会删除它们。

Packed sequence 的 batch 维在 `Attention.forward()` 中被 squeeze；DPA 返回 `[N_token,N_h/T,D_v]` 后，上游恢复为 `[N_token,1,H/T]` 再进入 row projection。不要把 dummy batch `1` 当成真实 micro-batch size。

## 8. GroupedLinear 与 MoE expert compute

### 8.1 可用性与构造

只有 TE `>=1.9.0.dev0` 时才定义 `TEGroupedLinear`、`TEColumnParallelGroupedLinear` 和 `TERowParallelGroupedLinear`；否则三个入口均为 `None`。GPT MoE spec 会据此选择 TE grouped、逐 expert TE linear 或 MCore grouped 实现。

`TEGroupedMLP` 把 `E_l` 个本地 expert 表示为 `num_gemms=E_l`：

```text
input                  : [N,H]
m_splits               : list[int], 长度 E_l，sum(m_splits)=N
FC1 expert e weight    : [G*F/ET,H]
FC1 local output       : [N,G*F/ET]
activation output      : [N,F/ET]
FC2 expert e weight    : [H,F/ET]
FC2 local output       : [N,H]
```

行区间按 `m_splits` 连续对应 expert；GroupedLinear 不负责路由、排序或概率加权。FP8 模式下 `Fp8Padding` 先把每个 expert 的 token 行数补到 kernel 所需粒度，FC2 后再由 `Fp8Unpadding` 恢复实际 token 数。

### 8.2 显式 expert 通信

只要 `is_expert=True` 且 `ET>1` 或 `E>1`，grouped wrapper 就设置 `explicit_expert_comm=True`，按 ET 缩小 local feature width并让 TE 以 `tp_size=1` 运行。EP AllToAll、expert-TP token replication/reduction 和逆 permutation 属于 dispatcher，不在 GroupedLinear 内部重复。

因此，单独调用 `TEColumnParallelGroupedLinear` 与 `TERowParallelGroupedLinear` 并不能构成正确的分布式 MoE；它们必须位于 `MoELayer -> token_dispatcher -> TEGroupedMLP -> token_dispatcher` 链中。

### 8.3 FP8 `_extra_state` 与分布式 checkpoint

TE GroupedLinear 在内存中把多个 GEMM 的 FP8 metadata 合在一个 `_extra_state`，而 MCore checkpoint 希望每个逻辑 expert 与逐 expert `SequentialMLP` 可互换。wrapper 在保存时执行：

```mermaid
flowchart TD
    ONE["GroupedLinear 单个 _extra_state"]
    DECODE["反序列化<br/>scale / scale_inv / amax_history"]
    SPLIT["按 gemm_idx 拆成 E_l 份"]
    SHARD["附加全局 expert axis offset<br/>再声明 TP axis"]
    KEYS["移除 local expert 编号前缀<br/>映射为稳定逻辑 key"]
    RID["replica_id 的 DP 分量<br/>替换为 expert-DP rank"]
    SAVE["ShardedStateDict"]

    ONE --> DECODE --> SPLIT --> SHARD --> KEYS --> RID --> SAVE
```

column grouped 的每个 weight/bias 沿 axis 0 分片；row grouped 的 weight 沿 axis 1 分片、bias 复制。全局 expert 数为 `E * E_l`，当前 EP rank 的 expert offset 为 `ep_rank * E_l`。

加载 distributed checkpoint 时，pre-hook 收集 `_extra_state`、`_extra_state1` ...，把每个 expert 的 forward 3 组、backward 2 组 scale/amax metadata 按 GEMM 维拼回 TE 所需的单个 grouped state。原生 PyTorch checkpoint 没有这些拆分 key 时，hook 直接返回。

这段转换是 checkpoint 兼容性的核心；修改 TE FP8 metadata 形状时，必须同时更新 `_split_extra_state()` 与 load pre-hook，且验证 grouped ↔ sequential expert 的双向加载。

## 9. FP8、RNG、activation recompute 与微批时序

### 9.1 `TEDelayedScaling`

`TransformerBlock.forward()` 在 `config.fp8` 为 `"e4m3"` 或 `"hybrid"` 时构造 `TEDelayedScaling`，再进入 `te.pytorch.fp8_autocast`：

| MCore 配置 | 传给 TE recipe 的含义 |
|---|---|
| `fp8_margin` | scale 计算 margin |
| `fp8_amax_compute_algo` | `most_recent` 或 history `max` |
| `fp8_amax_history_len` | amax history 长度 |
| `fp8_wgrad=False` | `override_linear_precision` 第三项为真，使 wgrad 使用更高精度 |
| `fp8_dot_product_attention` | TE `>=1.6.0.dev0` 时启用 FP8 DPA |
| `fp8_multi_head_attention` | TE `>=1.6.0.dev0` 时启用 FP8 MHA |
| `fp8_interval` | TE `<1.8.0` 时传递；新版忽略并发 warning |

`fp8_group` 默认是包含 CP 的 tensor+data reduction group；`tp_only_amax_red=True` 时缩小为 TP×CP。这个 group 只同步量化统计，不等同于梯度 DP group。

### 9.2 RNG tracker

`initialize_rng_tracker(use_te_rng_tracker=True)` 在 TE `>=1.5` 时构造 `TECudaRNGStatesTracker`。wrapper 补齐 MCore 所需的状态接口：

- `is_initialized()` 返回内部 `_is_initialized`；
- `add()`、`set_states()` 后置为已初始化；
- `reset()` 后置为未初始化。

Linear/DPA 构造时只有 tracker 已初始化才把 `get_cuda_rng_tracker` callback 交给 TE。TE `>=1.7` 时，expert linear 还传递 `get_expert_parallel_rng_tracker_name()`，保证 expert-TP/EP ranks 的随机流不同、expert-DP replicas 的流一致。RNG seed 拓扑和 checkpoint 重放原理见 [张量并行原语](tensor_parallel_primitives.md)。

### 9.3 `is_first_microbatch` 与权重转置缓存

TE linear 用 `is_first_microbatch` 决定何时刷新 FP8 weight/transpose cache：

```mermaid
sequenceDiagram
    participant S as Pipeline schedule
    participant M as MegatronModule
    participant L as TE linear wrappers
    participant TE as Transformer Engine

    S->>M: 当前 model chunk 的 microbatch 0
    M->>L: set_is_first_microbatch() = True
    L->>TE: forward(..., is_first_microbatch=True)
    TE-->>L: 刷新 FP8 参数/转置缓存
    L->>L: is_first_microbatch = False
    S->>L: microbatch 1..K 的 forward
    L->>TE: forward(..., is_first_microbatch=False)
    TE-->>L: 复用缓存
    Note over S,TE: 1F1B 中 backward 可与后续 microbatch forward 交错；标志按本地 model chunk 重置
    S->>M: 下一迭代该 chunk 的 microbatch 0
    M->>L: 再次置 True
```

只有 `config.fp8 is not None` 时 `MegatronModule.set_is_first_microbatch()` 才扫描并重置这些模块。`disable_parameter_transpose_cache=True` 时 wrapper 向 TE 传 `None`，不再使用该布尔缓存提示。

不要把该标志与 `TransformerBlock.current_microbatch` 混淆：后者主要用于按微批选择 CUDA graph；前者用于 TE 参数缓存。交错 pipeline 中“第一个微批”也是每个 virtual model chunk 各自的 microbatch 0，而不是全局最先抵达某个物理 rank 的任意请求。

### 9.4 FP8 activation recompute

`TransformerBlock._checkpointed_forward()` 的 full recompute 路径按精度选择：

```text
config.fp8 为真  -> te_checkpoint(
                       forward_func,
                       distribute_saved_activations,
                       get_cuda_rng_tracker,
                       TP group,
                       hidden_states, masks, context, RoPE)

config.fp8 为空  -> tensor_parallel.checkpoint(...)
```

`te_checkpoint()` 只适配 TE `>=1.5` 与旧版本的参数顺序，不改变重算边界。`uniform` 方法按连续 layer chunk checkpoint；`block` 方法只 checkpoint 每个 PP rank 的前若干 eligible layers。selective core-attention recompute 仍由 `Attention` 的 MCore checkpoint 路径处理。

`distribute_saved_activations=True` 时 TE checkpoint 使用传入 TP group 分发保存的 activation；MCore v0.10 配置禁止它与 sequence parallel 同时开启。Pipeline stage 间的 activation P2P 仍由 schedule 管理，不由 `te_checkpoint()` 发送。

### 9.5 放入 1F1B 流水线后的时序

TE wrapper 不感知 warmup、steady state 和 cooldown，但它的本地状态由这些阶段驱动：

| PP 阶段 | schedule 行为 | TE wrapper 可观察到的事件 |
|---|---|---|
| warmup | 各 stage 连续执行若干 forward，activation 向下一 stage P2P 发送 | 每个 model chunk 的 microbatch 0 到达时刷新一次 FP8 参数缓存；后续 forward 复用 |
| steady 1F1B | 同一 stage 的 backward 与后续 microbatch forward 交错 | 新 forward 仍传 `is_first_microbatch=False`；若启用 full recompute，backward 内部通过 `te_checkpoint` 重放对应 forward |
| cooldown | 不再接收新 forward，只排空剩余 backward | 不会再次触发首微批设置；梯度 P2P 与 DP/EDP 归约均在本模块之外 |
| 下一 optimizer iteration | schedule 再次从各 model chunk 的 microbatch 0 开始 | `set_is_first_microbatch()` 把该 chunk 中所有 TE linear 重置为 `True` |

```mermaid
sequenceDiagram
    participant P0 as PP stage 0
    participant P1 as PP stage 1
    participant P2 as PP stage 2

    P0->>P0: F(mb0), 刷新本地 TE cache
    P0-->>P1: send activation mb0
    P0->>P0: F(mb1), 复用 cache
    P1->>P1: F(mb0), 刷新本地 TE cache
    P1-->>P2: send activation mb0
    P2->>P2: F(mb0), 刷新 cache
    P2->>P2: B(mb0), 可触发 TE recompute
    P2-->>P1: send gradient mb0
    P1->>P1: B(mb0) 与后续 F 交错
    P1-->>P0: send gradient mb0
    P0->>P0: B(mb0)
```

图中每个 stage 的“刷新”发生在不同墙钟时刻，但都对应该 stage/model chunk 自己的 microbatch 0。virtual/interleaved pipeline 进一步把状态细分到 model chunk；不能在物理 rank 上只维护一个全局首微批布尔值。

## 10. CPU offload、fused RoPE 与可选能力

### 10.1 CPU offload

若 TE 能导入 `transformer_engine.pytorch.cpu_offload.get_cpu_offload_context`，adapter 统一返回 `(context, sync_func)`：

- TE `>=1.10.0.dev0`：传入 `enabled, num_layers, model_layers, activation_offloading, weight_offloading`；
- 更旧签名：不传 `model_layers`。

`TransformerBlock` 在每层 forward 外包 `offload_context`，随后用 `group_prefetch_offload_commit_async(hidden_states)` 提交异步 offload/prefetch。该特性在 MCore v0.10 有明确配置限制：

- `cpu_offloading_num_layers` 必须小于本模型总层数；
- 不支持与 pipeline parallel 同时使用；
- 不支持与 activation recompute 同时使用；
- TE 没有该 API 时，开启 CPU offload 会在 block 构造期断言失败。

### 10.2 Fused RoPE

`fused_apply_rotary_pos_emb()` 固定调用 TE `FusedRoPEFunc` 的 `sbhd` 模式。`transpose_output_memory=True` 在 TE 路径不受支持，会产生 warning 并被忽略。

`fused_apply_rotary_pos_emb_thd()` 传入 `thd`、`cu_seqlens`；TE `>1.11.0` 时还传 `cp_size` 与 `cp_rank`，使 packed RoPE 能按 CP shard 选择正确位置。若 TE 不提供 `FusedRoPEFunc`，调用方必须使用 Apex fallback 或在配置校验时报错。

### 10.3 Import-time feature detection

| 可选符号 | 不可用时行为 | 主要上游 |
|---|---|---|
| `SplitAlongDim` | `None` | 需要 TE attention split kernel 的调用点 |
| `get_cpu_offload_context` | `None` | `TransformerBlock` 禁止开启 CPU offload |
| `FusedRoPEFunc` wrappers | 不定义对应 wrapper | `rope_utils` 尝试 TE/Apex fallback |
| `Fp8Padding/Fp8Unpadding` | `None` | `TEGroupedMLP` 的 FP8 expert padding |
| GroupedLinear family | 三个类为 `None` | GPT MoE spec 选择其他 expert 实现 |

“`transformer_engine` 包可 import”不等于所有能力都存在。上游应检查具体符号或版本，而不是只维护一个全局 `HAVE_TE` 布尔值。

## 11. 版本兼容矩阵

下表描述 MCore v0.10 adapter 中的显式分支；严格大于用 `>` 表示。

| TE 版本门槛 | 启用或改变的能力 |
|---|---|
| `>=0.8.0` | linear UserBuffer overlap 参数 |
| `>=0.10.0` | DPA 构造参数 `attention_type` |
| `>=0.11.0` | RMSNorm、LayerNormLinear 的 `normalization`、GQA |
| `>=0.12.0` | 显式 `device` 构造参数 |
| `>0.12.0` | DPA forward 可动态传 `attn_mask_type` |
| `>0.13.0` | fused RoPE attention 可选择 `bshd` |
| `>=1.0.0` | context parallel |
| `>1.0.0` | overlap 开启时要求 `ub_name` |
| `>=1.2.0` | sliding window、`attention_bias` |
| `>=1.3.0` | packed DPA 接受预计算 `max_seqlen_q/kv` |
| `>=1.5.0` | 新 checkpoint 调用签名；普通 `TELinear` 的新一代 overlap flags；TE RNG tracker 最低要求；fused LayerNormLinear 的新 flags 要求严格 `>1.5.0` |
| `>1.6.0.dev0` | LayerNormLinear 的 RS-dgrad overlap 参数 |
| `>=1.6.0.dev0` | FP8 DPA/MHA recipe 字段 |
| `>=1.7.0` | expert `rng_tracker_name`；`thd` mask 规范化；MoE FP8 对零 token 的支持要求在 config 中检查为 `>=1.7.0.dev0` |
| `>=1.8.0` | `fp8_interval` 被弃用并忽略 |
| `>=1.9.0.dev0` | GroupedLinear family 可定义 |
| `>=1.9.0` | GPT QK LayerNorm 可使用 `TENorm`；更老版本因收敛问题使用 Apex norm |
| `>=1.10.0` | `cp_comm_type`、不同 K/V channels、`softmax_scale`、完整 padded `cu_seqlens` 支持 |
| `>=1.10.0.dev0` | CPU offload 新签名 |
| `>1.11.0` | `thd` fused RoPE 接受 `cp_size/cp_rank` |
| `>=1.12.0` | 分层 `a2a+p2p` context parallel |

版本判断由 `get_te_version()` 和 `packaging.version.Version` 完成。新增分支时应明确选择 `>=` 还是 `>`；`is_te_min_version(..., check_equality=False)` 在本代码中表示严格大于。

## 12. 失败模式与易错点

### 12.1 构造期直接失败

| 症状 | 原因 | 修复方向 |
|---|---|---|
| `gather_output = True` 报错 | TE column wrapper 不支持恢复完整输出 | 保持 local shard，或改用 MCore local column linear |
| `input_is_parallel = False` 报错 | TE row wrapper 不负责先切 input feature | 上游提供 shard，或选择 local row linear |
| `skip_weight_param_allocation` 报错 | TE wrapper 必须拥有 weight 参数 | 不使用外部分配 weight，或更换实现 |
| fused LayerNormLinear + MoE 报错 | 该 fused class 禁止 `is_expert=True` | 在 MoE 前放独立 `TENorm`，expert 内用普通/grouped linear |
| GQA、CP、window、bias 报版本错 | 安装的 TE 未达到对应门槛 | 升级 TE 或关闭特性 |
| QK scaling 配置不一致 | config 与 `NVTE_APPLY_QK_LAYER_SCALING` 不同 | 在进程启动前统一环境变量与 config |
| deterministic mode 报错 | `NVTE_ALLOW_NONDETERMINISTIC_ALGO` 非 0 | 启动前设置为 0，并重新建进程 |
| overlap 要求 buffer name | TE `>1.0` 且 `tp_comm_overlap=True`，调用方未命名 | 为 qkv/proj/fc1/fc2 传稳定 `tp_comm_buffer_name` |

### 12.2 运行期静默错误风险

1. **把 `S_l` 当成 DPA 的 sequence 长度**：SP column linear 先 AG，DPA 通常看到 `S_c`；CP 再负责覆盖完整 `S` 的 K/V。
2. **expert 通信做两次或完全不做**：`explicit_expert_comm` 路径已关闭 TE collective；必须由 dispatcher 做一次且仅一次布局交换。
3. **丢失 `(output,bias)` 契约**：直接用 TE module 替换 wrapper 可能返回单 Tensor 或零长度 bias，破坏 MLP/BDA 路径。
4. **错误复用 FP8 cache**：自定义 schedule 若不在每个 model chunk 的首微批调用 `set_is_first_microbatch()`，可能复用上一迭代的参数缓存。
5. **packed metadata 与 TE 版本不匹配**：不要绕过 wrapper 直接把所有 `PackedSeqParams` 字段传给旧 TE。
6. **把 amax group 当梯度 group**：amax 统计的 TP×DP×CP/TP×CP reduction 与 DDP 梯度同步是两套独立语义。
7. **Grouped checkpoint key 不稳定**：不要直接保存 TE 的物理 `weight0`/`_extra_state` 而绕过 `sharded_state_dict()`，否则 grouped 与 sequential experts 不可互换。
8. **final norm view 进入 PP 释放路径**：绕过 `TransformerBlock` 的 `make_viewless_tensor()` 可能让 `deallocate_output_tensor()` 拒绝 viewed output。

### 12.3 排障顺序

```mermaid
flowchart TD
    A["TE 路径异常"] --> B{"构造期还是运行期?"}
    B -- "构造期" --> C["核对 TE 版本与可选 symbol"]
    C --> D["核对 ModuleSpec 参数<br/>gather/input_parallel/expert/buffer name"]
    B -- "运行期" --> E{"shape/stride 还是数值?"}
    E -- "shape/stride" --> F["打印 qkv_format、PackedSeqParams<br/>S/S_c/S_l、head shard"]
    E -- "数值" --> G["核对 RNG、first microbatch<br/>amax group、环境变量"]
    F --> H["核对 TP/CP/ET group 与 collective 所有权"]
    G --> H
    H --> I["用相同 ModuleSpec 切换 local 后端做等价性对照"]
```

## 13. 贡献指南与验证清单

### 13.1 修改原则

- **先保持 MCore 契约，再暴露 TE 能力**：新增 TE 参数应从 `TransformerConfig` 或 `ModuleSpec` 显式进入，不要读取隐藏全局状态；TE 被迫使用环境变量的例外要做一致性检查。
- **保持 local/TE 可替换签名**：构造参数、`(output,bias)`、sharded checkpoint key 和参数属性必须兼容上游 `build_module()`。
- **不在 adapter 创建进程组**：只通过 `parallel_state.get_*()` 消费已建 group，并保留 `check_initialized=False` 的延迟初始化场景。
- **明确通信所有权**：每次引入 collective 都要写清 group、forward/backward 原语、输入/输出形状，以及是否与 dispatcher 或 TE 内部通信重复。
- **版本 fallback 必须局部化**：优先在 wrapper 内消化 TE API 差异，不要把大量版本判断扩散到 TransformerLayer/MLP。
- **可选 import 必须可诊断**：返回 `None` 的能力应由上游给出明确错误；不要在首次 kernel 调用时才出现难以定位的 `AttributeError`。
- **checkpoint 转换需双向稳定**：物理布局可随 TE 变化，逻辑 key、shard axis、expert offset 和 replica id 不应随实现选择变化。

### 13.2 最低验证矩阵

| 维度 | 至少覆盖的情形 | 核对内容 |
|---|---|---|
| 初始化 | GPU、CPU、`perform_initialization=False` | local shard 与 master init 等价；dtype/device 正确 |
| Linear | column/row、bias on/off、`skip_bias_add` on/off | 输出与 bias 协议；forward/backward 与 local 实现对齐 |
| 并行 | `T=1/2`、SP on/off | AG/RS/AR 次数、shape 与梯度一致 |
| Attention | MHA/GQA、`sbhd/bshd/thd` | mask、stride、packed 边界与输出布局 |
| CP | `C>1` 的 p2p，支持时再测 a2a/分层 CP | 每 rank 输出 query chunk；全局数值与无 CP 基线一致 |
| MoE | `E>1`、`ET>1`、零 token expert、grouped/ sequential | 无重复通信；`m_splits`、padding/unpadding 正确 |
| FP8 | e4m3/hybrid、多个微批、full recompute | amax 同步、RNG 重放、首微批 cache 刷新 |
| Checkpoint | column↔row、grouped↔sequential、不同 EP rank | shard axis、expert key、FP8 `_extra_state` 与 replica id |
| 可选能力 | 不同 TE 版本边界 | fallback 或错误发生在预期位置，信息清晰 |

已有初始化回归可从 `tests/unit_tests/tensor_parallel/test_initialization.py` 的 TE column/row cases 开始；新增 CP、FP8 或 grouped checkpoint 行为时必须补多进程测试，单 rank 单精度测试无法发现 group 所有权和 metadata 分片错误。

### 13.3 Code review 必问问题

1. 这个变化影响的是 MCore 逻辑 shape，还是只影响 TE 内部布局？
2. collective 使用哪个 ProcessGroup？forward 与 backward 的对偶是什么？
3. `T=1` 正确是否掩盖了 `T>1` 的重复/缺失通信？
4. EP 与 expert-TP 生效时，TE 内建通信是否已经关闭？
5. 首微批、重算 forward 和 CUDA graph replay 是否会更新错误的 FP8 cache/RNG state？
6. 保存后的 key 和 shard axis 能否被另一种 expert 实现加载？
7. 新 TE 参数的最低版本、严格/非严格版本比较和 fallback 是否都有测试？

## 14. 与其他模块文档的关系

- `TransformerConfig`、`ModuleSpec`、Attention/MLP/Block 的逻辑结构见 [Transformer Core](transformer_core.md)。
- TP linear 的数学、autograd collective 对偶和 RNG seed 拓扑见 [张量并行原语](tensor_parallel_primitives.md)。
- TP/CP/EP/expert-TP/expert-DP 组的构造与 rank 生成见 [并行运行时配置](parallel_runtime_configuration.md)。
- `PackedSeqParams` 与 inference state 的数据契约见 [模型执行参数](model_execution_parameters.md)。
- MoE 路由、token 通信和 grouped expert 的上游时序分别见 [MoE Routing](mixture_of_experts_routing.md)、[MoE Token Dispatch](mixture_of_experts_token_dispatch.md) 和 [MoE 专家计算](mixture_of_experts_expert_compute.md)。
- bias activation、local softmax 与 Apex norm 等非 TE 路径见 [融合 Transformer 操作](fused_transformer_operations.md)。
- 参数 `allreduce` 与 expert-DP bucket 语义见 [分布式数据并行](distributed_data_parallel.md)。
- sharded tensor、replica id 和重分片协议见 [分布式检查点](distributed_checkpointing.md)。
- microbatch 数量只决定 schedule 调用次数；TE 首微批缓存如何嵌入调度见 [微批调度](microbatch_scheduling.md)。

## 15. 总结

`transformer_engine_integration` 的价值不只是“调用更快的 kernel”，而是维持三层等价：

```text
模型等价：local ModuleSpec ↔ TE ModuleSpec
并行等价：TP/SP/CP/EP/ET 布局与 collective 所有权不变
状态等价：FP8/RNG/微批缓存/checkpoint 在重算和流水线中可恢复
```

阅读或修改本模块时，最有效的主线是：先确定输入输出 shape，再确定 ProcessGroup 与通信所有权，最后检查 TE 版本和微批状态。只要这三项中有一项含糊，单卡 forward 正常也不能说明分布式训练正确。
