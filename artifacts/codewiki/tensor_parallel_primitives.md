# 张量并行原语（Megatron Core v0.10）

`tensor_parallel_primitives` 是 Megatron Core（MCore）张量并行的数据面：它把线性层、词表 embedding、词表交叉熵、张量布局变换、CUDA RNG 与 activation checkpoint 组合成可被 autograd 正确求导的分布式算子。其核心目标不是简单地“把 tensor 切成几份”，而是在每个 TP rank 只保存和计算必要分片的同时，让 forward、backward、随机数重放、梯度累加和分布式 checkpoint 仍与未切分模型保持等价。

本文以源码标签 **`core_v0.10.0`** 为基线，只讨论 `megatron/core/tensor_parallel` 及其在 `megatron/core` 中的主线调用关系；不引用或混入 `legacy` 目录实现。

## 1. 设计动机

设一个 dense linear 使用 PyTorch 约定：

```text
Y = X W^T + b
X : [..., H_in]
W : [H_out, H_in]
Y : [..., H_out]
```

当 `W` 无法完整放入单卡时，可沿 `H_out` 或 `H_in` 切分。但切分本身会引出一组必须同时解决的问题：

1. **计算等价性**：column-parallel 产生分片输出，row-parallel 产生需要求和的部分结果；forward 和 backward 所需 collective 并不相同。
2. **显存占用**：sequence parallel（SP）希望复制算子只持有 `S/T` 个 token，但矩阵乘又可能要求完整 sequence 或 hidden shard。
3. **通信隐藏**：linear backward 中的 `dgrad` 通信应尽量与 `wgrad` GEMM 重叠，而不是串行等待。
4. **词表规模**：embedding table 和输出 logits 都常沿词表维切分，lookup 与 cross entropy 必须在不恢复完整 `[S,B,V]` logits 的前提下得到全局结果。
5. **可复现性**：不同 TP/DP/EP 维度需要不同的随机数共享关系；activation recompute 还必须重放第一次 forward 的全部 RNG 流。
6. **训练系统集成**：DDP 依赖参数属性和 `main_grad`，流水线会延迟 embedding wgrad，分布式 checkpoint 必须知道每个参数沿哪一维切分。

MCore 因此把实现拆为五层：

- `utils.py`：整除、切片、词表区间等无状态基础函数；
- `mappings.py`：把 collective 及其反向对偶封装成 `torch.autograd.Function`；
- `layers.py`：用这些映射构造 TP embedding 和 linear，并实现通信/计算重叠；
- `cross_entropy.py`：直接在 vocab shard 上计算全局 softmax loss；
- `random.py`：维护并行 RNG 流并让 activation checkpoint 可确定地重算。

## 2. 入口符号与建议阅读顺序

| 文件 | 入口符号 | 主要职责 |
|---|---|---|
| `tensor_parallel/utils.py` | `VocabUtility`、`split_tensor_along_last_dim()`、`split_tensor_into_1d_equal_chunks()`、`gather_split_1d_tensor()` | 词表区间、hidden 切分、checkpoint activation 一维切分 |
| `tensor_parallel/mappings.py` | `copy_to_tensor_model_parallel_region()`、`reduce_from_tensor_model_parallel_region()`、`scatter_to_tensor_model_parallel_region()`、`gather_from_tensor_model_parallel_region()` | 最后一维上的 TP copy/reduce/split/gather |
| 同上 | `scatter_to_sequence_parallel_region()`、`gather_from_sequence_parallel_region()`、`reduce_scatter_to_sequence_parallel_region()` | 第一维上的 SP split/all-gather/reduce-scatter |
| 同上 | `all_gather_last_dim_from_tensor_parallel_region()`、`reduce_scatter_last_dim_to_tensor_parallel_region()`、`all_to_all()`、`all_to_all_sp2hp()`、`all_to_all_hp2sp()` | 最后一维 AG/RS、通用 all-to-all 和 sequence↔hidden 布局交换 |
| `tensor_parallel/layers.py` | `VocabParallelEmbedding` | 沿 vocabulary 维切分 embedding table |
| 同上 | `ColumnParallelLinear`、`RowParallelLinear` | 沿输出/输入维切分 dense linear |
| 同上 | `LinearWithGradAccumulationAndAsyncCommunication`、`LinearWithFrozenWeight` | 自定义 linear autograd、异步 dgrad 通信、融合 wgrad 累加、冻结权重路径 |
| `tensor_parallel/cross_entropy.py` | `vocab_parallel_cross_entropy()`、`_VocabParallelCrossEntropy`、`VocabParallelCrossEntropy` | 在 vocab shard 上完成数值稳定的全局交叉熵及手写 backward |
| `tensor_parallel/random.py` | `model_parallel_cuda_manual_seed()`、`CudaRNGStatesTracker`、`get_cuda_rng_tracker()` | 为 DP、TP、expert 建立独立 CUDA RNG 流 |
| 同上 | `checkpoint()`、`CheckpointFunction` | 保存/恢复默认 RNG 与 tracker RNG，重算 activation；可选分布式保存输入 activation |

文件级关键调用关系：

| 子模块 | 主要上游 | 核心内部调用 | 主要下游/结果 |
|---|---|---|---|
| `utils.py` | `layers.py`、`mappings.py`、`random.py`、`cross_entropy.py` | `divide()`、`parallel_state.get_tensor_model_parallel_*()` | local slice、vocab range、checkpoint activation chunk |
| `mappings.py` | TP layers、MoE token dispatcher、其他布局转换调用点 | `torch.distributed` AR/AG/RS/A2A + 自定义 autograd | 带正确 backward 对偶的 layout tensor |
| `layers.py` | Transformer Attention/MLP、GPT embedding/output、MoE expert | `mappings`、RNG tracker、fused wgrad CUDA extension | TP 参数 shard、局部/归约后的 activation、DDP 参数元数据 |
| `cross_entropy.py` | `LanguageModule.compute_language_model_loss()` 等语言模型 loss 路径 | `VocabUtility` + TP MAX/SUM all-reduce | 每 token loss 与 local logits gradient shard |
| `random.py` | 初始化代码、Transformer activation recompute、TP 参数初始化 | CUDA RNG API、TP activation split/gather | 命名 RNG state、可确定的 recompute 与输入梯度 |

建议按以下顺序阅读源码：

1. `utils.py`：先确认整除、rank→slice 与词表半开区间 `[start,end)`；
2. `mappings.py`：逐个核对 forward collective 与 backward 对偶；
3. `LinearWithGradAccumulationAndAsyncCommunication`：理解 dgrad、wgrad、异步 handle 与 `main_grad`；
4. `ColumnParallelLinear`、`RowParallelLinear`、`VocabParallelEmbedding`：理解参数布局和组合模式；
5. `cross_entropy.py`：跟踪三次 TP `all_reduce` 如何避免 gather 完整 logits；
6. `random.py`：最后理解并行 seed 与 checkpoint recompute；
7. 再进入 [Transformer Core](transformer_core.md)、[GPT 语言模型](gpt_language_model.md) 和 [混合专家](mixture_of_experts.md) 查看实际装配。

## 3. 系统位置与依赖架构

```mermaid
flowchart TB
    Config["ModelParallelConfig<br/>SP、grad fusion、wgrad deferral"]
    State["parallel_state<br/>TP/ETP rank、world size、ProcessGroup"]
    TP["tensor_parallel_primitives"]
    Maps["autograd mappings<br/>AR / AG / RS / A2A"]
    Layers["VocabEmbedding<br/>ColumnLinear / RowLinear"]
    CE["vocab-parallel cross entropy"]
    RNG["RNG tracker<br/>activation checkpoint"]

    Transformer["Transformer Core<br/>Attention / MLP / Block"]
    GPT["GPT embedding / output / loss"]
    MoE["MoE experts / token dispatcher"]
    Pipe["Pipeline schedule<br/>microbatch / recompute / deferred wgrad"]
    DDP["MCore DDP<br/>main_grad / param.allreduce"]
    Opt["Optimizer / DistributedOptimizer"]
    Ckpt["Distributed checkpointing"]
    TE["Transformer Engine backend"]

    Config --> TP
    State --> TP
    TP --> Maps
    Maps --> Layers
    Maps --> MoE
    RNG --> Layers
    Layers --> Transformer
    Layers --> GPT
    Layers --> MoE
    CE --> GPT
    RNG --> Transformer
    RNG --> Pipe
    Pipe --> Transformer
    Layers --> DDP --> Opt
    Layers --> Ckpt
    TE -. "可替换 Column/Row/RNG 实现" .-> Transformer
```

上图中的依赖边界很重要：

- 进程组由 [并行运行时配置](parallel_runtime_configuration.md) 创建；本模块只通过 `get_*_group/rank/world_size()` 消费它们。
- TP collective 发生在**同一 PP stage 内**的 TP group；本模块不发送 pipeline P2P tensor。
- `Transformer` 的 `ModuleSpec` 可把原生 `ColumnParallelLinear`/`RowParallelLinear` 替换为 TE 实现。TE 的 FP8 与通信 overlap 细节见 [Transformer Engine 集成](transformer_engine_integration.md)，不在本文复制。
- `param.main_grad`、`param.allreduce` 与梯度 bucket 的关系见 [分布式数据并行](distributed_data_parallel.md)；optimizer state 分片见 [优化器](optimization.md)。
- 参数 shard 的持久化格式由 [分布式检查点](distributed_checkpointing.md) 解释；本文只列出 TP 层声明的切分轴。

## 4. 统一符号、布局与进程组

### 4.1 符号

| 符号 | 含义 |
|---|---|
| `T` | 普通 tensor model parallel world size |
| `ET` | expert tensor parallel world size |
| `E` | expert model parallel size |
| `P` | pipeline model parallel size |
| `S` | 全局 sequence length；SP rank 通常持有 `S/T` |
| `B` | micro batch size |
| `N` | 展平后的 token 数，常为 `S*B` |
| `H_in`, `H_out` | linear 输入、输出 hidden size |
| `V` | 全局 vocabulary size |
| `r` | 当前 TP local rank，`0 <= r < T` |

除 embedding 的 token id 通常使用 `[B,S]` 外，Transformer hidden states 的主线约定为 sequence-major：

```text
hidden_states : [S, B, H]
linear weight : [H_out, H_in]  # 存的是数学矩阵的转置布局
```

所有等分路径都要求被切维度能被 group world size 整除。`divide()` 会在构造阶段暴露不整除问题；第一维 RS、最后一维 split/RS 也有运行时断言或隐含 reshape 约束。

### 4.2 进程组

| 场景 | rank/world size 来源 | collective group | 语义 |
|---|---|---|---|
| 普通 dense、embedding、CE、默认 mappings | `get_tensor_model_parallel_rank/world_size()` | `get_tensor_model_parallel_group()` | 同一 PP/DP/CP 坐标内沿 TP 维通信 |
| `ColumnParallelLinear(is_expert=True)` / `RowParallelLinear(is_expert=True)` 的参数切片 | `get_expert_tensor_parallel_rank/world_size()` | 层内通常不发起普通 TP collective | expert 权重按 `ET` 切片；token 通信由 MoE 外层显式编排 |
| SP gather/RS 的高级调用 | 默认 TP group，也可传 `group=` | 调用方提供的 group | 支持同样的第一维变换复用于其他通信域 |
| `_AllToAll` | 显式 `group` 参数 | 该显式 group | equal split 或 all-to-all-v；backward 使用反向交换 |

`is_expert=True` 时，`explicit_expert_comm = is_expert and (ET > 1 or E > 1)`。该标志会关闭 dense linear 内建的 dgrad all-reduce、SP gather/RS 和 row 输出归约；调用方必须保证 MoE token dispatcher 与 expert 计算前后完成正确的布局交换。不要把一个普通 dense 层仅通过设置 `is_expert=True` 就当成完整的 expert 并行实现。

### 4.3 参数元数据

TP 参数会携带三个 Python 属性：

```text
tensor_model_parallel : bool
partition_dim         : int
partition_stride      : int
```

`set_tensor_model_parallel_attributes()` 要求属性此前不存在，防止静默覆盖；`set_defaults_if_not_set_tensor_model_parallel_attributes()` 用于给普通参数补默认值；`copy_tensor_model_parallel_attributes()` 在替换或派生 tensor 时传播布局信息。

`param_is_not_tensor_parallel_duplicate()` 用于全局统计：真正 TP-sharded 的参数每个 rank 都是唯一分片，复制参数则只在 TP rank 0 计数。这里的“duplicate”是统计/保存语义，不表示复制参数不参与训练。

Column/Row 权重和 bias 还会设置 `param.allreduce`：普通 dense 参数为 `True`；当 `is_expert=True` 且 `expert_model_parallel_size>1` 时为 `False`。MCore DDP 据此把 expert 参数放入 Expert-DP 而非普通 DP 归约域。Row bias 另带 `sequence_parallel` 属性，供最终梯度处理识别 SP 复制参数。不要在参数替换或权重共享时丢失这些属性。

## 5. 通信映射：forward 与 backward 必须成对设计

### 5.1 autograd 对偶表

`mappings.py` 的关键设计是把通信规则放进 autograd 边。调用层只描述 forward 布局，backward 自动执行数学对偶：

| 公共 wrapper / 内部类 | forward | backward | 典型形状变化 |
|---|---|---|---|
| `copy_to_tensor_model_parallel_region` / `_CopyToModelParallelRegion` | identity | TP `all_reduce(SUM)` | `[S,B,H] -> [S,B,H]` |
| `reduce_from_tensor_model_parallel_region` / `_ReduceFromModelParallelRegion` | TP `all_reduce(SUM)` | identity | `[S,B,H] -> [S,B,H]` |
| `scatter_to_tensor_model_parallel_region` / `_ScatterToModelParallelRegion` | 本地按最后一维 split | TP all-gather 最后一维 | `[S,B,H] -> [S,B,H/T]` |
| `gather_from_tensor_model_parallel_region` / `_GatherFromModelParallelRegion` | TP all-gather 最后一维 | 本地按最后一维 split | `[S,B,H/T] -> [S,B,H]` |
| `scatter_to_sequence_parallel_region` / `_ScatterToSequenceParallelRegion` | 本地按第一维 split | TP all-gather 第一维 | `[S,B,H] -> [S/T,B,H]` |
| `gather_from_sequence_parallel_region(..., True)` / `_GatherFromSequenceParallelRegion` | TP all-gather 第一维 | TP reduce-scatter 第一维 | `[S/T,B,H] -> [S,B,H]` |
| `gather_from_sequence_parallel_region(..., False)` | TP all-gather 第一维 | 本地按第一维 split | 同上；下游计算在各 rank 完全复制时使用 |
| `reduce_scatter_to_sequence_parallel_region` / `_ReduceScatterToSequenceParallelRegion` | TP reduce-scatter 第一维 | TP all-gather 第一维 | `[S,B,H] -> [S/T,B,H]` |
| `all_gather_last_dim_from_tensor_parallel_region` / `_AllGatherFromTensorParallelRegion` | TP all-gather 最后一维 | TP reduce-scatter 最后一维 | `[...,H/T] -> [...,H]` |
| `reduce_scatter_last_dim_to_tensor_parallel_region` / `_ReduceScatterToTensorParallelRegion` | TP reduce-scatter 最后一维 | TP all-gather 最后一维 | `[...,H] -> [...,H/T]` |
| `all_to_all` / `_AllToAll` | `all_to_all_single` | 再做一次 A2A，并交换 input/output split sizes | 第一维按目的 rank 重排 |

两个命名细节容易误导：

- `scatter_to_tensor_model_parallel_region()` 的 forward 是**无通信的本地切片**，不是 reduce-scatter；源码 wrapper 的简写注释不能替代实现语义。
- “gather last dim”底层先用 `all_gather_into_tensor` 沿第 0 维写入连续输出，再 `chunk(dim=0)` 并 `cat(dim=-1)`，因此输入必须 contiguous，且额外布局重排是实现的一部分。

### 5.2 数据流

```mermaid
flowchart LR
    X["复制布局<br/>[S,B,H]"]
    Xh["hidden shard<br/>[S,B,H/T]"]
    Xs["sequence shard<br/>[S/T,B,H]"]
    Full["完整布局<br/>[S,B,H]"]

    X -->|"local split last"| Xh
    Xh -->|"AG last"| Full
    Full -->|"local split first"| Xs
    Xs -->|"AG first"| Full
    Full -->|"RS first"| Xs
    Full -->|"RS last"| Xh
    Xs <-->|"A2A: SP ↔ HP"| Xh
```

`all_to_all_sp2hp()` 把 `[N/T,H]` 转为 `[N,H/T]`：先在本地把 hidden 切成 `T` 份并沿 token 轴拼接，再执行 A2A。`all_to_all_hp2sp()` 做逆变换。它们常用于 token/expert 布局交换；`H` 和 `N` 都必须满足相应等分条件。

### 5.3 first-dim 的不等长 split

`_gather_along_first_dim()` 支持 `output_split_sizes`，`_reduce_scatter_along_first_dim()` 支持 `input_split_sizes`。不传时走等长的 `all_gather_into_tensor`/`reduce_scatter_tensor`；传入时改用 tensor list 版本的 `all_gather`/`reduce_scatter`。约束如下：

- 所有 rank 必须对同一个 group 传入一致的 sizes 列表；
- 当前 rank 的本地第一维必须与对应列表项匹配；
- `use_global_buffer=True` 会从名为 `"mpu"` 的全局 memory buffer 取临时空间，返回值可能在后续复用中被覆盖，不能被长期持有。

## 6. TP linear 的分片数学

### 6.1 Column parallel

全局权重沿 `H_out` 切分：

```text
W = concat(W_0, ..., W_{T-1}, dim=0)
W_r : [H_out/T, H_in]
X   : [S, B, H_in]
Y_r = X W_r^T + b_r : [S, B, H_out/T]
```

每个 rank 独立得到一个输出 feature shard；只有 `gather_output=True` 时才 all-gather 为 `[S,B,H_out]`。反向中，各 rank 的 `dX_r = dY_r W_r` 是同一全局 `dX` 的部分贡献，因此非 SP 路径需要 TP `all_reduce(SUM)`。

### 6.2 Row parallel

全局权重沿 `H_in` 切分，输入也沿相同 hidden 维切分：

```text
W_r : [H_out, H_in/T]
X_r : [S, B, H_in/T]
Z_r = X_r W_r^T : [S, B, H_out]
Y   = sum_r(Z_r) + b
```

因此 row-parallel 的 forward 需要求和，而每个 rank 的 `dX_r = dY W_r` 已经是本地 input shard 的完整梯度，不需要 dgrad all-reduce。若 `input_is_parallel=False`，层会先本地 split 输入最后一维；其 autograd 反向会把各 `dX_r` all-gather 回完整 `dX`。

### 6.3 互补组合

```mermaid
flowchart LR
    In["X<br/>[S,B,H]"]
    Col["ColumnParallelLinear<br/>W1_r: [F/T,H]"]
    Act["逐元素激活<br/>[S,B,F/T]"]
    Row["RowParallelLinear<br/>W2_r: [H,F/T]"]
    Sum["AR 或 RS(first dim)"]
    Out["Y<br/>[S,B,H] 或 [S/T,B,H]"]

    In --> Col -->|"feature shard"| Act --> Row -->|"partial sum"| Sum --> Out
```

这正是 MLP 的常见 `FC1(Column) → activation → FC2(Row)` 结构。Attention 中 QKV 投影通常是 column-parallel，最终 output projection 通常是 row-parallel。实际类由 `ModuleSpec` 动态构造，可能是原生层，也可能是 TE 对应层；装配细节见 [Transformer Core](transformer_core.md)。

## 7. `ColumnParallelLinear`

### 7.1 构造与参数布局

`ColumnParallelLinear(input_size=H_in, output_size=H_out)` 在普通 dense 模式下创建：

```text
weight : [H_out/T, H_in]   partition_dim=0
bias   : [H_out/T]         partition_dim=0
```

`stride>1` 用于交错分片：CPU 初始化先把 master weight 按 `per_partition_per_stride_size` 切块，再取 `weight_list[rank::world_size]`。不要把 `partition_stride` 误解为 tensor 的内存 stride；它描述 checkpoint/初始化的逻辑分片交错。

`skip_weight_param_allocation=True` 时不创建 `self.weight`，forward 必须传入严格为 `[H_out/T,H_in]` 的 `weight`。这用于权重共享或外部管理，但 bias 仍按构造参数决定是否分配。

### 7.2 forward 路径选择

设输入为 `[S,B,H_in]`；开启 SP 时，进入层前通常为 `[S/T,B,H_in]`。

| 条件 | 输入准备 | linear 内通信 | 输出 |
|---|---|---|---|
| `T=1` | 原输入 | 无 | `[S,B,H_out]` |
| `T>1, sequence_parallel=False` | 直接使用复制输入 | 普通 dense 路径在 backward 异步 AR dgrad | `[S,B,H_out/T]` |
| `sequence_parallel=True` | 输入已经沿第一维切分 | forward AG first；backward RS first | `[S,B,H_out/T]` |
| `gather_output=True` | 同上，但 SP 被禁止 | forward 再 AG last；该 gather 的 backward local split | `[S,B,H_out]` |
| `explicit_expert_comm=True` | 外层提供正确布局 | 禁用层内 dgrad/SP collective | local expert shard，交给 MoE 外层 |
| `disable_grad_reduce=True` | 直接使用输入 | 不归约 dgrad；调用者负责补做或融合通信 | `[S,B,H_out/T]` |

`runtime_gather_output` 可在单次 forward 覆盖构造时的 `gather_output`，但不能绕过 `sequence_parallel` 与 gather 不兼容的断言。

### 7.3 bias 与融合

- `skip_bias_add=False`：bias 在 linear 内加入，返回 `(output, None)`；
- `skip_bias_add=True`：linear 不加 bias，返回 `(output, self.bias)`，供上层与 GELU/GeGLU/SwiGLU 等逐元素算子融合；
- `bias=False`：第二返回值自然为 `None`。

相关融合算子见 [融合 Transformer 操作](fused_transformer_operations.md)。调用者必须始终按二元组接收返回值，不能把层当作只返回 tensor 的 `torch.nn.Linear`。

### 7.4 dgrad、wgrad 与通信重叠

`LinearWithGradAccumulationAndAsyncCommunication` 手写三类梯度：

```text
grad_input  = grad_output @ weight
grad_weight = grad_output^T @ total_input
grad_bias   = sum(grad_output, dim=0)
```

SP 与普通 TP 的 backward 时序不同：

```mermaid
sequenceDiagram
    participant B as Autograd backward
    participant TP as TP ProcessGroup
    participant GEMM as CUDA GEMM / fused wgrad
    participant Buf as weight.main_grad

    alt sequence_parallel=True
        B->>TP: async AG input activation（first dim）
        B->>GEMM: 计算 grad_input = dY @ W
        B->>TP: 等待 activation AG（仅在要算 wgrad 时）
        B->>TP: async RS grad_input（first dim）
        B->>GEMM: 计算或累加 wgrad
        B->>TP: wait RS，返回 [S/T,B,H_in]
    else allreduce_dgrad=True
        B->>GEMM: 计算 local grad_input
        B->>TP: async AR grad_input
        B->>GEMM: 计算或累加 wgrad
        B->>TP: wait AR，返回完整 grad_input
    else 无层内 dgrad 通信
        B->>GEMM: 计算 grad_input 与 wgrad
    end
    GEMM->>Buf: gradient_accumulation_fusion 时直接写 main_grad
```

源码依赖提交顺序来争取 overlap，并建议设置：

```bash
CUDA_DEVICE_MAX_CONNECTIONS=1
```

未设置通常影响性能而非数学正确性。贡献者不能据此省略 `handle.wait()`；handle 的生命周期仍定义了输出可读的边界。

`gradient_accumulation_fusion=True` 时，`fused_weight_gradient_mlp_cuda` 直接把 wgrad 累加到 `weight.main_grad`，避免独立的 add kernel。它要求扩展可用，且 `main_grad.dtype` 只能是 FP32、FP16 或 BF16。与 DDP hook 的协调方式见 [分布式数据并行](distributed_data_parallel.md)：必要时函数返回 dummy `grad_weight`，确保 backward hook 在主反向线程执行，避免 overlap grad reduce 时死锁。

### 7.5 frozen weight 与延迟 wgrad

当 `weight.requires_grad=False` 时，层切换到 `LinearWithFrozenWeight`：forward 只保存 `weight`，不保存 input activation；backward 只算 dgrad，不算 wgrad/bias grad。SP wrapper 仍通过 `gather_from_sequence_parallel_region()` 保持 forward AG / backward RS 的布局对偶。

当 `defer_embedding_wgrad_compute=True` 时，常见于最后一个 PP stage 上与输入 embedding 共享的输出层：

- forward 把 `input_parallel` 放入 `embedding_activation_buffer`；
- backward 把 `grad_output` 放入 `grad_output_buffer`，在 deferral limit 未达到时跳过 wgrad GEMM；
- pipeline flush 阶段由外层代码消费成对 buffer，再计算延迟的 embedding wgrad。

`wgrad_deferral_limit=0` 表示不限制缓冲的 microbatch 数。该模块只负责保存和跳过，真正的 flush 编排属于流水线/模型集成；配置约束见 [并行运行时配置](parallel_runtime_configuration.md)。两个 buffer 必须按同一 microbatch 次序推进，否则 activation 与 `grad_output` 会错配。

## 8. `RowParallelLinear`

### 8.1 参数与 forward

`RowParallelLinear(input_size=H_in, output_size=H_out)` 创建：

```text
weight : [H_out, H_in/T]   partition_dim=1
bias   : [H_out]           不切分
```

forward 的完整过程：

```mermaid
flowchart TD
    X["input"] --> Par{"input_is_parallel?"}
    Par -->|"否"| Split["local split last dim<br/>[S,B,H_in/T]"]
    Par -->|"是"| Local["直接使用 local input shard"]
    Split --> MM["local GEMM<br/>[S,B,H_out]"]
    Local --> MM
    MM --> Mode{"输出模式"}
    Mode -->|"dense, SP off"| AR["TP all-reduce SUM"]
    Mode -->|"dense, SP on"| RS["TP reduce-scatter first dim"]
    Mode -->|"explicit expert"| Raw["保留 partial output"]
    AR --> Bias["加 bias 或返回 bias"]
    RS --> Bias
    Raw --> Bias
```

输出形状：

- 普通 TP：`[S,B,H_out]`，各 TP rank 都持有相同结果；
- SP：`[S/T,B,H_out]`，每个 rank 持有不同 sequence shard；
- explicit expert：`[S,B,H_out]` 形状的局部 partial sum，语义上尚未归约。

`sequence_parallel=True` 强制要求 `input_is_parallel=True`，因为 row 层期望输入已经是 hidden shard `[S,B,H_in/T]`；若先按 sequence 切分，局部 GEMM 将缺少所需 token/hidden 布局。

### 8.2 backward 对偶

- 普通 TP 的 forward AR 对应 backward identity；local linear 直接产生 `[S,B,H_in/T]` 的 dgrad。
- SP 的 forward RS first 对应 backward AG first：上游 `[S/T,B,H_out]` 梯度先恢复为 `[S,B,H_out]`，再做本地 dgrad/wgrad GEMM。
- 若本层自己执行了输入 last-dim split，该 split 的 backward 会 AG last，把各 local dgrad 拼回 `[S,B,H_in]`。

row bias 不分片，只能在 TP 求和/RS 之后加入。否则每个 rank 都加一次 bias，AR 后会变成 `T*bias`。`skip_bias_add=True` 把 bias 留给通信后的上层融合，是正确性和性能都相关的接口契约。

## 9. `VocabParallelEmbedding`

### 9.1 词表分片

每个 TP rank 持有连续词表区间：

```text
V_local = V / T
vocab_start_index = r * V_local
vocab_end_index   = (r + 1) * V_local
weight_r          : [V_local, H]
```

`VocabUtility` 使用半开区间 `[start,end)`；`V` 必须能被 `T` 整除。embedding 的 checkpoint shard 允许 global shape mismatch，以支持加载词表大小变化后的 checkpoint，但这不等于运行时 lookup 可以接受越界 token。

### 9.2 lookup 与通信

输入通常是 token ids `[B,S]`：

1. 当前 rank 标记不属于本地 vocab range 的 id；
2. 本地 id 减去 `vocab_start_index`，被 mask 的位置临时置 0；
3. 对本地 `weight_r` 做 embedding lookup；
4. 把非本地 token 的输出置 0；
5. 沿 TP group 求和，因此恰好只有拥有该 token 的 rank 提供非零向量。

```mermaid
flowchart LR
    IDs["token ids [B,S]"] --> Range["rank r 的 [v_start,v_end)"]
    Range --> Mask["mask 非本地 id<br/>本地 id 减 v_start"]
    Mask --> Lookup["weight_r lookup<br/>[B,S,H]"]
    Lookup --> Zero["非本地位置清零"]
    Zero --> Comm{"reduce_scatter_embeddings?"}
    Comm -->|"False"| AR["TP AR SUM<br/>[B,S,H]"]
    Comm -->|"True"| Trans["transpose [B,S,H] -> [S,B,H]"]
    Trans --> RS["TP RS first<br/>[S/T,B,H]"]
```

`deterministic_mode=True` 使用 `self.weight[masked_input]`，避免 `F.embedding` 在该版本路径中的非确定性 backward；这通常更适合测试而非最高吞吐训练。

## 10. Vocab-parallel cross entropy

### 10.1 输入输出契约

```text
vocab_parallel_logits : [S, B, V/T]
target                 : [S, B]，值域 [0,V)
loss                   : [S, B]
```

loss 在每个 TP rank 上都可用，但 logits 始终保持词表分片，避免构造完整 `[S,B,V]` tensor。

### 10.2 forward：三次全局归约

数值稳定 softmax 需要全局最大值和全局指数和。具体流程是：

```mermaid
sequenceDiagram
    participant R as 每个 TP rank
    participant G as TP ProcessGroup

    R->>R: logits 转 FP32，求 local max [S,B]
    R->>G: all_reduce MAX(logits_max)
    G-->>R: global max
    R->>R: logits -= global max
    R->>R: mask target，提取本地 predicted_logit 或 0
    R->>R: exp(logits)，求 local sum_exp
    R->>G: all_reduce SUM(predicted_logits)
    G-->>R: 全局 target logit
    R->>G: all_reduce SUM(sum_exp_logits)
    G-->>R: 全局 softmax 分母
    R->>R: loss = log(global sum_exp) - predicted_logit
    R->>R: 保存本地 softmax shard、target mask 与本地 target index
```

`calculate_predicted_logits()` 会原地减 max、原地 `exp`，`calculate_cross_entropy_loss()` 又原地归一化为 softmax。不要在调用后假定传入 logits 的底层存储仍保留原值；若同一 tensor 还要被其他分支使用，应在上层明确复制并验证 dtype/alias 行为。

### 10.3 backward

每个 rank 已保存自己的 softmax shard，因此 backward 不再通信：

```text
grad_logits_r = softmax_r
if target 属于 rank r:
    grad_logits_r[target_local] -= 1
grad_logits_r *= grad_output[..., None]
```

`target` 与 `label_smoothing` 不求梯度。forward 的三次 collective 已让每个 local shard 拥有计算其梯度所需的全局标量。

### 10.4 label smoothing 注意项

`label_smoothing=0` 表示关闭；非零时必须满足 `0 < alpha < 1`。v0.10 实现中变量 `vocab_size` 取自 `exp_logits.size(-1)`，即本地 partition vocab size `V/T`，且 `mean_log_probs` 也在本地 shard 上求均值。维护者若要把公式改成全局 `V`，不能只替换一个常量；还要同步设计跨 rank 的均值归约，并验证 fused/unfused 两条实现及 backward 一致性。

融合版本共享 `VocabParallelCrossEntropy` 的静态步骤；启用条件与 kernel 见 [融合 Transformer 操作](fused_transformer_operations.md)。

## 11. 权重初始化与 checkpoint shard

### 11.1 CPU 与 GPU 初始化

GPU 路径直接分配 local shard，并在相应 RNG tracker 的 `fork()` 中调用 `init_method`：普通 TP 权重使用 model-parallel RNG，expert 权重使用 expert-parallel RNG。

CPU 路径在每个 rank 上构造 FP32 master weight `[H_out,H_in]`，执行一次 `init_method`，转换到 `params_dtype` 后再按 `partition_dim` 与 `stride` 取本 rank 分片。这条路径显存友好且便于测试 master weight，但会在每个进程重复占用 CPU master weight 和初始化计算。

### 11.2 sharded state dict

| 模块 | checkpoint 切分轴 | bias | 特殊规则 |
|---|---:|---|---|
| `VocabParallelEmbedding` | `weight: dim 0` | 无 | `allow_shape_mismatch=True` |
| `ColumnParallelLinear` | `weight: dim 0` | `bias: dim 0` | 输出 feature/vocab shard |
| `RowParallelLinear` | `weight: dim 1` | 不切分 | bias 在每个 TP rank 复制 |

`get_extra_state()` 返回 `None`、`set_extra_state()` 忽略输入，并通过 load pre-hook 补 `_extra_state`，目的是与 TE state dict 接口兼容。不要把 `_extra_state` 当作原生 TP 层的可持久化运行时状态。

## 12. CUDA RNG：并行维度上的可复现性

### 12.1 三条 RNG 流

`model_parallel_cuda_manual_seed(seed)` 必须在 model-parallel 初始化之后调用，并取代后续直接调用 `torch.cuda.manual_seed()`：

| tracker name | seed 公式 | 跨 rank 共享关系 | 典型用途 |
|---|---|---|---|
| `data-parallel-rng` | `seed` | 同一 model-parallel group 内相同 | 非 TP 区域的 dropout 等复制计算 |
| `model-parallel-rng` | `seed + 2718 + tp_rank` | TP rank 间不同、对应 DP 副本间相同 | TP 区域初始化/dropout |
| `expert-parallel-rng` | `seed + 1024 + 100*ep_rank + etp_rank` | expert model/tensor rank 间不同，对应 expert-DP 副本间相同 | MoE expert 参数和随机算子 |

`CudaRNGStatesTracker.fork(name)` 的过程是：保存当前默认 CUDA RNG → 切到命名 state → 执行上下文 → 把推进后的 state 写回 tracker → 恢复原默认 state。若上下文期间 CPU RNG 发生变化，会记录 warning，因为该 context 只承诺管理 GPU RNG。

`initialize_rng_tracker(use_te_rng_tracker=True)` 需要 Transformer Engine `>=1.5`，可选择 cudagraph/FP8 友好的 `TECudaRNGStatesTracker`。tracker 是进程内单例且只初始化一次；首次创建后再改变参数不会自动替换实现。

### 12.2 RNG 关系图

```mermaid
flowchart TB
    Seed["用户 seed"]
    DP["data-parallel-rng<br/>同模型分片共享"]
    TP0["model-parallel-rng<br/>tp_rank 0"]
    TP1["model-parallel-rng<br/>tp_rank 1..."]
    EP0["expert-parallel-rng<br/>ep/etp 坐标 0"]
    EP1["expert-parallel-rng<br/>其他 ep/etp 坐标"]

    Seed --> DP
    Seed -->|"+2718+tp_rank"| TP0
    Seed -->|"+2718+tp_rank"| TP1
    Seed -->|"+1024+100*ep_rank+etp_rank"| EP0
    Seed -->|"+1024+100*ep_rank+etp_rank"| EP1
```

## 13. Activation checkpoint 与 RNG 重放

`checkpoint(function, distribute_saved_activations, *args)` 与普通 activation checkpoint 的差异是：它同时保存默认 CPU RNG、默认 CUDA RNG 和 tracker 中所有命名 CUDA RNG。

```mermaid
sequenceDiagram
    participant A as Autograd
    participant C as CheckpointFunction
    participant F as run_function
    participant TP as TP ProcessGroup
    participant RNG as CPU/CUDA/tracker RNG

    A->>C: forward(function, distribute, args)
    C->>RNG: 保存 forward 前三类 RNG state
    C->>F: torch.no_grad() 执行 forward
    opt distribute_saved_activations
        C->>C: 把 args[0] 展平并仅保留本 rank 的 1/T chunk
    end
    C-->>A: outputs；保存输入而不保存中间 activation

    A->>C: backward(grad_outputs)
    opt activation 已分布保存
        C->>TP: AG 一维 chunks，恢复 args[0] 原 shape
    end
    C->>RNG: 保存当前 backward RNG state
    C->>RNG: 恢复 forward 前 RNG state
    C->>F: enable_grad() 重算 forward
    C->>RNG: 恢复进入 backward 时的 RNG state
    C->>A: 对 tensor outputs 调 backward，返回输入 grads
```

关键约束：

- `distribute_saved_activations=True` 只切分 `args[0]`，并按**展平元素数**均分，不保留语义维度；其 `numel` 必须能被 `T` 整除。
- backward 前通过 TP all-gather 恢复完整 tensor，再 reshape 为原始形状；这节省保存 activation 的显存，但增加一次通信。
- 该实现不兼容 `torch.autograd.grad()`，应使用 `.backward()`。
- 非 tensor outputs 会在重算后从 backward 输入中滤除；自定义 `run_function` 的输出结构应稳定。
- forward 与 recompute 之间不能改变参与函数的参数、并行 group 或控制流，否则即使 RNG 相同也不能保证梯度等价。

## 14. 在 Transformer、GPT 与 MoE 中的关键调用关系

### 14.1 Dense Transformer

典型调用关系如下；`build_module()`/`ModuleSpec` 会让具体类在运行时解析：

```text
TransformerBlock.forward
  └─ TransformerLayer.forward
       ├─ SelfAttention.forward
       │    ├─ linear_qkv        -> ColumnParallelLinear 或 TEColumnParallelLinear
       │    ├─ core_attention
       │    └─ linear_proj       -> RowParallelLinear 或 TERowParallelLinear
       └─ MLP.forward
            ├─ linear_fc1        -> ColumnParallelLinear 或 TEColumnParallelLinear
            ├─ activation/fusion
            └─ linear_fc2        -> RowParallelLinear 或 TERowParallelLinear
```

SP 时，常见稳态布局是：

```text
LayerNorm/残差区域 : [S/T,B,H]
Column forward     : AG first -> [S,B,H] -> GEMM -> [S,B,F/T]
Row forward        : local GEMM -> [S,B,H] -> RS first -> [S/T,B,H]
```

这样 LayerNorm、dropout、残差等复制算子只处理 `S/T` token，而 Column→Row 之间保留 hidden shard，不做多余的完整 hidden gather。

### 14.2 GPT embedding、输出与 loss

```text
GPTModel.forward
  ├─ LanguageModelEmbedding
  │    └─ VocabParallelEmbedding
  ├─ TransformerBlock
  ├─ output_layer
  │    └─ ColumnParallelLinear（常沿 vocab 输出维切分，不 gather）
  └─ compute_language_model_loss
       └─ vocab_parallel_cross_entropy
```

输出层若保持 `[S,B,V/T]`，可直接进入 vocab-parallel CE，避免一次代价很高的 vocab all-gather。embedding/output 权重共享与 pipeline stage 布置由 [GPT 语言模型](gpt_language_model.md) 负责，词表切片和 loss collective 则由本文模块负责。

### 14.3 MoE

MoE 有两类通信，不应混为一谈：

- token dispatcher 的 A2A/AG 把 token 发往拥有目标 expert 的 rank；
- expert 内部 Column/Row 或 grouped linear 再按 `ET` 切分权重和计算。

`all_to_all_sp2hp()`/`all_to_all_hp2sp()` 可在 sequence-parallel 与 hidden-parallel token 布局间转换；`_AllToAll.backward()` 交换 split sizes 以执行逆路由。Top-K 路由、容量、重复 token 和 expert-DP group 的细节见 [混合专家](mixture_of_experts.md)。

## 15. Microbatch 与流水线时序

本模块没有 PP send/recv，但每个 microbatch 在一个 PP stage 内会穿过多次 TP collective。TP group 中所有 rank 必须以相同顺序执行这些 collective；不同 rank 若因条件分支跳过一次 AG/RS/AR，会在当前或随后 collective 上挂起。

```mermaid
sequenceDiagram
    participant Prev as 前一 PP stage
    participant S as 当前 PP stage 的 scheduler
    participant TP as 本 stage 全部 TP ranks
    participant Next as 后一 PP stage

    Prev->>S: recv activation（microbatch m）
    S->>TP: forward：Column AG/GEMM → Row GEMM/AR或RS
    TP-->>S: 本 stage output
    S->>Next: send activation（microbatch m）

    Next->>S: recv output grad（microbatch m）
    S->>TP: backward：Row 对偶通信/GEMM
    S->>TP: Column dgrad AR或RS 与 wgrad GEMM overlap
    TP-->>S: input grad
    S->>Prev: send input grad（microbatch m）

    opt 最后 stage 且 defer_embedding_wgrad_compute
        S->>S: 保存 activation/grad_output，暂不算 output embedding wgrad
        S->>TP: pipeline flush 时批量完成 deferred wgrad
    end
```

在 1F1B 或 interleaved schedule 中，不同 PP stage 可以处理不同 microbatch，但**同一 stage 的 TP ranks 必须对当前 model chunk 和 microbatch 保持锁步**。microbatch 数量和 ramp-up 规则见 [Microbatch 调度](microbatch_scheduling.md)；PP/VPP 配置和同步 hook 见 [并行运行时配置](parallel_runtime_configuration.md)。

## 16. 配置矩阵与不变量

| 配置/参数 | 影响 | 必须满足 |
|---|---|---|
| `tensor_model_parallel_size=T` | 所有普通 TP shard 与 group 大小 | `H_in`、`H_out`、`V` 等相应切分维可整除 |
| `sequence_parallel=True` | Column AG/RS dgrad；Row RS/AG output grad | `T>1`；Row 要求 `input_is_parallel=True`；Column 不可 `gather_output=True` |
| `gradient_accumulation_fusion=True` | wgrad GEMM 直接累加 `weight.main_grad` | CUDA 扩展存在；支持的 main-grad dtype；DDP 已正确建立 main_grad |
| `defer_embedding_wgrad_compute=True` | 暂存多个 microbatch 的 activation/grad_output | 仅合法 pipeline 配置；两个 buffer 同序；flush 必须消费 |
| `disable_grad_reduce=True` | Column 不归约 dgrad | 上层必须延迟并补做正确归约，典型为 adapter 梯度融合 |
| `is_expert=True` | 使用 ETP rank/world size，expert RNG 和显式通信模式 | MoE 外层必须完成 token/layout collective |
| `reduce_scatter_embeddings=True` | embedding 从 `[B,S,H]` 转为 SP `[S/T,B,H]` | 输入前两维语义是 `[B,S]`；`S` 可被 group size 整除 |
| `use_cpu_initialization=True` | 每 rank 构造 master weight 后切片 | CPU 内存足够；所有 rank 的 `init_method` 确定且一致 |

`allreduce_dgrad` 与 `sequence_parallel` 是互斥方案：前者返回复制的完整 dgrad，后者返回 sequence shard dgrad。代码在构造和 backward 中都维护该不变量。

## 17. 易错点与故障定位

### 17.1 形状和布局

- 把 `weight` 写成 `[H_in,H_out]`：MCore 调用 `weight.t()`，实际参数必须遵循 `[H_out,H_in]`。
- 混淆 TP 与 SP：TP hidden shard 通常切最后一维，SP 切第一维；`[S/T,B,H]` 与 `[S,B,H/T]` 元素数相同但语义完全不同。
- 忘记 contiguous：`torch.split` 返回 view，collective 和矩阵布局转换前常需 `.contiguous()`。
- 对 `use_global_buffer=True` 的输出做长期缓存：全局 buffer 可被下一算子复用覆盖。
- all-to-all-v 的 split sizes 在 rank 间不一致：常表现为 NCCL hang，而不是清晰 shape error。

### 17.2 collective 顺序和进程组

- 在同一 TP group 的 rank 上令 `runtime_gather_output`、SP 或 expert 分支不同，会破坏 collective 次序。
- 把 global group、DP group 或 CP group 误传给 first-dim helper，会得到错误 world size，甚至跨 PP stage 通信。
- `world_size==1` 快速路径可能掩盖多卡错误；测试不能只覆盖单卡。
- `disable_grad_reduce=True` 或 explicit expert path 不是“不要梯度”，而是“由外层负责通信”。漏掉外层归约会静默训练出不同结果。

### 17.3 梯度与性能

- 开启 grad accumulation fusion 但扩展缺失会在构造 Column 层时失败。
- `weight.main_grad` 未建立、dtype 不支持或 DDP hook 状态不匹配，会在 backward 才暴露。
- `CUDA_DEVICE_MAX_CONNECTIONS` 未设为 `1` 主要损失 overlap；若结果错误，应先查 shape、group、buffer 生命周期和缺失 wait，而不是把环境变量当正确性修复。
- frozen weight 路径不会产生 bias grad；它的接口目标是与冻结 linear 的统一执行路径，而不是训练 bias-only adapter。
- deferred wgrad 的 buffer 无界增长会耗尽显存；`wgrad_deferral_limit` 与 pipeline flush 频率必须一起评估。

### 17.4 RNG 与 checkpoint

- 在 `model_parallel_cuda_manual_seed()` 后再次调用 `torch.cuda.manual_seed()` 会破坏默认 stream 与 tracker 的共享关系。
- checkpoint recompute 中若使用未注册的自定义 CUDA generator，当前实现不会自动保存它。
- `fork()` 内改变 CPU RNG 只会 warning，不会自动回滚该变化。
- 使用 `.grad()` 触发 checkpoint backward 会直接报不兼容。

### 17.5 版本与接口

- v0.10 根据 PyTorch 版本选择公开 `all_gather_into_tensor`/`reduce_scatter_tensor` 或旧的私有 `_all_gather_base`/`_reduce_scatter_base`；修改兼容层时必须覆盖两套签名。
- `async_grad_allreduce` 已弃用，统一使用 `allreduce_dgrad`；不要在新调用点继续传播旧参数。
- 原生 TP 层的 `tp_comm_buffer_name` 未使用；它主要为 TE 接口兼容存在。

## 18. 贡献指南

修改本模块时，优先维护以下不变量：

1. **先写全局数学，再写 local shard 数学**：明确每个 rank 拥有什么、哪些量是 partial sum、最终在哪个轴恢复或归约。
2. **同时审查 forward 和 backward**：任何新增 layout transform 都必须有正确的 autograd 对偶；A2A-v 还要交换 split sizes。
3. **显式记录 group**：自定义 `autograd.Function.forward()` 若接收 group，应保存到 `ctx`，backward 不要重新猜测当前默认 group。
4. **保持单 rank 快速路径**：`T=1` 应与非并行 PyTorch 参考实现一致，且不发起 collective。
5. **保留参数属性和 checkpoint 轴**：改变 weight layout 时要同步 `_MODEL_PARALLEL_ATTRIBUTE_DEFAULTS`、`sharded_state_dict()`、初始化分片及加载兼容性。
6. **审查 buffer 所有权**：全局临时 buffer、deferred wgrad buffer 和 `main_grad` 都不是普通短生命周期 tensor；文档和测试要覆盖何时可覆盖、何时必须等待。
7. **不要只测 forward**：至少比较 output、dgrad、wgrad、bias grad，并覆盖 frozen weight 与 label smoothing。

建议的测试矩阵：

| 维度 | 最低覆盖 |
|---|---|
| TP size | `T=1`、`T=2`；条件允许再测跨节点 |
| linear | Column/Row，`gather_output`、`input_is_parallel`、`skip_bias_add` |
| SP | 开/关；确认中间 `[S,B,H/T]` 与边界 `[S/T,B,H]` |
| gradient | fusion 开/关、frozen/unfrozen、deferred/non-deferred |
| dtype | FP32、FP16、BF16；融合路径的 `main_grad` dtype |
| collectives | equal split 与 A2A-v/不等长 first-dim split |
| CE | 与 gather 后 `torch.nn.functional.cross_entropy` 对比 output 和 grad |
| RNG/checkpoint | dropout forward 与 recompute bitwise 一致；DP/TP/EP seed 共享关系 |
| checkpoint | Column dim0、Row dim1、embedding vocab resize |

对数值测试，先构造未切分 master weight/reference tensor，再按实现相同轴切到各 rank；不要分别随机初始化各 local tensor后直接与单卡参考比较，否则 RNG 流差异会污染结论。

## 19. 最短心智模型

可以用四句话概括本模块：

1. Column 把输出 feature 切开，backward 要合并 dgrad；Row 把输入 feature 切开，forward 要合并 partial output。
2. SP 用 Column 前的 AG first 与 Row 后的 RS first，把复制算子的 token 激活从 `S` 降到 `S/T`。
3. vocab embedding 用“本地 lookup + 清零 + 求和”，vocab CE 用“全局 max/target/分母归约”，两者都不恢复完整词表参数或 logits。
4. mappings、RNG tracker 和 checkpoint 共同保证这些布局在 backward 与 recompute 中仍然闭合。

沿着以下主链阅读，最容易把实现放回整个系统：

```text
parallel_state / ModelParallelConfig
  -> tensor_parallel.mappings
  -> ColumnParallelLinear + RowParallelLinear
  -> Transformer Attention / MLP
  -> GPT output logits
  -> vocab_parallel_cross_entropy
  -> DDP main_grad / optimizer / distributed checkpoint
```
