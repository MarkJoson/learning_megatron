# 并行运行时配置（Megatron Core v0.10）

`parallel_runtime_configuration` 是 Megatron Core（MCore）分布式执行的“控制平面”：它用 `ModelParallelConfig` 表达并行度、精度和通信策略，用 `RankGenerator` 将全局 rank 空间切分为相互正交的进程组，再通过 `parallel_state` 的查询函数把这些组交给张量并行层、流水线调度、DDP、分布式优化器、MoE 与 Transformer Engine。`ModelType` 则告诉流水线调度当前模型是单栈还是编码器—解码器结构，从而确定跨 stage 传输几个张量及其形状。

本文以源码标签 **`core_v0.10.0`** 为基线，限定为 Megatron Core v0.10 主线。路径、符号和行为均指 `megatron/core`；不混入 `legacy` 目录的参数解析、模型并行状态或调度实现。

## 1. 设计动机

大模型训练同时存在多种彼此独立的切分维度：参数可沿隐藏维切分（TP），层可沿深度切分（PP），序列可沿 token 维切分（CP/SP），样本可复制到多个数据副本（DP），MoE expert 还可单独切分（EP/ETP）。如果每个算子自行推导 rank，容易产生三个问题：

1. 同一个 global rank 在不同通信域中的 local rank 含义不一致；
2. 一处拓扑变更会把 rank 算法散落到线性层、attention、optimizer 和 pipeline schedule；
3. `torch.distributed.new_group` 的创建次序一旦在不同进程上不一致，就可能死锁。

本模块因此采用三层分离：

- **声明层**：`ModelParallelConfig` 描述“想怎样运行”，并尽早拒绝明显不合法的组合；
- **拓扑层**：`RankGenerator` 只做正交 rank 分解，`initialize_model_parallel()` 统一创建所有进程组；
- **消费层**：下游代码只调用 `get_*_group/rank/world_size()`，无需重算 global rank。

另一个重要设计点是：**配置对象与并行状态并非同一个对象**。`initialize_model_parallel()` 不接收 `ModelParallelConfig`，启动代码必须把相同的 TP/PP/CP/EP/ETP 值分别传给配置构造和并行状态初始化。这样使拓扑初始化不依赖具体模型类，但也要求调用方保证两处参数一致。

## 2. 入口符号与代码定位

| 文件 | 入口符号 | 职责 | 主要下游 |
|---|---|---|---|
| `megatron/core/model_parallel_config.py` | `ModelParallelConfig` | 并行、精度、初始化、通信重叠、流水线和 CPU offload 的基础 dataclass | `TransformerConfig`、TP 层、pipeline schedule、TE 封装 |
| `megatron/core/model_parallel_config.py` | `ModelParallelConfig.__post_init__` | 补默认值并校验局部配置约束 | 所有构造 `ModelParallelConfig`/`TransformerConfig` 的路径 |
| `megatron/core/parallel_state.py` | `RankGenerator` | 将笛卡尔 rank 空间按 token mask 生成正交进程组 | `initialize_model_parallel()` |
| `megatron/core/parallel_state.py` | `generate_masked_orthogonal_rank_groups()` | `RankGenerator` 的混合进制分解算法 | `RankGenerator.get_ranks()` |
| `megatron/core/parallel_state.py` | `initialize_model_parallel()` | 校验 world size，构造普通/专家 rank 生成器，按固定顺序创建进程组并注册全局状态 | 全部 `get_*` 查询函数及训练运行时 |
| `megatron/core/parallel_state.py` | `destroy_model_parallel()` | 清空模块级状态并销毁部分辅助 Gloo 组 | 测试隔离、同进程重复初始化 |
| `megatron/core/enums.py` | `ModelType` | 标识单栈、双栈及 RETRO 模型角色 | pipeline tensor-shape 与 schedule 分支 |

推荐从以下调用链开始阅读：

```text
ModelParallelConfig.__post_init__
initialize_model_parallel
  ├─ RankGenerator.__init__
  ├─ RankGenerator.get_ranks
  │    └─ generate_masked_orthogonal_rank_groups
  ├─ torch.distributed.new_group  (所有 rank 以相同顺序调用)
  └─ get_*_group/rank/world_size  (下游只消费，不重新推导)
```

## 3. 系统位置与依赖

```mermaid
flowchart TB
    Launcher["训练启动器<br/>先初始化 torch.distributed"]
    MPC["ModelParallelConfig<br/>静态执行策略"]
    TC["TransformerConfig<br/>模型结构 + 继承并行字段"]
    Init["initialize_model_parallel<br/>运行时拓扑编译"]
    RG["RankGenerator<br/>正交 rank 分解"]
    PS["parallel_state<br/>进程组/全局 ranks/局部 ranks"]
    MT["ModelType<br/>单栈/双栈语义"]

    TP["Tensor Parallel<br/>Linear / mappings / CE / RNG"]
    Pipe["Pipeline schedule<br/>P2P + 1F1B / interleaving"]
    DDP["DDP + DistributedOptimizer<br/>grad RS/AR + param AG"]
    MoE["MoE<br/>token dispatch + expert groups"]
    TE["Transformer Engine<br/>TP overlap + FP8 amax"]
    Model["Transformer / GPT model"]

    Launcher --> MPC
    MPC --> TC
    Launcher --> Init
    Init --> RG --> PS
    TC --> Model
    PS --> TP
    PS --> Pipe
    PS --> DDP
    PS --> MoE
    PS --> TE
    MT --> Pipe
    TP --> Model
    TE --> Model
    Pipe --> Model
```

详细算子实现不在本文重复：

- TP 切分与 autograd 通信见 [张量并行原语](tensor_parallel_primitives.md)；
- Transformer 如何消费这些字段见 [Transformer Core](transformer_core.md)；
- DDP bucket、梯度同步见 [分布式数据并行](distributed_data_parallel.md)；
- optimizer state 分片见 [优化器](optimization.md)；
- expert 路由与 token dispatcher 见 [混合专家](mixture_of_experts.md)；
- TE 的 overlap/FP8 集成见 [Transformer Engine 集成](transformer_engine_integration.md)；
- microbatch 数量 `M` 的计算见 [Microbatch 调度](microbatch_scheduling.md)；
- GPT 模型装配见 [GPT 语言模型](gpt_language_model.md)。

## 4. 核心对象职责

### 4.1 `ModelParallelConfig`：静态策略

`ModelParallelConfig` 是所有 rank 上都应一致的本地 Python dataclass。它不创建进程组，也不持有通信句柄；其作用是把模型构造与 schedule 需要的策略集中到一个对象。`TransformerConfig` 在其上增加 hidden size、layer 数、attention 等结构字段。

#### 并行拓扑字段

| 字段 | 默认值 | 含义与约束 |
|---|---:|---|
| `tensor_model_parallel_size` | `1` | 普通 dense 层的 TP 度 `T`；沿权重/激活隐藏维切分 |
| `pipeline_model_parallel_size` | `1` | 物理 PP stage 数 `P`；`P > 1` 时必须设置 `pipeline_dtype` |
| `virtual_pipeline_model_parallel_size` | `None` | 每个物理 stage 上的虚拟 model chunk 数 `V`；仅 `P > 1` 合法 |
| `sequence_parallel` | `False` | 在 TP 域内沿 sequence 维分摊 LayerNorm/dropout 激活；要求 `T > 1` |
| `context_parallel_size` | `1` | CP 度 `C`；把网络输入的 sequence 维切为 `C` 份 |
| `hierarchical_context_parallel_sizes` | `None` | CP 的分层通信子组大小，例如 `[2, 2, 4]`；各层乘积应覆盖 CP group |
| `expert_model_parallel_size` | `1` | EP 度 `E`；把不同 expert 分配到不同 rank |
| `expert_tensor_parallel_size` | `None` | expert 内部 TP 度 `ET`; `None` 在 `__post_init__` 中变为普通 `T` |
| `moe_extended_tp` | `False` | v0.10 已废弃并被忽略；由 `expert_tensor_parallel_size` 替代 |

这里的 SP 与 CP 都切 sequence，但生命周期不同：CP 在整个 attention 上持有不同上下文块，需要跨 CP rank 交换 K/V 或 dK/dV；SP 是 TP 内部针对 LayerNorm/dropout 等复制算子的临时布局，并在并行 linear 前后用 all-gather/reduce-scatter 转换。

#### 初始化、精度与训练钩子

| 字段 | 默认值 | 运行时作用 |
|---|---:|---|
| `perform_initialization` | `True` | 是否真正初始化权重；确定立即加载 checkpoint 时可关闭 |
| `use_cpu_initialization` | `False` | 在 CPU 建 master weight 后切片，或直接在各 GPU 上按 TP rank 初始化 |
| `fp16` / `bf16` | `False` | 混合精度模式标记；基础类不负责完整的互斥/硬件校验 |
| `params_dtype` | `torch.float32` | 权重创建 dtype |
| `pipeline_dtype` | `None` | PP P2P tensor dtype；`P > 1` 时必填，通常与参数/激活 dtype 一致 |
| `enable_autocast` | `False` | schedule 是否在 `torch.autocast` 上下文中执行 forward step |
| `autocast_dtype` | `None` | 未指定时由 `__post_init__` 设为 `params_dtype` |
| `grad_scale_func` | `None` | loss scaling 回调；输入 loss，返回缩放后的 loss |
| `finalize_model_grads_func` | `None` | 一个 iteration 的反向结束后，统一处理 DP、embedding、SP 等剩余梯度同步 |
| `no_sync_func` | `None` | microbatch 梯度累积阶段抑制 DDP 通信的 context manager 工厂 |
| `grad_sync_func` | `None` | 启动异步梯度同步，如 distributed optimizer 的 reduce-scatter |
| `param_sync_func` | `None` | 启动异步参数 all-gather，常用于预取后续 model chunk |
| `timers` | `None` | MCore timer 工厂/对象 |
| `deterministic_mode` | `False` | 选择可确定但通常较慢的执行路径，主要用于测试和调试 |
| `num_microbatches_with_partial_activation_checkpoints` | `None` | 在最大 outstanding microbatch 窗口内控制部分/完整 activation recompute 的分配 |

四个同步钩子把 pipeline schedule 与 DDP/optimizer 解耦。典型顺序是：非末 microbatch 进入 `no_sync_func`，bucket 就绪后由 `grad_sync_func` 启动异步同步，下一 model chunk 前由 `param_sync_func` 预取参数，最后由 `finalize_model_grads_func` 收尾。具体 buffer 语义见 [分布式数据并行](distributed_data_parallel.md) 与 [优化器](optimization.md)。

#### TP 与融合优化字段

| 字段 | 默认值 | 说明 |
|---|---:|---|
| `gradient_accumulation_fusion` | `False` | 将 weight-gradient 累加融合进 GEMM；依赖相应 CUDA 扩展 |
| `async_tensor_model_parallel_allreduce` | `False` | 已废弃并被忽略 |
| `use_te_rng_tracker` | `False` | 可用时使用 Transformer Engine RNG tracker |
| `tp_comm_overlap` | `False` | 总开关：允许 TP collective 与 linear GEMM 重叠 |
| `tp_comm_bulk_wgrad` | `True` | all-gather 与 activation-gradient GEMM 重叠 |
| `tp_comm_bulk_dgrad` | `True` | reduce-scatter 与 weight-gradient GEMM 重叠 |
| `tp_comm_overlap_ag` | `True` | pipeline 化 all-gather 与 GEMM |
| `tp_comm_overlap_rs` | `True` | pipeline 化 reduce-scatter 与 GEMM |
| `tp_comm_overlap_rs_dgrad` | `False` | pipeline 化 reduce-scatter 与 dgrad GEMM |
| `tp_comm_split_ag` / `tp_comm_split_rs` | `True` | TE 1.6 起已废弃的 split overlap 选项 |
| `tp_comm_atomic_ag` / `tp_comm_atomic_rs` | `False` | TE 1.6 起已废弃的 atomic overlap 选项 |
| `tp_comm_overlap_disable_qkv` | `False` | 只关闭 QKV 的 all-gather→GEMM overlap |
| `tp_comm_overlap_disable_fc1` | `False` | 只关闭 MLP FC1 的 all-gather→GEMM overlap |
| `tp_comm_bootstrap_backend` | `'nccl'` | TP overlap communicator 的 bootstrap backend：`nccl`、`mpi` 或 `gloo` |
| `cross_entropy_loss_fusion` | `False` | 使用 fused cross entropy 实现 |

这些细粒度开关多数只有在 `tp_comm_overlap=True` 且使用支持它们的 TE 版本时生效。废弃字段仍保留是为了配置兼容，不能把“字段存在”理解为“实现仍执行该路径”。

#### 流水线字段

| 字段 | 默认值 | 说明 |
|---|---:|---|
| `variable_seq_lengths` | `False` | 每个 microbatch 的 shape 可变；P2P 前额外通信 shape，固定长度时不要开启 |
| `overlap_p2p_comm` | `False` | 将部分 PP P2P 与计算重叠 |
| `batch_p2p_comm` | `True` | 使用 `torch.distributed.batch_isend_irecv` 合并 P2P；与 `overlap_p2p_comm` 互斥 |
| `batch_p2p_sync` | `True` | batch P2P 后 CUDA synchronize，规避旧 PyTorch 问题 |
| `use_ring_exchange_p2p` | `False` | 使用自定义 `ring_exchange`；要求定制 PyTorch |
| `deallocate_pipeline_outputs` | `False` | activation 发送后释放其伪数据，反向依靠 autograd engine；节省 PP 激活显存 |
| `defer_embedding_wgrad_compute` | `False` | 把 embedding wgrad GEMM 延迟到 pipeline flush，以隐藏 bubble |
| `wgrad_deferral_limit` | `0` | 延迟的 microbatch 上限；`0` 表示全部延迟 |
| `pipeline_model_parallel_split_rank` | `None` | 旧式 encoder/decoder split rank；当前仍用于兼容双栈布局 |
| `overlap_p2p_comm_warmup_flush` | `False` | warmup/flush 也重叠通信；要求 `overlap_p2p_comm=True` 且 `batch_p2p_comm=False` |
| `microbatch_group_size_per_vp_stage` | `None` | 每次连续执行同一 virtual stage 的 microbatch 数；默认设为物理 `P` |

`defer_embedding_wgrad_compute` 只有在 `P > 1`、`gradient_accumulation_fusion=True` 且 `wgrad_deferral_limit >= 0` 时合法。

#### CPU offload 与计时

`cpu_offloading` 是总开关；`cpu_offloading_num_layers` 指定 offload 层数，`cpu_offloading_activations` 与 `cpu_offloading_weights` 分别控制激活和权重。`_cpu_offloading_context` 是内部状态，调用方不应设置。`barrier_with_L1_time=True` 允许一级 timer 插入 barrier；自定义 timer 必须保证所有相关 rank 对称调用，否则会挂起。

### 4.2 `__post_init__`：早期失败与默认值归一化

```mermaid
flowchart TD
    New["构造 ModelParallelConfig"] --> SP{"sequence_parallel?"}
    SP -->|是且 T <= 1| E1["ValueError"]
    SP -->|否/合法| ET{"expert_tensor_parallel_size is None?"}
    ET -->|是| SetET["ET = T"]
    ET -->|否| PP
    SetET --> PP{"P > 1 且 pipeline_dtype is None?"}
    PP -->|是| E2["ValueError"]
    PP -->|否| AC["autocast_dtype ??= params_dtype"]
    AC --> DW{"defer_embedding_wgrad_compute?"}
    DW -->|P == 1 或未开启 grad fusion 或 limit < 0| E3["ValueError"]
    DW -->|合法/关闭| MOE{"E > 1 且 T > 1?"}
    MOE -->|sequence_parallel=False| E4["ValueError"]
    MOE -->|合法| MG["microbatch_group_size ??= P"]
    MG --> WF{"overlap warmup/flush?"}
    WF -->|未开 overlap 或仍开 batch P2P| E5["ValueError"]
    WF -->|合法/关闭| Ready["配置可供模型与 schedule 使用"]
```

注意基础类**不会**检查所有跨字段关系，例如它没有直接拒绝 `overlap_p2p_comm=True` 与 `batch_p2p_comm=True`；该互斥由字段契约和调用路径共同保证。贡献新字段时，不要假设下游一定会替你完成校验。

### 4.3 `RankGenerator`：把 rank 当作多维坐标

定义：

- `T`：tensor parallel size；
- `C`：context parallel size；
- `E`：expert parallel size；
- `D`：data parallel size；
- `P`：pipeline parallel size；
- `O`：encoder/decoder rank 段的 `rank_offset`。

默认 `order="tp-cp-ep-dp-pp"`，左侧维度变化最快。对应 global rank 为：

```text
global_rank = O
            + tp_rank
            + cp_rank * T
            + ep_rank * T*C
            + dp_rank * T*C*E
            + pp_rank * T*C*E*D
```

`RankGenerator.__init__()` 会把未出现在 `order` 中但 size 为 `1` 的维度追加到末尾；size 大于 `1` 却未写入 `order` 会报错。`get_ranks("tp-dp")` 把指定 token 标为 masked 维：masked 坐标在组内变化，未 masked 坐标固定并编号不同的组。底层 `generate_masked_orthogonal_rank_groups()` 通过 prefix product 计算 stride，再以混合进制 `decompose()` 还原各维坐标。

```mermaid
flowchart LR
    Sizes["tp, cp, ep, dp, pp sizes"] --> Order["按 order 形成 shape/stride"]
    Token["group token<br/>如 tp-dp"] --> Mask["布尔 mask"]
    Order --> Mask
    Mask --> GI["分解 group_index<br/>固定未选维度"]
    Mask --> RI["分解 rank_in_group<br/>遍历选中维度"]
    GI --> Dot["坐标 · global_stride"]
    RI --> Dot
    Dot --> Offset["加 rank_offset"]
    Offset --> Groups["List[List[global_rank]]"]
```

`RankGenerator` 内部断言 `ep == 1 or cp == 1`。这不是说整个作业不能同时开启 CP 和 EP；`initialize_model_parallel()` 会建立两个 lattice：普通 decoder generator 使用 CP、令 EP=1，expert generator 使用 EP、令 CP=1。两者必须在 decoder world 上给出相同 PP groups。

#### 16-rank 示例

设 `T=2, C=2, D=2, P=2, E=1`，默认 order，总 world size 为 16：

| 组类型 | 示例 groups | 变化维度 |
|---|---|---|
| TP | `[0,1]`, `[2,3]`, …, `[14,15]` | `tp` |
| CP | `[0,2]`, `[1,3]`, …, `[13,15]` | `cp` |
| DP | `[0,4]`, `[1,5]`, …, `[11,15]` | `dp` |
| PP | `[0,8]`, `[1,9]`, …, `[7,15]` | `pp` |
| DP+CP | `[0,2,4,6]`, `[1,3,5,7]`, `[8,10,12,14]`, `[9,11,13,15]` | `dp-cp` |
| model (`tp-pp`) | `[0,1,8,9]`, `[2,3,10,11]`, `[4,5,12,13]`, `[6,7,14,15]` | `tp-pp` |

这个例子也说明 `order` 是性能参数：将拓扑上相邻、带宽更高的 GPU 放在变化更快的 TP/CP 维，通常能减少跨节点高频通信；但改 `order` 会整体改变 group 成员，必须所有 rank 使用同一个字符串。

### 4.4 `initialize_model_parallel()`：拓扑编译与状态注册

前置条件是默认进程组已经由 `torch.distributed.init_process_group()` 初始化。函数执行以下步骤：

```mermaid
flowchart TD
    Dist["torch.distributed 已初始化"] --> Size["计算 encoder_model_size / decoder_model_size"]
    Size --> Div{"world_size 可整除 total_model_size?"}
    Div -->|否| Fail["RuntimeError"]
    Div -->|是| DP["D = world_size / total_model_size"]
    DP --> Gen["构造 encoder、decoder、expert RankGenerator"]
    Gen --> Check["检查 virtual PP、ET×E×P 整除性及 PP group 一致性"]
    Check --> New["所有 global rank 按同一循环顺序调用 new_group"]
    New --> Store["当前 rank 保存所属 group handle 与 global ranks"]
    Store --> Buffer["初始化 GlobalMemoryBuffer"]
    Buffer --> Ready["下游通过 get_* 查询"]
```

普通 decoder-only 情况下：

```text
world_size = T * P * C * D
D = world_size / (T * P * C)
```

独立 encoder pipeline 存在时：

```text
encoder_model_size = T_enc * P_enc * C
decoder_model_size = T_dec * P_dec * C
total_model_size   = encoder_model_size + decoder_model_size
D                  = world_size / total_model_size
encoder_world_size = encoder_model_size * D
decoder_world_size = decoder_model_size * D
```

encoder 占 global rank 前缀，decoder generator 使用 `rank_offset=encoder_world_size`。`generator_wrapper()` 对 `pp` 组进行拼接；当 encoder 与 decoder 的 TP 度不同，会循环映射 encoder PP ranks 到多个 decoder TP 路径。调用方因此不能假设复杂双栈拓扑下每个 rank 永远只对应一个简单 PP handle。

expert lattice 的 replica 数为：

```text
expert_data_parallel_size
  = decoder_world_size / (ET * E * P)
```

要求 `decoder_world_size` 能被 `ET * E * P` 整除，且 expert 与 non-expert 生成器得到相同的 PP groups。

## 5. 进程组目录与通信原语

### 5.1 普通进程组

| getter / group token | 典型组大小 | 参数/激活关系 | 主要通信原语与消费者 |
|---|---:|---|---|
| `get_tensor_model_parallel_group()` / `tp` | `T` | 权重沿 hidden/vocab 维分片 | `all_reduce`、`all_gather`、`reduce_scatter`、`scatter/gather`；TP linear、vocab CE |
| `get_pipeline_model_parallel_group()` / `pp` | `P`（双栈可拼接） | 不同 stage 持有不同层 | `isend/irecv`、`batch_isend_irecv` 或 `ring_exchange`；activation/gradient P2P |
| `get_data_parallel_group()` / `dp` | `D` | 参数复制，样本不同 | gradient `all_reduce`；不含 CP 的纯 DP 查询 |
| `get_data_parallel_group(with_context_parallel=True)` / `dp-cp` | `D*C` | 权重在 DP 与 CP 都复制 | gradient `all_reduce` 或 distributed optimizer `reduce_scatter` |
| `get_context_parallel_group()` / `cp` | `C` | sequence 分片、权重复制 | attention 的 K/V 与 dK/dV P2P/ring/all-to-all；权重梯度并入 DP+CP 同步 |
| `get_model_parallel_group()` / `tp-pp` | `T*P` | 同一模型副本的 TP×PP ranks | 模型副本级协作/元数据 |
| `get_tensor_and_data_parallel_group()` / `tp-dp` | `T*D` | TP 分片跨 DP 复制 | FP8 amax 等联合 reduction |
| `get_tensor_and_context_parallel_group()` / `tp-cp` | `T*C` | hidden 与 sequence 联合分片 | TP-only amax（含 CP）等联合 reduction |
| `get_amax_reduction_group(with_context_parallel=True)` / `tp-dp-cp` | `T*D*C` | FP8 标定覆盖完整副本域 | FP8 amax `all_reduce` |
| `get_embedding_group()` | 通常 2 | 首尾 PP stage 各有 tied embedding | embedding gradient `all_reduce` |
| `get_position_embedding_group()` | 通常 1 | 通常只有首 stage | 位置 embedding 同步；双栈 split 时可含额外 rank |

CP hierarchy 由 `create_hierarchical_parallel_groups()` 逐层创建。例如 CP group 有 16 个 rank、层级大小 `[2,2,4]` 时，先建相邻 2-rank 子组，再按 stride 2 建第二层 2-rank 子组，最后按 stride 4 建 4-rank 子组。attention 后端可按网络层级选择不同通信方式；此函数只创建组，不决定算法。

### 5.2 Expert 与 partial distributed-optimizer 组

| getter / token | 作用 |
|---|---|
| `get_expert_model_parallel_group()` / expert `ep` | 不同 rank 持有不同 experts；token dispatcher 在此域重排 token |
| `get_expert_tensor_parallel_group()` / expert `tp` | 一个 expert 的权重按 `ET` 切分 |
| `get_expert_tensor_and_model_parallel_group()` / `tp-ep` | expert TP 与 EP 联合域 |
| `get_expert_tensor_model_pipeline_parallel_group()` / `tp-ep-pp` | expert 模型在 TP×EP×PP 上的完整域 |
| `get_expert_data_parallel_group()` / expert `dp` | 同一 expert shard 的复制组，负责 expert gradient 同步 |
| `get_inter_partial_data_parallel_group()` | 多个 partial DistOpt instance 之间的对应 shard 组 |

当 `num_distributed_optimizer_instances=K>1` 时，初始化会从 `dp-cp` ranks 构造 intra-partial 与 inter-partial 组，要求 `D % K == 0`。前者供一个 optimizer instance 内部切分，后者连接不同 instance 的对应 shard。不要用纯 DP getter 请求 partial group；代码明确要求 partial DistOpt 包含 CP 域。

MoE token 的具体 `all_to_all`/`all_gather` 布局与容量处理属于 [混合专家](mixture_of_experts.md)，本模块只保证这些 collective 使用正确的 EP/ET/EDP handle。

### 5.3 backend 与创建顺序

GPU 计算组默认使用 NCCL。DP、DP+CP 与 expert-DP 还建立 Gloo companion group，供 CPU tensor、对象或控制面通信使用。`nccl_communicator_config_path` 可按 `dp`、`dp_cp`、`cp`、`mp`、`tp`、`pp`、`embd`、`tp_dp_cp`、`tp_dp`、`tp_cp`、`exp`、`tp_exp` 设置 `cga_cluster_size`、`max_ctas` 和 `min_ctas`。

初始化中的 group 创建顺序是正确性契约：

1. DP；
2. DP+CP，以及 partial DistOpt 子组；
3. CP 与 hierarchical CP；
4. model (`tp-pp`)；
5. TP；
6. PP、embedding、position embedding；
7. `tp-dp-cp`、`tp-dp`、`tp-cp`；
8. expert EP、ET、ET×EP、ET×EP×PP、expert DP；
9. `GlobalMemoryBuffer`。

每个进程都必须遍历全部 rank lists 并按相同顺序调用 `new_group()`，即使当前 rank 不属于某个组；只有“是否把 handle 保存到模块全局变量”依赖 membership。新增进程组时最危险的错误，是把 `new_group()` 放进仅部分 rank 执行的条件分支。

## 6. 张量形状契约与数据流

记全局 sequence length 为 `S`，micro batch size 为 `B`，hidden size 为 `H`，TP/CP 度分别为 `T/C`。MCore Transformer 主干通常使用 sequence-major activation：`[S, B, H]`。

```mermaid
flowchart LR
    Tok["tokens<br/>[B, S]"] --> CP["CP 切 sequence<br/>每 rank [B, S/C]"]
    CP --> Emb["embedding 后<br/>[S/C, B, H]"]
    Emb --> SP["SP 区域<br/>[S/(C*T), B, H]"]
    SP --> AG["TP all-gather sequence<br/>[S/C, B, H]"]
    AG --> Col["ColumnParallelLinear<br/>[S/C, B, Hout/T]"]
    Col --> Row["RowParallelLinear<br/>local partial [S/C, B, Hout]"]
    Row --> AR["TP all-reduce<br/>[S/C, B, Hout]"]
    Row --> RS["TP reduce-scatter sequence<br/>[S/(C*T), B, Hout]"]
    AR --> P2P["PP P2P 到下一 stage"]
    RS --> P2P
    P2P --> Loss["最后 stage 计算 loss"]
    Loss --> Grad["反向 gradient P2P"]
    Grad --> DPRS["DP+CP grad AR/RS"]
```

关键局部形状如下：

| 位置 | local tensor/weight 形状 | 说明 |
|---|---|---|
| CP 输入 activation | `[S/C, B, H]` | 每个 CP rank 持有不同上下文片段 |
| SP 的 LayerNorm/dropout 区域 | `[S/(C*T), B, H]` | TP ranks 沿当前 CP sequence 片段继续分摊 token |
| `ColumnParallelLinear` weight | `[H_out/T, H_in]` | 输出维分片 |
| `ColumnParallelLinear` output | `[S/C, B, H_out/T]` | 若输入来自 SP，linear 前先 all-gather sequence；是否 gather 输出由接口参数决定 |
| `RowParallelLinear` weight | `[H_out, H_in/T]` | 输入维分片 |
| `RowParallelLinear` input | `[S/C, B, H_in/T]` | 通常直接接 column-parallel 输出 |
| `RowParallelLinear` local partial | `[S/C, B, H_out]` | 各 TP rank 的 GEMM 只是输出和的一部分 |
| row-parallel 非 SP 输出 | `[S/C, B, H_out]` | TP `all_reduce` 后每个 TP rank 复制 |
| row-parallel SP 输出 | `[S/(C*T), B, H_out]` | TP `reduce_scatter` 同时求和并沿 sequence 分片 |
| PP 单栈边界 tensor | `[S/(C*T_sp), B, H]` | `T_sp=T` 当 `sequence_parallel=True`，否则为 1 |

pipeline schedule 的 tensor-shape 逻辑先做 `S // C`，再在 SP 开启时做 `// T`。因此 `S` 必须能被相关切分度整除；linear 的输入/输出维也必须能被相应 TP/ET 度整除。对于 `ModelType.encoder_and_decoder`，encoder sequence 与 decoder sequence 分别执行相同的 `C`、`T` 除法。

双栈且 decoder 做 cross-attention 时，decoder stage 的 PP 边界可能同时处理两个张量：

```text
decoder hidden: [S_dec/(C*T_sp), B, H]
encoder hidden: [S_enc/(C*T_sp), B, H]
```

`variable_seq_lengths=False` 时 schedule 根据配置预分配这些 shape；为 `True` 时 `_communicate_shapes` 先交换 shape 元数据，再分配接收 tensor，代价是每个 P2P 周期多一次控制通信。

## 7. 流水线时序

### 7.1 调度选择

pipeline 调度根据运行时状态选择，而不是只看配置对象：

```text
P == 1                         -> forward_backward_no_pipelining
P > 1 and V is None           -> forward_backward_pipelining_without_interleaving
P > 1 and V is not None       -> forward_backward_pipelining_with_interleaving
```

`ModelType` 决定边界张量数量和 encoder/decoder shape；`ModelType.encoder_or_decoder` 传一个主干 tensor，`encoder_and_decoder` 在 decoder cross-attention 路径可能传 decoder hidden 与 encoder hidden。`retro_encoder`、`retro_decoder` 是 RETRO 角色标记，本文不展开其专用模型实现。

### 7.2 非交错 1F1B

`M` 个 microbatches 在 `P` 个物理 stage 上执行 warmup、steady 1F1B、cooldown。对 PP rank `r`，典型 warmup forward 数为靠近尾 stage 所需的流水线距离（并受 `M` 限制）；稳态每接收/发送一个 forward，就尽快处理一个较早 microbatch 的 backward；最后清空剩余 backward。

```mermaid
sequenceDiagram
    participant P0 as PP rank 0
    participant P1 as PP rank 1
    participant P2 as PP rank 2 / loss

    rect rgb(235, 245, 255)
    Note over P0,P2: Warmup：填充流水线
    P0->>P1: F0 activation
    P1->>P2: F0 activation
    P0->>P1: F1 activation
    end

    rect rgb(235, 255, 240)
    Note over P0,P2: Steady：1F1B，通信可与计算重叠
    P2-->>P1: B0 activation grad
    P1-->>P0: B0 activation grad
    P1->>P2: F1 activation
    P0->>P1: F2 activation
    P2-->>P1: B1 activation grad
    P1-->>P0: B1 activation grad
    end

    rect rgb(255, 245, 235)
    Note over P0,P2: Cooldown：不再发新 forward，排空 backward
    P2-->>P1: remaining B grads
    P1-->>P0: remaining B grads
    end
```

图表示依赖顺序；实现会用 `send_forward_recv_backward`、`send_backward_recv_forward` 等组合操作让相邻方向的 P2P 重叠。`batch_p2p_comm=True` 时使用 `batch_isend_irecv`；`overlap_p2p_comm=True` 时保持异步 handle 并与算子重叠，两者不能同时开启。

### 7.3 虚拟流水线与 microbatch grouping

`V` 把每个物理 rank 上的层拆成多个 model chunks。以 16 层、`P=4, V=2` 为例：

```mermaid
flowchart LR
    R0["rank 0<br/>chunk 0: L1-2<br/>chunk 1: L9-10"]
    R1["rank 1<br/>chunk 0: L3-4<br/>chunk 1: L11-12"]
    R2["rank 2<br/>chunk 0: L5-6<br/>chunk 1: L13-14"]
    R3["rank 3<br/>chunk 0: L7-8<br/>chunk 1: L15-16"]
    R0 --> R1 --> R2 --> R3
    R3 -.->|下一 virtual chunk 绕回| R0
```

交错调度缩短同一物理 rank 两次有用计算之间的空隙，但增加切 chunk、P2P 和参数预取的调度复杂度。`set_virtual_pipeline_model_parallel_rank()` 会在执行不同 model chunk 前更新虚拟 rank；`is_pipeline_first_stage()`/`is_pipeline_last_stage()` 默认同时考虑物理与虚拟 rank。

`microbatch_group_size_per_vp_stage=G` 控制一次在某 virtual stage 连续执行多少 microbatches。默认 `G=P`，倾向 depth-first；较小 `G` 提高 stage 切换频率，可能改善 bubble，但也增加切换与通信开销。它必须与实际 `M`、`P`、`V` 一起压测，不能只凭单个 kernel 吞吐选择。

### 7.4 activation 生命周期与梯度同步

```mermaid
sequenceDiagram
    participant S as Pipeline schedule
    participant M as Model chunk
    participant P as PP peer
    participant D as DDP / grad buffer
    participant O as DistributedOptimizer

    S->>M: forward(microbatch i)
    M-->>S: activation
    S->>P: send_forward(activation, pipeline_dtype)
    opt deallocate_pipeline_outputs
        S->>S: 释放 output 伪数据，保留 autograd 关系
    end
    P-->>S: recv_backward(dOutput)
    S->>M: backward(dOutput)
    M-->>D: 累加 main_grad
    alt 非最后一个累积窗口
        S->>D: no_sync
    else bucket/窗口就绪
        S->>D: grad_sync_func
        D->>O: all-reduce 或 reduce-scatter
        O-->>S: param_sync_func / all-gather 预取
    end
    S->>D: finalize_model_grads_func
```

`deallocate_pipeline_outputs` 是显存优化，不是 detach：错误地切断 autograd graph 会使 backward 无法运行。`defer_embedding_wgrad_compute` 则把 embedding weight-gradient GEMM 移到 flush；它依赖 gradient accumulation fusion，并需要相应 activation/grad buffer 的生命周期覆盖到 flush。

## 8. `ModelType` 的语义

| 枚举值 | 调度语义 | 形状/进程组影响 |
|---|---|---|
| `encoder_or_decoder` | 单一 Transformer stack；GPT、纯 encoder 或纯 decoder 均走这一类 | 每个 PP 边界通常一个 hidden tensor |
| `encoder_and_decoder` | encoder 与 decoder 同时存在 | 结合 split/decoder-start 判断 stage；cross-attention decoder 可接收 decoder 与 encoder 两个 hidden tensors |
| `retro_encoder` | RETRO encoder 角色 | 供相应模型/调度分支识别；不改变 `RankGenerator` 数学 |
| `retro_decoder` | RETRO decoder 角色 | 同上 |

`ModelType` 不创建组，也不决定 TP/PP 数值。它是 pipeline 的数据契约标签：错误地把双栈模型标成 `encoder_or_decoder`，常见结果不是立即报错，而是接收 tensor 数量或 shape 与发送端不一致，最终在 P2P 或 forward 中挂起/报 shape 错误。

## 9. 生命周期与关键调用关系

```mermaid
sequenceDiagram
    participant L as Launcher
    participant TD as torch.distributed
    participant C as ModelParallelConfig
    participant PS as parallel_state
    participant R as RankGenerator
    participant X as 下游模块

    L->>TD: init_process_group()
    L->>C: 构造配置 / __post_init__()
    L->>PS: initialize_model_parallel(sizes...)
    PS->>TD: get_world_size(), get_rank()
    PS->>R: 普通/encoder/expert generators
    loop 固定的 group 类型与 rank lists
        PS->>R: get_ranks(token)
        PS->>TD: new_group(ranks, backend/options)
    end
    L->>X: 构造 Transformer、DDP、optimizer
    X->>PS: get_*_group/rank/world_size()
    L->>X: forward/backward step
    L->>PS: destroy_model_parallel()
```

主要调用关系可概括为：

- `initialize_model_parallel()` → `RankGenerator.get_ranks()` → `generate_masked_orthogonal_rank_groups()`；
- TP `ColumnParallelLinear`/`RowParallelLinear` → TP/ETP world-size 与 rank getter → TP mappings collective；
- pipeline `get_forward_backward_func()` → PP/virtual-PP world-size getter → 选择无 PP、普通 1F1B 或交错 1F1B；
- P2P `_communicate()` → PP group 与 prev/next rank getter；
- DDP/param-grad buffer → DP+CP group；distributed optimizer → 同组 reduce-scatter/all-gather；
- MoE token dispatcher → EP/ETP group；expert gradient → expert-DP group；
- TE FP8 → `get_amax_reduction_group()`，根据 CP 与 `tp_only_amax_red` 选择 TP、TP×DP、TP×CP 或 TP×DP×CP。

## 10. 易错点与诊断

### 配置与拓扑

- **配置/初始化参数漂移**：`config.tensor_model_parallel_size=4`，但 `initialize_model_parallel(tensor_model_parallel_size=2)` 不会被自动发现；模型按 4 切权重而 group 只有 2 个 rank，最终表现为 shape 或 collective 不匹配。
- **world size 公式遗漏 CP 或独立 encoder**：decoder-only 是乘积；独立 encoder+decoder 是两段 model size 之和后再乘 DP。
- **EP 与 CP 误读**：单个 `RankGenerator` 不允许二者同时大于 1，但整个运行时通过普通/专家两个 generator 支持组合；仍需满足 expert lattice 整除性。
- **不一致的 `order`**：所有 rank 必须一致；且非 1 维度必须出现在字符串中。
- **虚拟 PP 只改配置、不初始化状态**：schedule 看 `parallel_state` 的 virtual world size；两处必须一致。

### 进程组与通信

- **部分 rank 才调用 `new_group()`**：这是最典型的初始化死锁来源。membership 只用于保存 handle，不能用于跳过 group creation。
- **拿错 DP group**：开启 CP 后，权重在 CP ranks 间也复制，梯度同步通常应使用 DP+CP；只在纯数据副本语义下使用不含 CP 的 DP group。
- **NCCL/Gloo 混用**：CUDA tensor collective 使用 NCCL；CPU tensor/对象走对应 Gloo companion。不要把 CPU tensor 传给 NCCL group。
- **初始化两次未销毁**：全局 group 变量有 `is None` 断言；单元测试必须在 teardown 调用 `destroy_model_parallel()`。
- **销毁不完整的自定义状态**：新增全局 group/getter 时必须同时更新初始化、销毁和测试隔离路径。

### 形状与流水线

- **`S` 不可整除 `C*T_sp`**：PP 接收端按整数除法预分配 shape，错误往往直到 P2P 才暴露。
- **`pipeline_dtype` 缺失/两端不一致**：`P>1` 构造配置即报错；发送和接收 dtype 不同会破坏数据契约。
- **固定/可变长度设置错误**：实际 microbatch 长度变化却关闭 `variable_seq_lengths` 会接收错误 shape；长度固定却开启会引入无谓控制通信。
- **双栈 `ModelType` 错误**：发送/接收 tensor 数量不一致可能造成 hang，而不只是普通 Python 异常。
- **P2P 模式冲突**：`overlap_p2p_comm` 与 `batch_p2p_comm` 互斥；warmup/flush overlap 还要求前者开启、后者关闭。
- **SP 与 row-parallel 输入契约**：`RowParallelLinear` 开启 SP 时要求 `input_is_parallel=True`，否则构造时报错。

### 性能开关

- **把废弃开关当成有效优化**：`moe_extended_tp`、`async_tensor_model_parallel_allreduce` 被忽略；TE split/atomic flags 还取决于 TE 版本。
- **盲目开启 overlap**：overlap 会增加 stream、buffer 和 communicator 约束；先确认 TE/CUDA/NCCL 版本，再用端到端 step time 验证。
- **timer barrier 不对称**：`barrier_with_L1_time=True` 时，自定义一级 timer 若不是所有组内 rank 对称进入，会直接挂起。

诊断建议按以下顺序进行：先打印 global rank 对应的 `tp/dp/cp/pp/ep` local ranks 和 group global ranks；再核对 `world_size` 公式；随后核对跨 PP 边界的 tensor 数量、shape、dtype；最后才检查 overlap 与 fused kernel。这样能先排除控制平面错误，再进入算子性能问题。

## 11. 贡献指南

### 新增或修改配置字段

1. 在 `ModelParallelConfig` 中给出类型、稳定默认值和能说明生效条件的 docstring；
2. 明确该字段是基础 MCore 字段还是更适合放入 `TransformerConfig`、DDP config 或 optimizer config；
3. 在 `__post_init__` 中完成可本地判断的约束与默认值归一化；
4. 搜索并更新所有消费点，尤其是 schedule、TP layer 与 TE wrapper；
5. 为合法组合、边界值和失败组合各写测试；
6. 若字段废弃，保持兼容默认值并明确“ignored”，不要静默复用成新语义。

### 新增进程组或 rank 维度

1. 先定义数学语义：哪些坐标在组内变化、哪些固定，以及组大小；
2. 优先复用 `RankGenerator.get_ranks(token)`，不要在下游手写 global-rank 算术；
3. 将 `new_group()` 放入所有 rank 都以相同顺序执行的位置；
4. 同时保存 group handle 与必要的 global-rank list，提供带初始化断言的 getter；
5. 若需要 CPU/control collective，增加对应 Gloo group；
6. 为 NCCL options 选择稳定 group key；
7. 更新 `destroy_model_parallel()`，并测试初始化→使用→销毁→再次初始化；
8. 在至少两种 `order`、size=1 退化情况、跨节点 rank 排布和非法整除场景上验证。

### 推荐测试矩阵

| 场景 | 最小断言 |
|---|---|
| `T=1,P=1,C=1,E=1` | 所有 getter 可用，退化 group 大小为 1 |
| `T>1 + SP` | sequence local shape 为 `S/T`，row-parallel 走 reduce-scatter |
| `P>1` | `pipeline_dtype` 必填；首尾 stage、prev/next rank 正确 |
| `P>1,V>1` | schedule 选择 interleaving；virtual first/last 判断正确 |
| `C>1` | PP shape 先除 `C`；梯度使用 DP+CP group |
| `E>1,ET != T` | expert PP groups 与普通 PP groups 一致；expert world 可整除 |
| encoder+decoder | rank offset、拼接 PP group、双 tensor shape 正确 |
| partial DistOpt | `D % K == 0`；intra/inter group membership 正确 |
| teardown | 所有新增全局状态恢复为 `None`，Gloo helper 可安全销毁 |

测试辅助代码应始终使用 MCore 的 `parallel_state` 与主线 schedule，不导入 `legacy`。结构变更后还应运行相应 TP、pipeline、distributed、MoE 单元测试，并用多 rank smoke test 验证 collective 没有 hang。

## 12. 建议阅读顺序

1. `ModelParallelConfig` 字段与 `__post_init__`：先建立“允许哪些组合”的边界；
2. `generate_masked_orthogonal_rank_groups()`：理解混合进制坐标与 mask；
3. `RankGenerator`：理解 `order`、token 和 `rank_offset`；
4. `initialize_model_parallel()`：按创建顺序对照普通、CP、PP、联合与 expert groups；
5. `get_*_group/rank/world_size()` 与 first/last/prev/next stage helpers：理解下游 API；
6. pipeline schedule 的 `get_forward_backward_func()`、tensor-shape 计算与 P2P `_communicate()`：把拓扑映射到时序；
7. [张量并行原语](tensor_parallel_primitives.md) 的 column/row linear 与 mappings：把 group 映射到具体 collective；
8. [分布式数据并行](distributed_data_parallel.md) 和 [优化器](optimization.md)：理解 DP+CP 梯度与参数分片；
9. [混合专家](mixture_of_experts.md) 与 [Transformer Engine 集成](transformer_engine_integration.md)：最后阅读 expert lattice、通信重叠和 FP8 联合 reduction。

## 13. 相关模块文档

- [模型执行参数](model_execution_parameters.md)：inference cache 与 packed sequence 的运行时参数；
- [Microbatch 调度](microbatch_scheduling.md)：global/micro batch 如何决定本模块流水线中的 `M`；
- [分布式数据并行](distributed_data_parallel.md)：DP bucket、no-sync 与梯度通信；
- [张量并行原语](tensor_parallel_primitives.md)：TP shape 变换和 autograd collective；
- [Transformer Core](transformer_core.md)：`TransformerConfig`、attention、MLP、layer/block 结构；
- [混合专家](mixture_of_experts.md)：EP/ETP token dispatch 与 expert 执行；
- [Transformer Engine 集成](transformer_engine_integration.md)：TP overlap、FP8 与 TE 模块；
- [GPT 语言模型](gpt_language_model.md)：GPT 如何消费配置并组织 embedding/decoder/output；
- [优化器](optimization.md)：mixed precision、distributed optimizer 与参数同步；
- [分布式检查点](distributed_checkpointing.md)：并行 shard 的保存、加载与 resharding。
