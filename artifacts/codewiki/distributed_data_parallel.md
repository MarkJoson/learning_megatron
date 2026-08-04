# 分布式数据并行（Megatron Core v0.10）

`distributed_data_parallel` 是 Megatron Core（MCore）的数据并行执行层。它不直接复用 `torch.nn.parallel.DistributedDataParallel` 的 reducer，而是把可训练参数的梯度映射到连续 `main_grad` buffer，按反向传播顺序切成 bucket，并通过 autograd hook 在梯度就绪时发起 `all_reduce` 或 `reduce_scatter`。使用 `DistributedOptimizer` 时，同一套 buffer 还承载参数分片，并以 `all_gather` 在下一轮 forward 前恢复完整参数。

本文以源码标签 **`core_v0.10.0`** 为基线，只讨论 `megatron/core` 中的 MCore 主线。这里的 DDP、流水线调度和优化器关系均不引用或混入 `legacy` 目录实现。

## 1. 设计动机

普通 DDP 可以在参数梯度产生后做数据并行归约，但大模型训练还需要同时解决以下问题：

1. **减少 kernel 与 allocator 开销**：逐参数通信会产生大量小 collective；逐参数分配梯度也不利于连续访问和 optimizer 分片。
2. **隐藏通信延迟**：反向传播大致按模型参数注册顺序的反序产生梯度，应尽早归约已经完成的后层 bucket，而不是等待全部 backward 结束。
3. **支持不同精度**：参数可以是 BF16、FP16 或 FP8 存储，梯度却可能要求 FP32 累加和通信。
4. **支持分布式优化器**：梯度归约的结果只需落到本 rank 的 optimizer shard；更新后的参数 shard 再在下一次 forward 前 all-gather。
5. **适配 PP、VPP、CP 与 MoE**：不同参数需要不同数据并行域；多个 microbatch 必须先本地累加；不同 pipeline stage 的最优通信时机也不同。

因此，本模块把职责分成三层：

- `DistributedDataParallel` 负责包装模型、分类参数、安装 hook，并向流水线调度暴露同步入口；
- `_ParamAndGradBuffer` 负责连续存储、形状 view、padding 与 bucket 划分；
- `_ParamAndGradBucketGroup` 负责“何时可以通信”、collective 选择、异步 handle 与 CUDA stream 协调。

核心不变量是：**训练代码消费 `param.main_grad`，而不是把 `param.grad` 当作长期存储。** Autograd 产生的 `param.grad` 会被 hook 累加进连续 buffer，随后立即清空。

## 2. 系统位置与依赖

```mermaid
flowchart TB
    Train["训练循环 / pipeline schedule"]
    MB["microbatch 数量与 1F1B 时序"]
    PS["parallel_state<br/>DP/CP/EP/partial-DP 进程组"]
    TC["TransformerConfig<br/>per-token loss / PP hooks"]
    Model["Transformer / GPT / MoE 模型"]

    DDP["DistributedDataParallel<br/>包装与 hook 编排"]
    Buf["_ParamAndGradBuffer<br/>连续 param/main_grad 存储"]
    BG["_ParamAndGradBucketGroup<br/>就绪状态与 collective"]
    DistOpt["DistributedOptimizer<br/>optimizer state/param shard"]
    NCCL["torch.distributed / NCCL<br/>AR / RS / AG / broadcast"]
    Final["finalize_model_grads<br/>DP 收口 + SP/PP 特殊梯度"]
    Ckpt["state_dict / distributed checkpointing"]

    MB --> Train
    TC --> Train
    PS --> DDP
    Model --> DDP
    Train -->|forward / backward| DDP
    DDP --> Buf --> BG --> NCCL
    BG <--> DistOpt
    Train --> Final --> DDP
    DDP -->|透明转发模型 state_dict| Ckpt
```

相关模块的细节不在本文重复：

- 并行 rank、DP/CP/EP 组如何生成，见 [并行运行时配置](parallel_runtime_configuration.md)；
- microbatch 数量如何决定，见 [Microbatch 调度](microbatch_scheduling.md)；
- Transformer 参数与 `gradient_accumulation_fusion` 的来源，见 [Transformer Core](transformer_core.md)；
- expert 参数、`param.allreduce=False` 与 token dispatch，见 [混合专家](mixture_of_experts.md)；
- FP8 参数封装，见 [Transformer Engine 集成](transformer_engine_integration.md)；
- optimizer state、master parameter 和参数 shard 更新，见 [优化器](optimization.md)；
- 参数在 checkpoint 中的分片表达，见 [分布式检查点](distributed_checkpointing.md)。

## 3. 入口符号与建议阅读顺序

| 文件 | 入口符号 | 职责 | 关键调用关系 |
|---|---|---|---|
| `distributed/data_parallel_base.py` | `_BaseDataParallel` | DDP/FSDP 类包装器的最小接口；透明转发 `forward` 与 checkpoint API | `forward()` → wrapped `module`; 子类实现同步接口 |
| `distributed/distributed_data_parallel_config.py` | `DistributedDataParallelConfig` | 归约精度、bucket、通信重叠与 DistOpt 策略 | 由 `DistributedDataParallel`、buffer、bucket group 共同消费 |
| `distributed/distributed_data_parallel.py` | `DistributedDataParallel` | 主入口；参数分类、buffer 分配、hook 安装、训练生命周期 API | `__init__()` → `_ParamAndGradBuffer()` → `partition_buckets()` |
| `distributed/distributed_data_parallel.py` | `_make_backward_post_hook()` | 将 `param.grad` 累加到 `param.main_grad`，并报告 bucket 就绪 | hook → `register_grad_ready()` → `start_grad_sync()` |
| `distributed/distributed_data_parallel.py` | `_make_forward_pre_hook()` | 在模块使用参数前等待相应参数 all-gather | pre-hook → `finish_param_sync()` → 可预取下一 bucket group |
| `distributed/param_and_grad_buffer.py` | `_ParamAndGradBuffer` | 一维连续存储、参数 view、padding、bucket 元数据 | `_get()`、`_new_bucket()`、`reset()` |
| `distributed/param_and_grad_buffer.py` | `_ParamAndGradBucket` | 一个 buffer 区间的轻量元数据 | 被 bucket group 与 optimizer 消费 |
| `distributed/param_and_grad_buffer.py` | `_ParamAndGradBucketGroup` | 聚合一个或多个 bucket，维护就绪集合和通信 handle | `start/finish_grad_sync()`、`start/finish_param_sync()` |
| `distributed/param_and_grad_buffer.py` | `partition_buckets()` | 按普通、FP8 或强制单组策略形成通信组 | 返回 `_ParamAndGradBucketGroup[]` |
| `distributed/param_and_grad_buffer.py` | `BufferType` | 区分 `PARAM` 与 `GRAD` buffer view | `_ParamAndGradBuffer._get()` |

建议按以下顺序阅读源码：

1. `_BaseDataParallel`：先明确流水线调度依赖的抽象接口；
2. `DistributedDataParallelConfig`：建立策略开关与运行路径的对应关系；
3. `DistributedDataParallel.__init__()`：理解参数如何进入 dense/expert、dtype buffer 和 bucket group；
4. `_ParamAndGradBuffer.__init__()`：理解一维索引、padding、`param.data`/`main_grad` view；
5. `_make_backward_post_hook()` → `register_grad_ready()` → `start_grad_sync()`：追踪梯度路径；
6. `no_sync()` 与 `finish_grad_sync()`：补上多个 microbatch 和 iteration 收尾；
7. `_make_forward_pre_hook()` → `finish_param_sync()`：最后阅读 DistOpt 参数 all-gather 路径。

下划线开头的类是内部实现，不应被外部训练代码当作稳定公共 API。

## 4. 组件架构

```mermaid
classDiagram
    class MegatronModule
    class _BaseDataParallel {
        +module
        +forward()
        +no_sync()
        +start_grad_sync()
        +finish_grad_sync()
        +zero_grad_buffer()
        +broadcast_params()
    }
    class DistributedDataParallel {
        +ddp_config
        +buffers
        +expert_parallel_buffers
        +bucket_groups
        +expert_parallel_bucket_groups
        +start_param_sync()
        +scale_gradients()
    }
    class _ParamAndGradBuffer {
        +param_data Tensor?
        +grad_data Tensor
        +param_index_map
        +buckets
        +reset()
    }
    class _ParamAndGradBucket {
        +params_list
        +param_data Tensor?
        +grad_data Tensor
        +offset
        +numel_unpadded
        +bucket_id
    }
    class _ParamAndGradBucketGroup {
        +buckets
        +params_with_grad
        +grad_reduce_handle
        +param_gather_handle
        +register_grad_ready()
        +start_grad_sync()
        +finish_param_sync()
    }
    class DistributedDataParallelConfig

    MegatronModule <|-- _BaseDataParallel
    _BaseDataParallel <|-- DistributedDataParallel
    DistributedDataParallel --> DistributedDataParallelConfig
    DistributedDataParallel "1" o-- "0..*" _ParamAndGradBuffer
    _ParamAndGradBuffer "1" *-- "1..*" _ParamAndGradBucket
    DistributedDataParallel "1" o-- "0..*" _ParamAndGradBucketGroup
    _ParamAndGradBucketGroup "1" o-- "1..*" _ParamAndGradBucket
```

`_ParamAndGradBucket` 不拥有独立 tensor allocation；它的 `param_data` 和 `grad_data` 都是全局一维 buffer 的 view。bucket group 也不改变内存布局，只把若干 bucket 的 collective 合并进同一个 `_coalescing_manager`。

## 5. 配置：从策略到通信路径

`DistributedDataParallelConfig` 是无 `__post_init__()` 的 dataclass。字段组合大多在实际路径中以 assertion 约束，因此配置装配端必须主动保证合法性。

| 字段 | 默认值 | 实现效果与约束 |
|---|---:|---|
| `grad_reduce_in_fp32` | `False` | `grad_dtype=torch.float32`；参数仍保留原 dtype |
| `overlap_grad_reduce` | `False` | 为每个可通信 bucket 建立反向就绪触发；collective 使用异步 handle，或 partial DistOpt 使用独立 CUDA stream |
| `overlap_param_gather` | `False` | 仅 DistOpt 路径有效；注册全子模块 forward pre-hook，在真正用参前等待 AG |
| `align_param_gather` | `False` | 由 pipeline schedule 在各 PP stage 对齐启动 AG；pre-hook 不再串行派发下一 bucket |
| `use_distributed_optimizer` | `False` | 梯度从全量 `all_reduce` 改为 `reduce_scatter`，并分配连续 `param_data` 供 AG |
| `num_distributed_optimizer_instances` | `1` | 将 DP 域切成多个 partial DistOpt 实例；要求 `use_distributed_optimizer=True` |
| `check_for_nan_in_grad` | `False` | collective 前用 rerun state machine 校验每个 bucket 的 L2 norm |
| `bucket_size` | `None` | 近似 bucket 元素数上限；默认变为 `max(40_000_000, 1_000_000 * dp_size)` |
| `average_in_collective` | `False` | collective 使用 `ReduceOp.AVG`；否则先乘缩放因子再 `ReduceOp.SUM` |
| `fp8_param_gather` | `False` | 配置上声明以 FP8 做参数 AG；实际 FP8 buffer 以 `torch.uint8` 存储 |

几个重要的派生规则：

- `overlap_grad_reduce=False` 时，构造器会把 `bucket_size` 强制设为 `None`，即每个 dtype buffer 只有一个大 bucket；
- PP rank 大于 0 时也会禁用细粒度 bucketing，因为这些 stage 的 DP 通信通常不在关键路径上；
- `disable_bucketing=True` 同样形成单 bucket，并把跨 dtype bucket 强制合成一个 bucket group；该选项常用于 interleaved schedule 中首个 model chunk 之外的 chunk；
- `overlap_param_gather=True` 隐含要求 `use_distributed_optimizer=True`，否则 bucket group 的参数同步路径会 assertion；
- `num_distributed_optimizer_instances>1` 隐含要求 DistOpt，并需要 `parallel_state` 已创建 intra/inter partial-DP 组。

## 6. 构造过程

### 6.1 参数分类

`DistributedDataParallel.__init__()` 只处理 `requires_grad=True` 的参数。每个参数先初始化：

```text
param.grad_added_to_main_grad = False
```

随后按 `param.allreduce` 分类：

- 属性不存在或为 `True`：进入 `dense_params`；
- `False`：进入 `expert_parallel_params`，使用 Expert-DP 进程组。

这一区分不是“是否通信”，而是“在哪个复制域通信”。MoE expert 权重不应跨不同 expert rank 相加，但同一个 expert 的多个数据副本仍必须归约。

### 6.2 dtype 分组与 buffer 分配

每一类参数再按 `(param_dtype, grad_dtype)` 分组：

```text
param_dtype = actual parameter storage dtype
grad_dtype  = torch.float32 if grad_reduce_in_fp32 else param.dtype
```

Transformer Engine 的 `Float8Tensor` 是特殊情况：公开的 `param.dtype` 是 BF16/FP16 等“计算 dtype”，底层存储却是 `uint8`，因此参数 buffer 的 key 使用 `torch.uint8`；梯度 dtype 仍从公开 dtype 或 FP32 策略推导。

```mermaid
flowchart TD
    P["module.named_parameters()"] --> Req{"requires_grad?"}
    Req -->|否| Skip["不进入 DDP buffer"]
    Req -->|是| Kind{"param.allreduce?"}
    Kind -->|True/缺省| Dense["dense 参数<br/>DP+CP/partial-DP group"]
    Kind -->|False| Expert["expert 参数<br/>Expert-DP group"]
    Dense --> DType["按 param_dtype, grad_dtype 分组"]
    Expert --> DType
    DType --> Buffer["每个 dtype 对创建 _ParamAndGradBuffer"]
    Buffer --> Bucket["逆序参数切 bucket + padding"]
    Bucket --> Group["partition_buckets()"]
    Group --> Hooks["建立 param→bucket group 映射并安装 hooks"]
```

`param_indices` 记录参数在其“公开 dtype”同类参数中的原始序号，用于 native-FP8 模式加载非 native-FP8 checkpoint 时恢复对应关系。它不参与运行时 collective。

## 7. 连续 buffer、张量形状与 padding

### 7.1 形状约定

设某个 dtype 组内参数为 `p_i`，形状为 `S_i`，元素数为 `n_i = numel(S_i)`；padding 后总长度为 `N`，某个 bucket 的 padding 后长度为 `B`，intra DistOpt group 大小为 `D_i`。

| 对象 | 逻辑/物理形状 | 是否分配 | 说明 |
|---|---|---|---|
| `param.data` | `S_i` | 原参数已有；DistOpt 时被重映射 | DistOpt 时是 `param_data[start:start+n_i].view(S_i)` |
| `param.main_grad` | `S_i` | 始终映射 | `grad_data[start:start+n_i].view(S_i)` |
| `_ParamAndGradBuffer.grad_data` | `[N]` | 始终分配 | 同 dtype 组所有梯度及 padding 的连续 CUDA tensor |
| `_ParamAndGradBuffer.param_data` | `[N]` | 仅 DistOpt | full parameter workspace，也是 AG 输出 |
| `bucket.grad_data` | `[B]` | view | bucket 对全局 grad buffer 的一维切片 |
| `bucket.param_data` | `[B]` | DistOpt 时为 view | bucket 对全局 param buffer 的一维切片 |
| `local_data_view` | `[B / D_i]` | view | RS 输出或 AG 输入；由 `shard_buffer()` 等分得到 |

不使用 DistOpt 时，`param_data=None`，原始参数并不会被整理成连续存储；只有 `main_grad` 连续。使用 DistOpt 时，构造器会为每个参数保存旧 `param.data`，把它重映射到 `param_data` 的对应 view，再复制初始化值或 checkpoint 值。FP8 参数通过 `param._data` 完成底层重映射。

### 7.2 索引与对齐

参数按 `params[::-1]` 遍历，使 bucket 次序大致匹配 backward 的梯度产生次序。单个参数不会被切成两个 bucket，因此 `bucket_size` 是近似阈值而非严格上限。

DistOpt 路径还应用两级 padding：

- 参数起点补齐到 64 个元素的倍数，源码意图是让参数起始地址至少满足 128-byte 对齐；
- bucket 末尾补齐到 `lcm(data_parallel_world_size, 128)` 个元素的倍数，同时保证均匀 RS/AG 分片和 bucket 起始地址对齐。

因此：

```text
numel_unpadded = Σ bucket 内真实参数元素数
numel          = 包含参数间和 bucket 尾部 padding 的总长度
numel_unpadded <= numel
numel % data_parallel_world_size == 0   # 仅 DistOpt
```

`bucket.numel_unpadded` 用于区分真实元素与通信 padding，`bucket.offset` 则让 `DistributedOptimizer` 能把 bucket shard 映射回完整 grad buffer。修改布局代码时必须保持 `param_index_map`、`bucket_indices`、view 与 optimizer range 的同一索引系。

### 7.3 shared embedding 的独立 bucket

当参数带有 `shared_embedding=True` 且启用 DistOpt 时，它被单独切成 bucket。这样 PP 首尾 stage 对共享 embedding 使用一致的 optimizer-state 分片，可让 DP `reduce_scatter` 排在 embedding 专用 `all_reduce` 之前；否则不同 stage 的 bucket 边界可能不一致并破坏 collective 次序或分片对应关系。

### 7.4 bucket group 的合并策略

`partition_buckets()` 在内存 bucket 之上再建立通信组：

1. `force_single_bucket_group=True`：所有 dtype buffer 的所有 bucket 合成一个 group；
2. 不含 FP8 buffer：每个 bucket 独立成组，以获得最细的 backward overlap；
3. 含 FP8 buffer：前 `N-1` 个 FP8 bucket 各自成组，所有非 FP8 bucket 合并到最后一个 FP8 bucket group。

第三种策略针对“FP8 weight + BF16 bias”模型。bias 通常较小；把它们与最后一个、即靠近模型开头的 FP8 bucket 合并，既减少 back-to-back NCCL kernel，又不会让模型尾部 FP8 bucket 等待模型开头的 bias 梯度，从而保留早期 overlap。

## 8. 梯度数据流

### 8.1 从 autograd 到 `main_grad`

构造器通过 `param.expand_as(param).grad_fn.next_functions[0][0]` 取得每个叶子参数的 gradient accumulator，并注册 backward post-hook。`self.grad_accs` 持有 accumulator 引用，防止 hook 因对象离开作用域而失效。

hook 执行时：

1. 检查参数是否属于某个 bucket group；
2. 如果梯度尚未由融合 kernel 写入 `main_grad`，执行 `param.main_grad.add_(param.grad.data)`；
3. 设置 `param.grad=None`，避免保留第二份完整梯度；
4. 开启 `overlap_grad_reduce` 时调用 `register_grad_ready(param)`。

`param.grad_added_to_main_grad=True` 表示 weight-gradient fusion 已直接累加到 `main_grad`，hook 不应重复相加。`zero_out_wgrad=True` 是特殊路径，会允许 hook 处理当前 `param.grad`。贡献新 fused kernel 时，必须与这两个标记的语义一致。

```mermaid
flowchart LR
    BW["autograd backward<br/>产生 param.grad: S_i"]
    Hook["backward post-hook"]
    Main["param.main_grad: S_i<br/>grad_data 的 view"]
    Clear["param.grad = None"]
    Ready["register_grad_ready(param)"]
    Full{"group 内全部参数已就绪?"}
    Scale["bucket gradient scaling / NaN check"]
    AR["all_reduce [B]"]
    RS["reduce_scatter [B] → [B/D_i]"]

    BW --> Hook
    Hook -->|未被 fusion 预先累加| Main
    Hook --> Clear --> Ready --> Full
    Full -->|否| Wait["等待同组其他参数"]
    Full -->|是| Scale
    Scale -->|普通 optimizer| AR
    Scale -->|DistributedOptimizer| RS
```

### 8.2 microbatch 累加与 `no_sync()`

一个 global batch 含 `M` 个 microbatch 时，前 `M-1` 次 backward 只应本地累加。`DistributedDataParallel.no_sync()` 将所有 dense/expert bucket group 的 `is_last_microbatch` 设为 `False`；hook 仍把每次 `param.grad` 加入 `main_grad`，但 `register_grad_ready()` 不登记就绪，也不会提前通信。退出 context 后恢复为 `True`，最后一个 microbatch 的梯度就绪事件才能触发 bucket collective。

```mermaid
sequenceDiagram
    participant S as Pipeline schedule
    participant A as Autograd hook
    participant B as BucketGroup
    participant C as NCCL
    participant F as finalize_model_grads

    S->>B: no_sync().__enter__()<br/>is_last_microbatch=False
    loop microbatch 0 .. M-2
        S->>A: backward()
        A->>A: param.grad → add_ main_grad<br/>param.grad=None
        A-->>B: 不登记 ready
    end
    S->>B: no_sync().__exit__()<br/>is_last_microbatch=True
    S->>A: 最后一个 microbatch backward()
    A->>B: register_grad_ready(param)
    B->>C: bucket 全部 ready 后异步 AR/RS
    S->>F: iteration 反向结束
    F->>B: finish_grad_sync()
    B->>C: wait handle / wait_stream
    C-->>F: main_grad 或本地 grad shard 可供 optimizer 使用
```

`no_sync()` 不是“禁止写梯度”，而是“禁止把 bucket 标记为最终就绪”。若最后一次 backward 仍在 `no_sync()` 内，`overlap_grad_reduce=True` 时 bucket 永远不会自动启动，最终 `finish_grad_sync()` 会因缺少 handle 而 assertion。

## 9. 进程组、通信原语与缩放

### 9.1 参数类别对应的进程组

| 参数类别 | 判断 | DDP 构造时使用的组 | 含义 |
|---|---|---|---|
| dense | `getattr(param, "allreduce", True)` | `get_data_parallel_group(with_context_parallel=True, partial_data_parallel=True)` | 汇总同一模型 shard 上由 DP 副本和 CP sequence shard 产生的梯度；partial 模式取实例内子组 |
| expert | `param.allreduce == False` | `get_expert_data_parallel_group()` | 固定 expert 坐标，只在同一个 expert 的数据副本之间归约 |

CP rank 处理同一样本的不同 sequence 片段，因此 DDP 归约域显式包含 CP。Expert-DP 组则不能跨不同 expert 权重通信。组的 rank 组成与初始化顺序见 [并行运行时配置](parallel_runtime_configuration.md)。

### 9.2 普通 DDP：全量 `all_reduce`

`use_distributed_optimizer=False` 时，每个 rank 输入和输出都是完整 `bucket.grad_data[B]`：

```text
rank r: grad_data[B] --all_reduce(SUM/AVG, data_parallel_group)--> grad_data[B]
```

所有 rank 得到相同的已归约梯度，普通 optimizer 在每个 DP 副本上持有并更新完整 optimizer state。

### 9.3 DistOpt：实例内 `reduce_scatter`

`use_distributed_optimizer=True` 且只有一个实例时：

```text
bucket.grad_data[B]
    --reduce_scatter over intra-DP group of size D_i-->
local_data_view[B / D_i]
```

`local_data_view` 不是新 allocation，而是完整 `grad_data` 中与本 rank 对应的等长切片。collective 只保证该切片有效；完整 `[B]` 不再表示每个位置都由本 rank 拥有。`DistributedOptimizer` 只消费本地 shard。

### 9.4 Partial DistOpt：实例内 RS + 实例间 AR

当 `K = num_distributed_optimizer_instances > 1` 时，DP 域被划分为多个 optimizer 实例：

1. 在每个 `intra_distributed_optimizer_instance_group` 内对 `[B]` 做 RS，得到 `[B/D_i]`；
2. 在 `inter_distributed_optimizer_instance_group` 内对相同 shard 位置做 AR，使各实例的对应 optimizer shard 看到全局一致梯度。

```mermaid
flowchart LR
    Full0["实例 0 各 rank<br/>grad [B]"] --> RS0["intra RS"] --> Shard0["local shard [B/D_i]"]
    Full1["实例 1 各 rank<br/>grad [B]"] --> RS1["intra RS"] --> Shard1["local shard [B/D_i]"]
    Shard0 <--> AR["inter-instance AR<br/>相同 shard index"]
    Shard1 <--> AR
    AR --> Opt["每个实例的对应 optimizer shard"]
```

这一路径把 RS 与 AR 放到专用 `communication_stream`。源码将 `async_op` 设为 `False`，但 collective 相对默认 compute stream 仍可通过独立 CUDA stream 重叠；`finish_grad_sync()` 使用 `torch.cuda.default_stream().wait_stream(communication_stream)` 收口。不能仅凭 `async_op=False` 判断该路径没有 overlap。

### 9.5 collective 之前的操作顺序

每个 bucket group 的 `start_grad_sync()` 严格按以下顺序执行：

1. 可选 `check_for_nan_in_grad()`，在任何缩放和通信之前检查本地 L2 norm；
2. 乘 `bucket.gradient_scaling_factor`；
3. 选择 `ReduceOp.SUM` 或 `ReduceOp.AVG`；
4. 通过 `_coalescing_manager` 提交 group 内所有 bucket 的 AR/RS；
5. partial DistOpt 必要时追加 inter-instance AR。

### 9.6 梯度归一化

设 `W = get_data_parallel_world_size(with_context_parallel=True)`：

- `calculate_per_token_loss=False` 且 `average_in_collective=False`：dense 与 expert bucket 均先乘 `1/W`，再做 `SUM`；
- `calculate_per_token_loss=False` 且 `average_in_collective=True`：dense 通常乘 `1`，expert 乘 `1 / expert_model_parallel_world_size`，collective 使用 `AVG`；代码还校验实际 group size 与缩放因子匹配；
- `calculate_per_token_loss=True`：DDP 阶段缩放因子为 `1`。`finalize_model_grads(model, num_tokens)` 会把 token 数从 PP 最后 stage 广播到其他 stage，再跨 DP 汇总，最后调用 `scale_gradients(1 / num_tokens)`。

不要在 loss、DDP buffer 和 optimizer 中重复除以 DP world size。修改归一化时必须同时检查 dense/expert、`SUM/AVG`、CP 和 per-token loss 四条路径。

## 10. 梯度同步的启动与完成

### 10.1 overlap 开启

普通单实例路径中，`async_op=True`。当 bucket group 的 `params_with_grad == params` 时，`register_grad_ready()` 自动调用 `start_grad_sync()`，保存 coalescing manager 作为 `grad_reduce_handle`。`finish_grad_sync()` 在 iteration 末尾等待 handle 并清空它。

同一 group 只能有一个 outstanding 通信；重复启动会 assertion。若某个参数在最后 microbatch 没有梯度，group 也不会满足就绪条件。因此当前实现不等价于 PyTorch DDP 的 `find_unused_parameters=True`。

完成每个 bucket group 的梯度同步时还会把 `param_gather_dispatched` 复位为 `False`，使 optimizer 更新后的参数能为下一次 forward 重新派发 AG。该标记不由 `zero_grad_buffer()` 代替；上一轮通信必须先正常完成。

### 10.2 overlap 关闭

此时 backward hook 只负责 `main_grad` 累加，所有 dtype buffer 都是单 bucket。`finish_grad_sync()` 发现 `overlap_grad_reduce=False` 后同步调用 `start_grad_sync()`，因此“start”与“finish”在同一个阻塞调用内完成。

### 10.3 iteration 复位

训练 iteration 开头必须调用 `zero_grad_buffer()`：

- 所有参数的 `grad_added_to_main_grad=False`；
- 所有 `grad_data.zero_()`；
- 所有 bucket group 清空 `params_with_grad` 并恢复 `is_last_microbatch=True`。

仅调用普通 optimizer 的 `zero_grad()` 不能替代它，因为长期梯度存储位于 `main_grad` buffer。

## 11. DistOpt 参数 all-gather 与 forward overlap

### 11.1 参数同步形状

optimizer 更新完成后，每个 intra-DP rank 只拥有其本地参数 shard：

```text
local_data_view[B / D_i]
    --all_gather_into_tensor over intra-DP group-->
bucket.param_data[B]
```

由于 `param.data` 已是 `param_data` 的形状 view，AG 完成后模块无需逐参数复制即可读取完整权重。

### 11.2 forward pre-hook 按需等待

当 `use_distributed_optimizer and overlap_param_gather` 时，DDP 给 wrapped module 的每个子模块注册 forward pre-hook。hook 只检查 `module.parameters(recurse=False)`，对即将使用的每个参数找到 bucket group，并调用 `finish_param_sync()`：

- 当前 group 尚未派发时，先异步派发；
- 当前 group 有 handle 时等待；
- 默认在等待完成后派发 `next_param_gather_bucket_group`，形成链式预取。

`next_param_gather_bucket_group` 按 bucket 的反序连接，因为参数 AG 的消费顺序与 buffer bucket 顺序相反。`align_param_gather=True` 或 optimizer step 已经派发首 bucket 时，pre-hook 只等待，不擅自派发下一 group。

```mermaid
sequenceDiagram
    participant O as DistributedOptimizer
    participant D as DDP
    participant G0 as BucketGroup 0
    participant G1 as BucketGroup 1
    participant M as 即将执行的子模块

    O->>O: 更新本地 param shard
    alt 普通 lazy chaining
        M->>D: forward pre-hook
        D->>G0: 尚未派发则 async all_gather
        D->>G0: finish_param_sync() / wait
        G0->>G1: 派发下一 bucket group AG
        D-->>M: 当前参数完整，可执行 forward
        Note over G1,M: G1 的 AG 与 M 的计算重叠
    else 与 optimizer step overlap 或 PP 对齐
        O->>D: start_param_sync(force_dispatch=True)<br/>或 schedule 对齐派发
        D->>G0: async all_gather
        D->>G1: async all_gather
        M->>D: forward pre-hook
        D->>G0: 只等待当前 group，不重复派发下一组
        D-->>M: 当前参数完整，可执行 forward
    end
```

`disable_forward_pre_hook()` 会移除所有 hook，并强制同步全部参数；常用于不希望延迟等待或需要安全访问完整参数的阶段。持有 DistOpt 参数的外部代码不能假定任意时刻所有 `param.data` 都已完成 AG。

## 12. 流水线与 microbatch 时序

流水线 schedule 通过 `TransformerConfig` 中的回调与 DDP 解耦：

| schedule 回调 | DDP 对应方法 | 作用 |
|---|---|---|
| `no_sync_func` | `DistributedDataParallel.no_sync` | 前置 microbatch 只累加，不触发 bucket 就绪 |
| `grad_sync_func` | `DistributedDataParallel.start_grad_sync` | schedule 在选定 bubble/模型 chunk 时显式启动归约 |
| `param_sync_func` | `DistributedDataParallel.start_param_sync` | interleaved/对齐策略预取 model chunk 参数 |
| `finalize_model_grads_func` | `finalize_model_grads` | 等待 DDP，并继续处理 SP LayerNorm、PP embedding 和 token 归一化 |

### 12.1 无 PP 或普通 microbatch 累加

schedule 在反向开始前进入 `no_sync()`，最后 microbatch 前退出；最后一次 backward 的 hook 逐 bucket 启动 AR/RS。反向结束后 `finalize_model_grads()` 调用每个 model chunk 的 `finish_grad_sync()`。这时梯度通信可以和最后一段 backward 计算重叠。

### 12.2 非 interleaved 1F1B

物理 PP 大小为 `P`、当前 stage rank 为 `r` 时，warmup microbatch 数近似为 `min(P-r-1, M)`：靠前 stage 先连续 forward 填充流水线，随后进入 1F1B steady state，最后 drain backward。

```mermaid
sequenceDiagram
    participant P0 as PP rank 0<br/>细粒度 bucket
    participant P1 as 中间 PP rank<br/>单大 bucket
    participant PL as PP last rank<br/>单大 bucket
    participant F as finalize_model_grads

    Note over P0,PL: warmup：前部 stage 多次 F，后部 stage 更早进入 B
    P0->>P0: F0, F1, ... 填充
    P1->>P1: 接收 activation，F / B 交替
    PL->>PL: loss，开始 B0
    Note over P0,PL: steady：各 stage 进入 1F1B；大多数 microbatch 处于 no_sync
    P0->>P0: 最后本地 B：hook 按 bucket 启动异步 AR/RS
    P1->>P1: schedule 在 bubble/收尾显式 start_grad_sync
    PL->>PL: schedule 在 bubble/收尾显式 start_grad_sync
    Note over P0,PL: drain：剩余 backward 清空流水线
    P0->>F: finish_grad_sync
    P1->>F: finish_grad_sync
    PL->>F: finish_grad_sync
```

v0.10 的关键优化是：

- PP rank 0 保留细粒度 bucket，其归约处于 iteration 关键路径，可由最后 microbatch 的 autograd hook 尽早启动；
- PP rank `>0` 构造时禁用细粒度 bucketing，schedule 可把整组 `grad_sync_func` 放入本 stage 的 pipeline bubble 或 drain 区间；
- 无论 collective 何时发起，`finalize_model_grads()` 都是 optimizer step 前的完成屏障。

### 12.3 Interleaved 1F1B / VPP

每个物理 stage 有多个 model chunk 时，`no_sync_func`、`grad_sync_func` 与 `param_sync_func` 都可为按 chunk 排列的列表。schedule：

1. 开始时关闭异步梯度就绪；
2. 预同步前两个 model chunk 的参数；
3. 按 virtual microbatch 与物理 pipeline rank 的偏移，为后续 chunk 对齐预取参数；
4. 当某 chunk 的最后一个 backward 到达时，恢复同步或显式调用该 chunk 的 `grad_sync_func`；
5. flush 阶段启动尚未同步的 chunk；
6. 最后对整个 model chunk 列表调用 `finalize_model_grads_func`。

`align_param_gather=True` 的含义是让各 PP stage 由 schedule 同时发起 AG，减少 stage 间时长抖动；此时 forward pre-hook 只负责在用参点等待。若未对齐，则 bucket group 可以在前一个 group 等待完成后自行链式预取。

## 13. `finalize_model_grads()` 的边界

DDP 的 `finish_grad_sync()` 只完成 dense/Expert-DP bucket 的 AR/RS。MCore 的模型级收尾还包括：

1. 等待所有 model chunk 的 DDP 梯度；
2. 对 DiT 等模型的 conditional embedding 梯度做可选的 PP/VPP 同步；
3. 对 SP 或 Q/K LayerNorm 参数在 TP 组做额外 `all_reduce`；
4. 对 PP 首尾 stage 的共享/位置 embedding 梯度做额外同步；
5. per-token loss 模式下广播、DP 汇总 token 数并缩放全部 `main_grad`。

因此，训练循环不应以“DDP handle 已完成”替代 `finalize_model_grads_func`。SP 与 PP 的特殊复制关系不属于普通 DP bucket，漏掉它们会得到 rank 间不一致的权重更新。

## 14. 公共生命周期 API

| 方法 | 何时调用 | 后置条件 |
|---|---|---|
| `forward(*inputs, **kwargs)` | 正常模型执行 | 透明转发到 wrapped module；pre-hook 可先等待参数 |
| `zero_grad_buffer()` | 每个训练 iteration 开头 | `main_grad` 清零，bucket 就绪元数据复位 |
| `no_sync()` | 非最后 microbatch 的 backward 外层 | 仍累加 `main_grad`，但不启动归约 |
| `start_grad_sync()` | 显式 schedule 路径 | 同步完成，或存在 outstanding async/stream 工作 |
| `finish_grad_sync()` | optimizer step 之前 | 本 iteration 所有 DP/Expert-DP 梯度可消费 |
| `scale_gradients(factor)` | 全部归约后需要统一缩放时 | dense/expert 的整个 `grad_data` 原地缩放 |
| `start_param_sync()` | DistOpt 更新后/forward 前 | 参数 AG 已同步完成或已派发 |
| `broadcast_params()` | 初始化后需要统一副本时 | dense 参数从 dense 组 local rank 0 广播；expert 参数从 Expert-DP 组 local rank 0 广播 |
| `state_dict()` | 保存/检查模型状态 | 直接返回 wrapped module 状态，不暴露内部 bucket 元数据 |
| `load_state_dict()` | 恢复模型 | 直接转发 wrapped module；buffer view 已存在时值写入对应参数 view |

`state_dict_for_save_checkpoint()` 也透明转发给 wrapped module。分布式 checkpoint 的 shard metadata 与 optimizer state 由相应模块处理；DDP buffer 不是独立需要持久化的模型状态。

## 15. 易错点与排障

### 15.1 常见配置错误

- **开启 `overlap_param_gather` 却未开启 DistOpt**：参数 bucket 没有 `param_data`，同步路径会 assertion。
- **partial DistOpt 没有匹配的进程组**：所有 rank 必须用相同配置初始化 intra/inter partial-DP groups；不能在 DDP 构造后临时改变实例数。
- **把 `bucket_size` 当作字节数**：它近似表示元素数，且 bucket 不拆参数，padding 后实际通信长度可能更大。
- **同时手工平均 loss 和 DDP 梯度**：容易重复除以 DP/CP world size；优先从 `calculate_per_token_loss` 与 `average_in_collective` 推导唯一归一化位置。
- **在不同 rank 使用不同 bucket 边界**：collective 次序或形状不一致会直接挂起。参数注册顺序、dtype、`requires_grad`、shared embedding 标记和 bucket 配置必须在同一通信组内一致。

### 15.2 梯度生命周期错误

- **optimizer 读取 `param.grad`**：hook 已将其置为 `None`；MCore optimizer 应读取 `param.main_grad` 或对应 buffer shard。
- **iteration 开头漏调 `zero_grad_buffer()`**：会把上一轮梯度继续累加，并保留旧的 ready 元数据。
- **最后 microbatch 仍处于 `no_sync()`**：overlap 路径没有 handle，`finish_grad_sync()` assertion。
- **动态分支产生 unused parameter**：该 bucket 永远无法达到“所有参数 ready”。若模型确实允许动态 unused 参数，需要重新设计 ready 协议，不能只放宽 assertion。
- **融合 wgrad 标记不正确**：忘设 `grad_added_to_main_grad` 会重复累加；过早设置则可能丢梯度。

### 15.3 buffer 与参数错误

- **保存旧 `param.data` 引用**：DistOpt 构造会重映射参数并删除旧 storage；外部长期持有的 tensor 引用不会自动指向新 buffer。
- **原地改变参数 shape/numel**：`main_grad` 与 bucket index 在 DDP 构造时固定；之后重塑为不同元素数会破坏 view。
- **误写 padding**：optimizer 和 checkpoint range 必须跳过无效区；通信可以携带 padding，但它不是模型参数。
- **随意重排 FP8/non-FP8 bucket group**：可能增加 NCCL kernel，并把尾部 bucket 的早期通信推迟到模型开头梯度产生之后。

### 15.4 异步与 stream 错误

- **在 handle 完成前读完整梯度/参数**：必须先走 `finish_grad_sync()` 或参数的 forward pre-hook。
- **把 partial DistOpt 的 `async_op=False` 当成默认 stream 同步**：它仍运行在专用通信 stream，消费前必须 `wait_stream()`。
- **重复发起同一 bucket group**：`grad_reduce_handle` 和 `param_gather_handle` 都要求同组至多一个 outstanding 操作。
- **collective 调用不对称**：所有组内 rank 必须以同样 bucket group 顺序进入 `_coalescing_manager` 和 collective。

### 15.5 可观测性

- 构造时会在每个 PP stage 记录 bucket 数量、每个 bucket 的真实参数元素数和参数名；先用这些日志核对 rank 间布局；
- 配置 logger 开启时，DDP 构造参数会落盘；性能回归应同时保留 `DistributedDataParallelConfig` 与 PP rank；
- `check_for_nan_in_grad=True` 在通信前检查本地 bucket norm，可区分“本地 backward 已产生 NaN”和“collective 后才观察到异常”；
- 卡死时优先比较同一 process group 内各 rank 的 bucket 数、bucket shape、collective 类型和启动次序。

## 16. 贡献与修改指南

### 16.1 修改 buffer 布局

同时验证以下不变量：

```text
每个可训练 param 恰好出现一次
param.main_grad 与 param.data shape 相同
所有 bucket 区间不重叠且覆盖真实参数
DistOpt bucket length 可被 intra group size 整除
param_index_map == bucket offset == optimizer range 的共同坐标系
```

不要在 `_ParamAndGradBucket` 中新增独立 allocation；这会破坏连续 buffer 的设计目的。若增加 metadata，还要检查 optimizer checkpoint 与 native-FP8 restore 是否需要同步携带。

### 16.2 修改 collective 或 overlap

至少覆盖以下测试矩阵：

| 维度 | 必测取值 |
|---|---|
| optimizer | 普通 optimizer / DistOpt / partial DistOpt |
| grad overlap | 开 / 关 |
| param overlap | 开 / 关；对齐 / 非对齐 |
| dtype | FP32、BF16/FP16、FP8 weight + 非 FP8 bias |
| parallelism | DP、DP+CP、PP rank 0/非 0、VPP、MoE Expert-DP |
| microbatch | `M=1`、`M>1` + `no_sync()` |
| loss normalization | per-sequence SUM/AVG、per-token |

性能测试除总 step time 外，还应观察：bucket collective 数、首个 grad collective 相对 backward 的启动时间、AG wait 是否落在模块关键路径、PP bubble 是否真正容纳通信。

### 16.3 增加配置字段

`DistributedDataParallelConfig` 本身没有完整组合校验。新增字段时应：

1. 在 dataclass docstring 中写清单位、适用 collective 和依赖项；
2. 在最早能确定非法组合的位置显式报错，不依赖深层 NCCL failure；
3. 保证所有 rank 的控制流一致；
4. 更新 config logging；
5. 说明与 pipeline schedule、optimizer config 中同名或相近字段的所有权。

### 16.4 保持模块边界

- DDP 负责 DP/Expert-DP buffer 与通信；
- pipeline schedule 负责 microbatch、PP bubble 和 model chunk 时序；
- `finalize_model_grads()` 负责跨并行维度的最终梯度一致性；
- optimizer 负责 shard 更新与 optimizer state；
- distributed checkpointing 负责持久化 shard 的逻辑坐标。

若一个改动跨越这些边界，应通过现有回调/API 连接，而不是让 bucket 层直接依赖具体 GPT、Transformer layer 或 legacy 训练循环。

## 17. 一次训练迭代的端到端过程

```mermaid
flowchart TD
    Z["zero_grad_buffer()"] --> PAG{"DistOpt 参数是否已完整?"}
    PAG -->|否| AG["start/finish_param_sync<br/>AG: shard → full param"]
    PAG -->|是| FWD
    AG --> FWD["M 个 microbatch forward"]
    FWD --> NS["前 M-1 个 backward 位于 no_sync"]
    NS --> ACC["param.grad → main_grad 累加"]
    ACC --> LAST["最后 microbatch backward"]
    LAST --> READY["bucket ready → AR 或 RS"]
    READY --> FIN["finalize_model_grads"]
    FIN --> EXTRA["SP LayerNorm / PP embedding 同步"]
    EXTRA --> TOK{"per-token loss?"}
    TOK -->|是| SCALE["广播并汇总 num_tokens<br/>scale_gradients"]
    TOK -->|否| OPT
    SCALE --> OPT["optimizer step"]
    OPT --> DIST{"DistributedOptimizer?"}
    DIST -->|否| NEXT["下一 iteration"]
    DIST -->|是| SHARD["更新本地 param shard<br/>可与首 bucket AG overlap"]
    SHARD --> NEXT
```

理解这条路径时应始终区分三种“完成”：参数的 autograd 梯度已经产生、bucket 的 DP collective 已经完成、模型在 SP/PP 等其他并行维度上的特殊梯度已经最终一致。只有第三种完成之后，optimizer step 才是安全的。
