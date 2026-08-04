# 分布式优化器缓冲区（Megatron Core v0.10）

`optimization_distributed_optimizer_buffers` 说明 Megatron Core（MCore）如何把模型参数与累计梯度映射到连续的一维 CUDA buffer，再把 buffer 划为内存 bucket 和通信 bucket group。该层是 `DistributedDataParallel` 与 `DistributedOptimizer` 之间的共享数据平面：反向传播把梯度写入 `grad_data`，数据并行 collective 产生本 rank 的 optimizer shard，优化器更新后再以 `param_data` 为输入恢复下一轮 forward 所需的完整参数。

本文以源码标签 **`core_v0.10.0`** 为基线，范围严格限定在 `megatron/core/distributed/param_and_grad_buffer.py` 及其在 `megatron/core` 内的直接调用关系；不引用或混入 `legacy` 目录实现。核心入口是 `_ParamAndGradBuffer`、`_ParamAndGradBucketGroup` 与 `partition_buckets()`。这些名称以下划线开头，属于内部实现，不是稳定的公共 API。

## 1. 设计动机

这个模块首先解决的是布局和时序问题，而不只是“把几个 tensor 拼起来”：

1. **连续梯度存储**：逐参数保留 `param.grad` 会增加 allocation、碎片和 optimizer 遍历开销；MCore 将长期梯度存储统一为 `param.main_grad` 对 `grad_data` 的 view。
2. **大 collective 替代小 collective**：参数级通信会产生大量短 NCCL kernel；bucket 将相邻参数聚合为带宽友好的消息。
3. **让通信跟随 backward**：参数按注册顺序的反序布局，使模型后部、通常最先完成反向的参数位于前面的 bucket，可尽早启动梯度归约。
4. **为分布式优化器提供共同坐标系**：`bucket.offset`、`param_index_map` 和 padding 后的 bucket 长度共同定义 rank-local optimizer shard；优化器不应另行推导参数排列。
5. **复用同一参数工作区**：DistOpt 模式下，`param.data` 指向 `param_data` 的 view。更新后的本地 shard 写回后，`all_gather` 直接以该 buffer 为输入和输出，无需额外拼接。
6. **适配多 dtype 与 FP8**：参数存储 dtype 和梯度归约 dtype 可以不同；FP8 weight 与非 FP8 bias 还需要通信分组，以减少连续的小 kernel 又不牺牲 backward overlap。
7. **适配 PP、VPP、CP、MoE 和 partial DistOpt**：dense/expert 参数的复制域不同；多个 microbatch 只能在最后一次 backward 报告“就绪”；partial DistOpt 还需要实例内 RS 与实例间 AR 两级通信。

因此需要区分三个层次：

- **buffer** 决定存储、索引、shape view 和 padding；
- **bucket** 是 buffer 内一个连续通信区间；
- **bucket group** 不改变内存布局，只聚合一个或多个 bucket 的就绪条件、collective 和异步状态。

## 2. 系统位置与依赖

```mermaid
flowchart TB
    Schedule["Pipeline / microbatch schedule"]
    Model["GPT / Transformer / MoE model chunk"]
    Config["DistributedDataParallelConfig"]
    PS["parallel_state<br/>DP+CP / Expert-DP / partial-DP groups"]
    DDP["DistributedDataParallel<br/>参数分类、hook、生命周期 API"]
    Buffer["_ParamAndGradBuffer<br/>param_data / grad_data / index map"]
    Bucket["_ParamAndGradBucket<br/>连续 view + offset"]
    Group["_ParamAndGradBucketGroup<br/>ready set + handles + stream"]
    Dist["torch.distributed / NCCL<br/>AR · RS · AG"]
    Opt["DistributedOptimizer<br/>range ownership + Adam state shard"]
    Rerun["rerun_state_machine<br/>通信前 NaN 校验"]

    Schedule -->|forward / backward / sync calls| DDP
    Model --> DDP
    Config --> DDP
    Config --> Buffer
    Config --> Group
    PS -->|process groups| DDP
    DDP -->|构造| Buffer
    Buffer -->|包含| Bucket
    DDP -->|partition_buckets| Group
    Group -->|聚合| Bucket
    Group --> Dist
    Group --> Rerun
    Buffer -->|layout metadata + local views| Opt
    Opt -->|更新 local param shard| Buffer
    DDP <-->|start/finish param sync| Opt
```

边界关系如下：

- 模型包装、autograd hook、`no_sync()` 和 public lifecycle API 由 [分布式数据并行](distributed_data_parallel.md) 负责；
- 本模块负责这些 API 下方的连续存储和 collective 状态机；
- local shard 的区间所有权、FP32 main parameter、Adam state 与 checkpoint 坐标转换见 [分布式优化器分片](optimization_distributed_optimizer_sharding.md)；
- optimizer 工厂、mixed precision 与 `ChainedOptimizer` 见 [优化器核心](optimization_optimizer_core.md)；
- 进程组的成员与 rank 生成见 [并行运行时配置](parallel_runtime_configuration.md)；
- FP8 wrapper 与底层存储语义见 [Transformer Engine 集成](transformer_engine_integration.md)；
- expert 参数为何使用独立 Expert-DP 域见 [混合专家](mixture_of_experts.md)。

## 3. 入口符号、文件和关键调用关系

### 3.1 本文件的符号

| 符号 | 角色 | 关键输入/状态 | 主要调用关系 |
|---|---|---|---|
| `BufferType` | `_get()` 的内部选择器 | `PARAM`、`GRAD` | `_ParamAndGradBuffer._get()` 根据它选择底层 storage |
| `shard_buffer()` | 将一维 bucket 等分为 group-local shard view | `buffer[B]`、group size `D` | RS 输出与 AG 输入均选择第 `r` 个 `[B/D]` view |
| `_ParamAndGradBucket` | 单个连续 bucket 的元数据 | `params_list`、`param_data`、`grad_data`、`offset`、`numel_unpadded`、`bucket_id` | 被 bucket group 通信；被 DistOpt range map 消费 |
| `_ParamAndGradBuffer` | 连续参数/梯度数据平面 | dtype 组、参数列表、collective group、bucket size、缩放因子 | `__init__()` 两阶段布局；`_get()` 建 view；`_new_bucket()` 建 bucket；`reset()` 清梯度 |
| `_ParamAndGradBucketGroup` | collective 与就绪状态机 | 一个或多个 bucket、DDP 配置、collective group | `register_grad_ready()` → `start_grad_sync()`；`start/finish_param_sync()` 管理 AG |
| `partition_buckets()` | 在内存 bucket 上形成通信 group | 同一参数类别的一组 dtype buffers | 普通路径一 bucket 一 group；FP8 路径合并非 FP8 bucket；可强制单 group |

### 3.2 外部入口

| 外部符号 | 与本模块的关系 |
|---|---|
| `DistributedDataParallel.__init__()` | 按 dense/expert 和 `(param_dtype, grad_dtype)` 分类，构造 `_ParamAndGradBuffer`，调用 `partition_buckets()`，建立 `param → bucket_group` 映射并安装 hook |
| `DistributedDataParallel._make_backward_post_hook()` | 将临时 `param.grad` 累加到 `param.main_grad`；最后一个 microbatch 中调用 `register_grad_ready()` |
| `DistributedDataParallel._make_forward_pre_hook()` | 模块用参前调用所属 group 的 `finish_param_sync()` |
| `DistributedDataParallel.start/finish_grad_sync()` | 遍历 dense 和 expert bucket groups，发起或收口梯度 collective |
| `DistributedDataParallel.start_param_sync()` | 遍历 bucket groups，发起参数 AG |
| `DistributedOptimizer.__init__()` | 消费 `per_model_buffers`；再次按 model chunk 调用 `partition_buckets()` 保存 `per_model_bucket_groups`，并从 bucket/index metadata 构建 optimizer range |
| `DistributedOptimizer.step_with_ready_grads()` | 更新本地参数 shard并写回 `bucket.param_data`；非 overlap 路径经 model chunk DDP 发起同步 AG |

```mermaid
flowchart LR
    DDPInit["DistributedDataParallel.__init__"]
    Alloc["_allocate_buffers_for_parameters"]
    BufInit["_ParamAndGradBuffer.__init__"]
    Part["partition_buckets"]
    Hook["backward post-hook"]
    Ready["register_grad_ready"]
    GStart["start_grad_sync"]
    GFinish["finish_grad_sync"]
    OptInit["DistributedOptimizer.__init__"]
    Ranges["_build_gbuf_range_map"]
    Update["Adam update + local shard write-back"]
    PStart["start_param_sync"]
    PFinish["forward pre-hook → finish_param_sync"]

    DDPInit --> Alloc --> BufInit --> Part
    Hook --> Ready --> GStart --> GFinish --> Update
    BufInit --> OptInit
    OptInit --> Part
    OptInit --> Ranges
    Update --> PStart --> PFinish
```

`partition_buckets()` 的两类调用不要混淆：DDP 构造出的 group 是 hook 和实际 collective 的运行时状态；DistOpt 构造器还按 `model_idx` 保存一份 group 组织视图，并从同一批底层 bucket 读取长度与 offset。真正的参数 AG 仍通过 model chunk 的 DDP lifecycle 入口发起。

## 4. 对象模型与所有权

```mermaid
classDiagram
    class _ParamAndGradBuffer {
        +param_dtype
        +grad_dtype
        +params
        +param_indices
        +param_data Tensor?
        +grad_data Tensor
        +param_index_map
        +bucket_indices
        +buckets
        +scale_gradients(factor)
        +reset()
        -_get(shape, start, type) Tensor
        -_new_bucket(...) _ParamAndGradBucket
    }
    class _ParamAndGradBucket {
        +params_list List
        +params Set
        +param_data Tensor?
        +grad_data Tensor
        +offset int
        +numel_unpadded int
        +gradient_scaling_factor float
        +bucket_id int
    }
    class _ParamAndGradBucketGroup {
        +buckets List
        +param_to_bucket Dict
        +params Set
        +params_with_grad Set
        +is_last_microbatch bool
        +grad_reduce_handle
        +param_gather_handle
        +param_gather_dispatched bool
        +next_param_gather_bucket_group
        +register_grad_ready(param)
        +start_grad_sync()
        +finish_grad_sync()
        +start_param_sync(force_sync)
        +finish_param_sync(skip_next)
        +reset()
    }
    class DistributedDataParallelConfig
    class DistributedOptimizer

    _ParamAndGradBuffer "1" *-- "1..*" _ParamAndGradBucket
    _ParamAndGradBucketGroup "1" o-- "1..*" _ParamAndGradBucket
    _ParamAndGradBuffer --> DistributedDataParallelConfig
    _ParamAndGradBucketGroup --> DistributedDataParallelConfig
    DistributedOptimizer --> _ParamAndGradBuffer
    DistributedOptimizer --> _ParamAndGradBucket
```

所有权要点：

- 只有 `_ParamAndGradBuffer` 分配大 tensor；bucket 和 parameter 都只持有 view。
- bucket group 不拥有 bucket storage。多个 group 组织对象可以引用同一批 bucket，但各自的 ready set、handle 和派发标记互不共享。
- `param.main_grad` 始终是 `grad_data` 的同形 view；训练后续代码不能假设 `param.grad` 仍存在。
- `param.data` 只有在 `use_distributed_optimizer=True` 时重映射到 `param_data`；普通 optimizer 路径下 `param_data=None`。
- DistOpt 只更新每个 padded bucket 的 group-local slice 与真实参数区间的交集；完整 range 计算由优化器层负责，而不是 bucket group 负责。

## 5. `_ParamAndGradBuffer` 的构造实现

### 5.1 输入契约与 dtype 分组

DDP 在调用构造器之前完成两级分类：

```text
requires_grad parameters
  ├─ dense:  getattr(param, "allreduce", True) == True
  └─ expert: param.allreduce == False
       └─ each category grouped by (param_dtype, grad_dtype)
```

其中：

- 普通参数的 `param_dtype = param.dtype`；Transformer Engine `Float8Tensor` 的实际存储使用 `torch.uint8`；
- `grad_dtype = torch.float32` 当 `grad_reduce_in_fp32=True`，否则等于参数公开 dtype；
- `params` 必须无重复对象，否则构造器 assertion；
- `param_indices` 由 DDP 按参数的公开 dtype 序列计算，服务 native-FP8 checkpoint 对应关系，不改变通信布局；
- `data_parallel_group` 实际表示这个 buffer 的 collective/ownership group：dense 通常是包含 CP 的 partial-DP 组，expert 则是 Expert-DP 组。

`partition_buckets()` 进一步要求同一调用中的每个 buffer 具有唯一 `param_dtype`。DDP 的统一 `grad_reduce_in_fp32` 策略通常保证不会出现“相同 param dtype、不同 grad dtype”的两个 buffer；自定义调用方不能只依赖二元 `(param_dtype, grad_dtype)` 唯一。

### 5.2 两阶段布局

构造过程先计算全部索引，再一次性分配 storage 并重映射 view：

```mermaid
flowchart TD
    Input["params 与 dtype/group/config"]
    Unique["校验参数 identity 唯一"]
    Reverse["按 params[::-1] 遍历"]
    AlignP["DistOpt: 参数起点 pad 到 64 元素倍数"]
    Shared{"shared_embedding?"}
    CloseOld["先结束已有 bucket"]
    Record["记录 param_index_map<br/>(start, end, bucket_id)"]
    Threshold{"达到 bucket_size<br/>或 shared embedding?"}
    Close["记录 unpadded end<br/>bucket 尾 pad 到 lcm(D,128)"]
    Allocate["分配 grad_data[N]<br/>DistOpt 再分配 param_data[N]"]
    Remap["param.data / param._data → param_data view<br/>param.main_grad → grad_data view"]
    NewBucket["_new_bucket 建立一维 bucket views"]
    Log["各 PP stage 记录 bucket 与参数名"]

    Input --> Unique --> Reverse --> AlignP --> Shared
    Shared -->|是且已有参数| CloseOld --> Record
    Shared -->|否| Record
    Record --> Threshold
    Threshold -->|是| Close --> Reverse
    Threshold -->|否| Reverse
    Reverse -->|遍历结束| Allocate --> Remap --> NewBucket --> Log
```

第一阶段的关键行为：

1. 按 `params[::-1]` 布局，以大致匹配 backward 梯度产生顺序；
2. 单个参数永不跨两个 bucket，因此 `bucket_size` 是近似元素阈值，超大参数会独占一个超过阈值的 bucket；
3. DistOpt 下参数起点按 **64 个元素**对齐；
4. bucket 末端按 `lcm(group_size, 128)` 个元素对齐，保证长度可被分片组整除，并使下一个 bucket 的起点具有更好的地址对齐；
5. `shared_embedding=True` 的参数在 DistOpt 下单独成 bucket，使 PP 首尾 stage 对共享 embedding 得到一致的 optimizer 分片边界。

源码中的对齐常量以“元素”而非“字节”为单位。对 FP16/BF16/FP32，64/128 元素分别至少提供注释所期望的 128/256-byte 级别对齐；对底层 `uint8` 的 FP8 storage，实际字节数按 `element_size()` 计算，修改常量时不能把元素数直接当字节数。

### 5.3 分配与重映射

设 padding 后总元素数为 `N`：

```python
param_data = torch.zeros([N], dtype=param_dtype, device=current_cuda_device)  # 仅 DistOpt
grad_data  = torch.zeros([N], dtype=grad_dtype,  device=current_cuda_device)  # 始终存在
```

随后对参数 `p` 的区间 `[s,e)` 建立：

```text
p.data      := param_data[s:e].view(p.shape)   # 仅 DistOpt
p.main_grad := grad_data[s:e].view(p.shape)    # 所有路径
```

普通 tensor 通过 `param.data = new_view` 重映射；FP8 wrapper 使用 `param._data = new_view`。构造器先保留旧参数数据，将 view 替换后再 `copy_` 初始化值，因此有两个实现约束：

- 原 `param.data` 必须不是其他 tensor 的 view，源码要求 `old_param_data._base is None`；
- 外部代码不能长期缓存 DDP 构造前的 `param.data` storage 引用，并假设它会自动跟随重映射。

## 6. 张量形状、索引与 padding

### 6.1 统一记号

对一个 buffer 和其中一个 bucket 定义：

```text
S_i = 参数 p_i 的原始 shape
n_i = numel(S_i)
N   = 整个 buffer 的 padding 后长度
[a,b) = 参数 p_i 在 buffer 中的半开区间，b-a=n_i
o   = bucket.offset，即 bucket 在 buffer 中的起点
B   = bucket.grad_data.numel()，bucket padding 后长度
D   = collective group size
r   = process-group local rank
L   = B / D
```

形状关系：

| 对象 | shape | storage/view | 说明 |
|---|---|---|---|
| `buffer.grad_data` | `[N]` | allocation | 完整连续梯度工作区，包含对齐空洞与 bucket 尾 padding |
| `buffer.param_data` | `[N]` 或 `None` | allocation | 仅 DistOpt；完整参数 AG 输出工作区 |
| `param.main_grad` | `S_i` | `grad_data[a:b]` view | autograd 梯度的长期累计位置 |
| `param.data` | `S_i` | DistOpt 时为 `param_data[a:b]` view | forward 看到的参数对象 |
| `bucket.grad_data` | `[B]` | `grad_data[o:o+B]` view | AR/RS 输入 |
| `bucket.param_data` | `[B]` | `param_data[o:o+B]` view | AG 输出；普通 optimizer 时为 `None` |
| `local_data_view` | `[L]` | bucket 的第 `r` 个等分 view | RS 输出或 AG 输入 |

`shard_buffer()` 返回：

```text
[ buffer[0:L], buffer[L:2L], ..., buffer[(D-1)L:DL] ]
```

并要求 `B % D == 0`。选择 shard 时必须使用 `torch.distributed.get_rank(group=collective_group)` 的 **group-local rank**，不能使用 global rank。

### 6.2 三类 padding

DistOpt 下要区分：

1. **参数起点对齐空洞**：相邻参数之间可能出现；不属于任何参数；
2. **bucket 尾 padding**：从最后一个参数末端到对齐后的 bucket 末端；
3. **真实参数元素**：由 `param_index_map[param]=(start,end,bucket_id)` 精确描述。

`bucket.numel_unpadded` 的名字容易误导。实现记录的是“应用 bucket 尾部 padding 前，`param_end - bucket_start` 的跨度”，所以它排除 bucket 尾 padding，但可能包含 bucket 内部的参数起点对齐空洞；它不保证等于 `sum(param.numel())`。判断真实参数覆盖范围必须使用 `param_index_map`，不能仅用 `numel_unpadded`。

普通 optimizer 路径不做上述 DistOpt padding，满足：

```text
buffer.numel == buffer.numel_unpadded
```

DistOpt 路径只保证：

```text
buffer.numel_unpadded <= buffer.numel
buffer.numel % D == 0
```

### 6.3 数值示例

假设一个 DistOpt bucket 的 group size `D=4`，反序遍历后有两个一维参数：

```text
q: 70 elements  → [0,70)
alignment gap   → [70,128)
p: 100 elements → [128,228)
bucket tail pad → [228,256)
```

于是：

```text
B = 256
L = B / D = 64
bucket.numel_unpadded = 228
sum(real param elements) = 170
```

四个 rank 的 bucket-local shard 分别为 `[0,64)`、`[64,128)`、`[128,192)`、`[192,256)`。rank 1 的 shard 只含 `q` 的 6 个元素和对齐空洞，rank 3 的 shard 含 `p` 的后 36 个元素与尾 padding。RS/AG 按完整 `[64]` shard 通信；optimizer 只为 shard 与真实参数区间的交集建立 state。交集和四种 range 坐标详见 [分布式优化器分片](optimization_distributed_optimizer_sharding.md)。

## 7. 从 bucket 到 bucket group：`partition_buckets()`

内存 bucket 的边界由 `_ParamAndGradBuffer` 决定；`partition_buckets()` 只决定哪些 bucket 共享一次就绪条件和 `_coalescing_manager`。

```mermaid
flowchart TD
    In["buffers: unique param_dtype"]
    Force{"force_single_bucket_group?"}
    One["所有 buffer 的所有 bucket<br/>组成一个 group"]
    FP8{"存在 param_dtype=torch.uint8?"}
    Solo["每个 bucket 独立成 group"]
    FP8Groups["每个 FP8 bucket 建 group"]
    Merge["所有非 FP8 buckets<br/>追加到最后一个 FP8 group"]

    In --> Force
    Force -->|是| One
    Force -->|否| FP8
    FP8 -->|否| Solo
    FP8 -->|是| FP8Groups --> Merge
```

三种策略：

1. `force_single_bucket_group=True`：把全部 buffer 的全部 bucket 放进一个 group。DDP 在显式 `disable_bucketing=True` 时使用它，并断言所有 buffer 的配置、group 对象和 group size 相同。
2. 无 FP8 buffer：每个 bucket 独立成 group，允许一个 bucket 就绪后立即通信。
3. 有 `torch.uint8` FP8 buffer：前 `N-1` 个 FP8 bucket 各自成组，全部非 FP8 bucket 合并到最后一个 FP8 bucket group。

FP8 合并策略服务常见的“FP8 weight + BF16 bias”布局。bucket 0 大致对应模型后部、较早完成 backward；最后一个 FP8 bucket 大致对应模型前部、较晚完成。若把小 bias bucket 与第一个 FP8 bucket 合并，模型后部权重虽已就绪仍要等待模型前部 bias；合并到最后一组则能减少连续通信 kernel，同时保留早期 bucket overlap。

代价是：一个 group 内只有当 **所有 bucket 的所有参数**都 ready 时才发起整组 collective。`force_single_bucket_group` 和 FP8 合并都在“kernel 数量”与“最早启动时间”之间做权衡。

实现注意：v0.10 的 `partition_buckets()` docstring 中参数说明仍出现旧名称 `single_bucket_group_per_buffer`，实际签名 `force_single_bucket_group` 才是准确信息。

## 8. `_ParamAndGradBucketGroup` 状态机

### 8.1 核心状态

| 状态 | 含义 | 复位/变化时机 |
|---|---|---|
| `params` | group 负责的全部参数 identity 集合 | 构造后固定 |
| `param_to_bucket` | 参数到内存 bucket 的映射 | 构造后固定 |
| `params_with_grad` | 最后一个 microbatch 已报告 ready 的参数 | `reset()` 清空；`register_grad_ready()` 添加 |
| `is_last_microbatch` | 当前 backward 是否允许报告最终 ready | `reset()` 默认为 `True`；DDP `no_sync()` 临时置 `False` |
| `grad_reduce_handle` | 单实例 overlap 梯度 collective 的 outstanding handle | `start_grad_sync()` 设置；`finish_grad_sync()` wait 后清空 |
| `param_gather_handle` | overlap 参数 AG 的 outstanding coalescing handle | `start_param_sync()` 设置；`finish_param_sync()` wait 后清空 |
| `param_gather_dispatched` | 当前 iteration 的参数 AG 是否已派发 | AG start 后为 `True`；`finish_grad_sync()` 置回 `False` |
| `next_param_gather_bucket_group` | forward 顺序中的下一个预取 group | DDP 构造时按 bucket group 反序链接 |
| `communication_stream` | partial DistOpt 的专用 CUDA stream | `num_distributed_optimizer_instances>1` 时由 DDP 注入 |

group 对重复事件采取强 assertion：参数不能报告 ready 两次；同一 group 不能同时存在两个梯度 collective；非强制 AG 不能在旧 handle 未收口时再次派发。这些检查是 collective 顺序协议的一部分，不应以“容错”为由随意删除。

### 8.2 进程组

`_ParamAndGradBucketGroup` 构造参数叫 `collective_group`，其语义取决于配置：

| 路径 | group 属性 | group-local size/rank | 用途 |
|---|---|---|---|
| 普通 optimizer | `data_parallel_group` | collective 内完整复制域 | 对完整 `grad_data[B]` 做 AR |
| DistOpt | `intra_distributed_optimizer_instance_group` | `D_i` 与 `r_i` | 将 bucket 等分；梯度 RS 与参数 AG |
| partial DistOpt | `inter_distributed_optimizer_instance_group` | optimizer 实例数 `K` | 对每个实例相同 shard 位置做补充 AR |

dense buffer 的传入组通常是 `get_data_parallel_group(with_context_parallel=True, partial_data_parallel=True)`；expert buffer 使用 `get_expert_data_parallel_group()`。不要把这两个 group 互换，也不要假定它们的 local rank 等于 global rank。进程组拓扑见 [并行运行时配置](parallel_runtime_configuration.md)。

## 9. 梯度同步：从 backward ready 到 optimizer shard

### 9.1 collective 与形状

| 配置 | 原语 | 输入 → 本 rank 有效输出 | 执行域 |
|---|---|---|---|
| `use_distributed_optimizer=False` | `all_reduce(SUM/AVG)` | `[B] → [B]` | `data_parallel_group` |
| DistOpt，单实例 | `reduce_scatter_tensor(SUM/AVG)` | `[B] → [B/D_i]` | intra instance group |
| DistOpt，`K>1` | 先 `reduce_scatter_tensor`，再 `all_reduce` | `[B] → [B/D_i] → [B/D_i]` | 先 intra instance，再 inter instance |

PyTorch ≥ 1.13 使用公开的 `reduce_scatter_tensor` 与 `all_gather_into_tensor`；更旧版本回退到 `_reduce_scatter_base` 与 `_all_gather_base`。本文以 MCore v0.10 的兼容分支描述 API，实际 NCCL 算法由 PyTorch/NCCL 决定。

### 9.2 启动顺序

`start_grad_sync()` 对 group 内所有 bucket 执行：

1. 确认没有旧 `grad_reduce_handle`；
2. 可选执行每个本地 `bucket.grad_data.norm(p=2)` 的 NaN 校验；
3. 就地乘以 `bucket.gradient_scaling_factor`；
4. 根据 `average_in_collective` 选择 `ReduceOp.AVG` 或 `SUM`；
5. 进入 `_coalescing_manager`，为 group 内每个 bucket 发起 AR 或 RS；
6. partial DistOpt 再对各 bucket 的 local shard 发起 inter-instance AR；
7. 记录异步 handle，或在同步/专用 stream 路径中依靠后续 stream wait 建立可见性。

```mermaid
sequenceDiagram
    participant S as Pipeline schedule
    participant H as Backward post-hook
    participant G as BucketGroup
    participant Intra as Intra DP/DistOpt group
    participant Inter as Inter-instance group
    participant O as DistributedOptimizer

    S->>H: 前 M-1 个 microbatch backward<br/>DDP.no_sync()
    H->>H: param.grad → add_ param.main_grad
    H-->>G: is_last_microbatch=False，不报告 ready
    S->>H: 最后一个 microbatch backward
    H->>G: register_grad_ready(param)
    G->>G: params_with_grad == params?
    alt 普通 optimizer
        G->>Intra: all_reduce bucket.grad_data[B]
    else DistOpt 单实例
        G->>Intra: reduce_scatter [B] → [B/D_i]
    else partial DistOpt
        G->>Intra: reduce_scatter [B] → [B/D_i]
        G->>Inter: all_reduce local shard [B/D_i]
    end
    S->>G: finish_grad_sync()
    G-->>S: wait(handle) 或 default_stream.wait_stream(comm_stream)
    S->>O: step 读取已完成的 local grad shard
```

`register_grad_ready()` 只有在 `overlap_grad_reduce=True` 时合法。它只在 `is_last_microbatch=True` 时登记参数；达到 `len(params_with_grad)==len(params)` 后立即调用 `start_grad_sync()`。因此动态分支产生 unused parameter 时，group 可能永远不满足就绪条件。

### 9.3 完成语义

- `overlap_grad_reduce=False`：backward hook 不启动 collective；`finish_grad_sync()` 内部调用同步 `start_grad_sync()`。
- overlap、单 DistOpt 实例或普通 optimizer：`start_grad_sync()` 使用 async collective，`finish_grad_sync()` 等待 `grad_reduce_handle`。
- overlap、partial DistOpt：RS 与后续 AR 在专用 `communication_stream` 上按序发起；`finish_grad_sync()` 让 default stream `wait_stream(communication_stream)`，而不是等待一个异步 Work handle。

partial 路径中的 collective 可以使用 `async_op=False`，但仍与 default compute stream 重叠，因为它们运行在独立 CUDA stream。不能只看 `async_op` 判断是否存在通信/计算 overlap。

`finish_grad_sync()` 还会把 `param_gather_dispatched=False`，为 optimizer 更新后的下一轮参数 AG 开启新的派发周期。

## 10. 参数同步：从 local 更新到完整 forward 参数

### 10.1 形状与数据流

DistOpt 更新完成后，每个 rank 只在 bucket 中拥有第 `r_i` 个 local slice：

```text
local_data_view = bucket.param_data[r_i*L : (r_i+1)*L]  # [L], L=B/D_i
```

优化器先把本地 FP32 main parameter cast/copy 回这个 slice 与真实参数的交集，再由 bucket group 执行：

```text
all_gather_into_tensor(
    output=bucket.param_data[B],
    input=local_data_view[L],
    group=intra_distributed_optimizer_instance_group,
)
```

AG 完成后，`param.data` 的各个 shape view 自动看到完整的新参数。optimizer 如何从 local range 写回、padding 如何跳过，见 [分布式优化器分片](optimization_distributed_optimizer_sharding.md)。

### 10.2 `start_param_sync()` 与 `finish_param_sync()`

`start_param_sync(force_sync=False)`：

- 仅 DistOpt 路径合法；
- `overlap_param_gather=True` 时使用异步 coalesced AG，并保存 `param_gather_handle`；
- overlap 关闭或 `force_sync=True` 时同步完成；
- 若 `force_sync=True` 且已有异步 handle，只等待旧 handle并返回，不重复发起 AG；
- 完成派发后设置 `param_gather_dispatched=True`。

`finish_param_sync(skip_next_bucket_dispatch=False)`：

- 只允许在 `overlap_param_gather=True` 时使用；
- 当前 group 尚未派发时先自行 `start_param_sync()`，覆盖首次 forward 的按需启动场景；
- 等待当前 handle；
- 默认立即派发 `next_param_gather_bucket_group`，形成 forward 顺序的链式预取；
- `align_param_gather=True` 或 AG 已与 optimizer step 重叠时，调用方通过 `skip_next_bucket_dispatch=True` 禁止这里重复派发。

### 10.3 组件交互与可见性

```mermaid
sequenceDiagram
    participant O as DistributedOptimizer
    participant B as bucket.param_data
    participant G as BucketGroup
    participant N as NCCL intra group
    participant P as DDP forward pre-hook
    participant M as Module forward

    O->>B: 写回 rank-local updated shard [B/D_i]
    O->>G: start_param_sync()<br/>同步路径或显式提前派发
    G->>N: all_gather [B/D_i] → [B]
    par overlap 开启
        N-->>G: async handle
    and 其他 optimizer / pipeline 工作
        O->>O: 更新其他 shard/chunk
    end
    P->>G: finish_param_sync()
    G->>N: wait current handle
    G->>G: 可选预取 next group
    P-->>M: 当前模块参数完整，可开始 forward
```

启用 AG overlap 后，`optimizer.step()` 返回不必然表示所有 `param.data` 已完整。安全性契约是：

```text
local main shard updated
  happens-before local param_data shard write
  happens-before all_gather reads local shard
  happens-before forward pre-hook completes
  happens-before module reads full param
```

任何绕过 DDP forward pre-hook直接读取完整参数的诊断、导出或自定义 kernel，都必须先显式收口参数同步。

## 11. Pipeline、VPP 与 CUDA 时序

### 11.1 bucket 顺序

bucket 按参数反序建立，因此列表通常是 backward 顺序：

```text
bucket[0] ≈ 模型末端参数，最早完成 backward
bucket[-1] ≈ 模型开头参数，最晚完成 backward、最早用于下一轮 forward
```

梯度 RS 按列表正向自然触发；参数 AG 的 forward 消费顺序相反。DDP 因而反向链接 `next_param_gather_bucket_group`，使模型开头 group 完成后预取它之后会被 forward 使用的 group。

### 11.2 PP/VPP 的策略来源

buffer 层本身不读取 pipeline rank 来决定 bucket 大小；DDP 在构造前做策略选择：

- `bucket_size` 未配置时取 `max(40,000,000, 1,000,000 × DP world size)` 个元素；
- `overlap_grad_reduce=False` 时把 `bucket_size` 设为 `None`；
- 非首个 PP stage 通常禁用细粒度 bucketing，因为这些 stage 的 DP 通信不在同一关键路径；
- interleaved schedule 的后续 model chunk 可通过 `disable_bucketing=True` 强制单 bucket group；
- `align_param_gather=True` 时，pipeline schedule 负责跨 PP stage 对齐 AG 派发，forward pre-hook 只等待而不链式派发下一 group。

完整 1F1B/VPP 调度说明见 [分布式数据并行](distributed_data_parallel.md)；本模块必须保持的时序是：

```mermaid
flowchart LR
    Z["iteration start<br/>grad_data.zero_ + group.reset"]
    F["microbatch forwards"]
    B0["前 M-1 个 backward<br/>只累计 main_grad"]
    BL["最后 backward<br/>bucket ready"]
    RS["AR / RS<br/>可与剩余 backward overlap"]
    FG["finish_grad_sync"]
    OPT["optimizer local update"]
    AG["parameter AG<br/>可与其他 update/next forward overlap"]
    NF["next forward pre-hook wait"]

    Z --> F --> B0 --> BL --> RS --> FG --> OPT --> AG --> NF
```

### 11.3 partial DistOpt stream 关系

```text
Default compute stream:  ---- gradient compute ---- wait(comm stream) ---- optimizer ----
Communication stream:          wait(default) ---- RS ---- inter AR ----------------------
NCCL internal stream:                            collective kernels
```

启动下一组通信前，communication stream 先等待 default stream 上该组梯度计算完成；优化器消费梯度前，default stream 再等待 communication stream。若改变 stream 或派发点，必须成对维护这两个方向的依赖。

## 12. 梯度缩放、平均与 NaN 检查

### 12.1 缩放发生在 collective 之前

每个 bucket 保存 `gradient_scaling_factor`。`start_grad_sync()` 在 AR/RS 前就地执行：

```text
bucket.grad_data *= gradient_scaling_factor
```

随后 collective 使用：

```text
ReduceOp.AVG  if ddp_config.average_in_collective
ReduceOp.SUM  otherwise
```

factor 已包含“SUM 后除以数据并行大小”或 MoE expert 域补偿等策略；bucket group 不再自行推导。DDP 构造端的典型契约是：

| 场景 | dense factor | expert factor | collective op |
|---|---:|---:|---|
| `calculate_per_token_loss=True` | `1` | `1` | `SUM/AVG` 仍由配置选择；后续按 token 数规范化 |
| collective 做 AVG | `1` | `1 / expert_model_parallel_world_size` | `AVG` |
| collective 做 SUM | `1 / DP_with_CP_world_size` | 同左 | `SUM` |

不要在 loss、DDP factor 和 optimizer 三处重复平均。per-token loss 的最终 token 计数和特殊梯度收口属于 DDP/finalization 层，见 [分布式数据并行](distributed_data_parallel.md)。

### 12.2 NaN 校验

`check_for_nan_in_grad=True` 时，每个 bucket 在通信前计算本地二范数，并交给 `rerun_state_machine.validate_result()` 检查 `torch.isnan`；容忍度为 `0.001`，用于吸收 FlashAttention backward 的非确定性比较。这是 **collective 前的本地诊断**，不能替代 mixed-precision optimizer 的全局 Inf/NaN 协调。

由于范数覆盖整个 padded bucket，iteration 开头必须清零 `grad_data`；否则 padding 或旧梯度中的异常值也会进入检查。

## 13. 生命周期 API 与不变量

### 13.1 iteration 复位

`DistributedDataParallel.zero_grad_buffer()` 同时完成：

1. 对可训练参数设置 `param.grad_added_to_main_grad=False`；
2. 对所有 `_ParamAndGradBuffer` 调用 `reset()`，执行 `grad_data.zero_()`；
3. 对所有 bucket group 调用 `reset()`，清空 `params_with_grad` 并恢复 `is_last_microbatch=True`。

只清 `param.grad` 或只调用 optimizer 的原生 `zero_grad()` 都不足以复位本模块。

### 13.2 修改实现时必须保持的条件

```text
1. 每个输入 Parameter identity 只出现一次，并且只属于一个内存 bucket。
2. param.main_grad.shape == param.data.shape。
3. param_index_map、bucket_indices、bucket.offset 与实际 view 使用同一 buffer 坐标系。
4. DistOpt 下每个 bucket length B 可被其 intra collective group size D_i 整除。
5. bucket 和 parameter view 均不新增独立 storage。
6. group 内所有 rank 以相同 bucket 数、shape、顺序和 collective 类型进入通信。
7. 最后一个 microbatch 才能使 params_with_grad 达到 params。
8. finish_grad_sync happens-before optimizer 读取 local gradient shard。
9. optimizer 写回 local param shard happens-before 参数 AG。
10. finish_param_sync happens-before 对应 module forward 读取参数。
11. padding 可以参加 collective，但不能被当作真实模型参数或 optimizer state。
12. dense、expert 与 partial DistOpt 使用各自正确的 process-group local rank。
```

## 14. 易错点与排障

### 14.1 布局和 shape

- **把 `bucket_size` 当字节数**：它是近似元素数；参数不会被 bucket 边界切开，padding 后 `B` 还会增大。
- **把 `numel_unpadded` 当真实参数总元素数**：它可能包含 bucket 内的参数对齐空洞；真实范围看 `param_index_map`。
- **保存 DDP 构造前的参数 storage**：DistOpt 会重映射 `param.data`；旧引用不再代表模型工作区。
- **构造后改变参数 numel**：所有 view、bucket offset 和 optimizer range 已固定，会产生越界或静默错位。
- **让原始参数本身是 view**：构造器断言 `old_param_data._base is None`。
- **用 `buffer.numel_unpadded` 做 RS/AG**：collective shape 必须是 padding 后的 `B`。

### 14.2 ready 与 microbatch

- **最后一个 microbatch 仍在 `no_sync()` 中**：不会产生 handle；overlap 路径在 `finish_grad_sync()` 处 assertion。
- **存在动态 unused parameter**：group 的 `params_with_grad` 永远无法等于 `params`。
- **同一参数报告 ready 两次**：通常说明 hook 重复注册、重入 backward 或 fusion 标记错误。
- **忘记 `zero_grad_buffer()`**：旧 `main_grad`、padding 和 ready 集合进入下一 iteration。
- **误用 `param.grad`**：hook 将其累加到 `main_grad` 后置 `None`；optimizer 应读取 buffer/local shard。
- **融合 wgrad 标志不一致**：`grad_added_to_main_grad` 漏设会重复加，过早设置会丢梯度；`zero_out_wgrad` 是特殊覆盖路径。

### 14.3 collective 与 process group

- **用 global rank 选择 shard**：必须使用 ownership group 的 local rank。
- **rank 间参数注册顺序或 dtype 不同**：bucket shape/collective 次序不一致，常表现为 NCCL hang。
- **把 dense group 用于 expert 参数**：会把不同 expert 权重相加；反向误用也会漏归约。
- **只执行 partial DistOpt 的实例内 RS**：还必须在 inter-instance group 对同一 local shard 做 AR。
- **重复发起 AG**：遵守 `param_gather_dispatched`、handle 和 `force_dispatch` 协议。
- **认为 `async_op=False` 就没有 overlap**：partial DistOpt 的 overlap 来自专用 CUDA stream。
- **在 handle/stream 收口前读取数据**：梯度先 `finish_grad_sync()`；参数由 forward pre-hook 或强制同步收口。

### 14.4 FP8 与 bucket grouping

- **用 FP8 的公开 dtype 分配参数 buffer**：底层 storage 必须用 `torch.uint8`。
- **让同一 `param_dtype` 出现多个 buffer**：`partition_buckets()` 会 assertion。
- **随意把非 FP8 bias 合并到第一个 FP8 group**：会让模型末端的早期梯度等待模型开头 bias，削弱 overlap。
- **假定强制单 group 只影响 kernel 数**：它也把启动条件推迟到组内最后一个参数 ready。

### 14.5 快速定位

构造日志会在每个 PP stage 打印 bucket 数、真实参数元素计数和参数名。通信卡住时优先比较同一 process group 内各 rank 的以下元组：

```text
(global_rank, group_local_rank, param_dtype, grad_dtype,
 bucket_id, bucket.offset, bucket.grad_data.numel(),
 len(group.params), len(group.params_with_grad),
 collective_type, param_gather_dispatched)
```

若 shape 和顺序一致，再检查 handle、default/communication stream wait 与最后 microbatch 的 `is_last_microbatch`。

## 15. 贡献与修改指南

### 15.1 修改布局或对齐

任何对 `_ParamAndGradBuffer.__init__()` 的改动都要同步核对：

1. 第一次索引计算和第二次 view 重映射是否产生完全相同的 bucket 边界；
2. `param_index_map`、`bucket_indices`、`bucket.offset` 和 DistOpt `_build_gbuf_range_map()`；
3. shared embedding 在 PP 首尾 stage 的边界一致性；
4. FP8 `param_indices` 的 checkpoint 对应关系；
5. 参数起点与 bucket 尾 padding 的元素/字节单位；
6. `numel_unpadded` 的 checkpoint 兼容语义。

不要让 optimizer 重新遍历模型并猜测 buffer 顺序；buffer metadata 应保持唯一事实来源。若持久化格式也受影响，检查 [分布式 checkpoint 映射与校验](distributed_checkpointing_mapping_and_validation.md)。

### 15.2 修改 bucket grouping

评估两个相反指标：

- group 越小，ready 越早、backward overlap 越细；
- group 越大，coalesced collective 越少、短 kernel 开销越低。

新增策略必须保证所有输入 buffer 的 config、process group 和 group-local size 兼容，并说明在 backward 顺序和 forward AG 反序中的位置。不要只测最终 loss；同时记录首个 RS 启动时间、collective 数量、AG wait 落点和 step time。

### 15.3 修改通信或 overlap

对每个新派发点画出并验证 happens-before 链：

```text
gradient compute
  → gradient factor/NaN check
  → intra RS or AR
  → optional inter AR
  → optimizer reads local grad
  → optimizer writes local param
  → intra AG
  → module reads full param
```

同时检查 `_coalescing_manager` 的 handle 语义、partial DistOpt stream wait、异常路径是否在所有 rank 对称进入 collective，以及 PyTorch 兼容分支是否仍成立。

### 15.4 建议测试矩阵

| 维度 | 至少覆盖 |
|---|---|
| optimizer 路径 | 普通 optimizer、DistOpt、partial DistOpt 多实例 |
| group size | `D=1,2,4`；global rank 与 group-local rank 不同的子组 |
| bucket | 单 bucket、多 bucket、超大单参数、尾 padding、内部参数对齐空洞、shared embedding |
| grouping | 普通一 bucket 一 group、`force_single_bucket_group`、FP8 + BF16 bias 合并 |
| dtype | FP32、FP16、BF16、FP8 storage；`grad_reduce_in_fp32` 开/关 |
| overlap | grad reduce 开/关 × param gather 开/关；`align_param_gather` 开/关 |
| microbatch | `M=1`、`M>1` 且前 `M-1` 次 `no_sync()` |
| parallelism | DP、DP+CP、PP rank 0/非 0、VPP 多 chunk、dense + expert |
| 数值 | SUM/AVG、per-token loss、expert scaling、NaN before collective |
| 生命周期 | zero/reset、重复 ready、重复 AG、禁用/启用 forward pre-hook |

数值验证应分别比较：AG 后完整 `param.data`、RS 后本地 `grad_data` shard、真实参数区间、内部/尾部 padding，以及不同 overlap 配置下的最终参数一致性。

## 16. 建议阅读顺序

按“布局 → 梯度 → 参数 → 优化器”的顺序最容易建立正确心智模型：

1. `BufferType` 与 `shard_buffer()`：确认一维 view 和 group-local shard；
2. `_ParamAndGradBucket`：认识 bucket 只保存 view 与 metadata；
3. `_ParamAndGradBuffer.__init__()` 的第一次反序遍历：手算参数起点、bucket 边界和 padding；
4. `_get()`、`_new_bucket()` 与第二次遍历：确认 `param.data`/`main_grad` 如何映射；
5. `partition_buckets()`：理解内存 bucket 与通信 group 是两个层次；
6. `_ParamAndGradBucketGroup.register_grad_ready()`、`start_grad_sync()`、`finish_grad_sync()`：跟踪 backward RS/AR；
7. `start_param_sync()`、`finish_param_sync()`：跟踪 optimizer 后 AG 和链式预取；
8. `DistributedDataParallel._allocate_buffers_for_parameters()` 与两个 hook：看外部如何配置并驱动本模块；
9. `DistributedOptimizer._build_gbuf_range_map()` 与参数 copy 路径：最后理解 rank-local optimizer state。

## 17. 相关模块文档

- [分布式数据并行](distributed_data_parallel.md)：DDP 配置、autograd hook、microbatch、PP/VPP 与完整 lifecycle；
- [分布式优化器分片](optimization_distributed_optimizer_sharding.md)：bucket range ownership、FP32 main shard、Adam state、参数回写与 checkpoint；
- [优化模块总览](optimization.md)：梯度预处理、mixed precision、optimizer step 和调度器全景；
- [优化器核心](optimization_optimizer_core.md)：工厂、parameter groups、grad scaler 与 `ChainedOptimizer`；
- [并行运行时配置](parallel_runtime_configuration.md)：DP/CP/PP/EP/partial-DP 进程组与 rank 语义；
- [Transformer Engine 集成](transformer_engine_integration.md)：FP8 tensor wrapper、存储 dtype 和相关算子；
- [混合专家](mixture_of_experts.md)：expert 参数属性、EP/Expert-DP 边界；
- [Microbatch 调度](microbatch_scheduling.md)：global batch 与 microbatch 数量的计算；
- [分布式 checkpoint 映射与校验](distributed_checkpointing_mapping_and_validation.md)：`ShardedTensor` 等持久化坐标与验证规则。
