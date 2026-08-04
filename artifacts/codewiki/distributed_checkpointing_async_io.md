# 分布式检查点异步 I/O（Megatron Core v0.10）

`distributed_checkpointing_async_io` 是 Megatron Core（MCore）分布式检查点的执行与落盘层。它把已经规划好的本 rank checkpoint 数据先在训练进程中转移到 CPU，再用后台进程并行写入 `*.distcp` 文件；随后只有在所有默认进程组 rank 都完成写入后，才在前台依次提交 PyTorch DCP `.metadata` 和 MCore `metadata.json`。

本文以源码标签 **`core_v0.10.0`** 为基线，范围严格限定为 `megatron/core/dist_checkpointing/strategies/{async_utils.py,filesystem_async.py}`，并仅引用理解入口所必需的 `megatron/core/dist_checkpointing` 主线代码；不混入 `legacy` 目录。MCore shard 的 shape、offset 与 replica 语义见 [分布式检查点映射与校验](distributed_checkpointing_mapping_and_validation.md)，strategy、planner、DCP 格式及保存/加载全流程见 [分布式检查点策略与 Torch backend](distributed_checkpointing_strategy_and_torch_backend.md)。

## 1. 设计动机

大模型 checkpoint 的慢路径通常不是构造 Python `state_dict`，而是把大量 GPU tensor 写到共享存储。如果训练进程一直等到所有文件落盘，checkpoint 周期会直接转化为 accelerator idle time。简单地把整个 `save()` 放到后台同样不安全，原因包括：

1. **tensor 会继续变化**：下一训练迭代可能原地更新参数和 optimizer state；后台进程不能长期引用仍会被修改的 GPU storage。
2. **保存包含 collective**：DCP plan、完成状态、write result 汇总以及 metadata 发布都要求所有 rank 以一致顺序参与，不能由互不协调的本地线程随意执行。
3. **数据文件不是提交标志**：某些 `*.distcp` 已出现不代表整个 checkpoint 可加载；必须等所有 rank 成功后再写 `.metadata` 和 `metadata.json`。
4. **单个 rank 也需要并行 I/O**：一个 rank 可能负责多个大 tensor shard，需要把写项按大小分桶，并让多个 OS process 同时写不同文件。
5. **fork 与 CUDA 生命周期敏感**：后台子进程继承父进程地址空间；未完成的 D2H copy、子进程 GC 清理父进程拥有的 tensor，均可能产生 CUDA 错误。
6. **没有 payload 的 rank 仍是事务参与者**：fully-parallel 分配或空 local plan 可能使某个 rank 无文件可写，但该 rank 仍必须参加完成判定和 finalizer collective。

MCore v0.10 因而把保存拆成三个阶段：

- **前台准备**：state-dict 转换、DCP local/global plan、按桶解析数据、GPU→CPU staging；
- **后台写数据**：每个有数据的 rank 启动一个异步代理进程，代理再为非空 bucket 启动 worker；
- **前台分布式提交**：所有 rank 确认后台进程结束，收集 `WriteResult`，提交两层 metadata。

这里的“异步”只覆盖 payload 文件 I/O。planning、D2H staging 和 distributed finalization 都仍在训练主进程的同步路径上。

## 2. 系统位置与职责边界

```mermaid
flowchart LR
    Model["GPT / Transformer / MoE<br/>model shards"]
    Opt["Optimizer<br/>optimizer shards"]
    Map["mapping.py<br/>global shape · offset · replica"]
    Ser["serialization.save()<br/>事务编排"]
    Strategy["TorchDistSaveShardedStrategy<br/>MCore → DCP + planning"]

    Writer["FileSystemWriterAsync<br/>分桶 · CPU staging · worker I/O"]
    Request["AsyncRequest<br/>后台函数 + finalizer 链"]
    Queue["AsyncCallsQueue<br/>FIFO 调度与提交"]
    Caller["DistributedAsyncCaller<br/>每 rank 一个后台代理进程"]

    DCP["PyTorch DCP<br/>SavePlan · WriteResult · .metadata"]
    Storage["共享 checkpoint 目录<br/>*.distcp · .metadata · metadata.json"]

    Model --> Map
    Opt --> Map
    Map --> Ser --> Strategy
    Strategy --> Writer
    Writer --> Request
    Request --> Queue --> Caller
    Caller --> Writer
    Writer --> Storage
    Queue --> DCP --> Storage
    Ser --> Storage
```

职责边界如下：

- `async_utils.py` 管理请求生命周期、后台代理进程以及跨 rank 的完成语义；它不知道 tensor shard 如何映射到全局 tensor，也不直接写 checkpoint 文件。
- `filesystem_async.py` 把 DCP `SavePlan` 转换成 CPU 数据与文件 bucket，并执行实际文件 I/O；它不自行决定何时启动后台保存，也不提交 MCore `metadata.json`。
- `TorchDistSaveShardedStrategy.async_save()` 创建 writer、同步完成 DCP planning，并把 writer 的保存函数包装为 `AsyncRequest`。详细的格式转换和 planner 行为见 [分布式检查点策略与 Torch backend](distributed_checkpointing_strategy_and_torch_backend.md)。
- `serialization.save(async_sharded_save=True)` 是应用级入口。它同步保存 `common.pt`，并把写 `metadata.json` 的动作追加到 request finalizer 链末尾。
- 本模块只实现 save 侧；load 仍由 DCP `FileSystemReader` 和 load strategy 完成。
- 本模块不创建 TP、PP、DP、CP 或 EP process group。未显式传 `group` 的 collective 均作用于默认全局进程组；rank 拓扑背景见 [并行运行时配置](parallel_runtime_configuration.md)。
- fully-parallel wrapper 可以在进入本模块前改变“哪个 rank 写哪个 shard”，但不会改变这里的请求、进程和提交协议。

### 2.1 依赖关系

```mermaid
flowchart TD
    Serialization["dist_checkpointing/serialization.py<br/>应用事务入口"]
    Base["strategies/base.py<br/>AsyncSaveShardedStrategy"]
    TorchStrategy["strategies/torch.py<br/>TorchDistSaveShardedStrategy"]
    Saver["strategies/state_dict_saver.py<br/>plan / DCP finalize"]

    AsyncUtils["async_utils.py"]
    FSAsync["filesystem_async.py"]

    TorchDist["torch.distributed<br/>all_reduce · barrier · gather_object"]
    TorchMP["torch.multiprocessing<br/>fork · spawn Manager · Queue"]
    DCP["torch.distributed.checkpoint<br/>FileSystemWriter · SavePlan · WriteItem"]
    DCPPrivate["DCP private APIs<br/>_StoragePrefix · _write_item"]
    Runtime["Python / OS<br/>deque · gc · queue · os.fsync · pathlib"]
    Psutil["psutil<br/>worker RSS debug"]

    Serialization --> Base --> TorchStrategy
    TorchStrategy --> AsyncUtils
    TorchStrategy --> FSAsync
    TorchStrategy --> Saver
    Saver --> FSAsync
    Saver --> DCP
    AsyncUtils --> TorchDist
    AsyncUtils --> TorchMP
    FSAsync --> TorchMP
    FSAsync --> DCP
    FSAsync --> DCPPrivate
    FSAsync --> Runtime
    FSAsync --> Psutil
```

其中 `state_dict_saver.py` 是本模块的直接编排依赖，但不属于当前模块树的核心组件；本文只说明它与 async I/O 的接口，不重复 planner 实现。PyTorch 私有 DCP API 是版本升级时风险最高的依赖，见第 14.4 节。

## 3. 文件、入口符号与建议阅读顺序

| 文件 | 入口符号 | 主要职责 | 关键调用关系 |
|---|---|---|---|
| `strategies/async_utils.py` | `AsyncRequest` | 描述一个可调度保存：`async_fn`、参数和有序 finalizer | strategy 构造；serialization 追加 metadata finalizer；queue 冻结并调度 |
| 同上 | `DistributedAsyncCaller` | 在本 rank fork 后台代理进程，并用 global `all_reduce` 判断所有 rank 是否完成 | `schedule_async_call()` → `torch.cuda.synchronize()` → `mp.Process.start()`；`is_current_async_call_done()` → `all_reduce()` → `join()` |
| 同上 | `_ActiveAsyncRequest` | 把本地递增 `idx`、caller 和冻结后的 request 绑定为队列元素 | 仅供 `AsyncCallsQueue` 内部使用 |
| 同上 | `AsyncCallsQueue` | FIFO 管理多个请求、运行 finalizer、检查各 rank 的 request index 一致 | `schedule_async_request()`；`maybe_finalize_async_calls()`；`close()` |
| `strategies/filesystem_async.py` | `FileSystemWriterAsync` | 把 DCP write items 分桶、staging 到 CPU，并由多进程写文件 | `prepare_write_data()` → `get_save_function_and_args()` → `write_preloaded_data_multiproc()` → `retrieve_write_results()` |
| 同上 | `_split_by_size_and_type()` | BYTE_IO 轮询分配；tensor 按估算字节数做贪心负载均衡 | `prepare_write_data()` 调用 |
| 同上 | `_split_by_separation_hint()` | 按 `WriteItem.index.fqn` 前缀把 bucket 再分成两组 | 影响文件名和文件隔离，不改变 checkpoint 逻辑 key |
| 同上 | `_item_size()` | 用 DCP chunk shape 与 dtype 估算 tensor item 字节数 | 仅用于分桶，不改变真实 tensor |
| 同上 | `_disable_gc()` / `_process_memory()` | fork 子进程中抑制 GC；记录 worker RSS 变化 | 两层写进程使用；RSS 只用于 debug 日志 |

推荐阅读顺序：

1. 先读 `AsyncRequest`，明确“后台数据写”和“前台提交”的分界；
2. 再读 `FileSystemWriterAsync.prepare_write_data()` 与 `get_save_function_and_args()`，理解 request 的函数和参数从何而来；
3. 沿 `DistributedAsyncCaller.schedule_async_call()` 看 outer process 的启动；
4. 读 `write_preloaded_data_multiproc()` 与 `write_preloaded_data()`，理解每 rank 内部的 process tree、结果队列和错误返回；
5. 最后读 `AsyncCallsQueue.maybe_finalize_async_calls()`，再跳到 `save_state_dict_async_finalize()` 和 `serialization.save()` 查看 `.metadata` / `metadata.json` 的提交顺序；
6. 若要理解 `WriteItem` 如何从 `ShardedTensor` 生成，再转到 [分布式检查点策略与 Torch backend](distributed_checkpointing_strategy_and_torch_backend.md)，不要从本模块反推全局 shard 语义。

下划线开头的 class/function 和从 `torch.distributed.checkpoint` 导入的私有符号均应视为内部实现，不是稳定扩展 API。

## 4. 核心对象模型

```mermaid
classDiagram
    class AsyncRequest {
        +Optional~Callable~ async_fn
        +Tuple async_fn_args
        +List~Callable~ finalize_fns
        +bool is_frozen
        +add_finalize_fn(fn)
        +execute_sync()
        +freeze() AsyncRequest
    }

    class DistributedAsyncCaller {
        +Optional~Process~ process
        +Optional~float~ start_time
        +schedule_async_call(async_fn, save_args)
        +is_current_async_call_done(blocking) bool
    }

    class _ActiveAsyncRequest {
        +int idx
        +DistributedAsyncCaller async_caller
        +AsyncRequest async_request
    }

    class AsyncCallsQueue {
        +deque async_calls
        +int call_idx
        +schedule_async_request(request) int
        +maybe_finalize_async_calls(blocking) List~int~
        +get_num_unfinalized_calls() int
        +close()
    }

    class FileSystemWriterAsync {
        +List~WriteBucket~ write_buckets
        +Queue results_queue
        +Optional~str~ separation_hint
        +prepare_write_data(plan, planner)
        +get_save_function_and_args()
        +write_preloaded_data_multiproc()
        +write_preloaded_data()
        +retrieve_write_results()
    }

    AsyncCallsQueue "1" o-- "0..*" _ActiveAsyncRequest
    _ActiveAsyncRequest --> DistributedAsyncCaller
    _ActiveAsyncRequest --> AsyncRequest
    AsyncRequest ..> FileSystemWriterAsync : async_fn / finalize closure
    FileSystemWriterAsync --|> FileSystemWriter
```

### 4.1 `AsyncRequest`：执行描述而不是运行中的 Future

`AsyncRequest` 是一个 `NamedTuple`：

```text
AsyncRequest(
    async_fn: Optional[Callable],
    async_fn_args: Tuple,
    finalize_fns: List[Callable],
    is_frozen: bool = False,
)
```

它不包含线程、进程、完成事件或返回值，也不自动开始执行。`async_fn=None` 表示本 rank 没有 payload 要写；该 rank 的 finalizer 仍会运行，因此仍能参加 global transaction。

`finalize_fns` 按列表顺序同步执行。默认 Torch save 路径的顺序是：

1. strategy finalizer：收集 writer result，coordinator 写 `.metadata`，然后 global barrier；
2. serialization finalizer：global rank 0 写 `metadata.json`，然后 global barrier；
3. 上层在 request 被调度前追加的其他 finalizer。

`add_finalize_fn()` 只允许在 `is_frozen=False` 时调用。`freeze()` 返回一个新的 tuple，并把 `is_frozen` 设为 `True`；它不会深拷贝 `finalize_fns`。因此冻结是**浅层约束**：持有原列表引用的代码仍能修改冻结 request 看到的列表。扩展代码不应依赖这种可变性，应在 `schedule_async_request()` 前完成 finalizer 注册。

`execute_sync()` 在当前进程调用 `async_fn(*async_fn_args)`，执行一次默认 global barrier，然后依次调用 finalizer。它用于需要同步执行同一 request 协议的场景；queue 路径还额外提供后台 process、全局存活判定、FIFO 与 call index 校验，因此两者不是完全相同的调度实现。

### 4.2 `_ActiveAsyncRequest` 与 `AsyncCallsQueue`

`_ActiveAsyncRequest` 是队列内部的三元组：

```text
(idx, DistributedAsyncCaller, frozen AsyncRequest)
```

`AsyncCallsQueue.call_idx` 从 `-1` 开始，每次本地调度先递增。所有 rank 必须以同一顺序调度相同的逻辑保存，否则 finalizer 中的 collective 可能先失配，队尾的 index 检查也会报错。

队列严格按 FIFO 查看队首：后一个请求即使先写完，也不能越过仍在运行的前一个请求提交 metadata。这既保持 checkpoint 提交顺序，也会造成 head-of-line blocking。

### 4.3 `DistributedAsyncCaller`

每个 active request 在每个 rank 上拥有独立 caller。caller 最多管理一个 outer background process：

- `schedule_async_call()` 先对当前 CUDA device 执行 `torch.cuda.synchronize()`，再用 multiprocessing `fork` 启动 `async_fn`；
- `is_current_async_call_done()` 把本地 `process.is_alive()` 转为当前 CUDA device 上 shape 为 `[1]`、dtype 为 `torch.int` 的 tensor；
- 默认 `all_reduce` 使用 SUM。只要全局和大于 0，就表示至少一个 rank 的 outer process 仍存活；
- 全局完成后，本 rank `join()` 自己的 process 并清空 handle；
- caller 本身不检查 `process.exitcode`，实际错误主要依靠 writer 的 result queue 在 finalizer 阶段报告。

`blocking=False` 只表示“若任一 rank 仍在写，不等待它完成”；该方法本身仍执行一次阻塞式 distributed `all_reduce`，不是无通信的本地 poll。

## 5. 保存协议：前台 staging、后台 payload、前台提交

```mermaid
flowchart TD
    Input["本 rank DCP state_dict"]
    Plan["local/global SavePlan<br/>前台 collective"]
    Bucket["WriteItem 分桶<br/>按 size/type/prefix"]
    Resolve["planner.resolve_data(item)"]
    Stage["tensor.detach().to('cpu', non_blocking=True)<br/>bytes 保持 CPU object"]
    Sync["torch.cuda.synchronize()<br/>确保 D2H 完成"]
    Fork["fork outer async process"]
    Workers["每个非空 bucket 一个 fork worker"]
    Files["写 *.distcp<br/>flush via close + os.fsync"]
    Results["每 worker List[WriteResult]"]
    Gather["各 rank gather_object(write_results)"]
    DCPMeta["coordinator 0: FileSystemWriter.finish()<br/>写 .metadata"]
    Barrier1["global barrier"]
    MCoreMeta["global rank 0: save_config()<br/>写 metadata.json"]
    Barrier2["global barrier"]

    Input --> Plan --> Bucket --> Resolve --> Stage --> Sync --> Fork --> Workers --> Files --> Results --> Gather --> DCPMeta --> Barrier1 --> MCoreMeta --> Barrier2
```

### 5.1 阶段一：planning 与 `prepare_write_data()`

`TorchDistSaveShardedStrategy.async_save()` 先调用 `save_state_dict_async_plan()`。该 helper 在默认进程组上完成 local/global planning，得到本 rank 的 central `SavePlan`，然后同步调用：

```python
storage_writer.prepare_write_data(central_plan, planner)
```

`FileSystemWriterAsync.prepare_write_data()` 完成以下工作：

1. 从 `plan.storage_data` 取得 DCP `_StoragePrefix`；
2. 按 `thread_count` 和可选 `separation_hint` 计算 bucket 数；
3. 将 BYTE_IO 项轮询分配，将 tensor 项按估算大小从大到小贪心放入当前最小 bucket；
4. 对 BYTE_IO 调用 `planner.resolve_data(item)`，保留解析后的 bytes-like object；
5. 对 tensor 调用 `planner.resolve_data(item).detach().to('cpu', non_blocking=True)`；
6. 为每个非空 bucket 分配唯一文件名并保存为 `WriteBucket`；
7. 若本 rank 有文件要写，取得一个 multiprocessing manager queue 作为 outer process → 训练主进程的结果通道。

这一步在 `async_save()` 返回前完成。`non_blocking=True` 可能只把 D2H copy 排入 CUDA 队列；真正 fork 前，`DistributedAsyncCaller.schedule_async_call()` 的 `torch.cuda.synchronize()` 会等待当前 device 上的 copy 完成。源码没有显式调用 `pin_memory()`，不要把这里描述为保证使用 pinned host memory。

### 5.2 tensor shape 与字节数

对一个 tensor `WriteItem`，分桶估算为：

```text
item_bytes = product(item.tensor_data.chunk.sizes)
             × torch._utils._element_size(item.tensor_data.properties.dtype)
```

其中：

- `chunk.sizes` 是 DCP planner 视角下这个 write item 的 chunk shape；
- `planner.resolve_data(item)` 返回的 tensor 会保持其解析后 shape 与 dtype，并整体 staging 到 CPU；
- 普通 shard 的 chunk shape 通常对应待写局部块；N-D flattened tensor 可能已经被 strategy reformulate，不能简单等同于原 MCore `ShardedTensor.local_shape`；
- BYTE_IO 没有 `tensor_data`，不参与 `_item_size()` 计算；它按 item 个数轮询，而不是按序列化后字节数均衡；
- 本模块不会 all-gather tensor payload，也不会把局部 shard 拼成完整 global tensor。global shape 与 offset 已在上游 mapping/planner metadata 中表达。

shape 和 reformulation 的完整规则见 [分布式检查点映射与校验](distributed_checkpointing_mapping_and_validation.md) 与 [分布式检查点策略与 Torch backend](distributed_checkpointing_strategy_and_torch_backend.md)。

### 5.3 `WriteBucket` 与文件布局

类型别名为：

```text
WriteBucket = Tuple[
    Path,                       # 实际文件路径
    str,                        # DCP storage key / 文件名
    Tuple[
        list[(WriteItem, bytes_data)],
        list[(WriteItem, CPU Tensor)],
    ],
]
```

文件名概念上为：

```text
{group_prefix}{storage_plan.prefix}{local_file_index}{DEFAULT_SUFFIX}
```

`DEFAULT_SUFFIX` 通常是 `.distcp`。空 bucket 不创建文件；每个非空 bucket 对应一个 worker 和一个文件。

构造器只支持父类配置 `single_file_per_rank=True`；传 `False` 会立即抛出 `NotImplementedError`。这个 DCP compatibility flag 不应按字面理解为“物理上每 rank 恰好一个文件”：当前实现仍可按 `thread_count` 为一个 rank 生成多个 bucket 文件，实际文件数由下表决定。

| 配置 | 初始 bins | 分组后最大非空文件数 / rank | 行为 |
|---|---:|---:|---|
| `separation_hint is None` | `thread_count` | `thread_count` | 所有 key 共同做大小均衡 |
| `separation_hint != None` | `thread_count // 2` | `2 × floor(thread_count / 2)`，且不超过 `thread_count` | 每个 bin 再拆为 prefix 匹配组与默认组 |

使用 `separation_hint` 时 `thread_count` 必须大于 1。匹配规则是 `item.index.fqn.startswith(separation_hint)`，不是正则或包含匹配。hint 还会原样参与文件名前缀；应使用稳定、安全、不含路径穿越含义的 key prefix。

### 5.4 阶段二：后台 process tree

虽然配置名是 `thread_count`，MCore v0.10 的实际写并发单位是 **OS process**，不是 Python thread：

```mermaid
flowchart TD
    Parent["每个 distributed rank<br/>训练主进程"]
    Manager["spawn context Manager server<br/>全局 results queue"]
    Outer["fork outer async process<br/>write_preloaded_data_multiproc"]
    W0["fork worker 0<br/>bucket 0 → file 0"]
    W1["fork worker 1<br/>bucket 1 → file 1"]
    WN["fork worker N<br/>bucket N → file N"]
    LQ["local_results_queue<br/>worker result / Exception"]
    CQ["count_queue<br/>JoinableQueue completion"]
    GQ["本 rank 模块级 manager results_queue<br/>dict / Exception"]

    Parent --> Manager
    Parent --> Outer
    Outer --> W0
    Outer --> W1
    Outer --> WN
    W0 --> LQ
    W1 --> LQ
    WN --> LQ
    W0 --> CQ
    W1 --> CQ
    WN --> CQ
    LQ --> Outer
    CQ --> Outer
    Outer --> GQ --> Parent
```

进程层次如下：

1. 训练主进程在 `prepare_write_data()` 中按需创建/复用本 rank 的 manager queue；该 manager 使用 `spawn` context。
2. `DistributedAsyncCaller` 使用 `fork` 启动 outer async process，target 是 `write_preloaded_data_multiproc()`。
3. outer process 再使用 `fork`，为每个非空 `WriteBucket` 启动一个 worker。
4. worker 把 `(local_proc_idx, List[WriteResult] | Exception)` 放入 local queue，再对 count queue 调用 `task_done()`。
5. outer process 等 `count_queue.join()`，收齐结果，整理为 `dict[local_proc_idx, List[WriteResult]]` 或一个 `Exception`，放入 manager queue。
6. 训练主进程在 finalizer 中调用 `retrieve_write_results()`，把 dict 展平成单个 `List[WriteResult]`。

outer process 和 worker 都用 `_disable_gc()` 包裹。原因不是性能优化，而是避免 fork 子进程的 GC 清理从父进程继承、由父进程拥有的 tensor，从而触发 CUDA 生命周期错误。维护者不应在这些子进程中加入 CUDA kernel、D2H/H2D copy 或 distributed collective。

### 5.5 worker 的实际写顺序

`write_preloaded_data()` 对单个 bucket 执行：

1. 以 `wb` 打开目标文件；
2. 先写 bucket 内的 BYTE_IO；
3. 再写 CPU tensor，并断言 `tensor.is_cpu`；
4. 每一项由 PyTorch DCP 私有 helper `_write_item()` 写入并产生 `WriteResult`；
5. 默认调用 `os.fsync(stream.fileno())`；
6. 关闭文件，把结果或捕获到的异常放入 local queue；
7. 记录该 worker 前后 RSS 差值到 debug 日志。

文件直接写最终路径，没有临时文件 + rename 的 item-level 原子发布。worker 崩溃可能留下截断或部分写入的 `.distcp`；正确性依赖 finalizer 不发布最终 metadata，而不是依赖 payload 文件本身原子。

### 5.6 阶段三：result 汇总与双层 metadata 提交

后台 process 结束只意味着本 rank 的 payload worker 已退出。完整提交还需：

1. `FileSystemWriterAsync.retrieve_write_results()` 从 manager queue 读取本 rank 结果；
2. 检查是否为 `Exception`，以及结果 bucket 数是否等于 `write_buckets` 数；
3. `save_state_dict_async_finalize()` 通过 DCP `_DistWrapper.gather_object()` 把每 rank 的 `List[WriteResult]` 汇总到 coordinator；
4. coordinator rank 0 在没有 node failure 时调用 `FileSystemWriter.finish(global_metadata, all_results)`，写 DCP `.metadata`；
5. strategy finalizer 执行一次默认 global `barrier()`；
6. serialization finalizer 在 global rank 0 调用 `save_config()`，写 MCore `metadata.json`；
7. serialization finalizer 再执行一次默认 global `barrier()`；
8. queue 用 `all_reduce(MAX)` 检查所有 rank 的本地 `call_idx` 是否一致，然后把该 index 报告为 finalized。

目录可见性按以下顺序增长：

```text
common.pt（同步）
    → 部分或全部 *.distcp
    → DCP .metadata
    → MCore metadata.json
```

对 MCore 加载入口而言，`metadata.json` 是 backend/version 可解析的最终提交标志。在它出现前，即使 payload 文件和 `.metadata` 已存在，也不应把目录当作完整 MCore distributed checkpoint。

## 6. 组件交互与端到端时序

```mermaid
sequenceDiagram
    participant A as 应用 / training loop
    participant S as serialization.save
    participant T as TorchDistSaveShardedStrategy
    participant W as FileSystemWriterAsync
    participant Q as AsyncCallsQueue
    participant C as DistributedAsyncCaller
    participant O as outer process
    participant P as bucket workers
    participant V as save_state_dict_async_finalize
    participant D as DCP coordinator rank 0
    participant F as shared filesystem

    A->>S: save(..., async_sharded_save=True)
    S->>S: preprocess + common.pt
    S->>T: async_save(sharded_state_dict, dir)
    T->>T: MCore → DCP + global planning
    T->>W: prepare_write_data(plan, planner)
    W->>W: resolve + GPU→CPU staging + buckets
    T-->>S: AsyncRequest(save_fn, strategy_finalize)
    S->>S: append metadata_finalize_fn
    S-->>A: AsyncRequest

    A->>Q: schedule_async_request(request)
    Q->>C: schedule_async_call(save_fn, args)
    C->>C: torch.cuda.synchronize()
    C->>O: fork
    Q-->>A: call_idx

    par 后续训练计算
        A->>A: next forward/backward/optimizer work
    and 后台 payload I/O
        O->>P: fork one worker per bucket
        P->>F: write *.distcp + fsync
        P-->>O: WriteResult / Exception
        O-->>W: manager results queue
    end

    A->>Q: maybe_finalize_async_calls(False)
    Q->>C: global all_reduce(is_alive)
    alt 任一 rank 仍在写
        C-->>Q: False
        Q-->>A: []
    else 所有 rank outer process 已结束
        C->>C: join local process
        Q->>V: run strategy finalizer
        V->>W: retrieve_write_results()
        W-->>V: local List[WriteResult]
        V->>D: gather_object(write_results)
        D->>F: write .metadata
        V->>V: global barrier
        Q->>S: serialization finalizer
        S->>F: global rank 0 writes metadata.json
        Q->>Q: global barrier
        Q->>Q: all_reduce(MAX, call_idx)
        Q-->>A: [finalized call_idx]
    end
```

这里有两个容易混淆的“队列”：

- `AsyncCallsQueue.async_calls` 是训练主进程中的 FIFO，请求级队列；
- `FileSystemWriterAsync.results_queue` 是 multiprocessing manager queue，用于传递本 rank 某次 writer 的 worker 结果。

二者既不是 CUDA stream，也不是 PyTorch `Future`。`FileSystemWriterAsync.write_data()` 明确抛出 `NotImplementedError`，说明这个 writer 不能直接代入标准 DCP `write_data()` 流程，必须走“plan → external async function → finalize”协议。

## 7. `AsyncCallsQueue` 的状态机与顺序保证

```mermaid
stateDiagram-v2
    [*] --> Mutable: AsyncRequest created
    Mutable --> Frozen: schedule_async_request / freeze
    Frozen --> Running: outer process started<br/>or async_fn is None
    Running --> Running: nonblocking poll<br/>global alive sum > 0
    Running --> Ready: global alive sum == 0
    Running --> Ready: blocking=True and local join completes
    Ready --> Finalizing: pop FIFO head
    Finalizing --> Finalized: run finalize_fns<br/>validate call_idx
    Finalized --> [*]
```

### 7.1 调度

`schedule_async_request()` 必须由所有 rank 调用：

1. 本地 `call_idx += 1`；
2. 新建 `DistributedAsyncCaller`；
3. `async_request.freeze()`；
4. 调度 `async_fn`；无函数的 rank 不创建 process；
5. 把 `_ActiveAsyncRequest` 加到 deque 末尾；
6. 返回 index 供上层跟踪。

该方法没有 collective；如果某个 rank 漏调度，问题通常会在后续 poll/finalizer collective 中表现为 hang 或 index mismatch，而不是在调度点立即报错。

### 7.2 非阻塞 finalize

`maybe_finalize_async_calls(blocking=False)` 只检查队首：

- 每个 rank 计算本地 outer process 是否存活；
- 对 shape `[1]` 的 CUDA int tensor做默认 global SUM `all_reduce`；
- 和大于 0 时所有 rank 返回“未完成”，queue 停止继续检查；
- 和等于 0 时各 rank join 自己已结束的 process，弹出队首并运行 finalizer；
- 完成一个 request 后继续查看下一个队首，直到遇到尚未完成的请求或队列为空。

因此一次调用可能返回零个、一个或多个 finalized index。

### 7.3 阻塞 finalize 与关闭

`blocking=True` 时，caller 在第一次 status `all_reduce` 后直接 `join()` 本地 process；无 payload 的 rank 会更早进入 finalizer，并在其中的 gather/barrier 等待其他 rank。queue 会持续处理，直至所有 active request 均 finalized。

`close()` 只是：

```text
maybe_finalize_async_calls(blocking=True)
```

它不会禁止后续再次 schedule，也没有 context-manager protocol。应用应在训练退出、切换 checkpoint 目录或销毁 distributed process group 前显式调用，并确保所有 rank 同步执行。

### 7.4 call index 校验

每个 request 的所有 finalizer 执行完后，queue 构造 shape `[1]` 的 CUDA int tensor `[call_idx]`，执行默认 global `all_reduce(op=MAX)`。本 rank 断言 reduce 后的值仍等于自己的 `call_idx`。

这只能作为末端一致性检查，不能替代正确的 collective 顺序：

- 若 rank 在前面的 DCP gather 或 barrier 已经处理了不同请求，程序可能在到达该 assert 前就阻塞；
- 当 index 不同时，持有较小 index 的 rank 会失败，持有全局最大 index 的 rank 可能通过该本地断言；
- 正确做法是让所有 rank 在相同训练控制点创建、调度和 finalize 相同保存序列。

## 8. 进程组、rank、device 与通信原语

本模块所有显式 distributed 调用都省略 `group` 参数，因此使用默认全局 process group。不要把它们误解为 TP、PP、DP、CP 或 EP subgroup collective。

| 阶段 | 原语 | process group / rank | 数据与 shape | 作用 |
|---|---|---|---|---|
| staging | `Tensor.to('cpu', non_blocking=True)` | 本 rank、无 process group | 每个 resolved tensor，保持解析后 shape/dtype | GPU→CPU 数据移动，不是 rank 间通信 |
| fork 前 | `torch.cuda.synchronize()` | 本 rank 当前 CUDA device | 无通信 payload | 等待 D2H 和先前 device work，避免 fork 继承未完成 copy |
| 完成轮询 | `torch.distributed.all_reduce(ten)` | 默认全局 group，默认 SUM | CUDA `int` tensor，shape `[1]`，值为本地 `is_alive` | 判断是否任一 rank 仍在写 |
| 本地回收 | `Process.join()` | 本 rank、无 process group | 无 | 回收 outer process |
| writer result 汇总 | `_DistWrapper.gather_object(write_results)` | planning 使用的 group；默认 `None` 即全局，coordinator 0 | Python `List[WriteResult]` / failure 信息 | coordinator 获取所有文件条目 |
| DCP metadata 完成 | `torch.distributed.barrier()` | 默认全局 group | 无 tensor payload | 保证所有 rank 观察到 `.metadata` 阶段完成 |
| MCore metadata 完成 | rank 0 `save_config()` + `barrier()` | global rank 0 + 默认全局 group | 小型 JSON 控制面 | 发布并同步 `metadata.json` |
| request index 校验 | `all_reduce(MAX)` | 默认全局 group | CUDA `int` tensor，shape `[1]` | 检查本地 request 序列号一致 |
| `execute_sync()` 分界 | `barrier()` | 默认全局 group | 无 | `async_fn` 完成后再运行 finalizer |

重要约束：

- `torch.cuda.current_device()` 和 `torch.cuda.synchronize()` 使该实现假设每个 distributed worker 有可用 CUDA device；它不是通用 CPU-only/Gloo 异步 writer。
- status/index tensor 位于 CUDA device。默认 process group 必须能处理该 device tensor；典型 MCore 训练使用 NCCL。
- 每个 PP stage、TP rank、DP replica 和 EP rank 只写上游分配给自己的 local items，但它们仍以 global rank 参与 queue collective。
- 文件 payload 通过共享文件系统传输，不通过 NCCL all-gather/all-to-all。训练态 tensor collective 见 [张量并行原语](tensor_parallel_primitives.md) 和 [分布式数据并行](distributed_data_parallel.md)。

## 9. 与流水线并行训练的时序

本模块不发送 activation、不安排 microbatch，也不理解 1F1B/interleaved schedule。它与 pipeline parallelism 的关系是**保存边界和资源重叠**。

```mermaid
flowchart LR
    Drain["完成当前迭代<br/>排空所有 PP microbatches"]
    Stable["optimizer step 完成<br/>参数与 state 稳定"]
    AllRanks["所有 global ranks<br/>进入 serialization.save"]
    Foreground["同步 preprocessing + plan<br/>GPU→CPU staging"]
    Spawn["所有 rank 同序调度 request"]
    NextIter["下一迭代 PP forward/backward"]
    IO["后台 *.distcp I/O"]
    Poll["所有 rank 在一致控制点 poll"]
    Commit["DCP finalize + 两次 barrier<br/>metadata.json 可见"]

    Drain --> Stable --> AllRanks --> Foreground --> Spawn
    Spawn --> NextIter
    Spawn --> IO
    NextIter --> Poll
    IO --> Poll --> Commit
```

推荐时序是：

1. 当前训练迭代的所有 pipeline microbatch 已结束；若使用 interleaved schedule，也必须完成所有 virtual pipeline chunk 的相关更新；
2. optimizer step 和需要进入 checkpoint 的 scheduler/RNG 状态已经稳定；
3. 所有 global ranks 同步进入 save preprocessing、DCP planning 与 CPU staging；
4. 所有 rank 以相同 request 顺序调用 `schedule_async_request()`；
5. 训练可开始下一迭代，PP compute 与后台文件 I/O 重叠；
6. 所有 rank 在训练循环中的一致控制点调用 `maybe_finalize_async_calls()`；
7. finalizer collective 完成后 checkpoint 才提交。

不能在某个 PP stage 单独 poll，也不能让不同 stage 根据本地 wall-clock 独立决定是否调用 poll。即使 `blocking=False`，poll 仍包含 global `all_reduce`；调用次数或顺序不一致会与训练中的其他 collective 交叉，导致 hang。

前台 staging 完成前不要恢复会修改源 tensor 的 optimizer 工作。调度返回后，worker 只依赖 staged CPU tensor，GPU 参数才可以继续变化。这里的 CPU 快照语义依赖 planner 解析到的数据已完整 copy；删除 `torch.cuda.synchronize()` 或把 staging 移到 fork 后都会破坏这一保证。

## 10. 内存、并发度与背压

### 10.1 CPU 内存生命周期

每个 tensor item 在前台创建一份 detached CPU tensor。一个请求的近似 staging payload 为：

```text
sum(product(resolved_tensor.shape) × element_size(dtype))
    + serialized BYTE_IO
    + Python / planner / WriteResult overhead
```

实际 RSS 还包括 fork 页表、queue serialization 和文件系统 buffer。fork 通常以 copy-on-write 共享页，但不能把它理解为“异步保存不占额外 CPU 内存”。父进程中的 writer/request closure 会一直持有 staged buckets，直到 finalizer 完成并释放 request。

`thread_count` 只改变 bucket/worker/文件并行度，不减少 staging 的 tensor 总字节数。多个未完成 request 会近似线性累积 CPU 快照，并增加文件描述符、process 和 manager queue 压力。

### 10.2 没有内建背压

`AsyncCallsQueue` 对长度没有上限，也不会在 schedule 前自动 finalize 旧请求。调用方应使用：

```text
queue.get_num_unfinalized_calls()
```

实施自己的策略，例如只允许一个 in-flight checkpoint，或在达到阈值时调用 `maybe_finalize_async_calls(blocking=True)`。该计数是本地值，不含 collective；它只有在各 rank 调度序列本来就一致时才可用于全局控制决策。

### 10.3 v0.10 的跨请求结果队列风险

`_get_write_results_queue()` 在**每个训练 rank 内**懒加载一个全局 manager queue，并被该 rank 后续的 `FileSystemWriterAsync` 实例复用。queue 消息没有 checkpoint index 或 writer identity。

如果同一 rank 同时存在多个 outer writer process，后创建的请求可能先把结果放入共享 queue。FIFO request finalization 随后由较早 writer 调用 `get_nowait()`，可能取到另一个请求的结果：

- bucket 数不同通常触发 incomplete-results 检查；
- bucket 数相同则未必能在本模块内识别错误归属；
- 对应的 `WriteResult` 可能与当前 metadata/planner 不匹配。

因此对 MCore v0.10，稳妥的运行建议是**每个 rank 最多保留一个实际写入中的 checkpoint request**。若要正式支持多 in-flight save，应给结果消息增加 request id、为每个 writer 使用独立结果通道，或在 manager 侧做按 id 分流，并增加乱序完成测试。

## 11. 失败模型与提交一致性

### 11.1 正常 Python 写异常

worker 捕获 `open()`、`_write_item()`、`fsync()` 等异常，把异常对象经 local queue 传给 outer process。outer process 再把它放入 manager queue；`retrieve_write_results()` 将其转换为：

```text
RuntimeError("Worker failure: ...")
```

此时当前 rank 不会提交 DCP `.metadata`，后续 `metadata.json` 也不应发布。

### 11.2 硬崩溃与无超时等待

实现没有 worker watchdog 或 timeout：

- worker 若在调用 `count_queue.task_done()` 前被 kill，outer process 可能永久阻塞在 `count_queue.join()`；
- outer process 若在写 manager queue 前异常退出，caller 只观察到“不再 alive”并 join，finalizer 随后看到空 queue；
- caller 不检查非零 `exitcode`，因此错误要到 result retrieval 才暴露；
- `close(blocking=True)` 也没有超时，遇到卡住的 filesystem 或 worker 时可能永久等待。

生产训练应依赖作业级 watchdog、distributed timeout 和 checkpoint 目录清理策略，不应把 `close()` 当作故障恢复机制。

### 11.3 跨 rank 错误传播的限制

`save_state_dict_async_finalize()` 在调用 `gather_object()` 前，先在每个 rank 本地执行 `retrieve_write_results()`。如果某个 rank 在 retrieval 阶段抛异常，其他 rank 可能已经进入 gather 并等待该失败 rank，造成 collective timeout，而不是所有 rank 同步得到同一异常。

贡献者若增强错误处理，应先把本地 success/error 包装成可 gather 的对象，让所有 rank 都参加同一个 collective，再由 coordinator 形成统一 failure map；不要让单 rank 在 global finalize collective 之前提前退出。

### 11.4 部分目录的语义

| 目录状态 | 可能原因 | 是否视为完整 MCore checkpoint |
|---|---|---|
| 只有 `common.pt` | sharded planning/staging 前失败 | 否 |
| `common.pt` + 部分 `*.distcp` | worker 失败、进程被 kill、节点故障 | 否 |
| payload 完整但无 `.metadata` | DCP result 汇总或 coordinator finish 失败 | 否 |
| 有 `.metadata` 但无 `metadata.json` | strategy finalize 后、serialization finalize 前失败 | 否 |
| `metadata.json` 已写且最终 barrier 完成 | 正常提交 | 是，但仍应由上层做完整性/加载校验 |

payload 文件直接写最终名称，MCore v0.10 也没有目录级原子 rename。恢复代码应以 metadata 协议判断，而不是以“目录非空”或“存在 `.distcp`”判断。

## 12. 配置与性能取舍

### 12.1 `thread_count`

`thread_count` 由 `TorchDistSaveShardedStrategy` 传给 writer，默认值为 `2`。调优时同时考虑：

- 每个非空 bucket 会产生一个 worker process 和一个数据文件；
- 并发过低无法利用并行文件系统带宽；
- 并发过高会增加 process fork、open/fsync、metadata 和小文件开销；
- BYTE_IO 仅轮询均衡，少量超大 object 可能造成 bucket 倾斜；
- tensor 贪心均衡依据逻辑 item 字节数，不考虑压缩、存储 stripe 或实时 filesystem contention。

应在真实 checkpoint shape、saving rank 数和目标文件系统上测量，而不是只看单 rank 顺序写带宽。

### 12.2 `separation_hint`

该选项适合需要把某类 key 隔离到独立文件的维护流程，例如后续按 prefix 删除一组 tensor。代价是为默认组和 hint 组各保留一半初始 bins，可能降低负载均衡并增加小文件。

它只检查 DCP FQN 前缀，不理解 Python state-dict 的原始嵌套 path，也不验证 prefix 是否覆盖完整语义集合。与删除/metadata 维护的约束见 [分布式检查点策略与 Torch backend](distributed_checkpointing_strategy_and_torch_backend.md)。

### 12.3 poll 频率

高频调用 `maybe_finalize_async_calls(False)` 会反复执行 global all-reduce，并干扰训练 collective；过低频率则延后 metadata 提交并延长 CPU staging 内存占用。较好的位置通常是所有 rank 都会经过的迭代级控制点，而不是每个 microbatch、每个 PP stage 本地事件或异步日志线程。

## 13. 易错点与排查表

| 症状 / 做法 | 根因 | 建议 |
|---|---|---|
| `async_save()` 返回后立即加载目录 | request 尚未调度或 finalizer 未完成 | 只在对应 `call_idx` 被返回为 finalized 后发布/加载 checkpoint |
| 只有 rank 0 调用 `schedule_async_request()` | queue 调度语义要求所有 rank 参与 | 所有默认-group rank 同序调用；无数据 rank 使用 `async_fn=None` 参与 |
| 只有部分 PP stage 调用 nonblocking poll | poll 内含 global all-reduce | 把 poll 放在所有 rank 一致到达的训练控制点 |
| 把 `blocking=False` 当成本地无阻塞查询 | 它仍是阻塞 collective | 控制调用频率，并保证 collective 次序一致 |
| 在 schedule 后调用 `add_finalize_fn()` | request 已冻结 | 调度前注册；不要直接修改共享 `finalize_fns` list |
| 修改/删除 `torch.cuda.synchronize()` | fork 可能看到未完成的 D2H 数据 | 保持 staging→device sync→fork 顺序，或用经过验证的非 fork 架构替代 |
| 在 worker 中访问 CUDA tensor | fork + CUDA/GC 生命周期不安全 | worker 只接收已 staging 的 CPU tensor/bytes |
| `thread_count` 增大但吞吐下降 | 实际创建的是 process 和文件，不是轻量线程 | 联合调优 saving ranks、worker 数、文件系统 stripe 与 fsync 成本 |
| `separation_hint` 与 `thread_count=1` | 两组至少需要两个写槽 | 设 `thread_count > 1` |
| 调用 writer 的 `write_data()` | async writer 故意不实现标准直接写接口 | 使用 strategy 的 plan/request/finalize 路径 |
| 多个 in-flight checkpoint 结果混淆 | 每 rank 复用无 request id 的全局 result queue | v0.10 限制为单 in-flight，或实现 request-aware result routing |
| worker 被 kill 后 finalize 永久等待 | `count_queue.join()` 无 timeout | 使用作业 watchdog；增强实现时加入故障检测和统一错误传播 |
| 看到残留 `.distcp` 就认为可恢复 | payload 非原子且 metadata 尚未提交 | 以有效 `.metadata` + `metadata.json` 和加载校验为准 |
| CPU 内存随 checkpoint 次数上涨 | request 未 finalize，staged buckets 仍被引用 | 定期 finalize，限制 queue 深度，退出前 `close()` |
| CPU-only 测试在 `current_device()` 失败 | queue 状态 tensor 强依赖 CUDA | 使用 GPU distributed test；若要支持 CPU，需显式设计 device/backend 分支 |

## 14. 开发与贡献指南

### 14.1 保持三阶段边界

修改 writer 或 strategy 时，应维持以下不变量：

```text
plan + resolve + GPU→CPU staging
    happens before training mutates source tensors

payload file I/O
    may happen in background

result gather + .metadata + metadata.json
    happens synchronously and in this order on all ranks
```

不要把需要 collective 的 planning/finalize 直接移进互不协调的 fork worker。也不要在 payload 完成前创建最终 metadata。

### 14.2 扩展 `AsyncRequest`

- finalizer 应短小、确定、在所有 rank 上以相同顺序可调用；
- 若 finalizer 内有 collective，明确其 process group，并确保无数据 rank 也参与；
- 在 request 进入 queue 前用 `add_finalize_fn()` 注册；
- 不要让 finalizer 依赖后台进程中未通过 queue 明确返回的可变状态；
- 若新增返回值或取消语义，需要重新设计 request state，而不是把更多隐式状态塞进 mutable list。

### 14.3 扩展 writer

新的 async storage writer 至少要提供等价协议：

1. `prepare_write_data(plan, planner)`：在前台冻结/复制之后会被修改的数据；
2. `get_save_function_and_args()`：返回可 picklable/fork-safe 的保存入口和参数，或无工作时 `(None, ())`；
3. 后台函数：把本地 I/O 结果或错误可靠传回前台；
4. `retrieve_write_results()`：验证结果完整性并返回 DCP `WriteResult`；
5. `finish(metadata, all_results)`：只由正确 coordinator 在全局成功后调用。

若改用 thread、spawn-only process、对象存储或远端 RPC，仍要保留上述阶段语义，但不必复制当前 fork/process tree。

### 14.4 PyTorch 私有 API 兼容性

`filesystem_async.py` 直接依赖：

- `torch.distributed.checkpoint.filesystem._StoragePrefix`
- `torch.distributed.checkpoint.filesystem._write_item`
- `torch._utils._element_size`

这些以下划线开头的符号没有稳定兼容承诺。升级 PyTorch 时应至少验证 import path、`WriteItem`/`WriteResult` schema、storage prefix、`FileSystemWriter.finish()` 和 DCP planner 生命周期。若签名变化，优先做显式版本适配，不要静默吞掉字段。

### 14.5 必测场景

建议测试矩阵至少覆盖：

| 类别 | 场景 |
|---|---|
| 等价性 | 同一 state 用 async 与 sync 路径保存，加载结果逐项相同 |
| shape/dtype | 标量、普通 N-D tensor、1-D flattened、N-D flattened、不同 dtype、BYTE_IO |
| rank 分布 | 所有 rank 有数据、部分 rank `async_fn=None`、不同 rank bucket 数不同 |
| bucket | `thread_count=1/2/多值`、极不均衡 item、空 plan、`separation_hint` 两组均有/一组为空 |
| 生命周期 | nonblocking 未完成、一次 finalize 多个请求、blocking close、退出前 queue 为空 |
| 错误 | open/write/fsync 异常、worker Python 异常、worker hard exit、outer process hard exit、result 数不完整 |
| 分布式 | rank 漏调度、call index 不同、不同 PP stage poll 次序错误、collective timeout |
| 多请求 | 后请求先完成、共享 result queue 乱序、CPU 内存上限和 backpressure |
| 提交 | 各失败点均不产生最终 `metadata.json`；正常路径严格按 payload→`.metadata`→`metadata.json` |
| 兼容性 | 支持的 PyTorch 版本组合与 DCP private API |

单元测试之外，应在真实多节点共享文件系统上做故障注入。单机 tmpfs 无法暴露 metadata 可见延迟、fsync 成本、并行写拥塞或节点间挂载差异。

### 14.6 可观测性

现有 debug 日志提供：

- D2H synchronize 耗时；
- fork/schedule 耗时；
- plan 与 `prepare_write_data()` 耗时；
- worker write 总时长；
- result gather 与 metadata write 时长；
- 每个 worker RSS 前后差值；
- rank、本地 `is_alive` 与 join 时长。

分析 checkpoint stall 时，应把时间拆成 foreground plan、D2H、后台文件写、等待最慢 rank、result gather 和 metadata commit 六段。只记录 `serialization.save()` 返回耗时会遗漏真正的后台完成时间。

## 15. 典型调用模式

真异步路径由应用持有 queue：

```python
request = serialization.save(
    sharded_state_dict,
    checkpoint_dir,
    async_sharded_save=True,
)

# 必须在所有默认-group ranks 上、以相同顺序执行。
call_idx = async_calls_queue.schedule_async_request(request)

# 后续迭代中，只能在所有 ranks 一致到达的位置轮询。
finalized = async_calls_queue.maybe_finalize_async_calls(blocking=False)
if call_idx in finalized:
    checkpoint_is_committed = True

# distributed shutdown 前，所有 ranks 一起调用。
async_calls_queue.close()
```

`serialization.save(..., async_sharded_save=False)` 则通过 `AsyncSaveShardedStrategy.save()` 使用模块级 queue，调度后立即 `blocking=True` finalize，对调用者呈现同步语义。两条路径共用相同 writer 和 metadata 协议，区别在于谁持有 request、训练是否在 payload 写入期间继续。

## 16. 建议的端到端阅读路线

1. 本文 `AsyncRequest` 与三阶段协议；
2. `FileSystemWriterAsync.prepare_write_data()`，观察 `WriteItem` 如何变成 CPU bytes/tensor；
3. `_split_by_size_and_type()`、`_split_by_separation_hint()` 与 `_item_size()`；
4. `DistributedAsyncCaller`，理解 CUDA sync、fork 和 global alive reduction；
5. `write_preloaded_data_multiproc()` / `write_preloaded_data()`，理解 process tree、queue 和 fsync；
6. `AsyncCallsQueue.maybe_finalize_async_calls()`，理解 FIFO、blocking 与 index check；
7. [分布式检查点策略与 Torch backend](distributed_checkpointing_strategy_and_torch_backend.md) 中的 `TorchDistSaveShardedStrategy.async_save()`、`save_state_dict_async_plan()` 和 `save_state_dict_async_finalize()`；
8. `serialization.save()`，确认 `common.pt`、`.metadata`、`metadata.json` 的最终顺序；
9. [分布式检查点映射与校验](distributed_checkpointing_mapping_and_validation.md)，回溯每个 write item 的 global shape、offset、replica 与严格性来源；
10. 最后结合 [并行运行时配置](parallel_runtime_configuration.md)、[分布式数据并行](distributed_data_parallel.md) 和 [优化器](optimization.md)，定位各 TP/PP/DP/EP rank 实际提交的模型与 optimizer shard。

## 17. 核心结论

- MCore v0.10 的异步边界在 **CPU staging 之后、distributed metadata finalize 之前**；不是整个 checkpoint save 都在后台。
- `FileSystemWriterAsync` 的 `thread_count` 实际控制每 rank 的多进程 bucket writer 和文件数。
- 本模块不传输 rank 间 tensor payload；显式通信是默认全局组上的状态 `all_reduce`、DCP result `gather_object` 和 barrier。
- 所有 rank，包括没有本地 payload 的 rank，都必须同序 schedule、poll 和 finalize。
- checkpoint 提交顺序必须保持 `*.distcp` → `.metadata` → `metadata.json`；部分 payload 文件不是成功标志。
- 新一轮 PP/TP/DP 计算可以与后台文件 I/O 重叠，但 planning、D2H 和 finalizer collective 仍是全局同步点。
- v0.10 缺少 queue 背压、worker timeout 和 request-aware result routing；生产使用应限制 in-flight 数量，并用作业级 watchdog 处理硬故障。
