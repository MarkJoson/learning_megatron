# 分布式检查点（Distributed Checkpointing）

本文说明 Megatron Core（MCore）v0.10 主线中 `megatron/core/dist_checkpointing` 的设计与实现。范围只覆盖 `megatron/core`；不讨论或混用 `legacy` 目录中的检查点格式与调用路径。

## 1. 设计动机与职责边界

大规模模型的参数、梯度与优化器状态同时受 tensor parallel（TP）、pipeline parallel（PP）、data parallel（DP）以及分布式优化器切分影响。若检查点直接记录“rank 3 上的某个 tensor”，它会把文件格式绑定到保存时的并行拓扑，改变 TP/PP/DP 规模后便很难恢复。

MCore 的分布式检查点用一个中间层解决这个问题：应用提交本 rank 的局部值，同时用 `ShardedTensor` 或 `ShardedObject` 描述它在逻辑全局对象中的位置。后端按全局 key 与几何元数据持久化；加载时，当前运行拓扑重新提交自己需要的分片描述，后端据此读取、切片或重分片。由此获得三项核心能力：

- 检查点格式与训练时 rank 布局解耦，可在兼容的全局形状上改变并行切分。
- 普通 Python 状态、张量分片和不可持久化本地对象采用不同生命周期，避免重复写入。
- I/O 策略、异步执行、全并行负载均衡和严格校验彼此可组合，而不是写死在模型代码中。

该模块不负责构造模型层、执行流水线前后向或决定何时触发保存。模型与优化器负责产生 sharded state dict；训练循环负责在一致的训练时刻集体调用 `save` / `load`，并调度与收尾异步请求。

## 2. 系统位置与总体架构

```mermaid
flowchart LR
    Model["模型与优化器\nsharded_state_dict()"] --> API["serialization.save / load"]
    API --> Map["分片语义\nShardedTensor / ShardedObject / Factory"]
    API --> Valid["完整性与 strict 校验"]
    API --> Common["Common strategy\ncommon.pt"]
    API --> Sharded["Sharded strategy"]
    Sharded --> FP["FullyParallel wrapper（可选）"]
    FP --> Torch["torch.distributed.checkpoint 适配"]
    Torch --> Reform["N-D flattened reformulation"]
    Torch --> Async["异步 D2H 与多进程文件 I/O（可选）"]
    Common --> FS["检查点目录"]
    Reform --> FS
    Async --> FS
    API --> Meta["metadata.json 最后提交"]
    Meta --> FS
```

架构分为五层：

1. `serialization.py` 是公共编排层，入口为 `save`、`load`、`load_common_state_dict` 与 `load_sharded_metadata`。
2. `mapping.py` 把局部数据映射到全局 key、形状、偏移、分片数和副本身份。
3. `validation.py` 检查所有主副本是否无重叠地覆盖全局对象，并处理 checkpoint/app key 不匹配。
4. `strategies/` 把 common 数据与 sharded 数据交给可替换后端；v0.10 主路径为 `torch` common 后端和 `torch_dist` sharded 后端。
5. `fully_parallel.py`、`exchange_utils.py`、`resharding.py` 与异步工具在基础策略外提供负载均衡、跨布局恢复和后台落盘。

## 3. 状态分类

| 状态类型 | 包装/表示 | 保存位置 | 关键语义 |
|---|---|---|---|
| 所有 rank 共有的普通状态 | 普通 `dict` / `list` / Python 对象 | `common.pt`，仅全局 rank 0 写 | 各 rank 应一致；可在保存前校验 |
| 分片张量 | `ShardedTensor` | `torch_dist` 的 `.distcp` 文件与 `.metadata` | `key + global_shape + global_offset` 定位逻辑全局张量 |
| 分片任意对象 | `ShardedObject` | 由能处理对象的 sharded/common strategy 保存 | 对象分片是原子的，不支持像 tensor 一样改变内部切分 |
| 可逆张量变换 | `ShardedTensorFactory` | 构建后的 `ShardedTensor` 子树 | `build_fn` 保存前展开，`merge_fn` 加载后逆变换 |
| 仅本地运行时状态 | `LocalNonpersistentObject` | 不写盘 | 加载时使用调用方当前提供的本地值 |

检查点目录通常包含：

```text
checkpoint_dir/
├── metadata.json      # MCore 后端及格式版本；成功完成后才写
├── common.pt          # rank 0 保存的 common state
├── .metadata          # torch.distributed.checkpoint 全局存储元数据
└── *.distcp           # 各保存 rank/worker 的 tensor 或 bytes 数据
```

若 `ShardedObject` 由 `TorchCommonSaveStrategy` 处理，还会出现 `<key>/shard_<offset>_<shape>.pt`。实际布局取决于选中的策略，读取方应通过 `metadata.json` 选择兼容策略，不应硬编码文件名。

## 4. 公共入口与关键调用关系

### 4.1 保存入口 `serialization.save`

高层调用链如下：

```text
save
├─ 选择 SaveShardedStrategy / SaveCommonStrategy
├─ save_preprocess
│  ├─ apply_factories
│  ├─ 去除 LocalNonpersistentObject
│  ├─ 分离 ShardedBase 与 common state
│  └─ 可选：determine_global_metadata → validate_sharding_integrity
├─ common_strategy.save_common
├─ 可选：common_strategy.save_sharded_objects
├─ sharded_strategy.save 或 async_save
└─ metadata_finalize_fn
   ├─ rank 0: save_config(metadata.json)
   └─ torch.distributed.barrier()
```

```mermaid
sequenceDiagram
    participant All as "所有训练 rank"
    participant R0 as "全局 rank 0"
    participant Strategy as "Sharded strategy"
    participant IO as "文件系统"

    All->>All: 构建 sharded state dict
    All->>All: factories / 分类 / 完整性校验
    R0->>IO: 写 common.pt
    alt 同步保存
        All->>Strategy: save(sharded_state_dict)
        Strategy->>IO: 写分片与 .metadata
        Strategy-->>All: 完成
        R0->>IO: 写 metadata.json
        All->>All: barrier
    else 异步保存
        All->>Strategy: async_save(...)
        Strategy-->>All: AsyncRequest
        All->>All: 以相同顺序 schedule
        Note over All,IO: D2H 准备完成后，子进程后台写盘
        All->>All: maybe_finalize_async_calls
        Strategy->>IO: finalize .metadata
        R0->>IO: 最后写 metadata.json
        All->>All: barrier / call_idx 一致性检查
    end
```

`metadata.json` 是提交标记：异步写入只有在数据与 PyTorch metadata 成功完成后才生成它。因此仅检查临时 `.distcp` 文件不能证明 checkpoint 完整；应使用 `check_is_distributed_checkpoint` 或 `maybe_load_config`。

### 4.2 加载入口 `serialization.load`

```text
load
├─ verify_checkpoint_and_load_strategy
├─ common_strategy.load_common
├─ load_preprocess
│  ├─ 保存 factories 作为 merge 模板
│  └─ 恢复 LocalNonpersistentObject
├─ parse_strict_flag
├─ 可选：load_sharded_metadata
├─ 可选：determine_global_metadata
├─ validate_integrity_and_strict_load
├─ 可选：common_strategy.load_sharded_objects
├─ sharded_strategy.load
├─ merge(common, sharded)
└─ apply_factory_merges
```

```mermaid
flowchart TD
    A["读取 metadata.json 并选择策略"] --> B["加载 common.pt"]
    B --> C["应用 factory / 提取本地对象"]
    C --> D{"strict 或完整性校验需要元数据？"}
    D -- "是" --> E["读取 checkpoint metadata\n并 all_gather_object 应用侧元数据"]
    D -- "否" --> F["直接准备加载"]
    E --> G["移除 unexpected key / 报告 mismatch"]
    G --> F
    F --> H["sharded strategy.load"]
    H --> I["torch DCP 读取、重分片、解包"]
    I --> J["factory merge 恢复原结构"]
    J --> K["合并 common / local / sharded state"]
```

## 5. 张量形状与分片坐标

设逻辑权重 `W` 的全局形状为 `[H_out, H_in]`，沿第 0 轴做 4 路 TP。每个 TP rank 持有 `[H_out / 4, H_in]`：

```python
ShardedTensor.from_rank_offsets(
    "decoder.layers.0.mlp.weight",
    local_weight,          # [H_out / 4, H_in]
    (0, tp_rank, 4),
    replica_id=(dp_rank, 0),
)
```

产生的核心元数据为：

- `local_shape = [H_out / 4, H_in]`
- `global_shape = [H_out, H_in]`
- `global_offset = [tp_rank * H_out / 4, 0]`
- `axis_fragmentations = [4, 1]`
- `global_slice = (slice(offset, offset + H_out / 4), slice(0, H_in))`

同一 TP shard 若在多个 DP rank 上复制，必须只有一个 `replica_id` 被视为主副本（整数 `0`，或元组所有元素均为 `0`），否则会重复写；完全没有主副本则形成覆盖空洞。`FullyParallelSaveStrategyWrapper` 可在指定组内重新把每个 shard 的一个副本标成 `0`，以均衡 I/O。

对先分片再展平的 N-D optimizer buffer，`flattened_range = slice(a, b)` 表示 `data` 是虚拟 `local_shape` 展平后的连续区间，故 `data.shape == [b-a]`。为避免不规则存储，N-D 全局形状 `[X,Y,Z]`、局部形状 `[x,y,z]` 被重写为：

```text
保存全局形状 = [X/x, Y/y, Z/z, x*y*z]
保存局部形状 = [1,   1,   1,   x*y*z]
```

加载到新切分时，`TensorReformulationMetadata` 根据保存布局与当前布局的 overlap 生成临时分片，读取后再由 factory merge 回当前 `flattened_range`。

## 6. 进程组、通信原语与 I/O

| 阶段 | 默认进程组/参与者 | 原语 | 目的 |
|---|---|---|---|
| 全局分片完整性 | 默认 world，全局 rank 0 判定 | `all_gather_object` | 汇总去数据后的 `ShardedBase` 元数据 |
| common 一致性 | 默认 world，汇集到 rank 0 | `gather_object` | 比较各 rank common state |
| 保存完成 | 默认 world | `barrier` | 保证 `.metadata` / `metadata.json` 对所有 rank 可见 |
| 异步完成探测 | 默认 world，当前 CUDA device | `all_reduce` | 只要任一 rank 子进程存活就不能集体 finalize |
| fully-parallel 规划 | `parallelization_group`，通常 DP group | `all_gather_object` | 交换 shard 元数据并确定唯一加载/保存 rank |
| fully-parallel 数据交换 | 同一 `parallelization_group` | `broadcast`、`all_gather` 或 `all_gather_object` | 将某 rank 读到的 shard 分发给需要它的副本 |

基础 `TorchDistSaveShardedStrategy` 使用默认 process group，coordinator 固定为组内/全局 rank 0；代码注释明确指出，若未来在更小 process group 上调用，coordinator 也必须相应调整。所有 collective API 都要求组内 rank 以相同顺序进入，否则会死锁。

## 7. 与流水线训练的时序关系

检查点模块没有 PP 的 `send` / `recv`，也不会替调用方排空流水线。安全用法是在一个一致的训练边界由所有 rank 调用，通常是本 iteration 的所有 microbatch 前后向与 optimizer step 已完成之后：

```mermaid
sequenceDiagram
    participant PP as "1F1B / interleaved pipeline"
    participant Opt as "Optimizer"
    participant Ckpt as "Distributed checkpoint"
    participant BG as "后台 I/O"

    PP->>PP: 完成本 iteration 全部 microbatch
    PP->>Opt: 梯度同步与 optimizer.step
    Opt-->>Ckpt: 稳定的 model/optimizer sharded state
    Ckpt->>Ckpt: 同步规划 + GPU→CPU 预拷贝
    Ckpt-->>BG: 启动异步磁盘写入
    Ckpt-->>PP: 训练可进入后续 iteration
    BG-->>Ckpt: 所有 rank 写入完成
    Ckpt->>Ckpt: 集体 finalize + 写 metadata.json
```

“异步”不等于完全无阻塞：v0.10 的 `FileSystemWriterAsync.prepare_write_data` 在父训练进程中发起 GPU→CPU 拷贝，`DistributedAsyncCaller.schedule_async_call` 又执行 `torch.cuda.synchronize()`，确保 fork 前 D2H 已完成。后台化的是后续 CPU 文件写入。调用方还必须周期性集体 finalize，并在退出、覆盖 buffer 或消费 checkpoint 前阻塞收尾。

## 8. 子模块导航

<!-- SUBMODULE_LINKS_START -->
- [分片数据模型与完整性校验](distributed_checkpointing_mapping_and_validation.md)：详解 `CheckpointingConfig`、`ShardedTensor`、`ShardedObject`、`ShardedTensorFactory`、`LocalNonpersistentObject` 与 `StrictHandling`；重点是 shape/offset/fragmentation/replica 不变量、flat range 覆盖以及默认 world 上的 metadata 校验。
- [策略层与 PyTorch Distributed Checkpoint 后端](distributed_checkpointing_strategy_and_torch_backend.md)：详解 strategy registry、common/sharded 接口、`MCoreSavePlanner`、`MCoreLoadPlanner` 与 `TorchDist*Strategy`；跟踪三类 tensor shape 如何转换为 PyTorch DCP plan、文件与 metadata。
- [异步检查点 I/O](distributed_checkpointing_async_io.md)：详解 `AsyncRequest`、`AsyncCallsQueue`、`DistributedAsyncCaller` 和 `FileSystemWriterAsync`；明确前台 plan/D2H、后台多进程落盘、全 rank FIFO finalization 与流水线训练重叠边界。
- [全并行 I/O 与跨布局重分片](distributed_checkpointing_fully_parallel_and_resharding.md)：详解 `ShardDistribution`、fully-parallel save/load wrapper、`broadcast`/`all_gather` 数据交换，以及 N-D flattened tensor 在新旧 fragmentation 间的 overlap 重组。

公共 `serialization.save` / `serialization.load` 只在本总览展开，因为它们属于单文件编排层；详细算法分别下沉到上述文档，避免重复。
<!-- SUBMODULE_LINKS_END -->

## 9. 与其他 MCore 模块的关系

- [optimization](optimization.md)：`DistributedOptimizer.sharded_state_dict` 产生带 `flattened_range` 的参数与 optimizer state，是 N-D reformulation 的主要使用者。
- [distributed_data_parallel](distributed_data_parallel.md)：参数/梯度 buffer 和 DP 副本布局决定 `replica_id` 及 fully-parallel 适合使用的 process group。
- [tensor_parallel_primitives](tensor_parallel_primitives.md)：TP 层的参数切分决定 `global_shape`、`global_offset` 与 `axis_fragmentations`；检查点只消费这些映射，不执行 TP collective。
- [parallel_runtime_configuration](parallel_runtime_configuration.md)：`parallel_state` 创建的 TP/PP/DP 组为模型 state dict 构造和 fully-parallel wrapper 提供拓扑上下文。
- [transformer_core](transformer_core.md) 与 [gpt_language_model](gpt_language_model.md)：模型通过递归 `sharded_state_dict` 接口提供稳定 key 和局部分片；本页不重复模型层级细节。

## 10. 扩展与贡献指南

### 新增一种 sharded strategy

1. 保存端继承 `SaveShardedStrategy`；需要后台写入则继承 `AsyncSaveShardedStrategy` 并返回 `AsyncRequest`。
2. 加载端继承 `LoadShardedStrategy`，至少实现 `load`、`load_tensors_metadata`、后端/版本兼容检查。
3. 明确 `can_handle_sharded_objects`；若为 `False`，必须保证 common strategy 能保存/加载对象分片。
4. 用 `register_default_strategy(StrategyAction, backend, version, strategy)` 注册，并把格式版本写入 `CheckpointingConfig`。
5. 保持 `metadata.json` 的最后提交语义；失败的写入不能伪装成有效 checkpoint。

### 修改 mapping 或 resharding

- 稳定 key 是跨拓扑恢复的身份，重命名相当于 checkpoint schema 迁移。
- 同一 key 的所有 rank 必须同 dtype、同 global/local shape 规则、同 flattened/non-flattened 类别。
- `global_offset` 的维数必须等于 `global_shape`；除 prepended axis 外，各 offset 必须可被对应 `local_shape` 整除。
- `flattened_range.step` 不受支持，且 `[start, stop)` 必须连续覆盖主副本的整个虚拟 local shard。
- 改动后至少覆盖：同拓扑 round trip、改变 TP/DP 布局加载、缺失/额外 key、重复/空洞主副本、同步与异步错误传播、FP8 与 flexible shape。

## 11. 常见易错点

- 把 state-dict 路径当成全局 `ShardedTensor.key`。前者可因容器嵌套变化，后者才是后端聚合与重分片身份。
- 让每个 DP 副本都使用主 `replica_id`，导致同一 shard 重复保存；或没有主副本，导致完整性校验失败。
- 在部分 rank 调用 save/load/finalize。该模块含多个 world/group collective，参与集合或调用顺序不一致会挂起。
- 异步请求返回后立刻认为 checkpoint 可用。只有 finalize 完成且 `metadata.json` 出现，保存才提交。
- 缓存 save plan 或 fully-parallel distribution 后改变 state dict 结构。缓存只适合跨 iteration 完全稳定的 key、shape 和分片集合。
- 将 `allow_shape_mismatch=True` 当成任意 reshape。它用于可容忍的部分覆盖/填零场景，不能绕开 dtype、key 与几何语义。
- 直接依赖 PyTorch 私有 `torch.distributed.checkpoint` API。v0.10 适配层使用多处私有符号，升级 PyTorch 必须做格式和 planner 回归测试。

## 12. 建议阅读顺序

1. 本页的状态分类、保存/加载调用链和张量形状示例。
2. `serialization.py::save`、`serialization.py::load`，理解总编排和提交边界。
3. 分片数据模型与校验文档，建立 key、shape、offset、replica 的不变量。
4. 策略与 PyTorch 后端文档，跟踪 MCore state dict 到 PyTorch DCP 的转换。
5. 异步 I/O 文档，理解 D2H、fork、worker 与 collective finalization 的精确时序。
6. 全并行与重分片文档，最后理解跨 DP 副本负载均衡和跨拓扑恢复。
