# 分片数据模型与完整性校验

本文深入说明 MCore v0.10 `megatron/core/dist_checkpointing` 的逻辑数据模型、格式配置和校验规则。先理解这一层，再阅读具体存储策略；后端只执行这里定义的语义。总览见 [distributed_checkpointing](distributed_checkpointing.md)。

## 1. 为什么需要独立的数据模型

PyTorch `state_dict` 只表达“某个路径下有一个 tensor”，无法说明它是逻辑全局参数的哪一块，也无法区分 DP 复制与真正分片。MCore 因而把局部数据与分片元数据绑定：

- `key` 提供跨 rank、跨拓扑稳定的逻辑身份。
- `global_shape` 与 `global_offset` 把局部块放到全局坐标系。
- `axis_fragmentations` 描述规则网格上每轴的块数。
- `replica_id` 区分同一个 shard 的复制副本，避免重复 I/O。
- `flattened_range` 表达分布式优化器 buffer 中“局部 N-D 块的一段连续展平区间”。

这使保存端无需知道未来并行拓扑，加载端也无需复刻保存时的 rank 编号。

## 2. 文件与入口符号

| 文件 | 入口符号 | 职责 |
|---|---|---|
| `dist_checkpointing/core.py` | `CheckpointingConfig`, `maybe_load_config`, `save_config` | `metadata.json` 的后端与格式版本 |
| `dist_checkpointing/mapping.py` | `ShardedTensor`, `ShardedObject`, `ShardedTensorFactory`, `LocalNonpersistentObject` | state dict 中的分片/本地对象语义 |
| `dist_checkpointing/validation.py` | `StrictHandling`, `validate_integrity_and_strict_load`, `validate_sharding_integrity`, `determine_global_metadata` | runtime 覆盖检查和 checkpoint key mismatch 处理 |

```mermaid
classDiagram
    class ShardedBase {
        +str key
        +object data
        +ReplicaId replica_id
        +validate_metadata_integrity()
        +without_data()
    }
    class ShardedTensor {
        +dtype
        +local_shape
        +global_shape
        +global_offset
        +axis_fragmentations
        +prepend_axis_num
        +allow_shape_mismatch
        +flattened_range
        +global_slice()
        +local_chunk_offset_in_global()
        +narrow()
    }
    class ShardedObject {
        +global_shape
        +global_offset
        +unique_key
    }
    class ShardedTensorFactory {
        +build_fn
        +merge_fn
        +build()
    }
    ShardedBase <|-- ShardedTensor
    ShardedBase <|-- ShardedObject
    ShardedBase <|-- ShardedTensorFactory
```

## 3. `CheckpointingConfig`：格式选择而非模型版本

`CheckpointingConfig` 写入检查点根目录的 `metadata.json`：

```json
{
  "sharded_backend": "torch_dist",
  "sharded_backend_version": 1,
  "common_backend": "torch",
  "common_backend_version": 1
}
```

这里的 version 只描述存储格式，不描述 GPT 结构、训练 step 或应用 schema。模型配置与训练状态属于 common/sharded state dict 自身。加载入口先调用 `maybe_load_config`，再按 `(StrategyAction, backend, version)` 查找策略；因此：

- 目录没有 `metadata.json` 时，不是有效 MCore distributed checkpoint。
- `metadata.json` 应在数据成功落盘后最后写入，不能提前充当“正在保存”标记。
- 新后端或不兼容格式必须提升自己的 backend version；不能借模型版本字段隐式区分。

## 4. `ShardedTensor` 的坐标模型

### 4.1 形状不变量

一个 `ShardedTensor` 满足：

```text
len(global_shape) == len(global_offset)
len(local_shape) + prepend_axis_num == len(global_shape)
global_offset[i] % local_shape[i - prepend_axis_num] == 0
```

未展平时还要求：

```text
data.dtype == dtype
tuple(data.shape) == local_shape
```

有 `flattened_range = slice(start, stop)` 时：

```text
data.ndim == 1
data.numel() == stop - start
flattened_range.step is None
0 <= start < stop <= product(local_shape)   # 由构造与覆盖校验共同保证
```

`prepend_axis_num` 表示全局视图前部存在若干本地 tensor 中没有的轴。例如 PP 层号或其他逻辑索引可作为整数坐标出现在 `global_slice()` 前部，而真实 tensor 维度仍由后续 slice 表达。

### 4.2 从 rank 坐标构造

`ShardedTensor.from_rank_offsets(key, data, *rank_offsets)` 是首选构造器。每个三元组 `(axis, rank_offset, fragmentation)` 表示：

```text
global_shape[axis] = fragmentation * local_axis_shape
global_offset[axis] = rank_offset * local_axis_shape
axis_fragmentations[axis] = fragmentation
```

以一个全局 `[8192, 4096]` 权重沿第 0 轴做 TP=4 为例：

| TP rank | `data.shape` | `global_offset` | `global_slice()` |
|---:|---|---|---|
| 0 | `[2048,4096]` | `[0,0]` | `[0:2048, 0:4096]` |
| 1 | `[2048,4096]` | `[2048,0]` | `[2048:4096, 0:4096]` |
| 2 | `[2048,4096]` | `[4096,0]` | `[4096:6144, 0:4096]` |
| 3 | `[2048,4096]` | `[6144,0]` | `[6144:8192, 0:4096]` |

对应调用：

```python
sharded = ShardedTensor.from_rank_offsets(
    key,
    local_weight,
    (0, tp_rank, 4),
    replica_id=(dp_replica_id, 0),
)
```

`local_chunk_offset_in_global()` 将元素偏移除以局部块大小，返回规则网格中的 chunk 坐标；上例分别为 `(0,0)` 到 `(3,0)`。fully-parallel 分配、完整性校验和 N-D reformulation 都依赖这个坐标。

### 4.3 `axis_fragmentations` 与实际 chunk 大小

`axis_fragmentations=(f0,...,fn)` 表示全局规则网格形状。理想情况下每轴 chunk 大小为 `global_shape[i] // fi`。当 `allow_shape_mismatch=False` 时，全局轴长度必须能整除分片数。

不要把 `max_allowed_chunks()` 的返回值理解为 chunk 数；它返回每轴允许的 chunk 大小。构造自定义 mapping 时，建议始终用 `from_rank_offsets`，避免手写 shape/offset/fragmentation 三者不一致。

## 5. 展平分片与 `narrow`

分布式优化器常把多个参数放进连续 buffer。`from_rank_offsets_flat` 用 `non_flat_local_shape` 保留虚拟 N-D 局部块形状，同时 `data` 只包含其展平区间：

```python
ShardedTensor.from_rank_offsets_flat(
    key,
    data=flat_buffer[start:stop],   # shape [stop-start]
    non_flat_local_shape=(x, y),
    (0, tp_rank, tp_size),
    flattened_range=slice(start, stop),
)
```

`local_coordinates()` 先在 `product(local_shape)` 的布尔 mask 上标记 `[start, stop)`，再 reshape 回 N-D 并取非零坐标；`global_coordinates()` 在这些局部坐标上加 `global_offset`。

`narrow(dim, start, length)` 对非展平 tensor 返回一个局部 view。对展平 tensor，v0.10 只支持 `dim == 0`，并计算原 flat range 与目标 N-D slab 的交集：无交集返回空列表，有交集返回一个新的连续 flat shard。不要假设任何维度都能直接 narrow；这会破坏 flat data 连续性。

## 6. 副本语义

`ReplicaId` 可以是整数或元组；`is_main_replica` 只把以下值视为主副本：

```text
0
(0, 0, ..., 0)
```

replica 的含义由应用负责，例如元组可编码 `(dp_rank, expert_replica_rank, ...)`。校验器不解释每一维，只关心同一逻辑 shard 恰好存在一个主副本。

```mermaid
flowchart LR
    A0["DP rank 0\nTP shard A\nreplica_id=0"] --> Save["保存 A 一次"]
    A1["DP rank 1\nTP shard A\nreplica_id=1"] -. "副本，不写" .-> Save
    A2["DP rank 2\nTP shard A\nreplica_id=2"] -. "副本，不写" .-> Save
```

`FullyParallelSaveStrategyWrapper` 会在指定组内临时改写为简单整数 `0/1`，使每个 shard 只有分配到的 rank 为主副本。详细算法见 [全并行与重分片](distributed_checkpointing_fully_parallel_and_resharding.md)。

## 7. `ShardedObject` 与本地对象

### 7.1 `ShardedObject`

`ShardedObject` 把任意 Python 对象视为一个不可再切分的原子 shard：

```text
unique_key = <key>/shard_<global_offset joined by '.'>_<global_shape joined by '.'>
```

它只校验 `global_shape` 与 `global_offset` 维数相同。与 `ShardedTensor` 不同，加载时不能把一个对象 shard 拆成新的几何切分；新拓扑必须仍请求相同 `unique_key` 集合。

`empty_from_unique_key` 用于从文件/metadata 名称重建无数据描述，并包含旧格式缺失最后一维 global shape 的兼容逻辑。贡献新格式时不要继续扩展文件名猜测，应通过版本化 metadata 表达。

### 7.2 `LocalNonpersistentObject`

它显式声明“此值属于本地运行时，不进入 checkpoint”：

- 保存预处理将其丢弃。
- 加载预处理调用 `unwrap()`，把当前应用提供的对象放回结果。

适合 process group、句柄、缓存或当前进程构造的辅助状态，不适合必须跨重启复现的计数器或随机状态。

## 8. `ShardedTensorFactory`：保存前变换、加载后逆变换

factory 用于把同一种逻辑变换同时应用到模型参数及其 optimizer state：

```mermaid
flowchart LR
    A["原始 tensor"] -->|"build_fn(key,data,replica_id,flat_range)"| B["ShardedStateDict 子树"]
    B --> C["后端保存 / 加载"]
    C --> D["已加载子树"]
    D -->|"merge_fn"| E["恢复后的单 tensor"]
```

关键调用关系：

```text
serialization.save
└─ save_preprocess
   └─ apply_factories
      └─ ShardedTensorFactory.build → build_fn

serialization.load
├─ load_preprocess（保留 factory 模板，并展开待加载子树）
├─ strategy.load
└─ apply_factory_merges → merge_fn
```

`build_fn` 的输出必须仅由 `(key, data, replica_id, flattened_range)` 决定；否则模型参数与 optimizer state 可能产生不同分片结构。`apply_factory_merges` 支持 dict、list 以及“用整数 key 选择 list 元素”的子树，但重复叶值或结构不匹配会报错。

## 9. 完整性校验

### 9.1 元数据交换

`determine_global_metadata` 在每个 rank 上收集 `nested_values(sharded_state_dict)`，调用 `without_data()` 去除 tensor 引用，再用默认 world 的 `torch.distributed.all_gather_object` 生成：

```text
local_metadata: 当前 rank 的 ShardedBase 列表
global_metadata: 按全局 rank 排列的列表的列表
```

随后只有全局 rank 0 执行重校验；所有 rank 仍必须参加 `all_gather_object`。

### 9.2 Tensor 覆盖规则

对同一个 `key`，所有分片必须具有相同：

- `dtype`
- `global_shape`
- `local_shape`
- 是否设置 `flattened_range`

校验器构造形状为 `axis_fragmentations` 的整数计数 tensor。每个主副本在 `local_chunk_offset_in_global()` 处加一，最终每个元素必须恰好为 `1`。

展平分片还按 `global_offset` 分组，排序所有主副本 `[start, stop)`；要求从 `0` 开始、相邻区间首尾衔接，并在 `product(local_shape)` 结束。它同时发现空洞、重叠和重复主副本。

`ShardedObject` 校验要求主 `unique_key` 无重复，数量等于 `product(global_shape)`。

### 9.3 Common state 一致性

保存时若启用 `validate_access_integrity`，common state 通过 `gather_object` 汇集到全局 rank 0，再与 rank 0 版本做递归 `diff`。发现差异会记录 warning。对含 rank-local 噪声的 common state，应通过 `preprocess_common_before_consistancy_check` 返回不修改原对象的预处理副本，而不是关闭全部分片校验。

## 10. `StrictHandling` 与 key mismatch

术语以“应用请求加载”为视角：

- `unexpected_keys = app_local_keys - checkpoint_keys`：应用请求了 checkpoint 不存在的 key，本 rank 可独立判断。
- `missing_keys = checkpoint_keys - app_global_keys`：checkpoint 有但所有 rank 都未请求的 key，必须先交换应用全局元数据。

| 值 | 磁盘 metadata 读取 | 应用全局 metadata | 行为 |
|---|---:|---:|---|
| `ASSUME_OK_UNEXPECTED` | 否 | 否 | 交由底层策略处理 unexpected；最低开销 |
| `LOG_UNEXPECTED` | 是 | 否 | 移除并 warning unexpected |
| `RAISE_UNEXPECTED` | 是 | 否 | 加载前对 unexpected 报错 |
| `RETURN_UNEXPECTED` | 是 | 否 | 返回 unexpected；忽略 missing |
| `LOG_ALL` | 是 | 是 | warning missing 与 unexpected |
| `RAISE_ALL` | 是 | 是 | 任一 mismatch 报错 |
| `RETURN_ALL` | 是 | 是 | 返回两类集合 |
| `IGNORE_ALL` | 是 | 是 | 移除不匹配后不报告；不推荐 |

`validate_access_integrity` 与 strict 是正交的：前者检查当前应用分片是否完整、无重叠；后者比较应用 key 与 checkpoint key。启用前者时已经付出全局 metadata 交换成本，此时选 `*_ALL` 通常没有额外通信代价。

## 11. 进程组与通信要求

本子系统使用默认 world：

- `determine_global_metadata`: `all_gather_object`
- common state 校验：`gather_object` 到全局 rank 0
- `validate_sharding_integrity`: 只在全局 rank 0 做 CPU 元数据计算

对象 collective 会 pickle metadata；`without_data()` 是避免发送实际 tensor 的关键。任何 rank 若跳过调用，其他 rank 会在 collective 中挂起。PP stage 即使没有某个 key，也必须提交自己的本地元数据列表并参与。

## 12. 关键易错点

- `axis_fragmentations=None` 可通过 dataclass 构造，但多个方法会迭代它；生产 mapping 应提供完整元组。
- `from_rank_offsets` 没有显式拒绝同一 axis 重复出现，后一个三元组会覆盖前者；调用方应保证 axis 唯一。
- `global_offset` 以元素为单位，`ShardedObject.global_offset` 则以对象 shard 为单位，不可混用。
- `replica_id` 不决定 shard 几何；改变它只能选择哪份副本负责 I/O。
- `allow_shape_mismatch` 不会让 dtype 或任意维度规则失效，且加载端会先把目标清零以保留未覆盖区域。
- `without_data()` 是浅层 dataclass replacement；自定义可变元数据仍可能共享引用。
- `StrictHandling.RETURN_*` 会改变 `load` 返回类型，调用方要显式解包 `(state_dict, missing, unexpected)`。

## 13. 贡献与测试建议

新增 mapping 规则或 factory 时至少测试：

1. `without_data` 后所有几何信息保持不变。
2. `global_slice` 与真实全局 tensor 拼接结果一致。
3. TP/DP 多 rank 上主副本覆盖计数全为一。
4. flat range 的首尾、空区间、相邻区间、重叠与空洞。
5. `build_fn` / `merge_fn` round trip，包括嵌套 dict/list。
6. strict 的 local-only 与 global 两组模式，以及返回类型。
7. 修改 key 时提供显式 schema 迁移或兼容读取策略。

## 14. 建议阅读顺序

1. `mapping.py::ShardedBase` 与 `ShardedTensor.from_rank_offsets`。
2. `ShardedTensor.validate_metadata_integrity`、`global_slice`、`local_chunk_offset_in_global`。
3. `ShardedObject.unique_key` 和 `LocalNonpersistentObject`。
4. `apply_factories`、`apply_factory_merges`。
5. `validation.py::determine_global_metadata` → `validate_sharding_integrity`。
6. `StrictHandling` → `validate_integrity_and_strict_load`。
7. 最后转到 [策略与 PyTorch 后端](distributed_checkpointing_strategy_and_torch_backend.md)，观察这些元数据如何被转换为存储计划。
