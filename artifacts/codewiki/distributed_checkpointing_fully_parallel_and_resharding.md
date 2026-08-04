# 全并行 I/O 与跨布局重分片

本文说明 MCore v0.10 中两个互补能力：`FullyParallel*StrategyWrapper` 如何在复制副本之间均衡 checkpoint I/O，以及 N-D flattened tensor 如何在保存布局与当前应用布局不同的情况下高效恢复。总览见 [distributed_checkpointing](distributed_checkpointing.md)。

## 1. 设计动机

### 1.1 为什么需要 fully-parallel

在 DP 中，同一个 TP/PP shard 往往有多个等价副本。基础策略通常只让 `replica_id==0` 的固定 DP rank 负责 I/O，这会使少数 rank 承担大部分读写，其他 rank 空闲。fully-parallel wrapper 先交换“哪些 rank 拥有哪些 shard”的元数据，再把每个 shard 指派给一个有副本且当前负载最小的 rank。

保存时不需要交换 tensor data：被指派的 rank 已有相同副本，只需改写主 `replica_id`。加载时每个 shard 也只从存储读取一次，但其他副本 rank 尚未有数据，所以读后必须在组内交换 tensor。

### 1.2 为什么需要 N-D flattened reformulation

分布式优化器常先按 TP 切一个 N-D 参数，再把本地 chunk 放入一维 buffer。保存的 `data` 是局部 N-D chunk 的 `[start, stop)` flat range。若恢复时 TP 切分变化，同一个新 chunk 可能与多个旧 chunk 相交；在原 N-D 坐标上直接读取会产生大量不规则小区域。

MCore 把每个旧 N-D chunk 视为规则网格上的一个 cell，并把 cell 内的 flat offset 变成最后一轴。这样存储读取保持连续，加载后再做局部 overlap merge。

## 2. 文件与入口符号

| 文件 | 入口符号 | 职责 |
|---|---|---|
| `strategies/fully_parallel.py` | `FullyParallelSaveStrategyWrapper` | 重新选择保存主副本，无 tensor 通信 |
| 同上 | `FullyParallelLoadStrategyWrapper` | 分布式读取子集并交换已加载 tensor |
| `exchange_utils.py` | `ShardDistribution`, `determine_main_replica_uniform_distribution`, `exchange_by_distribution` | 元数据汇聚、贪心分配与三种数据交换算法 |
| `strategies/resharding.py` | `TensorReformulationMetadata`, `apply_nd_flattened_tensors_reformulation`, `restore_nd_flattened_tensors_formulation` | N-D flat 保存布局适配和加载后恢复 |

```mermaid
flowchart LR
    SD["ShardedStateDict"] --> FP["FullyParallel wrapper"]
    FP --> Dist["ShardDistribution"]
    Dist --> Base["基础 save/load strategy"]
    Base --> Store["Checkpoint storage"]
    Store --> Reform["N-D reformulation（加载时可选）"]
    Reform --> Exchange["副本间 tensor exchange（load）"]
    Exchange --> Result["当前布局 StateDict"]
```

## 3. Shard 身份与分配模型

fully-parallel 不按 state-dict 路径分配，而按 `_sharded_tensor_shard_id(sh_ten)`。该 id 组合逻辑 key 与 shard 几何，必须在所有 rank 上确定性一致。

`ShardDistribution` 保存四张表：

```text
main_rank_for_shard: shard_id → 组内负责 I/O 的 rank
shards_in_this_group: 此组负责覆盖的 shard_id 集合
shard_to_metadata: shard_id → 无数据 ShardedTensor
all_ranks_for_shard: shard_id → 组内哪些 rank 需要/拥有它
```

这个对象只对生成它的 `parallelization_group` 有效，结构本身不记录 group。缓存后换组复用会把组内 rank 编号解释错。

### 3.1 元数据交换

`determine_main_replica_uniform_distribution` 在指定 group 中：

```text
local ShardedTensor list
→ without_data()
→ all_gather_object(group=parallelization_group)
→ shard_to_ranks / shard_to_size / shard_to_metadata
→ distribute_shards_to_ranks
```

`_shard_size` 以字节计算：

```text
普通 shard: product(local_shape) * element_size(dtype)
flat shard:  (stop - start)        * element_size(dtype)
```

对象 collective 只发送 metadata，不发送 tensor data。

### 3.2 贪心分配

`distribute_shards_to_ranks` 的排序优先级：

1. 可用 rank 数更少的 shard 优先，先满足受限任务。
2. 同覆盖度下，字节更大的 shard 优先。
3. 再按 shard id 排序，保证所有 rank 确定性得到相同结果。

每个 shard 被分给其候选集合里当前累计字节数最小的 rank。算法近似均衡，不保证数学最优，但无需 coordinator 再广播结果。

```mermaid
flowchart TD
    A["按 coverage↑, size↓, shard_id 排序"] --> B["取下一个 shard"]
    B --> C["过滤拥有该 shard 的候选 rank"]
    C --> D["选累计 bytes 最小的 rank"]
    D --> E["记录 main_rank_for_shard"]
    E --> F["增加该 rank 累计 bytes"]
    F --> G{"还有 shard？"}
    G -- "是" --> B
    G -- "否" --> H["所有 rank 得到相同分配"]
```

## 4. Fully-parallel 保存

入口：`FullyParallelSaveStrategyWrapper.save` / `async_save`。

```text
apply_saving_parallelization
├─ 取 cached_distribution，或
│  └─ determine_main_replica_uniform_distribution
├─ distribute_main_replicas_with_precomputed_distribution
│  ├─ 当前组内 rank 是 shard 分配 rank → replica_id=0
│  └─ 否则 → replica_id=1
├─ 首次分配后 validate_sharding_integrity
└─ 可选缓存 distribution
→ base_strategy.save / async_save
```

示例：A/B/C 在 3 个 DP rank 上都有副本。原 replica 可能都偏向 rank 0，wrapper 改成：

| rank | A | B | C |
|---:|---:|---:|---:|
| 0 | 0 | 1 | 1 |
| 1 | 1 | 0 | 1 |
| 2 | 1 | 1 | 0 |

基础策略只保留主副本，于是每 rank 写一个 shard。这里没有 tensor collective；`all_gather_object` 元数据交换完成后，各 rank 使用已有副本写盘。

`async_save` 只允许底层为 `AsyncSaveShardedStrategy`，否则抛 `CheckpointingException`。wrapper 返回底层 `AsyncRequest`，实际队列时序见 [异步 I/O](distributed_checkpointing_async_io.md)。

### 4.1 进程组选择

`parallelization_group=None` 表示默认 world。多数训练建议传 DP group，因为同一 TP/PP shard 的复制通常沿 DP 维存在；但严格要求是：group 必须覆盖期望参与均衡的副本模式。

- group 太小：每组内可用副本少，负载难均衡，但正确性可保持。
- group 混入不同 TP/PP 几何：许多 shard coverage 只有 1，通信增大而无收益。
- group 不含某 shard 的原主副本且 `ignore_groups=False`：该 shard 不属于此组负责集合，必须由其他组覆盖。

## 5. Fully-parallel 加载

入口：`FullyParallelLoadStrategyWrapper.load`。当 group size <=1 时直接调用基础策略。

```mermaid
sequenceDiagram
    participant Ranks as "parallelization group ranks"
    participant Plan as "本地确定性分配"
    participant Base as "基础 load strategy"
    participant Comm as "数据交换"

    Ranks->>Ranks: all_gather_object(无数据 shard metadata)
    Ranks->>Plan: 每个 rank 独立计算相同 ShardDistribution
    Plan->>Ranks: 负责读取的 shard 标 replica_id=0
    Ranks->>Base: 先加载 ShardedObject 子树
    Ranks->>Base: 再仅加载本 rank 的 ShardedTensor 子集
    Base-->>Ranks: loaded_tensors
    Ranks->>Comm: broadcast / all_gather / all_gather_object
    Comm-->>Ranks: 补齐本 rank 所需 shards
    Ranks->>Ranks: fill deferred tensors + merge
```

### 5.1 为什么对象与 tensor 分两次加载

`_defer_loading_sharded_tensors` 从输入中提取所有 `ShardedTensor`：

- 当前 rank 主副本放入 `to_load_shards`。
- 非主副本放入 `unloaded_shards`，等待通信填充。
- 剩余 state dict（含 `ShardedObject`）先交给 base strategy。

对象分片未参与 tensor exchange；tensor 需要以 `_ShardId` 跟踪“谁读、谁缺”，所以单独加载。加载结束后 `fill_in_deferred_sharded_tensors` 用 shard id 把包装对象完全替换成 `torch.Tensor`，再与对象结果 merge。

### 5.2 加载时 `ignore_groups=True`

加载分配调用 `determine_main_replica_uniform_distribution(..., ignore_groups=True)`，使组内所有需要的副本都计入，而不只看原始主 replica。原因是加载后此 group 必须补齐所有本地请求；保存时的 group 责任边界与加载需求不完全对称。因此 save distribution 不能直接作为 load distribution 复用。

## 6. 三种 tensor 交换算法

`exchange_by_distribution(..., exchange_algo)` 支持：

| 算法 | 原语 | 特点 | 建议用途 |
|---|---|---|---|
| `broadcast` | 每个需共享 shard 一次 `broadcast` | 简单；默认；调用次数与 shard 数相关 | 通用默认 |
| `gather_rounds` | 按 dtype 和 rank 轮次执行 `all_gather` | tensor collective；可并行交换每 rank 一个 shard | shard 较多、需实测吞吐 |
| `gather_object` | 一次 `all_gather_object` 整个 loaded dict | pickle/CPU 开销大，复制所有对象 | 调试正确性，不用于性能路径 |

### 6.1 `broadcast`

对每个 `shard_id → loading_rank`：

- 只有一个 rank 需要时跳过通信，并断言它就是 loading rank。
- 源 rank 将 loaded tensor 移到 CUDA。
- 其他 rank 根据 metadata 分配 CUDA 接收 tensor；需要该 shard 的 rank把结果记入输出，不需要的 rank只临时参与 collective。
- group-local source rank 通过 `torch.distributed.get_global_rank` 转为 `broadcast(src=global_rank)` 所需编号。
- 若目标原本在 CPU，broadcast 后拷回原 device。

`async_op=True` 只用于不需要随后 CPU copy 的临时/丢弃目标；需要拷回时必须同步完成。

### 6.2 `gather_rounds`

先按 dtype 分组，避免同一次 `all_gather` 混合 dtype。每个 loading rank 的 shard list 被转置成 rounds：一轮中每个 rank最多贡献一个 tensor；没有 tensor 的 rank贡献同 dtype、长度 0 的 CUDA tensor。

```text
rank0 shards: [A, B]
rank1 shards: [C]
rank2 shards: [D, E]

round0: [A, C, D]
round1: [B, empty, E]
```

每轮调用：

```python
torch.distributed.all_gather(
    output_tensor_list,
    round_tensors[local_rank],
    group=parallelization_group,
)
```

由于各 tensor shape 可不同，这条路径依赖代码为每个位置根据 shard metadata 构造匹配的输出 tensor。round 数按“每个 loading rank 分到多少 shard”决定，而分配优化目标是总字节数，二者不一定一致；可能出现许多近空 round。

### 6.3 FP8

Transformer Engine `Float8Tensor` 在交换前转为 nominal dtype 的普通 tensor（`from_float8()`），规避 TE collective/状态加载缺陷。交换后保留 nominal dtype，由 TE 在 state dict load 时处理。移除 workaround 前要覆盖 TE 版本矩阵。

## 7. N-D flattened 存储形状

判定函数：

```text
isinstance(sh_ten, ShardedTensor)
and flattened_range is not None
and len(global_shape) > 1
```

保存重写：

```text
orig global = [X0, X1, ..., Xn]
local       = [x0, x1, ..., xn]
fragment    = [X0/x0, X1/x1, ..., Xn/xn]

reform global = [fragment..., product(local)]
reform local  = [1, 1, ..., 1, product(local)]
```

例如：

```text
orig global = [8, 12]
saved local = [4, 4]
fragment    = [2, 3]
reform global = [2, 3, 16]
```

某个 local chunk 的 `flattened_range=slice(4,12)` 在 reformulated 存储中变成最后一轴 `[4:12]`，前两轴是该 chunk 的网格坐标。

`TensorReformulationMetadata` 记录：

- `ckpt_orig_global_shape=[8,12]`
- `ckpt_reform_global_shape=[2,3,16]`

前者来自 checkpoint 的 `mcore_data`，后者来自 DCP `state_dict_metadata[key].size`。

## 8. 跨布局 overlap 与恢复

假设当前应用把同一 `[8,12]` tensor 切为 local `[2,6]`：

```text
app fragment = [4,2]
app reform global = [4,2,12]
checkpoint reform global = [2,3,16]
```

两种 reform shape 不同，`apply_nd_flattened_tensors_reformulation` 将当前 `ShardedTensor` 替换为 `ShardedTensorFactory`：

```mermaid
flowchart TD
    A["当前 app flat ShardedTensor"] --> B["比较 checkpoint/app reform shape"]
    B -- "相同" --> C["直接加载"]
    B -- "不同" --> D["计算每轴可能重叠的旧 chunk offset"]
    D --> E["product 生成所有旧布局 ShardedTensor"]
    E --> F["DCP 连续读取旧 chunk flat 数据"]
    F --> G["_shards_get_overlap_region_wrt_saved_tensor"]
    G --> H["narrow src/dest 并 copy_ 到 app local N-D tensor"]
    H --> I["flatten 后取当前 flattened_range"]
```

每轴旧 chunk 候选范围由比例计算：

```text
first = int(ckpt_frag / app_frag * app_chunk_offset)
next  = ceil(ckpt_frag / app_frag * (app_chunk_offset + 1))
range(first, next)
```

所有轴范围做笛卡尔积，得到与当前 app chunk 可能重叠的 checkpoint chunks。每个临时 `ShardedTensor` 使用旧 local shape、旧 fragmentation 与完整 flat range，确保 DCP 按保存布局连续读取。

加载后 `merge_fn`：

1. 分配形状为当前 `local_shape` 的 N-D 目标。
2. 对每个旧 chunk 用 PyTorch `_shards_get_overlap_region_wrt_saved_tensor` 得到每轴 `(src_offset, dst_offset, length)`。
3. 逐轴 `narrow` 源和目标并 `copy_`。
4. 目标 `flatten()[current.flattened_range]`，恢复应用原来的一维 buffer view。

factory 只是保存 build/merge 逆变换的载体；`restore_nd_flattened_tensors_formulation` 最终调用 `apply_factory_merges`。

## 9. 组合顺序

fully-parallel 与 resharding 都包装基础策略，但作用阶段不同：

```text
serialization.load
→ FullyParallelLoadStrategyWrapper.load
   → 规划哪些 rank 读取哪些当前请求 shards
   → base_strategy.load(to_load_shards)
      → TorchDistLoadShardedStrategy.load
         → 对 N-D flat 请求做保存布局 reformulation
         → DCP 读取并 merge 回当前 shard
   → 在 parallelization_group 中交换当前 shards
→ 合并最终 StateDict
```

因此存储布局 overlap 在每个负责读取的 rank 本地解决，副本交换传输的是已经符合当前应用 shard shape 的 tensor。

## 10. 通信、设备与时序

| 阶段 | group | 原语 | 数据类型 |
|---|---|---|---|
| fully-parallel 规划 | `parallelization_group` | `all_gather_object` | 无 data 的 `ShardedTensor` metadata |
| save 应用分配 | 本地 | 改 `replica_id` | 无通信 |
| load 读取 | 基础策略默认语义 | 文件 I/O / DCP plan | tensor shard |
| load 副本补齐 | `parallelization_group` | `broadcast` / `all_gather` / `all_gather_object` | 实际 tensor |
| load 交换后 | 本地 CUDA + 可选 CPU copy | `torch.cuda.synchronize()` | 保证交换完成 |

流水线训练本身没有在这里通信。wrapper 应在模型/optimizer state 稳定的统一加载/保存边界执行。PP stage 提交不同 key 很正常；DP group 的选择应让同一 PP/TP 几何副本位于同一组。

## 11. 缓存与性能

两个 wrapper 都可缓存 `ShardDistribution`：

- save 默认参数在代码签名中为 `do_cache_distribution=False`；只有 state dict 结构跨保存完全稳定时才开启。
- load 通常只发生一次，默认不缓存。
- cache 命中时跳过 `all_gather_object` 和贪心计算。

“结构稳定”至少包括 shard key/id、dtype、local/global shape、flattened range、拥有该 shard 的 rank 集合以及 process group 成员不变。仅 tensor 数值变化不影响缓存。

性能权衡：

- fully-parallel save 节约慢 rank I/O 热点，额外成本只是 metadata exchange。
- fully-parallel load 减少重复存储读取，但增加 GPU 通信和临时接收 buffer；存储快、网络慢时未必收益。
- `gather_object` 会把 tensor pickle 到对象通信路径，通常最慢但最适合对拍调试。
- `broadcast` collective 次数多；`gather_rounds` 轮次数少一些但可能有 shape/空 tensor 调度浪费，应按模型 shard 分布实测。
- reformulation 把随机小读转为连续 chunk 读，但新旧切分差异大时，一个 app shard 仍可能读取多个旧 chunk。

## 12. 常见易错点

- 在错误 process group 上复用 cached distribution；组内 rank 是局部编号，不可跨组解释。
- process group 未覆盖 replica pattern，却期待均匀分配；coverage=1 的 shard 无法迁移 I/O。
- save 与 load 共用同一 distribution。加载使用 `ignore_groups=True`，责任语义不同。
- 某些 rank 选择不同 `exchange_algo` 或不同 shard 顺序；collective 会失配。
- broadcast 的 `src` 传组内 rank 而非 global rank；实现已转换，自定义算法也必须处理。
- 忘记交换需要 CUDA tensor；CPU state 会临时搬到 CUDA再拷回，需预留显存与 PCIe 时间。
- N-D flat metadata 中缺失 `nd_reformulated_orig_global_shape`；加载无法推断旧逻辑形状，会明确报错。
- checkpoint 与应用的 fragmentation 维数不同；当前算法要求轴数一致。
- 旧 global shape 不能被旧 fragmentation 整除；无法构造规则旧 local chunk。
- 把 `flattened_range` 设为不连续 step 或让多个主 range 重叠/有洞，reformulation 也无法修复非法 mapping。

## 13. 扩展与测试建议

### Fully-parallel

1. 非均匀 shard size、不同 coverage 和确定性 tie-break。
2. group size 1 的直接退化路径。
3. 每个 shard 只有一个/多个需要 rank。
4. 三种 exchange 算法与基础策略结果对拍。
5. CPU target、CUDA target、FP8 target。
6. cache 命中与 group/state structure 变化时显式禁用。
7. 某 rank 缺少交换结果时的 `Missing shards` 错误。

### Resharding

1. 保存/加载 reform shape 相同的无操作路径。
2. 每个新 shard 覆盖一个、多个、边界相切的旧 shard。
3. 多轴 fragmentation 同时增大/减小。
4. 非零 `prepend_axis_num`。
5. 部分 `flattened_range`，结果与完整全局 tensor slice 对拍。
6. dtype、device 和 factory data 引用释放。

## 14. 建议阅读顺序

1. `ShardDistribution` 与 `_shard_size`。
2. `determine_main_replica_uniform_distribution` → `distribute_shards_to_ranks`。
3. `distribute_main_replicas_with_precomputed_distribution`。
4. `FullyParallelSaveStrategyWrapper.apply_saving_parallelization`。
5. `FullyParallelLoadStrategyWrapper.load` 与 `_defer_loading_sharded_tensors`。
6. `exchange_loaded_tensors_broadcast`，再比较 `gather_rounds` / `gather_object`。
7. `nd_flattened_tensor_reformulated_global_shape`。
8. `apply_nd_flattened_tensors_reformulation` → `reformulate_single_nd_flattened_tensor` → restore。
