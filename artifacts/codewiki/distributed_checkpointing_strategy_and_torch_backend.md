# 策略层与 PyTorch Distributed Checkpoint 后端

本文说明 MCore v0.10 如何把应用侧 `ShardedTensor` / `ShardedObject` 转换为 `torch.distributed.checkpoint`（下文简称 PyTorch DCP）的计划、元数据和文件。总览见 [distributed_checkpointing](distributed_checkpointing.md)，分片字段不变量见 [分片数据模型与校验](distributed_checkpointing_mapping_and_validation.md)。

## 1. 设计动机

MCore 需要稳定的应用语义，但不应把文件组织、planner 细节或第三方格式写进模型层。因此策略层把两个变化轴隔离开：

- common 与 sharded 数据生命周期不同：common 状态通常只写一次，tensor shards 由多个 rank 并行写。
- 后端格式可替换：`metadata.json` 记录 backend/version，运行时 registry 决定实现。
- 同一异步 sharded 策略应能退化为同步使用。
- `ShardedObject` 既可由 common strategy 单独保存，也可由支持 bytes 的 sharded strategy 一并保存。

v0.10 主路径使用：

```text
common:  backend=torch,      version=1 → common.pt
sharded: backend=torch_dist, version=1 → .metadata + *.distcp
```

## 2. 策略接口与注册表

```mermaid
classDiagram
    class SaveStrategyBase {
        +backend
        +version
        +can_handle_sharded_objects
    }
    class LoadStrategyBase {
        +check_backend_compatibility()
        +check_version_compatibility()
        +can_handle_sharded_objects
    }
    class SaveCommonStrategy {
        +save_common()
        +save_sharded_objects()
    }
    class LoadCommonStrategy {
        +load_common()
        +load_sharded_objects()
        +load_sharded_metadata()
    }
    class SaveShardedStrategy {
        +save()
    }
    class AsyncSaveShardedStrategy {
        +async_save() AsyncRequest
    }
    class LoadShardedStrategy {
        +load()
        +load_tensors_metadata()
        +load_sharded_metadata()
    }
    SaveStrategyBase <|-- SaveCommonStrategy
    SaveStrategyBase <|-- SaveShardedStrategy
    SaveShardedStrategy <|-- AsyncSaveShardedStrategy
    LoadStrategyBase <|-- LoadCommonStrategy
    LoadStrategyBase <|-- LoadShardedStrategy
```

`StrategyAction` 把 registry 分成四个命名空间：`SAVE_COMMON`、`LOAD_COMMON`、`SAVE_SHARDED`、`LOAD_SHARDED`。key 为 `(backend, version)`：

```text
get_default_strategy
├─ zarr       → 懒加载 tensorstore/zarr 注册函数
├─ torch_dist → 懒加载 register_default_torch_strategies
└─ default_strategies[action][(backend, version)]
```

common 的 `torch` 策略通过 `register_default_common_strategies` 注册。懒加载让未安装可选依赖时仍能 import MCore；只有实际选择该后端才抛带安装提示的 `CheckpointingException`。

`AsyncSaveShardedStrategy.save` 的默认实现调 `async_save`，把返回请求放入全局 `AsyncCallsQueue`，然后阻塞 finalize，因此一个 async strategy 自动满足同步接口。

## 3. Common strategy

### 3.1 保存

`TorchCommonSaveStrategy.save_common` 只在全局 rank 0 调用：

```python
torch.save(common_state_dict, checkpoint_dir / "common.pt")
```

若 sharded strategy 不能处理 `ShardedObject`，`serialization.save` 会先将对象分片提取出来，再逐主副本保存到：

```text
<checkpoint_dir>/<key>/shard_<offset>_<shape>.pt
```

这里的对象是 Python pickle 语义，不能像 tensor 一样根据新几何布局拆读。

### 3.2 加载

`TorchCommonLoadStrategy.load_common` 使用 `map_location='cpu'` 读取 `common.pt`。对象分片按 `unique_key` 逐个 `torch.load` 并原位替换 state dict 中的 `ShardedObject`；它还兼容旧版错误的 suffix 位置。

`load_sharded_metadata` 遍历一级子目录中的 `shard_*.pt`，用文件名重建无数据的 `ShardedObject`。旧格式若缺失最后一维 global shape，会用最大 last offset 推断 `max_offset + 1`。

common strategy 不发起 tensor collective；不过所有 rank 都执行入口，只有 common 文件写入限定 rank 0。

## 4. MCore state dict 到 PyTorch DCP state dict

### 4.1 扁平化、按逻辑 key 分组

PyTorch DCP 期望以 flat fully qualified name（FQN）组织对象。MCore 的嵌套容器路径与逻辑 tensor key 不一定相同，因此转换分两步：

```text
_replace_state_dict_keys_with_sharded_keys
├─ flatten_state_dict → flat_sd + flat_mapping
├─ MCore 路径 FQN → ShardedBase.key / ShardedObject.unique_key
├─ 同 key 的本地多个 shard 聚成 List[ShardedBase]
└─ rename_mapping 记录逻辑 key → 原 FQN 列表
```

保存端默认 `keep_only_main_replica=True`，非主 `replica_id` 在转换前被过滤。加载完成后 `_replace_sharded_keys_with_state_dict_keys` 用 `rename_mapping` 还原每个叶路径，`unflatten_state_dict` 恢复容器层次，`_restore_dict_types` 修复非字符串 dict key。

### 4.2 三种 tensor 形态

`sharded_tensor_to_torch_sharded_tensor` 把 MCore shard 转为 `torch.distributed._shard.sharded_tensor.ShardedTensor`，但不执行通信。它为规则网格枚举所有 `ShardMetadata`，当前 rank 的实际 shard 带 tensor，其他 rank 只提供占位 placement metadata。

| 类型 | MCore 输入 | PyTorch DCP 存储视图 | offset |
|---|---|---|---|
| 普通 N-D | `flattened_range is None` | 原 `global_shape`；prepended axis 以 singleton view 补齐 | `global_offset` |
| 1-D flattened | 全局维数为 1 | 保持原一维 global shape | `global_offset[0] + flattened_range.start` |
| N-D flattened | N>1 且有 range | `[f0,...,fN, product(local_shape)]` | chunk 坐标后追加 flat start |

普通 tensor 示例：

```text
MCore local_shape=[2048,4096], prepend_axis_num=1
PyTorch local view=[1,2048,4096]
MCore global_shape=[L,8192,4096]
PyTorch shard offset=[layer_index,tp_rank*2048,0]
```

解包时 `_unwrap_pyt_sharded_tensor` 对普通 tensor squeeze prepended singleton 轴；对 flattened tensor 把 `[1,...,1,n]` view 恢复为 `[n]`。

### 4.3 N-D flattened reformulation

设原全局形状 `[X,Y,Z]`，保存时 MCore local chunk 为 `[x,y,z]`，每轴分片数为 `[X/x,Y/y,Z/z]`。实际 DCP shape 为：

```text
[X/x, Y/y, Z/z, x*y*z]
```

每个 local flat range 在最后一轴并行写。这比在原 N-D 坐标中把一段 flat interval 展开成许多不规则读区高效。原 `global_shape` 被放进 `MCoreSavePlan.mcore_data[key]['nd_reformulated_orig_global_shape']`，供加载时恢复。

详细 overlap 算法见 [全并行与重分片](distributed_checkpointing_fully_parallel_and_resharding.md)。

### 4.4 对象转换

同逻辑 `unique_key` 下的 `ShardedObject` 数据先组成 list，再用 `torch.save(list, io.BytesIO())`。因此在 PyTorch DCP 中表现为 `BytesStorageMetadata`。`MCoreSavePlanner` 必须让 bytes write item 出现在每个相关 rank，而不是只在 coordinator 写一次。

## 5. `MCoreSavePlanner`

`MCoreSavePlanner` 继承 `DefaultSavePlanner`，有三项关键差异：

1. `create_local_plan` 对每个 tensor/bytes FQN 直接调用 `_create_write_items`，让已经按 `replica_id` 去重的 bytes 在非 coordinator rank 也能写。
2. 返回 `MCoreSavePlan`，附带每个 tensor 的 `mcore_metadata`。
3. `create_global_plan` 合并所有 rank 的 `mcore_data` 并挂到 PyTorch `Metadata`；`transform_object` 不再次序列化已是 `BytesIO` 的对象。

PyTorch 2.3 弃用了 `dedup_replicated_tensors` 参数，所以构造器只在 PyTorch <=2.2 时传入，避免新版本 warning。适配代码依赖 PyTorch 私有 planner API，升级 PyTorch 时必须核对 `_create_write_items`、metadata 字段和 plan hook。

## 6. 保存策略调用流

入口符号：`TorchDistSaveShardedStrategy.async_save`。

```mermaid
flowchart TD
    A["MCore ShardedStateDict"] --> B["按 sharded key 分组\n可选只保留主副本"]
    B --> C["mcore_to_pyt_state_dict"]
    C --> D["TorchShardedTensor / BytesIO"]
    D --> E["FileSystemWriterAsync"]
    E --> F["save_state_dict_async_plan"]
    F --> G["MCoreSavePlanner local/global plan"]
    G --> H["同步 D2H 与 write buckets"]
    H --> I["AsyncRequest: 后台 write"]
    I --> J["save_state_dict_async_finalize"]
    J --> K["torch.distributed.barrier"]
```

关键配置：

- `keep_only_main_replica=True`：先按 MCore `replica_id` 去重，推荐保留。
- `thread_count=2`：实际是每个 rank 最多多少本地写 worker/bucket，也影响文件数。
- `cached_metadata=True`：前两次验证 plan 稳定，后续复用 central/local plan 与 coordinator metadata。
- `separation_hint`：以 key prefix 把一组 tensor 写到带前缀的独立文件；要求 `thread_count > 1`。

`coordinator=0` 且 process group 参数为 `None`，因此这里使用默认 world。若把策略移入子 process group，必须同时修正 coordinator 语义和所有 finalize collective。

保存策略返回的 `AsyncRequest` 只负责 sharded 部分。`serialization.save(async_sharded_save=True)` 还会追加 MCore `metadata.json` finalizer，确保它最后提交。

## 7. `MCoreLoadPlanner`

`MCoreLoadPlanner` 在默认 planner 前增加全局 shape 校验：

```text
非 N-D flattened: expected = ShardedTensor.global_shape
N-D flattened:    expected = reformulated_global_shape
loaded = metadata.state_dict_metadata[key].size
```

仅 `allow_shape_mismatch=False` 的 tensor 进入该严格 shape 校验。允许 mismatch 的目标在初始化时先置零，DCP 只拷贝 checkpoint 中重叠区域，未覆盖部分保持零。

FP8 是另一特殊路径。若 PyTorch reader 对非连续 `Float8Tensor` 目标做 `copy_`，可能缺少 kernel；`resolve_tensor` 创建连续中间 FP8 tensor，`commit_tensor` 立即把它复制回原目标。`_intermediate_read_item_and_target` 假设 resolve/commit 严格成对且不交错，升级 reader 并发模型时要重点测试。

## 8. 加载策略调用流

入口符号：`TorchDistLoadShardedStrategy.load`。

```mermaid
sequenceDiagram
    participant App as "当前应用布局"
    participant Reform as "Reformulation"
    participant DCP as "PyTorch DCP"
    participant Restore as "MCore restore"

    App->>Reform: 提交 ShardedTensor 几何
    Reform->>Reform: 读取 checkpoint mcore_data
    alt N-D flattened 保存/当前布局不同
        Reform->>Reform: 生成与保存布局重叠的临时 shards
    end
    Reform->>DCP: 转为 TorchShardedTensor / BytesIO
    DCP->>DCP: MCoreLoadPlanner 校验 global shape
    DCP-->>Restore: 填充本地 shards
    Restore->>Restore: unwrap + 恢复 FQN/容器类型
    Restore->>Restore: factory merge 回当前 flat range
    Restore-->>App: 普通 StateDict
```

具体调用关系：

```text
TorchDistLoadShardedStrategy.load
├─ get_reformulation_metadata
│  └─ FileSystemReader.read_metadata
├─ apply_nd_flattened_tensors_reformulation
├─ _replace_state_dict_keys_with_sharded_keys
├─ mcore_to_pyt_state_dict(is_loading=True)
├─ checkpoint.load_state_dict(MCoreLoadPlanner)
├─ _unwrap_pyt_sharded_tensor
├─ _replace_sharded_keys_with_state_dict_keys
├─ _restore_dict_types
└─ restore_nd_flattened_tensors_formulation
```

`load_tensors_metadata` 可不分配实际数据，从 `.metadata` 构造 `device='meta'` 的 `ShardedTensor.without_data()`；`load_sharded_metadata` 还把 `BytesStorageMetadata` 还原为 `ShardedObject`。strict load 依靠这条 metadata-only 路径比较 key。

## 9. 进程组与通信原语

| 操作 | 参与者 | 通信/同步 |
|---|---|---|
| DCP save plan 全局合并 | 默认 world | PyTorch DCP 内部的分布式 plan 协调 |
| 保存 finalize | 默认 world | `torch.distributed.barrier()` |
| common 写入 | 全局 rank 0 执行 | 无 tensor collective |
| DCP load | 默认 world/默认 reader 语义 | planner 根据 metadata 为本 rank 生成 read items |
| MCore→TorchShardedTensor 转换 | 各 rank 本地 | 不通信；枚举规则网格 metadata |

不要把“构造 `TorchShardedTensor`”误认为 all-gather tensor：代码用 `_init_from_local_shards_and_global_metadata`，只在本地构造容器。真正通信发生在 DCP plan 协调或 fully-parallel wrapper 中。

## 10. 错误边界与易错点

- `TorchDistLoadShardedStrategy.check_backend_compatibility` 与 `check_version_compatibility` 在 v0.10 仍是 TODO/no-op；不能把它当成完整格式兼容保证。应通过受控 backend/version 和 round-trip 测试约束。
- `can_handle_sharded_objects` 在基类语义上是 property；新增实现应保持属性访问风格，调用方不要擅自加括号。
- 规则网格是 `sharded_tensor_to_torch_sharded_tensor` 的前提。任意不规则 offset/shape 可能在 metadata 完整性检查或加载 overlap 中失败。
- 转换会把非连续 shard 改为 contiguous，并对 `sh_ten.data` 做 view/detach；调用方不应依赖包装对象内部 data 引用完全不变。
- `cached_metadata` 只适合跨 checkpoint 调用的 key、shape、dtype、分片列表和文件分组全部稳定。模型扩容、MoE expert 数变化或 optimizer state 延迟创建都会使缓存危险。
- `separation_hint` 按逻辑 FQN prefix 匹配；prefix 选错不会改变 tensor 内容，但会破坏预期文件隔离与删除策略。
- `remove_sharded_tensors` 要求 PyTorch >=2.3，并直接重写 `.metadata`、备份后删除相关 distcp 文件；它是破坏性维护 API，key prefix 与文件组织必须先核验。

## 11. 扩展与测试建议

实现新 strategy 时建议维持以下分层：

```text
应用 ShardedStateDict
→ 稳定逻辑 key 分组
→ 后端对象/plan
→ 存储 writer/reader
→ 还原路径与 factory merge
```

测试矩阵至少包括：

1. 普通 tensor、1-D flat、N-D flat 和 `prepend_axis_num > 0`。
2. `ShardedObject` 由 sharded strategy 与 common strategy 两条路径分别处理。
3. 同拓扑与改变 TP/DP 分片后的加载。
4. `allow_shape_mismatch` 的部分覆盖与零填充。
5. FP8 连续/非连续目标。
6. PyTorch 支持范围中的最低、默认和升级版本。
7. cached plan 在稳定结构上命中，在结构变化时禁用。
8. 写 worker 失败时不生成最终 `metadata.json`。

## 12. 建议阅读顺序

1. `strategies/base.py` 的接口与 registry。
2. `strategies/common.py` 的 `common.pt` 与对象分片路径。
3. `torch.py::flatten_state_dict` 和两个 key replacement 函数。
4. `sharded_tensor_to_torch_sharded_tensor` 的三种 shape 分支。
5. `MCoreSavePlanner` → `TorchDistSaveShardedStrategy.async_save`。
6. `MCoreLoadPlanner` → `TorchDistLoadShardedStrategy.load`。
7. 再阅读 [异步 I/O](distributed_checkpointing_async_io.md) 和 [全并行与重分片](distributed_checkpointing_fully_parallel_and_resharding.md)。
