# dist_checkpointing

> 提供分布式检查点保存与加载的 GPU 优化组件，支持张量分片、并行策略与异步保存。

该模块是开源 PyTorch 库中用于分布式训练检查点的核心组件。它定义了张量分片与对象分片的元数据表示（ShardedTensor、ShardedObject），提供了保存/加载入口（save/load），并支持多种后端策略（如 Zarr、PyTorch Distributed、TensorStore）。模块内部包含状态字典转换、数据交换、验证、异步保存、重分片等子模块，旨在实现高效、可扩展的分布式检查点管理。

## Files

### `__init__.py`

模块入口，导出核心类与函数。

- `load` (function) - 从检查点加载状态字典。
- `save` (function) - 保存状态字典到检查点。
- `ShardedTensor` (class) - 表示分片张量的元数据。
- `LocalNonpersistentObject` (class) - 表示非持久化本地对象。

### `core.py`

定义检查点配置与元数据管理。

- `CheckpointingConfig` (dataclass) - 记录检查点使用的后端与版本。
- `check_is_distributed_checkpoint` (function) - 检查目录是否为有效的分布式检查点。
- `maybe_load_config` (function) - 加载检查点配置，若不存在返回 None。
- `save_config` (function) - 保存配置到检查点目录。

### `dict_utils.py`

提供字典和列表的递归操作工具。

- `extract_matching_values` (function) - 根据谓词提取匹配与非匹配值，保持层级结构。
- `diff` (function) - 递归比较两个字典，返回差异。
- `merge` (function) - 递归合并两个字典。
- `nested_values` (function) - 遍历嵌套字典/列表，返回所有叶子值。

### `exchange_utils.py`

实现跨 rank 的数据交换与分布计算。

- `ShardDistribution` (NamedTuple) - 描述分片张量在并行组中的分布。
- `exchange_by_distribution` (function) - 根据分布进行数据交换。
- `determine_main_replica_uniform_distribution` (function) - 计算均匀的主副本分布。

### `mapping.py`

定义分片张量、对象和工厂的核心类。

- `ShardedTensor` (class) - 表示全局张量的一个分片，包含元数据与本地数据。
- `ShardedObject` (class) - 表示非张量对象的全局分片。
- `ShardedTensorFactory` (class) - 用于延迟创建 ShardedTensor 的工厂。
- `LocalNonpersistentObject` (class) - 表示不保存的本地对象。

### `optimizer.py`

基于模型参数分片生成优化器状态的分片。

- `get_optim_param_to_id_map` (function) - 生成优化器参数到 ID 的映射。
- `get_param_id_to_sharded_param_map` (function) - 生成优化器状态 ID 到模型分片参数的映射。
- `make_sharded_optimizer_tensor` (function) - 根据模型分片参数构建优化器分片张量。
- `optim_state_to_sharding_state` (function) - 将优化器状态字典转换为分片状态字典。

### `serialization.py`

提供保存和加载的入口函数。

- `load` (function) - 加载分布式检查点，根据提供的分片状态字典指导加载。
- `save` (function) - 保存分片状态字典到检查点。
- `load_common_state_dict` (function) - 加载公共状态字典。
- `load_tensors_metadata` (function) - 加载张量元数据。

### `state_dict_transformation.py`

提供状态字典预处理与转换功能。

- `save_preprocess` (function) - 保存前预处理：应用工厂、提取非持久化对象、分离公共状态。
- `load_preprocess` (function) - 加载前预处理：应用工厂、提取非持久化对象和工厂。
- `prepare_state_dict_for_save` (function) - 准备保存的状态字典。

### `strategies/__init__.py`

策略包初始化，注册默认公共策略。

### `strategies/async_utils.py`

提供异步保存的辅助工具。

- `AsyncRequest` (NamedTuple) - 表示异步请求，包含异步函数和最终化函数。
- `DistributedAsyncCaller` (class) - 管理异步进程并确保分布式同步。
- `AsyncCallsQueue` (class) - 管理异步请求队列。

### `strategies/base.py`

定义策略基类与注册机制。

- `StrategyAction` (Enum) - 枚举保存/加载与分片/公共动作。
- `get_default_strategy` (function) - 获取默认策略。
- `register_default_strategy` (function) - 注册默认策略。
- `LoadShardedStrategy` (class) - 分片加载策略基类。
- `SaveShardedStrategy` (class) - 分片保存策略基类。

### `strategies/common.py`

实现基于 torch 的公共状态保存/加载策略。

- `TorchCommonSaveStrategy` (class) - 使用 torch.save 保存公共状态。
- `TorchCommonLoadStrategy` (class) - 使用 torch.load 加载公共状态。

### `strategies/filesystem_async.py`

实现异步文件系统写入器。

- `FileSystemWriterAsync` (class) - 支持异步保存的 FileSystemWriter 扩展。

### `strategies/fully_parallel.py`

实现全并行保存策略包装器。

- `FullyParallelSaveStrategyWrapper` (class) - 包装任意保存策略，通过元数据交换实现均匀分布保存。

### `strategies/resharding.py`

实现扁平化张量的高效重分片。

- `TensorReformulationMetadata` (dataclass) - 存储张量形状重组的元数据。
- `apply_nd_flattened_tensors_reformulation` (function) - 应用 N-D 扁平化张量重组。
- `restore_nd_flattened_tensors_formulation` (function) - 恢复原始张量形状。

### `strategies/state_dict_saver.py`

实现异步保存状态字典的规划与最终化。

- `save_state_dict_async_plan` (function) - 异步保存的第一阶段：规划。
- `save_state_dict_async_finalize` (function) - 异步保存的最终化阶段。

### `strategies/tensorstore.py`

实现基于 TensorStore 的 Zarr 加载策略。

- `TensorStoreLoadShardedStrategy` (class) - 使用 TensorStore 加载 Zarr 数组。

### `strategies/torch.py`

实现基于 PyTorch Distributed 的保存/加载策略。

- `TorchDistSaveShardedStrategy` (class) - 使用 torch.distributed.checkpoint 保存分片张量。
- `TorchDistLoadShardedStrategy` (class) - 使用 torch.distributed.checkpoint 加载分片张量。

### `strategies/two_stage.py`

实现两阶段加载策略，减少存储访问。

- `TwoStageDataParallelLoadShardedStrategy` (class) - 从存储加载一个副本并广播到其他节点。

### `strategies/zarr.py`

实现基于 Zarr 的保存策略。

- `ZarrSaveShardedStrategy` (class) - 使用 Zarr 格式保存分片张量。

### `utils.py`

提供分片张量操作辅助函数。

- `extract_sharded_tensors` (function) - 从状态字典中提取所有 ShardedTensor。
- `extract_sharded_base` (function) - 提取所有 ShardedBase 对象。
- `extract_nonpersistent` (function) - 提取非持久化对象。

### `validation.py`

提供加载严格性检查与验证功能。

- `StrictHandling` (Enum) - 定义加载时对不匹配键的处理方式。
- `determine_global_metadata` (function) - 确定全局元数据。
- `validate_sharding_integrity` (function) - 验证分片完整性。
- `parse_strict_flag` (function) - 解析严格性标志。

## Key Concepts

- **ShardedTensor**: 表示全局张量的一个分片，包含本地数据、全局形状、偏移和分片信息。
- **ShardedObject**: 表示非张量对象的全局分片，用于保存如 tokenizer 等对象。
- **ShardedTensorFactory**: 延迟创建 ShardedTensor 的工厂，用于在加载时动态生成分片。
- **策略 (Strategy)**: 定义保存/加载的具体实现，支持不同后端（如 Zarr、PyTorch Distributed）和版本。
- **异步保存**: 通过将保存过程分为规划、异步执行和最终化三个阶段，实现后台保存，减少训练中断。
- **重分片 (Resharding)**: 针对扁平化张量优化存储布局，提高加载性能。
- **严格性处理 (StrictHandling)**: 控制加载时对缺失或多余键的处理方式，如忽略、记录、返回或报错。

## Internal Relationships

- `__init__.py` → `core.py`: 导出 core 中的检查点配置函数。
- `__init__.py` → `mapping.py`: 导出 ShardedTensor 等核心类。
- `__init__.py` → `serialization.py`: 导出 load/save 等入口函数。
- `serialization.py` → `state_dict_transformation.py`: 调用预处理函数进行状态字典转换。
- `serialization.py` → `strategies/base.py`: 获取默认策略。
- `state_dict_transformation.py` → `exchange_utils.py`: 使用数据交换工具进行张量分布。
- `state_dict_transformation.py` → `validation.py`: 调用验证函数检查分片完整性。
- `strategies/torch.py` → `strategies/filesystem_async.py`: 使用异步文件系统写入器。
- `strategies/torch.py` → `strategies/resharding.py`: 应用重分片逻辑。
- `strategies/torch.py` → `strategies/state_dict_saver.py`: 使用异步保存规划与最终化。
- `strategies/tensorstore.py` → `strategies/zarr.py`: 复用 Zarr 的元数据加载函数。
- `strategies/fully_parallel.py` → `exchange_utils.py`: 使用分布计算与数据交换。
- `strategies/two_stage.py` → `strategies/tensorstore.py`: 使用 TensorStore 加载策略。
- `optimizer.py` → `mapping.py`: 使用 ShardedTensor 和 ShardedTensorFactory。
- `utils.py` → `dict_utils.py`: 使用 extract_matching_values 等工具。
- `validation.py` → `strategies/base.py`: 使用策略基类获取默认策略。
