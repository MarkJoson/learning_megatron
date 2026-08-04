# distributed

> 提供 GPU 优化的数据并行与全分片数据并行（FSDP）组件，支持梯度同步、梯度分桶与异步通信。

该模块是 Megatron-Core 中负责分布式数据并行（DDP）和 PyTorch FSDP2 集成的核心部分。它定义了统一的 DDP 基类，实现了基于连续缓冲区的高效梯度存储与通信（支持 all-reduce 和 reduce-scatter），并提供了可配置的梯度分桶、梯度缩放、梯度同步重叠等功能。同时，该模块还封装了 PyTorch 原生 FSDP2 API，支持对 Transformer 子模块进行细粒度分片。模块内部包含参数与梯度缓冲区管理、梯度最终化（包括 DTensor 处理）、以及条件嵌入梯度的跨流水线同步等辅助功能。

## Files

### `distributed/README.md`

提供使用 PyTorch FSDP2 的简要说明和必要启动参数。

### `distributed/__init__.py`

模块入口，导出主要类与函数。

- `DistributedDataParallel` (class) - 自定义 DDP 实现，支持梯度分桶与异步通信。
- `DistributedDataParallelConfig` (class) - DDP 配置数据类。
- `finalize_model_grads` (function) - 完成模型梯度同步，包括条件嵌入梯度的 all-reduce。
- `TorchFullyShardedDataParallel` (class) - 封装 PyTorch FSDP2 的类。

### `distributed/data_parallel_base.py`

定义所有数据并行实现的抽象基类，提供统一接口。

- `_BaseDataParallel` (class) - 继承自 MegatronModule，包含 forward、no_sync、start_grad_sync、finish_grad_sync 等接口，默认实现为空操作或直接转发。

### `distributed/distributed_data_parallel.py`

实现自定义 DDP，支持梯度分桶、异步通信、梯度缩放和分布式优化器。

- `DistributedDataParallel` (class) - 核心 DDP 类，管理参数分组、缓冲区分配、梯度同步和通信。
- `start_grad_sync` (method) - 启动梯度同步（all-reduce 或 reduce-scatter），支持异步。
- `finish_grad_sync` (method) - 等待梯度同步完成。
- `scale_gradients` (method) - 按缩放因子缩放梯度。
- `zero_grad_buffer` (method) - 清零梯度缓冲区。
- `broadcast_params` (method) - 广播参数以同步所有数据并行 rank。

### `distributed/distributed_data_parallel_config.py`

定义 DDP 的配置项，如梯度归约精度、重叠选项、桶大小等。

- `DistributedDataParallelConfig` (class) - dataclass，包含 grad_reduce_in_fp32、overlap_grad_reduce、bucket_size 等字段。

### `distributed/finalize_model_grads.py`

提供模型梯度最终化功能，包括 DTensor 转换和条件嵌入梯度跨流水线同步。

- `_unshard_if_dtensor` (function) - 将 DTensor 转换为完整张量。
- `_reshard_if_dtensor` (function) - 根据参考张量重新分片。
- `_allreduce_conditional_embedding_grads` (function) - 对条件嵌入梯度执行跨流水线 all-reduce。
- `finalize_model_grads` (function) - 主函数，遍历模型参数，处理梯度同步和缩放。

### `distributed/param_and_grad_buffer.py`

管理参数和梯度的连续缓冲区，支持分桶和异步通信。

- `BufferType` (enum) - 缓冲区类型枚举（PARAM 或 GRAD）。
- `shard_buffer` (function) - 将缓冲区切分为数据并行大小相等的分片。
- `_ParamAndGradBucket` (class) - 表示一个参数/梯度桶，包含参数列表和对应的数据视图。
- `_ParamAndGradBucketGroup` (class) - 将多个桶分组，聚合通信，并在所有参数梯度就绪时启动异步通信。
- `_ParamAndGradBuffer` (class) - 管理整个模型的参数和梯度缓冲区，负责分配、分桶和通信。

### `distributed/torch_fully_sharded_data_parallel.py`

封装 PyTorch FSDP2 API，对 Transformer 子模块进行分片。

- `TorchFullyShardedDataParallel` (class) - 继承 _BaseDataParallel，使用 fully_shard 包装指定子模块，并处理自定义属性保存与恢复。

## Key Concepts

- **梯度分桶（Gradient Bucketing）**: 将模型梯度分成多个桶，每个桶独立进行通信，以重叠通信与计算，减少同步延迟。
- **异步梯度同步**: 通过启动异步 all-reduce 或 reduce-scatter，使梯度通信与反向传播计算重叠，提高训练效率。
- **分布式优化器（Distributed Optimizer）**: 使用 reduce-scatter 聚合梯度，并将优化器状态分片，减少内存占用。
- **FSDP2 全分片**: 利用 PyTorch FSDP2 API 对模型子模块进行分片，参数按需 all-gather，支持细粒度内存优化。
- **DTensor 处理**: 在梯度最终化过程中，支持 DTensor 与普通张量的转换，以兼容分布式张量表示。

## Internal Relationships

- `distributed/__init__.py` → `distributed/distributed_data_parallel.py`: 导出 DistributedDataParallel 类。
- `distributed/__init__.py` → `distributed/distributed_data_parallel_config.py`: 导出 DistributedDataParallelConfig 类。
- `distributed/__init__.py` → `distributed/finalize_model_grads.py`: 导出 finalize_model_grads 函数。
- `distributed/__init__.py` → `distributed/torch_fully_sharded_data_parallel.py`: 导出 TorchFullyShardedDataParallel 类。
- `distributed/distributed_data_parallel.py` → `distributed/data_parallel_base.py`: 继承 _BaseDataParallel。
- `distributed/distributed_data_parallel.py` → `distributed/distributed_data_parallel_config.py`: 使用 DistributedDataParallelConfig 配置。
- `distributed/distributed_data_parallel.py` → `distributed/param_and_grad_buffer.py`: 使用 _ParamAndGradBuffer 和 partition_buckets 管理缓冲区。
- `distributed/torch_fully_sharded_data_parallel.py` → `distributed/data_parallel_base.py`: 继承 _BaseDataParallel。
- `distributed/finalize_model_grads.py` → `distributed/distributed_data_parallel.py`: 在 finalize_model_grads 中调用 DDP 的 finish_grad_sync 等方法。
- `distributed/param_and_grad_buffer.py` → `distributed/distributed_data_parallel_config.py`: 使用 DistributedDataParallelConfig 配置桶组行为。
