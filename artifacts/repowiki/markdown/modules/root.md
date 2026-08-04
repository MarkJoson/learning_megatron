# root

> Megatron-Core 根模块，提供 GPU 优化的 Transformer 训练组件与系统级并行技术的核心 API 和基础设施。

该模块是 Megatron-Core 库的入口，包含版本信息、并行状态管理、计时器、配置、工具函数等核心基础设施。它导出了并行状态、张量并行、分布式数据并行、推理参数、模型并行配置等关键组件，并提供了学习率调度、微批次数计算、重跑状态机等高级功能。

## Files

### `README.md`

项目介绍文档，说明库的功能、兼容性、快速链接和使用方式。

### `requirements.txt`

声明库运行所需的最小依赖包。

### `QuickStart.md`

快速入门指南，演示如何在 2 个 GPU 上初始化 Megatron-Core、构建 GPT 模型、训练并保存/加载检查点。

### `README_STRAGGLER.md`

文档说明 StragglerDetector 类的用法，用于检测 TP 组中的落伍 GPU。

### `__init__.py`

包初始化文件，导入并导出核心模块和类，设置 mpu 别名。

- `mpu` (variable) - parallel_state 的别名，保留旧名称兼容性。
- `__all__` (variable) - 定义包公开导出的符号列表。

### `config_logger.py`

提供配置日志记录功能，将配置和模型结构以 JSON 格式序列化并保存到磁盘。

- `JSONEncoderWithMcoreTypes` (class) - 自定义 JSON 编码器，处理 Megatron-Core 特有的类型如 nn.Module、dataclass 等。
- `log_config_to_disk` (function) - 将配置字典序列化并写入文件，支持按迭代次数生成多个文件。
- `has_config_logger_enabled` (function) - 检查配置中是否启用了配置日志记录。

### `enums.py`

定义模型类型枚举。

- `ModelType` (class) - 枚举模型类型，包括 encoder_or_decoder、encoder_and_decoder、retro_encoder、retro_decoder。

### `inference_params.py`

定义推理参数类，用于在推理过程中高效存储和交换 KV 缓存。

- `InferenceParams` (class) - 存储推理时的最大批大小、序列长度、偏移量以及各层的 KV 缓存字典。
- `swap_key_value_dict` (method) - 根据给定的 batch 索引交换 KV 缓存，用于批处理切换。

### `jit.py`

根据 PyTorch 版本选择合适的 JIT 编译函数。

- `jit_fuser` (variable) - 在 PyTorch 2.2 及以上使用 torch.compile，否则使用 torch.jit.script。

### `model_parallel_config.py`

定义模型并行配置数据类，包含所有并行化相关的超参数。

- `ModelParallelConfig` (class) - 数据类，包含张量并行、流水线并行、序列并行、上下文并行、专家并行等配置项。

### `num_microbatches_calculator.py`

提供全局微批次数计算器，支持恒定和 rampup 两种批大小策略。

- `init_num_microbatches_calculator` (function) - 初始化全局微批次数计算器。
- `get_num_microbatches` (function) - 获取当前微批次数。
- `update_num_microbatches` (function) - 根据已消费样本数更新微批次数。
- `reconfigure_num_microbatches_calculator` (function) - 重新配置计算器，用于动态调整批大小。

### `optimizer_param_scheduler.py`

实现学习率和权重衰减的调度器，支持多种衰减风格（如线性、余弦、WSD）。

- `OptimizerParamScheduler` (class) - 管理学习率和权重衰减的调度，提供 step 方法更新参数。
- `get_wd` (method) - 根据当前步数计算权重衰减值。

### `package_info.py`

定义包的版本号和元数据。

- `__version__` (variable) - 包的完整版本号。
- `__package_name__` (variable) - 包名 'megatron_core'。

### `packed_seq_params.py`

定义打包序列格式的参数，用于注意力机制和融合旋转位置编码。

- `PackedSeqParams` (class) - 数据类，包含 qkv_format、cu_seqlens 等参数。

### `parallel_state.py`

管理模型并行和数据并行的进程组，提供初始化、查询和动态调整并行状态的功能。

- `initialize_model_parallel` (function) - 初始化所有并行进程组（张量、流水线、数据、专家等）。
- `get_tensor_model_parallel_rank` (function) - 获取当前 rank 的张量并行 rank。
- `get_data_parallel_group` (function) - 获取数据并行进程组。

### `rerun_state_machine.py`

实现实验性的重跑状态机，用于验证计算结果并诊断硬件故障。

- `RerunStateMachine` (class) - 单例类，管理重跑状态，支持验证结果和报告确定性统计。
- `RerunDiagnostic` (class) - 枚举诊断结果类型（正确、瞬态错误、持久错误）。
- `RerunMode` (class) - 枚举运行模式（禁用、验证结果、报告确定性）。

### `timers.py`

提供计时器类，用于测量训练各阶段的时间，支持同步和异步操作。

- `Timer` (class) - 可启动/停止的计时器，支持 barrier 同步和重置。
- `DummyTimer` (class) - 空操作计时器，用于占位。
- `Timers` (class) - 管理多个 Timer 实例的容器，支持按名称获取和汇总。

### `utils.py`

提供通用工具函数，包括版本检查、张量操作、日志记录、StragglerDetector 等。

- `is_torch_min_version` (function) - 检查 PyTorch 版本是否满足最低要求。
- `divide` (function) - 确保整除并返回商。
- `StragglerDetector` (class) - 检测 TP 组中落伍 GPU 的上下文管理器，收集 RTT、功耗、温度等指标。

## Key Concepts

- **模型并行**: 包括张量并行、流水线并行、序列并行、上下文并行和专家并行，通过 parallel_state 管理进程组。
- **分布式训练基础设施**: 提供计时器、微批次数计算、学习率调度、配置日志等支持大规模训练的工具。
- **推理支持**: InferenceParams 类管理 KV 缓存，支持高效的推理过程。
- **故障诊断**: StragglerDetector 和 RerunStateMachine 用于检测硬件异常和验证计算结果。

## Internal Relationships

- `__init__.py` → `parallel_state.py`: 导入并导出 parallel_state，并设置 mpu 别名。
- `__init__.py` → `utils.py`: 导入 utils 模块，使工具函数可用。
- `__init__.py` → `timers.py`: 导入 Timers 类。
- `config_logger.py` → `parallel_state.py`: 使用 parallel_state.get_all_ranks() 获取 rank 信息。
- `jit.py` → `utils.py`: 使用 utils.is_torch_min_version 检查 PyTorch 版本。
- `optimizer_param_scheduler.py` → `utils.py`: 使用 utils.log_single_rank 记录日志。
- `rerun_state_machine.py` → `parallel_state.py`: 使用 mpu 获取并行状态信息。
- `timers.py` → `utils.py`: 使用 utils.is_torch_min_version 选择 all_gather 函数。
- `utils.py` → `parallel_state.py`: 使用 parallel_state 获取并行组信息。
- `utils.py` → `dist_checkpointing.mapping`: 导入 ShardedTensor 用于检查点映射。
