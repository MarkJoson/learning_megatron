# optimizer

> 提供 GPU 优化的 Transformer 训练优化器组件，包括混合精度、梯度裁剪和分布式优化器状态分片。

该模块是 Megatron 核心库的优化器子模块，提供从基础优化器（Adam/SGD）到分布式优化器的完整实现。它支持 FP16/BF16 混合精度训练，动态损失缩放，梯度范数计算与裁剪，以及将优化器状态分布到数据并行副本上的分布式优化器。模块通过多后端（Transformer Engine、Apex、原生 PyTorch）的自动降级机制，确保在不同环境下都能运行。核心设计包括参数分组、梯度缓冲区管理、主参数与模型参数同步，以及与分布式检查点系统的集成。

## Files

### `optimizer/__init__.py`

模块入口，负责导入和重新导出优化器相关类，并提供参数分组工具函数。

- `_get_param_groups` (function) - 根据权重衰减条件、学习率缩放条件和专家并行标志，将模型参数划分为多个参数组，返回适合 torch.optim.Optimizer 的参数字典列表。

### `optimizer/clip_grads.py`

实现梯度范数计算和梯度裁剪功能，支持 FP32 和混合精度场景，并处理模型并行和分布式张量。

- `get_grad_norm_fp32` (function) - 计算梯度列表的 L2 或无穷范数，支持分布式数据并行组和模型并行组的归约，返回全局梯度范数。
- `clip_grad_by_total_norm_fp32` (function) - 根据全局总范数对梯度进行裁剪，使用多张量操作提高效率，支持 FP32 和混合精度。
- `count_zeros_fp32` (function) - 统计梯度中零元素的个数，用于日志记录和调试。

### `optimizer/distrib_optimizer.py`

实现分布式优化器，将优化器状态分片到数据并行副本上，减少内存占用，并支持梯度缓冲区管理和参数收集。

- `Range` (class) - 表示张量分片的起始和结束索引，用于在完整张量中定位子区域。
- `DistributedOptimizer` (class) - 继承 MixedPrecisionOptimizer，实现分布式优化器。负责将梯度缓冲区按数据并行世界大小分区，每个 rank 只更新自己拥有的参数分片，并通过 all-gather 同步完整参数。

### `optimizer/grad_scaler.py`

提供梯度缩放器，用于混合精度训练中的损失缩放管理。

- `MegatronGradScaler` (class) - 抽象基类，定义缩放器接口，包括 scale 属性、inv_scale 属性和 update 方法。
- `ConstantGradScaler` (class) - 恒定缩放器，损失缩放值固定不变，不响应梯度中的 NaN/Inf。
- `DynamicGradScaler` (class) - 动态缩放器，根据梯度中 NaN/Inf 的出现频率自动调整缩放值，支持增长和回退机制。

### `optimizer/optimizer.py`

定义优化器基类和混合精度优化器实现，包括参数状态管理、梯度同步和检查点支持。

- `MegatronOptimizer` (class) - 抽象基类，封装底层 torch.optim.Optimizer，提供参数获取、状态字典管理和梯度归零等通用接口。
- `Float16OptimizerWithFloat16Params` (class) - 混合精度优化器，维护 FP32 主参数和 FP16/BF16 模型参数，处理梯度缩放、裁剪和参数同步。
- `FP32Optimizer` (class) - 全精度优化器，直接使用 FP32 参数，支持梯度裁剪和状态管理。
- `ChainedOptimizer` (class) - 链式优化器，将多个优化器串联执行，用于处理不同参数组的独立优化。

### `optimizer/optimizer_config.py`

定义 OptimizerConfig 数据类，集中管理优化器的所有配置参数。

- `OptimizerConfig` (class) - 数据类，包含优化器类型、学习率、权重衰减、混合精度设置、损失缩放参数、分布式优化器开关等全部配置字段。

## Key Concepts

- **混合精度优化**: 通过维护 FP32 主参数和 FP16/BF16 模型参数，结合动态损失缩放，在保持数值稳定性的同时减少内存和计算开销。
- **分布式优化器**: 将优化器状态（如 Adam 的动量）分片到数据并行副本上，每个 rank 只更新自己拥有的参数分片，通过 all-gather 同步完整参数，显著减少内存占用。
- **梯度裁剪**: 计算全局梯度范数（支持 L2 和无穷范数），并根据阈值缩放梯度，防止梯度爆炸。支持多张量并行操作以提高效率。
- **参数分组**: 根据权重衰减条件、学习率缩放条件和专家并行标志，将参数划分为不同组，每组可应用不同的优化器超参数。
- **多后端降级**: 优先使用 Transformer Engine 和 Apex 的融合优化器，若不可用则回退到原生 PyTorch 实现，确保代码在不同环境下的可移植性。

## Internal Relationships

- `optimizer/__init__.py` → `optimizer/distrib_optimizer.py`: __init__.py 导入 DistributedOptimizer 类并对外暴露。
- `optimizer/__init__.py` → `optimizer/optimizer.py`: __init__.py 导入 ChainedOptimizer、Float16OptimizerWithFloat16Params、FP32Optimizer 和 MegatronOptimizer 类。
- `optimizer/__init__.py` → `optimizer/grad_scaler.py`: __init__.py 导入 ConstantGradScaler 和 DynamicGradScaler 类。
- `optimizer/__init__.py` → `optimizer/optimizer_config.py`: __init__.py 导入 OptimizerConfig 类。
- `optimizer/distrib_optimizer.py` → `optimizer/optimizer.py`: DistributedOptimizer 继承 MixedPrecisionOptimizer，并复用其梯度同步和状态管理逻辑。
- `optimizer/distrib_optimizer.py` → `optimizer/grad_scaler.py`: DistributedOptimizer 使用 MegatronGradScaler 进行损失缩放。
- `optimizer/optimizer.py` → `optimizer/clip_grads.py`: optimizer.py 导入 clip_grad_by_total_norm_fp32、count_zeros_fp32 和 get_grad_norm_fp32 用于梯度裁剪和统计。
- `optimizer/optimizer.py` → `optimizer/grad_scaler.py`: optimizer.py 使用 MegatronGradScaler 管理混合精度训练中的损失缩放。
- `optimizer/optimizer.py` → `optimizer/optimizer_config.py`: optimizer.py 中的类接受 OptimizerConfig 对象作为配置参数。
