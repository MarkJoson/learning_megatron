# ssm

> 提供 GPU 优化的状态空间模型（SSM）训练组件，包括 Mamba 层、混合层分配和 Triton 缓存管理。

该模块实现了基于 Mamba 架构的 Transformer 训练组件，包含 Mamba 堆栈、单层 Mamba 层、混合层分配策略（自动或覆盖模式）以及用于并行训练时 Triton 缓存管理的补丁。所有组件与 Megatron 核心的并行状态、检查点分片和模块构建系统集成。

## Files

### `ssm/mamba_block.py`

定义 Mamba 堆栈（MambaStack）和子模块规格，负责层分配和权重初始化。

- `_init_weights` (function) - 初始化模型权重，包括线性层、嵌入层和特定层（如 in_proj）的初始化，并支持 GPT-2 风格的残差缩放。
- `MambaStackSubmodules` (dataclass) - 定义 Mamba 堆栈的子模块规格，包括 mamba_layer、attention_layer 和 mlp_layer。
- `MambaStack` (class) - Mamba 堆栈类，根据配置和子模块规格构建层，支持混合层分配和权重初始化。

### `ssm/mamba_hybrid_layer_allocation.py`

提供混合层分配算法，决定哪些层是 Mamba、注意力或 MLP。

- `Symbols` (class) - 定义层类型符号：MAMBA='M'、ATTENTION='*'、MLP='-'。
- `_allocate_auto` (function) - 根据目标注意力比例和 MLP 比例自动分配层类型，注意力层均匀分布，MLP 层右对齐。
- `_allocate_override` (function) - 根据用户提供的覆盖模式字符串分配层类型，并验证长度和字符合法性。
- `allocate_layers` (function) - 主入口函数，自动分配层类型，如果提供覆盖模式则验证并应用。

### `ssm/mamba_layer.py`

实现单个 Mamba 层，包含归一化、混合器和偏置-丢弃-加法操作。

- `MambaLayerSubmodules` (dataclass) - 定义 Mamba 层的子模块规格：norm、mixer 和 mamba_bda。
- `MambaLayer` (class) - 单个 Mamba 层，前向传播执行归一化、混合器和偏置-丢弃-加法。

### `ssm/mamba_mixer.py`

实现 Mamba 混合器，包含输入/输出投影、因果卷积和选择性 SSM 操作。

- `ExtendedRMSNorm` (class) - 扩展的 RMSNorm，支持分片状态字典。
- `MambaMixerSubmodules` (dataclass) - 定义混合器的子模块规格：in_proj 和 out_proj。
- `MambaMixer` (class) - 核心混合器类，实现 Mamba 的卷积和 SSM 计算，支持多种配置参数。

### `ssm/triton_cache_manager.py`

提供 Triton 缓存管理器的补丁，解决多模型并行时的缓存冲突问题。

- `default_cache_dir` (function) - 返回默认的 Triton 缓存目录路径。
- `ParallelFileCacheManager` (class) - 继承 FileCacheManager，重写 put 方法，使用临时目录和原子替换避免并发写入问题。

## Key Concepts

- **Mamba 架构**: 一种状态空间模型，结合因果卷积和选择性 SSM，用于高效序列建模。
- **混合层分配**: 在堆栈中自动或手动分配 Mamba、注意力和 MLP 层，以平衡性能和计算资源。
- **Triton 缓存管理**: 通过补丁解决多进程并行时 Triton 缓存写入冲突，确保训练稳定性。

## Internal Relationships

- `ssm/mamba_block.py` → `ssm/mamba_hybrid_layer_allocation.py`: mamba_block.py 导入 allocate_layers 函数用于层分配。
- `ssm/mamba_block.py` → `ssm/mamba_layer.py`: mamba_block.py 使用 MambaLayer 作为默认的 mamba_layer 子模块。
- `ssm/mamba_layer.py` → `ssm/mamba_mixer.py`: mamba_layer.py 使用 MambaMixer 作为默认的 mixer 子模块。
- `ssm/mamba_mixer.py` → `ssm/triton_cache_manager.py`: mamba_mixer.py 依赖 Triton 缓存管理器的补丁来避免并行训练时的缓存问题。
