# tensor_parallel

> 提供 GPU 优化的张量并行（Tensor Parallelism）训练组件，包括并行层、通信原语、随机状态管理和交叉熵损失计算。

该模块实现了 Megatron 风格的张量模型并行（TP）所需的核心组件。它提供了将线性层、嵌入层和损失函数按张量并行维度切分的实现，以及对应的通信原语（如 all-gather、reduce-scatter、all-reduce 等）。同时包含 RNG 状态跟踪器，确保在并行训练中随机数生成的可复现性。模块还提供了工具函数用于张量切分和词汇表分区。所有组件均针对 GPU 优化，并支持与序列并行（SP）和专家并行（EP）的交互。

## Files

### `__init__.py`

模块入口，导出所有公共 API。

- `__all__` (list) - 列出所有公开导出的符号，包括损失函数、层、映射、随机状态管理和工具函数。

### `cross_entropy.py`

实现词汇表并行交叉熵损失，将词汇表维度切分到多个 TP rank 上计算。

- `VocabParallelCrossEntropy` (class) - 静态方法集合，用于计算词汇表并行交叉熵的前向和反向。包含计算 logits 最大值、预测 logits、损失和梯度等步骤。
- `vocab_parallel_cross_entropy` (function) - 顶层函数，封装了 VocabParallelCrossEntropy 的完整前向和反向过程，返回损失和 softmax 输出。

### `data.py`

提供数据广播功能，将数据从 TP 组的 rank 0 广播到其他 rank。

- `broadcast_data` (function) - 接受键列表和数据字典，从 TP 组的源 rank 广播数据到所有成员，返回广播后的数据字典。
- `_build_key_size_numel_dictionaries` (function) - 在 rank 0 上构建每个键的尺寸和元素数，并通过广播同步到所有 rank。

### `layers.py`

实现张量并行层（ColumnParallelLinear、RowParallelLinear、VocabParallelEmbedding）以及参数属性管理。

- `ColumnParallelLinear` (class) - 列并行线性层，将权重矩阵按列切分，输入在每个 TP rank 上独立计算，输出通过 all-gather 或 reduce-scatter 组合。
- `RowParallelLinear` (class) - 行并行线性层，将权重矩阵按行切分，输入先通过 all-gather 或 reduce-scatter 分发，输出通过 all-reduce 汇总。
- `VocabParallelEmbedding` (class) - 词汇表并行嵌入层，将嵌入矩阵按词汇表维度切分，支持序列并行。
- `set_tensor_model_parallel_attributes` (function) - 为张量设置 TP 属性（是否并行、分区维度、步长）。
- `linear_with_grad_accumulation_and_async_allreduce` (function) - 融合梯度累积和异步 all-reduce 的线性层前向/反向实现，优化通信和计算重叠。

### `mappings.py`

提供张量并行通信原语，包括切分、收集、归约等操作。

- `copy_to_tensor_model_parallel_region` (function) - 将输入复制到 TP 区域，不做通信，仅标记。
- `gather_from_tensor_model_parallel_region` (function) - 从 TP 区域收集张量，沿最后一维拼接。
- `reduce_from_tensor_model_parallel_region` (function) - 对输入进行 all-reduce，汇总所有 TP rank 的结果。
- `scatter_to_tensor_model_parallel_region` (function) - 将输入沿最后一维切分并分发到各 TP rank。
- `reduce_scatter_to_sequence_parallel_region` (function) - 对输入进行 reduce-scatter，用于序列并行。
- `gather_from_sequence_parallel_region` (function) - 从序列并行区域收集张量。
- `all_to_all` (function) - 执行 all-to-all 通信，用于专家并行等场景。

### `random.py`

管理 CUDA RNG 状态，支持模型并行、专家并行和数据并行下的随机数可复现性。

- `CudaRNGStatesTracker` (class) - 跟踪多个 RNG 状态，支持添加、分叉和恢复状态。
- `model_parallel_cuda_manual_seed` (function) - 设置模型并行种子，为每个 TP rank 生成不同的 RNG 状态。
- `checkpoint` (function) - 实现激活检查点，支持在张量并行下正确保存和恢复 RNG 状态。
- `get_cuda_rng_tracker` (function) - 返回全局的 CudaRNGStatesTracker 实例。

### `utils.py`

提供张量切分、收集和词汇表分区等工具函数。

- `split_tensor_along_last_dim` (function) - 将张量沿最后一维切分为指定数量的块。
- `split_tensor_into_1d_equal_chunks` (function) - 将张量展平后按 TP 世界大小切分为等长 1D 块，返回当前 rank 的部分。
- `gather_split_1d_tensor` (function) - 将各 rank 的 1D 块收集并拼接为完整张量。
- `VocabUtility` (class) - 提供词汇表分区范围计算，根据全局词汇表大小和 TP 世界大小返回每个 rank 的词汇索引范围。

## Key Concepts

- **张量并行（Tensor Parallelism）**: 将模型参数（如权重矩阵）按行或列切分到多个 GPU，每个 GPU 只持有部分参数，通过通信原语（如 all-gather、all-reduce）在计算过程中同步结果。
- **序列并行（Sequence Parallelism）**: 与张量并行结合，将序列维度上的激活切分到不同 rank，减少激活内存占用，通过 reduce-scatter 和 all-gather 在层间通信。
- **词汇表并行（Vocab Parallel）**: 将词汇表维度切分到多个 TP rank，每个 rank 只计算部分词汇的 logits，通过 all-reduce 汇总损失和梯度。
- **RNG 状态跟踪**: 为了在并行训练中保证随机数可复现，每个 TP rank 维护独立的 RNG 状态，通过 CudaRNGStatesTracker 管理，并在激活检查点时保存和恢复。
- **通信原语**: 包括 all-gather、reduce-scatter、all-reduce、all-to-all 等，用于在 TP 组内交换张量数据，是并行层实现的基础。

## Internal Relationships

- `layers.py` → `mappings.py`: layers.py 导入 mappings.py 中的通信原语（如 copy_to_tensor_model_parallel_region、gather_from_tensor_model_parallel_region 等）来实现并行层的前向传播。
- `layers.py` → `random.py`: layers.py 使用 random.py 中的 get_cuda_rng_tracker 和 get_expert_parallel_rng_tracker_name 来管理并行层中的 dropout 等随机操作。
- `layers.py` → `utils.py`: layers.py 使用 utils.py 中的 VocabUtility 和 divide 函数来计算词汇表分区和维度划分。
- `cross_entropy.py` → `utils.py`: cross_entropy.py 使用 utils.py 中的 VocabUtility 来确定每个 TP rank 的词汇表索引范围。
- `mappings.py` → `utils.py`: mappings.py 使用 utils.py 中的 split_tensor_along_last_dim 来实现张量切分。
- `random.py` → `utils.py`: random.py 使用 utils.py 中的 split_tensor_into_1d_equal_chunks 和 gather_split_1d_tensor 来处理 RNG 状态的分发和收集。
- `data.py` → `parallel_state`: data.py 依赖 megatron.core.parallel_state 获取 TP 组和 rank 信息。
