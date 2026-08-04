# Reading Guide

本代码库是 Megatron-Core，一个用于 GPU 优化的 Transformer 训练与推理的分布式框架。建议从配置与入口文件开始，理解模型与并行策略的初始化方式；随后深入核心的分布式检查点与张量并行模块，掌握数据流与状态管理；最后通过 Retro 数据集与索引相关代码，了解大规模检索增强训练的数据管道。阅读时重点关注类之间的依赖关系、装饰器的作用以及状态字典的映射逻辑。

## Step 1: 理解模型配置与并行基础 (~15 min)

**Files:** `transformer/transformer_config.py`, `model_parallel_config.py`

阅读 TransformerConfig 类，了解模型超参数（如层数、隐藏维度、注意力头数）如何定义，以及如何与并行配置（如 tensor_model_parallel_size、pipeline_model_parallel_size）交互。在 model_parallel_config.py 中，查看 ModelParallelConfig 如何被继承和扩展，注意默认值、校验逻辑以及如何通过环境变量或命令行覆盖。这是理解后续所有并行组件的前提。

## Step 2: 掌握张量并行核心工具 (~10 min)

**Files:** `tensor_parallel/utils.py`

该文件提供了张量并行中的常用工具函数，例如分片尺寸计算、通信组获取、随机状态同步等。重点看如何根据 tensor_model_parallel_size 计算每个分片的维度，以及如何通过 get_tensor_model_parallel_group() 获取通信组。这些工具被后续的并行层和检查点逻辑广泛调用。

## Step 3: 深入分布式检查点映射机制 (~20 min)

**Files:** `dist_checkpointing/mapping.py`, `dist_checkpointing/core.py`

mapping.py 定义了检查点中张量分片与合并的映射类（如 ShardedTensor、ReplicatedTensor），以及如何将本地分片映射到全局状态字典。core.py 是检查点保存/加载的入口，包含 save 和 load 函数。阅读时注意 StateDict 的层级结构、分片元数据（如 axis、offset）如何被记录，以及如何通过 mapping 实现跨并行策略的转换。

## Step 4: 解析检查点工具与策略 (~15 min)

**Files:** `dist_checkpointing/utils.py`, `dist_checkpointing/strategies/base.py`

utils.py 包含检查点相关的辅助函数，如状态字典的扁平化、分片键的生成、以及并行上下文管理。strategies/base.py 定义了保存/加载策略的抽象基类，以及如何将映射应用到实际存储。重点看如何将 mapping 中的分片信息转换为具体的文件读写操作，以及如何处理不同并行配置下的兼容性。

## Step 5: 理解 Transformer 模块封装 (~10 min)

**Files:** `transformer/module.py`

该文件定义了 Megatron 的 TransformerModule 基类，它集成了张量并行、流水线并行和检查点功能。阅读时关注如何通过 sharded_state_dict() 方法暴露模型参数的分片视图，以及如何与 dist_checkpointing 的 mapping 交互。这是连接模型定义与分布式状态管理的桥梁。

## Step 6: 探索 Retro 数据集与数据库工具 (~15 min)

**Files:** `datasets/retro/db/dataset.py`, `datasets/retro/db/utils.py`

dataset.py 定义了 Retro 数据库的样本结构，包括文本、邻接信息等。utils.py 提供了数据库的构建、加载和查询工具。阅读时注意数据如何被分块、索引如何关联，以及这些工具如何为后续的索引构建和查询提供基础。

## Step 7: 理解 Retro 索引构建流程 (~20 min)

**Files:** `datasets/retro/index/build.py`, `datasets/retro/index/factory.py`, `datasets/retro/index/utils.py`

build.py 是索引构建的主流程，包含数据采样、嵌入计算、索引训练和添加等步骤。factory.py 根据配置创建不同类型的索引。utils.py 提供索引构建的辅助函数。重点看索引构建如何与分布式训练并行，以及如何通过 Faiss 等库实现高效检索。

## Step 8: 深入 Faiss 索引实现 (~15 min)

**Files:** `datasets/retro/index/indexes/faiss_base.py`, `datasets/retro/index/indexes/faiss_par_add.py`, `datasets/retro/index/indexes/__init__.py`

faiss_base.py 定义了 Faiss 索引的基类，封装了训练、添加和搜索操作。faiss_par_add.py 实现了并行添加索引的优化，利用多线程或分布式资源。__init__.py 导出索引类型。阅读时关注如何通过索引工厂创建具体实例，以及并行添加如何与数据分片结合。

## Step 9: 了解 Retro 查询与 GPT 数据集 (~10 min)

**Files:** `datasets/retro/query/utils.py`, `datasets/retro/query/gpt_chunk_dataset.py`

query/utils.py 提供查询相关的工具，如将查询文本转换为索引检索的输入格式。gpt_chunk_dataset.py 定义了用于 GPT 训练的块级数据集，它利用检索到的邻居信息增强训练样本。阅读时注意数据集的迭代逻辑、如何与索引交互，以及如何将检索结果整合到训练流程中。

## Step 10: 综合回顾与全局工具 (~15 min)

**Files:** `utils.py`, `dist_checkpointing/dict_utils.py`

utils.py 是全局工具模块，包含各种辅助函数（如日志、参数解析、模型初始化）。dict_utils.py 提供了嵌套字典的合并、提取和映射操作，是检查点状态字典处理的核心。阅读时重点关注这些工具如何被上述模块复用，以及它们如何简化分布式环境下的复杂操作。

## Tips

- 阅读时先画一个模块依赖图，明确每个文件被谁引用，避免迷失在细节中。
- 重点关注装饰器（如 @torch.no_grad）和上下文管理器（如 get_tensor_model_parallel_group），它们决定了并行行为。
- 对于检查点相关代码，多对比保存和加载的对称性，理解状态字典的键如何映射到模型参数。
- Retro 部分涉及大量数据流，建议先运行一个小型示例，观察索引构建和查询的日志输出。
- 不要忽略 __init__.py 文件，它们往往定义了模块的公共接口，有助于快速了解模块功能。
