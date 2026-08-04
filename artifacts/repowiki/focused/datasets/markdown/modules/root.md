# root

> 提供 Megatron Core 数据管道的核心实现，包括数据集构建、混合采样、索引映射和底层二进制数据访问。

该模块是 Megatron Core 数据预处理和加载的核心。它定义了从原始二进制数据（IndexedDataset）到高层数据集（GPT、BERT、T5、多模态）的完整层次结构，并支持多个数据集的混合（BlendedDataset）。模块包含配置类（BlendedMegatronDatasetConfig）、构建器（BlendedMegatronDatasetBuilder）、抽象基类（MegatronDataset）、具体数据集实现、C++ 加速辅助函数（helpers.cpp）以及 S3 支持。所有数据集均基于 torch.utils.data.Dataset 接口，支持分布式训练。

## Files

### `Makefile`

编译 C++ 辅助函数为 Python 扩展模块（helpers_cpp）。

- `default` (target) - 默认目标，生成 helpers_cpp 扩展模块。

### `bert_dataset.py`

实现 BERT 掩码词片数据集，支持下一句预测和动态掩码。

- `BERTMaskedWordPieceDatasetConfig` (class) - BERT 数据集配置，增加 classification_head 选项。
- `BERTMaskedWordPieceDataset` (class) - BERT 数据集，继承 MaskedWordPieceDataset，实现样本构建和掩码逻辑。

### `blended_dataset.py`

实现多个数据集的混合采样，根据权重生成样本索引。

- `BlendedDataset` (class) - 混合数据集，组合多个 MegatronDataset，按权重采样。
- `_build_indices` (method) - 构建数据集索引和样本索引，支持缓存。

### `blended_megatron_dataset_builder.py`

构建所有数据 split 的顶层入口，支持分布式和混合配置。

- `BlendedMegatronDatasetBuilder` (class) - 构建器类，根据配置构建 BlendedDataset 或 MegatronDataset。
- `build` (method) - 构建所有 split 的数据集，处理 None 和混合情况。

### `blended_megatron_dataset_config.py`

定义数据集构建的配置类，包括混合比例、split 矩阵等。

- `BlendedMegatronDatasetConfig` (class) - 配置类，包含随机种子、序列长度、混合参数等。

### `gpt_dataset.py`

实现 GPT 数据集，包括文档索引、样本索引和 shuffle 索引的构建。

- `GPTDatasetConfig` (class) - GPT 数据集配置，增加 reset_position_ids 等选项。
- `GPTDataset` (class) - GPT 数据集，继承 MegatronDataset，实现核心索引构建。

### `helpers.cpp`

提供 C++ 加速的索引构建函数，用于混合采样和样本索引生成。

- `build_exhaustive_blending_indices` (function) - 构建穷举混合索引，按精确数量采样。
- `build_blending_indices` (function) - 构建基于权重的混合索引。
- `build_sample_idx_int32` (function) - 构建样本索引（32位整数版本）。
- `build_sample_idx_int64` (function) - 构建样本索引（64位整数版本）。

### `helpers.py`

Python 包装器，根据数据大小选择 int32 或 int64 的 C++ 样本索引构建函数。

- `build_sample_idx` (function) - 根据文档大小和序列长度构建样本索引。

### `indexed_dataset.py`

实现底层二进制数据集（.bin/.idx）的读写和索引访问。

- `DType` (class) - 枚举数据类型，用于索引文件。
- `IndexedDataset` (class) - 底层数据集类，支持随机访问和文档/序列索引。
- `IndexedDatasetBuilder` (class) - 构建器，用于创建和合并 IndexedDataset。

### `masked_dataset.py`

实现掩码词片数据集的抽象基类，支持 N-gram 掩码和排列。

- `MaskedWordPieceDatasetConfig` (class) - 掩码数据集配置，包含掩码概率等参数。
- `MaskedWordPieceDataset` (class) - 抽象基类，实现掩码逻辑和样本构建。

### `megatron_dataset.py`

定义所有高层数据集的抽象基类，提供唯一标识和缓存机制。

- `MegatronDataset` (class) - 抽象基类，继承 torch.utils.data.Dataset，管理数据集元数据。

### `megatron_tokenizer.py`

定义 tokenizer 抽象基类，提供统一的 tokenize/detokenize 接口。

- `MegatronTokenizer` (class) - 抽象 tokenizer 类，包含 vocab 和特殊 token 属性。

### `multimodal_dataset.py`

实现多模态数据集的配置和 mock 数据集，支持图像和文本。

- `MultimodalDatasetConfig` (class) - 多模态配置，增加图像尺寸和预处理函数。
- `MockMultimodalDataset` (class) - Mock 多模态数据集，生成假图像和文本样本。

### `readme.md`

提供数据管道的文档，包括预处理和加载的类层次说明。

### `t5_dataset.py`

实现 T5 掩码词片数据集，支持编码器-解码器序列长度。

- `T5MaskedWordPieceDatasetConfig` (class) - T5 配置，增加 sequence_length_decoder。
- `T5MaskedWordPieceDataset` (class) - T5 数据集，继承 MaskedWordPieceDataset，实现 T5 特定逻辑。

### `utils.py`

提供通用工具函数，包括 Split 枚举、权重归一化、blend 解析和 C++ 编译。

- `Split` (class) - 枚举 train/valid/test split。
- `compile_helpers` (function) - 编译 C++ 辅助函数。
- `normalize` (function) - 归一化权重列表。
- `get_blend_from_list` (function) - 从列表解析混合配置。

### `utils_s3.py`

提供 S3 路径处理、下载和缓存功能，支持从 S3 加载数据。

- `S3Config` (class) - S3 配置，包括缓存路径和块大小。
- `is_s3_path` (function) - 判断路径是否为 S3 路径。
- `parse_s3_path` (function) - 解析 S3 路径为 bucket 和 key。
- `maybe_download_file` (function) - 下载 S3 文件到本地，支持分布式。

## Key Concepts

- **IndexedDataset**: 底层二进制数据集，包含 .bin 数据文件和 .idx 索引文件，支持高效随机访问。
- **MegatronDataset**: 高层数据集抽象，基于 IndexedDataset 构建，提供样本索引和唯一标识。
- **BlendedDataset**: 混合多个数据集，按权重采样，用于多分布训练。
- **BlendedMegatronDatasetBuilder**: 分布式构建器，根据配置构建所有 split 的数据集。
- **样本索引**: 将文档索引映射到具体样本的索引数组，由 C++ 函数高效生成。
- **混合权重**: 控制各数据集在混合中的采样比例，支持归一化和精确数量。
- **S3 支持**: 允许从 S3 加载数据文件，支持缓存和分布式下载。

## Internal Relationships

- `blended_megatron_dataset_builder.py` → `blended_dataset.py`: 构建器在需要混合时实例化 BlendedDataset。
- `blended_megatron_dataset_builder.py` → `megatron_dataset.py`: 构建器实例化 MegatronDataset 子类（如 GPTDataset）。
- `gpt_dataset.py` → `megatron_dataset.py`: GPTDataset 继承 MegatronDataset。
- `bert_dataset.py` → `masked_dataset.py`: BERTMaskedWordPieceDataset 继承 MaskedWordPieceDataset。
- `t5_dataset.py` → `masked_dataset.py`: T5MaskedWordPieceDataset 继承 MaskedWordPieceDataset。
- `masked_dataset.py` → `megatron_dataset.py`: MaskedWordPieceDataset 继承 MegatronDataset。
- `multimodal_dataset.py` → `gpt_dataset.py`: MockMultimodalDataset 继承 MockGPTDataset。
- `helpers.py` → `helpers.cpp`: helpers.py 导入 helpers.cpp 编译的扩展模块。
- `utils.py` → `helpers.cpp`: utils.py 的 compile_helpers 调用 make 编译 helpers.cpp。
- `indexed_dataset.py` → `utils_s3.py`: indexed_dataset.py 使用 utils_s3 处理 S3 路径和下载。
- `blended_megatron_dataset_config.py` → `utils.py`: 配置类使用 utils 中的 normalize 和 Split。
- `megatron_dataset.py` → `blended_megatron_dataset_config.py`: MegatronDataset 使用配置对象。
