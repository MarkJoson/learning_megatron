# Architecture

**Type:** pipeline

该代码库实现了一个用于Retro预训练的数据预处理流水线，包含数据库构建、索引构建和邻居查询等阶段。各阶段通过配置对象和文件系统解耦，支持独立执行和验证。

## Component Diagram

```mermaid
graph TD
  A[Config] --> B[DatabaseBuilder]
  B --> C[IndexBuilder]
  C --> D[QueryEngine]
  D --> E[RetroDataset]
  F[DatasetUtils] --> B
  F --> C
  F --> D
  G[ExternalLibs] --> C
```

## Components

### Config

定义Retro预处理的所有配置参数，包括GPT/Bert模型、索引类型、数据路径等。

Files: `retro/config/config.py`, `retro/config/bert_embedders.py`, `retro/config/gpt_chunk_datasets.py`, `retro/config/tokenizers.py`

### DatabaseBuilder

将原始GPT数据集转换为分块数据库，供后续索引和查询使用。

Files: `retro/db/build.py`, `retro/db/dataset.py`, `retro/db/utils.py`

### IndexBuilder

训练并构建向量索引，支持Faiss等后端，提供索引的保存和加载。

Files: `retro/index/build.py`, `retro/index/factory.py`, `retro/index/index.py`, `retro/index/indexes/faiss_base.py`, `retro/index/indexes/faiss_par_add.py`, `retro/index/utils.py`, `retro/index/validate.py`

### QueryEngine

使用构建好的索引查询预训练邻居，生成Retro数据集所需的邻居信息。

Files: `retro/query/query.py`, `retro/query/gpt_chunk_dataset.py`, `retro/query/multi_split_gpt_dataset.py`, `retro/query/retro_dataset.py`, `retro/query/utils.py`

### DatasetUtils

提供通用的数据集处理工具，包括GPT、Bert、多模态等数据集的加载和转换。

Files: `gpt_dataset.py`, `bert_dataset.py`, `t5_dataset.py`, `multimodal_dataset.py`, `blended_dataset.py`, `masked_dataset.py`, `megatron_dataset.py`, `indexed_dataset.py`, `helpers.py`, `utils.py`, `utils_s3.py`

### ExternalLibs

封装外部依赖（如Faiss）的导入和初始化。

Files: `retro/external_libs.py`

## Sequence Diagram

```mermaid
sequenceDiagram
  participant U as User
  participant C as Config
  participant DB as DatabaseBuilder
  participant IB as IndexBuilder
  participant Q as QueryEngine
  U->>C: 提供配置
  C->>DB: 传递配置
  DB->>DB: 构建分块数据库
  DB->>IB: 提供数据库
  IB->>IB: 训练并添加索引
  IB->>Q: 提供索引
  Q->>Q: 查询邻居
  Q->>U: 输出邻居数据
```

## Data Flow

原始GPT数据首先通过DatabaseBuilder转换为分块数据库，然后IndexBuilder使用这些分块训练并构建向量索引，最后QueryEngine利用索引查询每个训练样本的邻居，生成Retro预训练所需的邻居数据集。
