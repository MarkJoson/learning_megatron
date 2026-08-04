# datasets

# Megatron Retro Dataset Preprocessing

> 预处理 Retro 模型训练数据，构建块数据库、向量索引和检索邻居。

该项目是 NVIDIA Megatron 框架的一部分，专注于 Retro 模型的训练数据预处理。Retro 模型通过检索相似文本块来增强语言模型的预测能力。项目提供了一套完整的流水线，包括将原始文本分词并切分为块、生成 BERT 嵌入、构建向量索引（基于 Faiss）、以及为每个训练块查询最近邻。

代码库包含多个数据集类（如 GPT、BERT、T5、多模态）和混合数据集构建器，用于处理不同格式的输入数据。核心的 retro 子目录实现了预处理配置、索引构建与查询、以及数据集封装。项目还包含一个 C++ 辅助模块（helpers.cpp），通过 pybind11 提供高性能的底层操作。

整个流水线支持分阶段执行（如仅构建数据库、仅构建索引等），并支持对已有结果进行抽样验证，确保数据一致性。

## Tech Stack

- **Python** 3.10+ (language)
- **C++** C++11 (language)
- **Pybind11** latest (library)
- **Faiss** latest (library)
- **PyTorch** latest (library)
- **NumPy** latest (library)

## Key Features

- 支持多种数据集格式（GPT、BERT、T5、多模态）
- 分阶段预处理流水线：数据库构建、索引构建、邻居查询
- 基于 Faiss 的向量索引，支持训练和增量添加
- 可配置的块大小和文档块大小，便于内存管理
- 支持任务验证，抽样检查已有结果的正确性

## Getting Started

1. 安装 Python 3.10+ 和依赖库：pip install pybind11 faiss-cpu torch numpy
2. 编译 C++ 辅助模块：在项目根目录运行 make，生成 helpers_cpp*.so 文件
3. 确保 Megatron 核心库已安装或位于 PYTHONPATH 中

## Contents

- [Overview](index.md)
- [Architecture](architecture.md)
- **Modules**
  - [root](modules/root.md)
  - [retro](modules/retro.md)
- [Reading Guide](reading-guide.md)
