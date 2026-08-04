# models

# Megatron-Core Retro

> 基于 Megatron-Core 的 Retro 模型实现，支持检索增强的 Transformer 预训练。

该项目是 NVIDIA Megatron-Core 框架的一部分，实现了 Retro（Retrieval-Enhanced Transformer）模型。Retro 模型在标准 Transformer 架构上增加了检索增强的交叉注意力机制，通过从外部数据库中检索相关文本块来提升语言模型的性能。项目包含完整的模型配置、编码器/解码器注意力实现、数据预处理支持以及训练配置验证。

代码库还包含其他模型变体（如 T5、BERT、GPT、Mamba、多模态 LLaVA 和视觉模型），但 Retro 模块是核心，它依赖于 TransformerConfig 基类，并针对检索任务添加了特定参数（如邻居数量、块长度、编码器层数等）。项目结构清晰，按模型类型分目录组织，便于扩展和维护。

## Tech Stack

- **Python** 3.10+ (language)
- **PyTorch** 2.0+ (framework)
- **Megatron-Core** latest (library)

## Key Features

- 检索增强的交叉注意力（CCA）机制
- 支持自定义检索邻居数量和块长度
- 与 Transformer Engine 集成，但需禁用 flash attention
- 包含数据预处理验证和配置检查
- 模块化设计，支持多种模型架构（T5、BERT、GPT、Mamba、LLaVA）

## Getting Started

1. 安装 Python 3.10 及以上版本，并创建虚拟环境。
2. 安装依赖：pip install torch megatron-core transformers
3. 设置环境变量 NVTE_FLASH_ATTN=0 和 NVTE_FUSED_ATTN=0（如果使用 Transformer Engine >= 1.3）
4. 准备 Retro 预处理数据，按照 tools/retro/README.md 构建项目目录和邻居文件。

## Contents

- [Overview](index.md)
- [Architecture](architecture.md)
- **Modules**
  - [retro](modules/retro.md)
  - [common](modules/common.md)
  - [bert](modules/bert.md)
  - [vision](modules/vision.md)
  - [T5](modules/T5.md)
  - [multimodal](modules/multimodal.md)
  - [mamba](modules/mamba.md)
  - [gpt](modules/gpt.md)
- [Reading Guide](reading-guide.md)
