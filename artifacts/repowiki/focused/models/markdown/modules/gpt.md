# gpt

> 提供基于 Megatron-Core 的 GPT 模型定义和 Transformer 层规格，支持检索增强的预训练。

该模块包含 GPT 模型的核心实现和层规格配置。gpt_model.py 定义了 GPTModel 类，继承自 LanguageModule，负责构建完整的 GPT 语言模型，包括嵌入层、Transformer 块和输出层，支持流水线并行、张量并行、序列并行等特性。gpt_layer_specs.py 提供了构建 Transformer 层规格的函数，支持 Transformer Engine (TE) 和 MoE 等高级特性。__init__.py 仅导出 GPTModel 供外部使用。

## Files

### `gpt/__init__.py`

模块入口，导出 GPTModel 类。

- `GPTModel` (class) - 从 gpt_model 模块导入并重新导出，作为模块的公共接口。

### `gpt/gpt_layer_specs.py`

定义 GPT 模型的 Transformer 层规格（ModuleSpec），支持 TE、MoE、MLA 等配置。

- `get_gpt_layer_with_transformer_engine_spec` (function) - 返回使用 Transformer Engine 模块的 TransformerLayer 规格，支持 MoE、qk_layernorm、multi_latent_attention 和 fp8 选项。
- `_get_mlp_module_spec` (function) - 内部函数，根据是否使用 TE、MoE 等参数返回 MLP 或 MoELayer 的模块规格。
- `get_gpt_layer_local_spec` (function) - 返回使用本地（非 TE）模块的 TransformerLayer 规格，用于无 TE 环境。

### `gpt/gpt_model.py`

定义 GPTModel 类，实现 GPT 语言模型的完整前向传播和状态管理。

- `GPTModel` (class) - 继承 LanguageModule，构造函数接收 TransformerConfig 和层规格，构建嵌入层、TransformerBlock 和输出层，支持多种位置编码和并行策略。
- `forward` (method) - 执行前向传播，处理输入 token 和位置信息，返回 logits 或损失。
- `set_input_tensor` (method) - 设置输入张量，用于流水线并行。
- `embedding` (property) - 返回嵌入层（LanguageModelEmbedding）。
- `rotary_pos_emb` (property) - 返回旋转位置编码（RotaryEmbedding）实例。

## Key Concepts

- **ModuleSpec**: Megatron-Core 中用于描述 Transformer 层结构的规格对象，指定模块类、子模块和参数。
- **TransformerEngine (TE)**: NVIDIA 的 Transformer 引擎库，提供优化的层实现，支持 fp8 训练。gpt_layer_specs 中通过条件导入支持 TE。
- **MoE (Mixture of Experts)**: 专家混合层，通过多个专家网络提升模型容量，gpt_layer_specs 支持配置 MoE 层。
- **Multi-Latent Attention (MLA)**: 一种注意力变体，通过潜在向量压缩 KV 缓存，gpt_layer_specs 支持 MLA 规格。
- **Pipeline Parallelism**: 通过 pre_process 和 post_process 参数控制模型分片，GPTModel 支持流水线并行。

## Internal Relationships

- `gpt/__init__.py` → `gpt/gpt_model.py`: 导入 GPTModel 类，作为模块的公共导出。
- `gpt/gpt_model.py` → `gpt/gpt_layer_specs.py`: GPTModel 构造函数接收 transformer_layer_spec 参数，该参数通常由 gpt_layer_specs 中的函数生成。
