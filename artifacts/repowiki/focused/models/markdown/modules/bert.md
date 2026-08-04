# bert

> 实现 BERT 模型的 Transformer 层、语言模型头和池化层，支持检索增强预训练中的编码器部分。

该模块基于 Megatron-Core 提供 BERT 模型的核心组件，包括层规格定义（支持 Transformer Engine 和本地实现）、掩码语言模型头、完整的 BERT 模型类以及用于分类任务的池化层。这些组件组合起来可用于构建 BERT 编码器，用于检索增强的 Transformer 预训练（如 Retro 模型）中的上下文编码。

## Files

### `bert_layer_specs.py`

定义 BERT Transformer 层的模块规格（ModuleSpec），支持 Transformer Engine 和本地实现。

- `get_bert_layer_with_transformer_engine_spec` (function) - 返回使用 Transformer Engine 模块的 BERT 层规格，用于 fp8 训练。
- `bert_layer_local_spec` (variable) - 使用 Megatron-Core 本地模块的 BERT 层规格，不依赖 Transformer Engine。
- `__getattr__` (function) - 提供对旧属性名 bert_layer_with_transformer_engine_spec 的向后兼容访问，并发出弃用警告。

### `bert_lm_head.py`

实现 BERT 的掩码语言模型头，用于预测被掩码的 token。

- `BertLMHead` (class) - 包含一个线性层、GELU 激活和层归一化，将隐藏状态映射到词汇表大小的 logits。
- `forward` (method) - 执行 dense -> gelu -> layer_norm 的前向传播。

### `bert_model.py`

定义完整的 BERT 模型类，整合嵌入、Transformer 层、语言模型头和池化层，支持流水线并行和配置日志。

- `BertModel` (class) - 继承 LanguageModule，构建 BERT 编码器，支持 pre_process/post_process、位置嵌入类型、二进制头等选项。
- `get_te_version` (function) - 向后兼容函数，返回 Transformer Engine 版本。

### `pooler.py`

实现池化层，用于从序列中提取特定 token（如 [CLS]）的表示并应用线性变换和 tanh。

- `Pooler` (class) - 对指定序列索引的隐藏状态进行池化，支持序列并行。
- `forward` (method) - 从序列维度收集数据，提取指定 token 的隐藏状态，经过线性层和 tanh 激活。

## Key Concepts

- **ModuleSpec**: Megatron-Core 中用于定义模块结构和子模块的规格对象，允许灵活替换实现（如 TE 或本地）。
- **Transformer Engine (TE)**: NVIDIA 的库，提供优化的 Transformer 模块，支持 fp8 训练，通过 get_bert_layer_with_transformer_engine_spec 启用。
- **流水线并行 (Pipeline Parallelism)**: 通过 pre_process 和 post_process 参数控制模型的分段，支持将 BERT 模型拆分到多个流水线阶段。
- **序列并行 (Sequence Parallelism)**: 在序列维度上并行化计算，池化层和语言模型头需要处理序列并行的情况。
- **位置嵌入类型**: 支持 learned_absolute 和 rope（旋转位置编码），后者用于长序列外推。

## Internal Relationships

- `bert_model.py` → `bert_layer_specs.py`: bert_model.py 导入 bert_layer_local_spec 作为默认的 Transformer 层规格。
- `bert_model.py` → `bert_lm_head.py`: bert_model.py 使用 BertLMHead 作为语言模型头（当 post_process 为 True 时）。
- `bert_model.py` → `pooler.py`: bert_model.py 使用 Pooler 类实现二进制分类头（当 add_binary_head 为 True 时）。
- `bert_lm_head.py` → `bert_layer_specs.py`: bert_lm_head.py 使用与层规格相同的 LNImpl 选择逻辑（FusedLayerNorm 或 Torch Norm）。
