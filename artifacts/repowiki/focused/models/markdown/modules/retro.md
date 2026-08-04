# retro

> 实现基于 Megatron-Core 的 Retro 模型，支持检索增强的 Transformer 预训练。

该模块提供了 Retro 模型的完整实现，包括配置、模型结构、注意力机制和模块规格。Retro 模型通过检索相邻文本块来增强 Transformer 的预训练，使用 chunked cross-attention 机制。模块包含配置验证、解码器和编码器的自定义注意力实现、模型前向传播逻辑以及用于构建模块的规格定义。

## Files

### `config.py`

定义 RetroConfig 数据类，用于配置 Retro 模型的所有参数，并在初始化时进行验证。

- `RetroConfig` (class) - 继承自 TransformerConfig 的配置类，包含 Retro 特有的参数如 retro_project_dir、retro_block_size、retro_chunk_length 等，并在 __post_init__ 中验证 Transformer Engine 版本和预处理分割设置，预计算 retrieved length。

### `__init__.py`

导出 Retro 模块的公共接口。

- `RetroConfig` (class) - 从 config.py 导入并导出。
- `RetroModel` (class) - 从 model.py 导入并导出。
- `get_retro_decoder_block_spec` (function) - 从 decoder_spec.py 导入并导出。

### `base_attention.py`

定义 Retro 交叉注意力的基类，为编码器和解码器注意力提供公共参数。

- `BaseRetroCrossAttention` (class) - 继承自 MegatronModule，初始化 CrossAttention 实例，并保存 retro_num_neighbors、retro_chunk_length、retro_retrieved_length 参数。

### `decoder_attention.py`

实现 Retro 解码器的 chunked cross-attention 操作，包括自定义的 bias-dropout-add 和可选的编码器块。

- `RetroDecoderCrossAttention` (class) - 继承自 BaseRetroCrossAttention，在第一个解码器层中实例化编码器块，forward 方法处理邻居嵌入并执行 chunked cross-attention。
- `RetroDecoderBiasDropoutAdd` (class) - 实现解码器的 bias-dropout-add 操作，对每个邻居块分别应用。

### `decoder_spec.py`

定义 Retro 解码器层的模块规格，支持 Transformer Engine 和本地实现。

- `get_retro_decoder_layer_te_spec` (function) - 返回使用 Transformer Engine 组件的解码器层规格，包含自定义交叉注意力和 bias-dropout-add。
- `get_retro_decoder_layer_local_spec` (function) - 返回使用本地组件的解码器层规格。
- `get_retro_decoder_block_spec` (function) - 根据配置返回完整的解码器块规格，决定使用 TE 还是本地实现。

### `encoder_attention.py`

实现 Retro 编码器的交叉注意力操作，用于编码检索到的邻居块。

- `RetroEncoderCrossAttention` (class) - 继承自 BaseRetroCrossAttention，forward 方法对每个邻居块分别执行交叉注意力，返回注意力输出和残差。
- `RetroEncoderBiasDropoutAdd` (class) - 实现编码器的 bias-dropout-add 操作，对每个邻居块分别应用。
- `RetroEncoderLayerNorm` (class) - 实现编码器的层归一化，对每个邻居块分别应用。

### `encoder_spec.py`

定义 Retro 编码器层的模块规格，支持 Transformer Engine 和本地实现。

- `get_retro_encoder_layer_te_spec` (function) - 返回使用 Transformer Engine 组件的编码器层规格。
- `get_retro_encoder_layer_local_spec` (function) - 返回使用本地组件的编码器层规格。
- `get_retro_encoder_block_spec` (function) - 根据配置返回完整的编码器块规格。

### `model.py`

定义 RetroModel 类，继承自 GPTModel，处理上下文嵌入并传递给 Transformer 块。

- `RetroModel` (class) - 继承自 GPTModel，forward 方法接受上下文输入 ID 和位置 ID，嵌入后传递给 GPTModel 的 forward，并设置 non_homogeneous_layers 元数据。

### `utils.py`

提供 Retro 模块的辅助函数。

- `get_config_path` (function) - 返回项目目录中的配置文件路径。
- `get_gpt_data_dir` (function) - 返回项目目录中的 GPT 数据目录路径。
- `get_all_true_mask` (function) - 返回全真掩码，当前实现返回 None，因为 Flash/Fused Attention 兼容性仍在开发中。

## Key Concepts

- **Chunked Cross-Attention (CCA)**: Retro 模型的核心机制，将输入序列分成块，每个块与检索到的邻居块进行交叉注意力，增强上下文理解。
- **Retrieval-Augmented Pretraining**: 通过从外部数据库检索相关文本块来增强预训练，使模型能够利用外部知识。
- **Encoder-Decoder 交织**: Retro 的编码器嵌入在第一个解码器层中，编码器输入来自解码器自注意力的输出，实现编码器和解码器的计算交织。
- **ModuleSpec**: Megatron-Core 中用于定义模块结构的规格对象，支持 Transformer Engine 和本地实现的切换。

## Internal Relationships

- `config.py` → `base_attention.py`: base_attention.py 导入 RetroConfig 用于类型注解和参数访问。
- `decoder_attention.py` → `base_attention.py`: decoder_attention.py 继承 BaseRetroCrossAttention。
- `encoder_attention.py` → `base_attention.py`: encoder_attention.py 继承 BaseRetroCrossAttention。
- `decoder_spec.py` → `decoder_attention.py`: decoder_spec.py 导入 RetroDecoderCrossAttention 和 RetroDecoderBiasDropoutAdd 用于构建规格。
- `encoder_spec.py` → `encoder_attention.py`: encoder_spec.py 导入 RetroEncoderCrossAttention、RetroEncoderBiasDropoutAdd 和 RetroEncoderLayerNorm 用于构建规格。
- `decoder_spec.py` → `encoder_spec.py`: decoder_spec.py 调用 get_retro_encoder_block_spec 来获取编码器块规格，用于第一个解码器层。
- `model.py` → `config.py`: model.py 使用 RetroConfig 配置模型（通过 GPTModel 间接使用）。
- `__init__.py` → `config.py`: __init__.py 导出 RetroConfig。
- `__init__.py` → `decoder_spec.py`: __init__.py 导出 get_retro_decoder_block_spec。
- `__init__.py` → `model.py`: __init__.py 导出 RetroModel。
