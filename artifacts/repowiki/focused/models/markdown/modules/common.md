# common

> 提供 Megatron-Core 中语言模型和视觉模型共用的基础模块，包括嵌入层、旋转位置编码和模型基类。

该模块包含三个子模块：embeddings 提供词嵌入和多种旋转位置编码（RoPE、YaRN）的实现；language_module 提供语言模型基类，包含损失计算和嵌入/输出层共享逻辑；vision_module 是视觉模型基类的占位实现。这些模块被上层 GPT、BERT、Retro 等模型复用，支持张量并行、序列并行和上下文并行。

## Files

### `common/embeddings/__init__.py`

导出 embeddings 子模块中的公共接口，包括 RoPE 应用函数和旋转嵌入类。

- `apply_rotary_pos_emb` (function) - 应用旋转位置编码到输入张量，支持多种后端（fused、flash-attn）。
- `RotaryEmbedding` (class) - 标准旋转位置编码模块，生成频率并计算 cos/sin 缓存。
- `YarnRotaryEmbedding` (class) - YaRN 变体旋转位置编码，支持长度外推和缩放。
- `_yarn_get_mscale` (function) - 计算 YaRN 中使用的 mscale 缩放因子。

### `common/embeddings/language_model_embedding.py`

实现语言模型的嵌入层，包括词嵌入、位置嵌入和 token 类型嵌入，支持序列并行和参数共享。

- `LanguageModelEmbedding` (class) - 语言模型嵌入模块，组合词嵌入（VocabParallelEmbedding）、可选位置嵌入和 token 类型嵌入，并应用 dropout。
- `forward` (method) - 前向传播，输入 token ids、位置 ids 和可选 token 类型 ids，返回嵌入向量。
- `zero_parameters` (method) - 将所有嵌入参数置零并标记为共享，用于权重共享初始化。

### `common/embeddings/rope_utils.py`

提供旋转位置编码的底层工具函数，包括频率处理、张量旋转和上下文并行下的位置嵌入切分。

- `get_pos_emb_on_this_cp_rank` (function) - 在上下文并行下，从完整位置嵌入中提取当前 rank 对应的部分。
- `_rotate_half` (function) - 将输入张量的后半部分取反并拼接，实现 RoPE 的符号变换。
- `_apply_rotary_pos_emb_bshd` (function) - 对 [batch, seq, head, dim] 形状的张量应用 RoPE，支持 MLA 和 mscale。
- `_apply_rotary_pos_emb_thd` (function) - 对 [total_tokens, head, dim] 形状的张量应用 RoPE，用于 packed sequence。
- `apply_rotary_pos_emb` (function) - 统一入口，根据输入形状选择 bshd 或 thd 实现，并处理上下文并行。

### `common/embeddings/rotary_pos_embedding.py`

实现标准旋转位置编码模块，支持线性插值、Llama 3.1 缩放和缓存。

- `RotaryEmbedding` (class) - 标准 RoPE 模块，计算逆频率并生成 cos/sin 缓存，支持 seq_len_interpolation_factor 和 rope_scaling。
- `_apply_scaling` (method) - 应用 Llama 3.1 的 RoPE 缩放策略，调整低频和高频分量的频率。
- `forward` (method) - 根据最大序列长度和偏移生成旋转位置编码张量，带缓存。

### `common/embeddings/yarn_rotary_pos_embedding.py`

实现 YaRN（Yet another RoPE extensioN）旋转位置编码，用于扩展上下文长度。

- `YarnRotaryEmbedding` (class) - 继承 RotaryEmbedding，使用额外的频率插值和 mscale 缩放，支持 beta_fast/beta_slow 参数。
- `forward` (method) - 生成 YaRN 风格的旋转位置编码，结合原始频率和插值频率。

### `common/language_module/language_module.py`

提供语言模型基类，封装损失计算和嵌入/输出层权重共享逻辑。

- `LanguageModule` (class) - 继承 MegatronModule，提供 compute_language_model_loss 和 setup_embeddings_and_output_layer 方法。
- `compute_language_model_loss` (method) - 计算交叉熵损失，支持融合版本，返回 [batch, seq] 形状的损失。
- `setup_embeddings_and_output_layer` (method) - 设置嵌入层和输出层的参数共享属性，处理流水线并行下的权重同步。

### `common/vision_module/vision_module.py`

视觉模型基类占位，未来扩展用于 CLIP、ViT 等模型。

- `VisionModule` (class) - 继承 MegatronModule，目前为空实现，预留公共辅助函数。

## Key Concepts

- **旋转位置编码 (RoPE)**: 通过旋转矩阵将位置信息注入注意力计算，支持多种变体（标准、YaRN）和多种实现（fused、flash-attn）。
- **上下文并行 (Context Parallel)**: 将序列切分到多个 GPU，位置嵌入需要按 rank 切分，rope_utils 提供相应函数。
- **权重共享**: 嵌入层和输出层共享权重，在流水线并行下通过 all-reduce 同步，减少参数量。
- **序列并行 (Sequence Parallel)**: 嵌入层支持 reduce-scatter 操作，减少激活内存，与张量并行结合。

## Internal Relationships

- `common/embeddings/__init__.py` → `common/embeddings/rope_utils.py`: 导入 apply_rotary_pos_emb 函数。
- `common/embeddings/__init__.py` → `common/embeddings/rotary_pos_embedding.py`: 导入 RotaryEmbedding 类。
- `common/embeddings/__init__.py` → `common/embeddings/yarn_rotary_pos_embedding.py`: 导入 YarnRotaryEmbedding 类和 _yarn_get_mscale 函数。
- `common/embeddings/rotary_pos_embedding.py` → `common/embeddings/rope_utils.py`: 导入 _apply_rotary_pos_emb_bshd 等函数用于前向计算。
- `common/embeddings/yarn_rotary_pos_embedding.py` → `common/embeddings/rope_utils.py`: 导入 get_pos_emb_on_this_cp_rank 用于上下文并行。
- `common/embeddings/yarn_rotary_pos_embedding.py` → `common/embeddings/rotary_pos_embedding.py`: 继承 RotaryEmbedding 基类。
- `common/language_module/language_module.py` → `common/embeddings/language_model_embedding.py`: 在 setup_embeddings_and_output_layer 中访问 self.embedding.word_embeddings，依赖嵌入层结构。
