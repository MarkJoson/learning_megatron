# multimodal

> 实现 LLaVA 多模态模型，将视觉编码器与语言模型结合以支持图像-文本联合训练与推理。

该模块提供 LLaVA（Large Language and Vision Assistant）多模态模型的 Megatron-Core 实现。它包含模型主类 LLaVAModel，负责组合视觉 Transformer（CLIPViTModel）、多模态投影器（MultimodalProjector）和 GPT 语言模型，并处理图像 token 与文本 token 的融合、位置嵌入、pipeline parallel 分片等逻辑。同时提供语言模型解码器的两种规格（Transformer Engine 和本地实现），用于配置 Transformer 层的子模块。该模块处于开发阶段，可能缺少部分功能。

## Files

### `multimodal/__init__.py`

模块初始化文件，仅包含版权声明，无实际代码。

### `multimodal/llava_model.py`

定义 LLaVAModel 类，实现多模态模型的构建、前向传播、图像嵌入处理及与语言模型的交互。

- `LLaVAModel` (class) - 多模态模型主类，继承 MegatronModule，组合视觉编码器、投影器和 GPT 语言模型。构造函数接收语言/视觉 Transformer 配置、层规格、投影配置等参数，并初始化各子模块。
- `IGNORE_INDEX` (constant) - 标签中应被忽略的 ID，值为 -100。
- `DEFAULT_IMAGE_TOKEN_INDEX` (constant) - 默认图像 token 索引，值为 -200，实际值可能依赖 tokenizer。
- `IMAGE_TOKEN` (constant) - 图像 token 的字符串表示，值为 '<image>'。

### `multimodal/llava_spec.py`

提供 LLaVA 语言模型解码器的 Transformer 层规格（ModuleSpec），支持 Transformer Engine 和本地实现两种后端。

- `decoder_model_with_transformer_engine_default_spec` (function) - 返回使用 Transformer Engine 组件的解码器规格，包括自注意力（TEDotProductAttention）、MLP 等，支持 MoE 和 QK LayerNorm 配置。
- `decoder_model_with_local_default_spec` (function) - 返回使用本地 PyTorch 组件的解码器规格，包括 ColumnParallelLinear、DotProductAttention 等，同样支持 MoE 和 QK LayerNorm。

## Key Concepts

- **多模态融合**: 模型将图像通过视觉编码器和投影器转换为与文本 token 嵌入维度一致的向量，然后与文本 token 序列拼接，输入语言模型进行联合处理。
- **Pipeline Parallel 分片**: 通过 pre_process、post_process、add_encoder、add_decoder 参数控制编码器（视觉）和解码器（语言）在不同 pipeline stage 上的分布，支持大规模并行训练。
- **Transformer Engine 支持**: 模型可选用 Transformer Engine 的注意力、归一化等算子以提升性能，若未安装则回退到本地实现，但 Context Parallelism 需要 TE 支持。

## Internal Relationships

- `multimodal/llava_model.py` → `multimodal/llava_spec.py`: llava_model.py 中的 LLaVAModel 类会使用 llava_spec.py 提供的解码器规格（decoder_model_with_transformer_engine_default_spec 或 decoder_model_with_local_default_spec）来构建语言模型部分。
- `multimodal/llava_model.py` → `megatron.core.models.gpt.GPTModel`: LLaVAModel 内部使用 GPTModel 作为语言模型组件，处理文本 token 的嵌入和 Transformer 层。
- `multimodal/llava_model.py` → `megatron.core.models.vision.clip_vit_model.CLIPViTModel`: LLaVAModel 使用 CLIPViTModel 作为视觉编码器，提取图像特征。
- `multimodal/llava_model.py` → `megatron.core.models.vision.multimodal_projector.MultimodalProjector`: LLaVAModel 使用 MultimodalProjector 将视觉特征投影到语言模型的嵌入空间。
