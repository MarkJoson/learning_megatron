# vision

> 实现 CLIP/SigLIP/InternViT 视觉编码器及多模态投影器，为 Retro 模型提供图像特征提取与维度对齐能力。

该模块包含三个文件：clip_vit_model.py 定义 CLIPViTModel 类，继承 VisionModule，实现基于 Transformer 的视觉 Transformer（ViT）编码器，支持不同子类型（clip、siglip、internvit），处理图像 patch 嵌入、class token（可选）和层归一化；multimodal_projector.py 定义 MultimodalProjector 类，将视觉编码器输出的特征投影到语言模型的隐藏维度，支持 mlp 和 affine 两种投影方式；vit_layer_specs.py 提供构建 ViT 层所需的 ModuleSpec，支持使用 Transformer Engine（TE）或本地 Megatron-Core 层，并配置注意力掩码和 MLP 子模块。三个文件共同构成视觉前端，为检索增强的 Transformer 预训练提供图像输入处理能力。

## Files

### `clip_vit_model.py`

定义 CLIPViTModel 类，实现视觉 Transformer 编码器，支持多种子类型和可配置的 patch 大小、图像尺寸、class token 等。

- `CLIPViTModel` (class) - 视觉 Transformer 模型，继承 VisionModule，初始化时根据 model_subtype 设置层归一化、卷积偏置和 padding，计算 patch 数量与序列长度，并构建 ln_pre 或 ln_post。
- `__init__` (method) - 构造函数，接收 transformer_config、transformer_layer_spec、ln_pre_impl、ln_post_impl、add_class_token、class_token_len、patch_dim、img_h、img_w、model_subtype 等参数，进行断言检查并初始化模型结构。

### `multimodal_projector.py`

定义 MultimodalProjector 类，将视觉编码器输出投影到语言模型隐藏维度，支持 mlp 和 affine 两种投影方式。

- `MultimodalProjector` (class) - 继承 MegatronModule，根据 projector_type 构建 MLP 或 affine 投影层，forward 方法执行投影并处理偏置和 viewless tensor。
- `forward` (method) - 接收 hidden_states，调用 encoder 得到输出和偏置，相加后通过 make_viewless_tensor 创建 viewless tensor 返回。

### `vit_layer_specs.py`

提供构建 ViT 层所需的 ModuleSpec，支持 Transformer Engine 和本地层两种实现，并定义 MLP 子模块规格。

- `get_vit_layer_with_transformer_engine_spec` (function) - 返回使用 Transformer Engine 模块的 ViT 层 ModuleSpec，包括 SelfAttention（无掩码）、TELayerNormColumnParallelLinear、TEDotProductAttention、TERowParallelLinear 和 MLP。
- `get_vit_layer_with_local_spec` (function) - 返回使用 Megatron-Core 本地层的 ViT 层 ModuleSpec，包括输入层归一化、SelfAttention（causal 掩码）、ColumnParallelLinear、DotProductAttention、RowParallelLinear 和 MLP。
- `_get_mlp_module_spec` (function) - 辅助函数，根据 use_te 参数返回使用 TE 或本地线性层的 MLP ModuleSpec。

## Key Concepts

- **VisionModule**: Megatron-Core 中视觉模块的基类，CLIPViTModel 继承自它，提供统一的配置和接口。
- **ModuleSpec**: 用于描述模块结构的规格对象，指定模块类、参数和子模块，便于灵活构建 Transformer 层。
- **Transformer Engine (TE)**: NVIDIA 的高性能 Transformer 库，提供 fp8 训练支持，vit_layer_specs.py 中提供 TE 版本的层规格。
- **class token**: 在视觉 Transformer 中，可选地在 patch 序列前添加的可学习 token，用于聚合全局信息，SigLIP 不支持。
- **viewless tensor**: 通过 make_viewless_tensor 创建的张量，避免在 pipeline 调度中因视图操作导致内存释放错误。

## Internal Relationships

- `clip_vit_model.py` → `vit_layer_specs.py`: CLIPViTModel 的 transformer_layer_spec 参数通常由 vit_layer_specs.py 中的函数生成，用于构建 TransformerBlock 的层规格。
- `multimodal_projector.py` → `clip_vit_model.py`: MultimodalProjector 通常接收 CLIPViTModel 的输出作为输入，将视觉特征投影到语言模型维度，但两者在代码层面无直接导入关系，通过外部调用组合。
