# root

> 提供高性能 MoE 模型训练库中 Transformer 核心组件的实现，包括注意力、MLP、层归一化、模块规范与构建工具。

该模块是 Megatron 风格 Transformer 架构的核心实现，包含注意力机制（自注意力、交叉注意力、多潜在注意力）、MLP、Transformer 层与块、配置类、模块构建工具以及 CUDA Graph 支持。它支持多种并行策略（张量并行、流水线并行、上下文并行）和优化技术（选择性激活重计算、FP8、CUDA Graph）。模块通过 ModuleSpec 和 build_module 实现灵活的子模块替换，便于定制不同架构。

## Files

### `__init__.py`

导出模块的公共接口，包括 MegatronModule、ModuleSpec、build_module、TransformerConfig 和 TransformerLayer。

- `MegatronModule` (class) - 所有模型的基础类，继承自 torch.nn.Module，提供分布式检查点支持。
- `ModuleSpec` (class) - 模块规范 dataclass，用于指定模块的路径或类以及初始化参数。
- `build_module` (function) - 根据 ModuleSpec 或类构建模块实例，支持动态导入和参数传递。
- `TransformerConfig` (class) - Transformer 配置类，包含所有模型架构和并行策略参数。
- `TransformerLayer` (class) - 单个 Transformer 层的实现，包含注意力、MLP 和层归一化。

### `attention.py`

定义注意力机制的抽象基类以及自注意力和交叉注意力的子模块配置。

- `Attention` (class) - 注意力层抽象类，包含 QKV 投影、核心注意力和输出投影的构建逻辑。
- `SelfAttentionSubmodules` (class) - 自注意力子模块配置，包括 linear_qkv、core_attention、linear_proj 等。
- `CrossAttentionSubmodules` (class) - 交叉注意力子模块配置，包括 linear_q、linear_kv 等。

### `cuda_graphs.py`

提供 CUDA Graph 支持，将模块包装为可捕获的 callable，并管理图的前向/后向状态。

- `CudaGraphCallable` (class) - 包装模块以支持 CUDA Graph，记录输入输出描述并重新插入非张量参数。
- `GraphStatus` (class) - 枚举类型，跟踪 CUDA Graph 是否准备好进行前向或后向传播。
- `GraphStatusFunc` (class) - 自定义 autograd Function，在图中插入节点以跟踪后向传播状态。
- `TensorDescription` (class) - 记录张量的形状、dtype 和设备，用于验证输入是否匹配捕获时的张量。

### `dot_product_attention.py`

实现标准的点积注意力机制，支持掩码、softmax 缩放和 dropout。

- `DotProductAttention` (class) - 点积注意力层，使用 FusedScaleMaskSoftmax 进行缩放掩码 softmax，支持选择性激活重计算。

### `enums.py`

定义模型类型、注意力类型和掩码类型的枚举。

- `ModelType` (class) - 枚举模型类型，如 encoder_or_decoder 和 encoder_and_decoder。
- `AttnType` (class) - 枚举注意力类型，如 self_attn 和 cross_attn。
- `AttnMaskType` (class) - 枚举注意力掩码类型，如 padding、causal、no_mask 等。

### `identity_op.py`

提供恒等操作模块和函数，用于作为默认子模块占位符。

- `IdentityOp` (class) - 恒等操作模块，forward 返回输入不变。
- `IdentityFuncOp` (class) - 恒等函数操作，forward 返回自身，用于需要返回函数的场景。

### `mlp.py`

实现 MLP 模块，支持门控线性单元、激活函数融合和专家并行。

- `MLP` (class) - MLP 层，包含两个线性层和激活函数，支持 bias 融合和门控激活。
- `MLPSubmodules` (class) - MLP 子模块配置，包括 linear_fc1 和 linear_fc2。

### `module.py`

定义所有模型的基础类 MegatronModule，提供分布式检查点状态字典和 FP8 支持。

- `MegatronModule` (class) - 继承自 torch.nn.Module，提供 sharded_state_dict 和 set_is_first_microbatch 等方法。
- `param_is_not_shared` (function) - 检查参数是否非共享。

### `multi_latent_attention.py`

实现多潜在注意力（MLA）机制，用于 DeepSeek 风格的模型，支持低秩 KV 压缩。

- `MultiLatentAttention` (class) - 继承自 Attention，实现 MLA 的前向传播，包括 Q/KV 下投影和上投影。
- `MLASelfAttentionSubmodules` (class) - MLA 自注意力子模块配置，包括 linear_q_proj、linear_kv_down_proj 等。

### `spec_utils.py`

提供模块规范（ModuleSpec）的定义和构建工具，支持动态导入和参数传递。

- `ModuleSpec` (class) - dataclass，定义模块的位置或类以及初始化参数。
- `build_module` (function) - 根据 spec 或类构建模块实例，处理函数类型和动态导入。
- `import_module` (function) - 从模块路径动态导入类。

### `torch_layer_norm.py`

提供 PyTorch LayerNorm 的别名，兼容旧代码。

- `WrappedTorchLayerNorm` (class) - 别名，指向 WrappedTorchNorm。

### `torch_norm.py`

提供条件包装器，根据配置选择 PyTorch 的 LayerNorm 或 RMSNorm。

- `WrappedTorchNorm` (class) - 根据 config.normalization 返回 LayerNorm 或 RMSNorm 实例。

### `transformer_block.py`

实现 Transformer 块，管理多个 Transformer 层的构建、前向传播和分布式检查点。

- `get_num_layers_to_build` (function) - 根据流水线并行配置计算当前阶段应构建的层数。
- `TransformerBlock` (class) - 包含多个 TransformerLayer，支持流水线并行和虚拟流水线。

### `transformer_config.py`

定义 TransformerConfig 和 MLATransformerConfig 配置类，包含所有模型架构和并行策略参数。

- `TransformerConfig` (class) - dataclass，继承 ModelParallelConfig，定义层数、隐藏大小、注意力头数、MoE 等参数。
- `MLATransformerConfig` (class) - 继承 TransformerConfig，添加 MLA 特定参数如 qk_head_dim、v_head_dim 等。

### `transformer_layer.py`

实现单个 Transformer 层，包括自注意力、交叉注意力、MLP 和层归一化，支持 CUDA Graph。

- `TransformerLayerSubmodules` (class) - 定义 Transformer 层子模块的配置，包括 layernorm、attention、mlp 等。
- `TransformerLayer` (class) - 单个 Transformer 层，继承 MegatronModule 和 BaseTransformerLayer。
- `BaseTransformerLayer` (class) - 抽象基类，用于标识 Transformer 层实现。

### `utils.py`

提供 Transformer 相关的工具函数，包括注意力掩码、激活函数和检查点张量包装。

- `attention_mask_func` (function) - 将注意力分数中掩码位置填充为 -10000.0。
- `get_default_causal_mask` (function) - 返回因果上三角掩码。
- `make_sharded_tensors_for_checkpoint` (function) - 将状态字典中的张量包装为 ShardedTensor 或 ShardedObject。

## Key Concepts

- **ModuleSpec**: 一种 dataclass，用于描述模块的类或路径以及初始化参数，支持灵活的子模块替换和动态导入。
- **并行策略**: 支持张量并行、流水线并行、上下文并行和专家并行，通过 parallel_state 管理。
- **选择性激活重计算**: 在注意力区域进行激活重计算以节省内存，通过 config.recompute_granularity 控制。
- **CUDA Graph**: 通过 CudaGraphCallable 将模块包装为可捕获的图，减少内核启动开销。
- **多潜在注意力 (MLA)**: 一种注意力机制，通过低秩投影压缩 KV 状态，减少 KV 缓存大小。
- **分布式检查点**: 通过 sharded_state_dict 将模型参数转换为 ShardedTensor，支持跨并行维度的分片保存和加载。

## Internal Relationships

- `__init__.py` → `module.py`: 导出 MegatronModule 类。
- `__init__.py` → `spec_utils.py`: 导出 ModuleSpec 和 build_module 函数。
- `__init__.py` → `transformer_config.py`: 导出 TransformerConfig 和 MLATransformerConfig。
- `__init__.py` → `transformer_layer.py`: 导出 TransformerLayer 和 TransformerLayerSubmodules。
- `attention.py` → `dot_product_attention.py`: Attention 类使用 build_module 构建 core_attention，通常指向 DotProductAttention。
- `attention.py` → `spec_utils.py`: 使用 build_module 构建子模块。
- `attention.py` → `transformer_config.py`: 使用 TransformerConfig 配置注意力参数。
- `attention.py` → `module.py`: 继承 MegatronModule。
- `cuda_graphs.py` → `module.py`: 使用 MegatronModule 作为基础。
- `dot_product_attention.py` → `transformer_config.py`: 使用 TransformerConfig 配置。
- `dot_product_attention.py` → `module.py`: 继承 MegatronModule。
- `mlp.py` → `spec_utils.py`: 使用 build_module 构建线性层。
- `mlp.py` → `transformer_config.py`: 使用 TransformerConfig 配置。
- `mlp.py` → `module.py`: 继承 MegatronModule。
- `multi_latent_attention.py` → `attention.py`: 继承 Attention 类。
- `multi_latent_attention.py` → `transformer_config.py`: 使用 MLATransformerConfig 配置。
- `transformer_block.py` → `transformer_layer.py`: 使用 TransformerLayer 构建块。
- `transformer_block.py` → `transformer_config.py`: 使用 TransformerConfig 配置。
- `transformer_block.py` → `module.py`: 继承 MegatronModule。
- `transformer_layer.py` → `attention.py`: 使用 Attention 类作为自注意力或交叉注意力。
- `transformer_layer.py` → `mlp.py`: 使用 MLP 类。
- `transformer_layer.py` → `spec_utils.py`: 使用 build_module 构建子模块。
- `transformer_layer.py` → `cuda_graphs.py`: 使用 CudaGraphManager 支持 CUDA Graph。
- `transformer_layer.py` → `identity_op.py`: 使用 IdentityOp 和 IdentityFuncOp 作为默认子模块。
- `transformer_layer.py` → `module.py`: 继承 MegatronModule。
- `torch_norm.py` → `transformer_config.py`: 使用 TransformerConfig 判断归一化类型。
- `utils.py` → `transformer_config.py`: 使用配置中的初始化方法。
