# mamba

> 实现基于 Mamba 架构的检索增强 Transformer 模型，支持混合注意力与 MLP 层。

该模块定义了 Mamba 模型的规格和模型类，基于 Megatron-Core 的 SSM 组件构建。它通过 ModuleSpec 配置 Mamba 层、注意力层和 MLP 层的具体实现，并提供了 MambaModel 类用于构建完整的语言模型，支持流水线并行、张量并行以及混合层模式。

## Files

### `mamba/__init__.py`

导出 MambaModel 类，作为模块的公共接口。

- `MambaModel` (class) - 从 .mamba_model 导入，供外部使用。

### `mamba/mamba_layer_specs.py`

定义 Mamba 模型各层（Mamba、注意力、MLP）的 ModuleSpec 配置。

- `mamba_stack_spec` (variable) - ModuleSpec 实例，指定 MambaStack 及其子模块（Mamba 层、注意力层、MLP 层）的具体实现，使用 Transformer Engine 的线性层和注意力。

### `mamba/mamba_model.py`

定义 MambaModel 类，构建完整的 Mamba 语言模型。

- `MambaModel` (class) - 继承 LanguageModule，初始化嵌入层、Mamba 堆栈和输出层，支持混合注意力/MLP 比例、位置嵌入类型等配置。

## Key Concepts

- **ModuleSpec**: Megatron-Core 中用于声明式配置模块结构的规范，指定模块类和子模块，便于灵活替换实现。
- **MambaStack**: 由多个 Mamba 层、注意力层和 MLP 层组成的堆栈，支持混合架构。
- **混合层模式**: 通过 hybrid_attention_ratio 和 hybrid_mlp_ratio 控制注意力层和 MLP 层在总层数中的比例，实现混合模型。

## Internal Relationships

- `mamba/__init__.py` → `mamba/mamba_model.py`: 导入 MambaModel 类以提供模块入口。
- `mamba/mamba_model.py` → `mamba/mamba_layer_specs.py`: MambaModel 构造函数接收 mamba_stack_spec 参数，该参数通常由 mamba_layer_specs 提供，用于构建模型堆栈。
