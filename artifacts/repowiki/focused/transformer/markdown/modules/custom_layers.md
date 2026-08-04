# custom_layers

> 提供自定义层模块的兼容性转发，将已弃用的导入重定向到新的扩展模块。

该模块包含一个文件 transformer_engine.py，它仅用于向后兼容。它发出弃用警告，并重新导出 megatron.core.extensions.transformer_engine 中的所有符号，以便旧代码可以继续工作，同时引导用户迁移到新路径。

## Files

### `transformer_engine.py`

作为旧导入路径的兼容性层，转发到新的 transformer_engine 扩展模块。

## Key Concepts

- **弃用警告**: 模块在导入时发出 DeprecationWarning，提示用户该路径将在未来版本中移除。
- **符号重导出**: 使用 from ... import * 将所有公共 API 从新位置重新导出，保持旧导入路径的可用性。

## Internal Relationships

- `transformer_engine.py` → `megatron.core.extensions.transformer_engine`: transformer_engine.py 通过 import * 从 megatron.core.extensions.transformer_engine 导入所有公共符号，以实现无缝转发。
