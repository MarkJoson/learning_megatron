# export

> 提供将 Megatron Core 模型导出并构建为 TensorRT-LLM 引擎的组件与工具。

该模块是 Megatron Core 的导出子模块，负责将训练好的 Transformer 模型（支持 GPT、LLaMA、Falcon 等架构）转换为 TensorRT-LLM 可用的格式，并构建推理引擎。它定义了模型类型、数据类型、导出配置等基础枚举和数据结构，提供了层名称映射、权重转换（支持单设备和分布式）以及引擎构建的完整流程。核心入口是 TRTLLMHelper 类，它协调配置、权重转换和引擎构建。

## Files

### `export/__init__.py`

模块初始化文件，仅包含版权声明。

### `export/data_type.py`

定义支持的数据类型枚举。

- `DataType` (enum) - 枚举，包含 bfloat16、float16、float32 三种数据类型。

### `export/export_config.py`

定义导出配置的数据类。

- `ExportConfig` (class) - 数据类，包含推理时的张量并行大小、流水线并行大小、是否使用并行嵌入和嵌入共享等配置。

### `export/model_type.py`

定义支持的模型类型枚举。

- `ModelType` (enum) - 枚举，包含 gpt、gptnext、llama、falcon、starcoder、mixtral、gemma 等模型类型。

### `export/trtllm/__init__.py`

TRTLLM 子模块初始化文件。

### `export/trtllm/engine_builder/__init__.py`

engine_builder 子模块初始化文件。

### `export/trtllm/engine_builder/trtllm_engine_builder.py`

提供 TRTLLM 引擎构建器，负责调用 TensorRT-LLM 构建引擎并保存。

- `TRTLLMEngineBuilder` (class) - 静态工具类，包含 build_and_save_engine 方法，用于构建并保存 TRTLLM 引擎。
- `build_and_save_engine` (method) - 静态方法，接收引擎目录、模型权重、模型配置等参数，配置插件和构建选项，调用 TensorRT-LLM 构建引擎并保存。

### `export/trtllm/model_to_trllm_mapping/__init__.py`

模型映射子模块初始化文件。

### `export/trtllm/model_to_trllm_mapping/default_conversion_dict.py`

定义默认的 Megatron Core 层名称到 TRTLLM 层名称的映射字典。

- `DEFAULT_CONVERSION_DICT` (dict) - 字典，将常见的 mcore 层名称（如 embedding.word_embeddings.weight）映射到 TRTLLMLayers 枚举值。

### `export/trtllm/trt_model_config.py`

提供模型类型到 TensorRT-LLM 配置类的映射。

- `TRT_MODEL_CONFIG` (dict) - 字典，将 ModelType 枚举映射到对应的 TensorRT-LLM 配置类（如 GPTConfig、LLaMAConfig 等）。

### `export/trtllm/trt_model_type.py`

提供模型类型到 TensorRT-LLM 模型类型字符串的映射。

- `TRT_MODEL_TYPE_STRING` (dict) - 字典，将 ModelType 枚举映射到 TensorRT-LLM 模型类型字符串（如 'GPTForCausalLM'）。

### `export/trtllm/trtllm_helper.py`

提供 TRTLLMHelper 类，作为导出和构建 TRTLLM 模型的主要入口。

- `TRTLLMHelper` (class) - 协调配置、权重转换和引擎构建，提供 get_trtllm_pretrained_config_and_model_weights 和 build_and_save_engine 等公共方法。

### `export/trtllm/trtllm_layers.py`

定义 TRTLLM 层名称枚举和辅助函数，用于层名称映射和重命名。

- `TRTLLMLayers` (enum) - 枚举，定义 TRTLLM 中使用的层名称（如 transformer.position_embedding.weight）。
- `return_layer_name_and_number` (staticmethod) - 从输入层名称中提取层编号并返回去除编号的层名称。
- `rename_input_layer_names_to_trtllm_layer_names` (staticmethod) - 根据转换字典将模型状态字典中的层名称重命名为 TRTLLM 层名称。

### `export/trtllm/trtllm_weights_converter/__init__.py`

权重转换子模块初始化文件。

### `export/trtllm/trtllm_weights_converter/distributed_trtllm_model_weights_converter.py`

提供分布式（GPU）权重转换器，用于将已分片的模型权重转换为 TRTLLM 格式。

- `DistributedTRTLLMModelWeightsConverter` (class) - 在 GPU 上转换模型权重，假设模型已按目标并行配置分片，处理张量并行和流水线并行。
- `_add_to_trtllm_model_weights` (method) - 将转换后的张量添加到 trtllm_model_weights 字典中，处理数据类型转换和缩放。

### `export/trtllm/trtllm_weights_converter/single_device_trtllm_model_weights_converter.py`

提供单设备（CPU）权重转换器，用于将完整模型权重转换为 TRTLLM 格式并按并行配置拆分。

- `SingleDeviceTRTLLMModelWeightsConverter` (class) - 在 CPU 上转换模型权重，并根据导出配置（TP/PP 大小）拆分权重，返回每个 rank 的权重列表。
- `_convert_non_transformer_layer` (method) - 转换非 Transformer 层（如嵌入、输出层），从状态字典中移除并转换数据类型。
- `_cast_value` (method) - 将权重转换为目标数据类型，并根据缩放因子进行缩放。

## Key Concepts

- **层名称映射**: 通过 DEFAULT_CONVERSION_DICT 和 TRTLLMLayers 枚举，将 Megatron Core 的层名称（如 decoder.layers.self_attention.linear_qkv.weight）映射到 TensorRT-LLM 的层名称（如 transformer.layers.attention.qkv.weight）。
- **权重转换**: 支持两种转换方式：SingleDeviceTRTLLMModelWeightsConverter 在 CPU 上处理完整权重并按并行配置拆分；DistributedTRTLLMModelWeightsConverter 在 GPU 上处理已分片的权重。两者都处理数据类型转换、维度转置和 FP8 缩放。
- **引擎构建**: TRTLLMEngineBuilder 封装了 TensorRT-LLM 的构建流程，配置插件（如 attention、gemm）、KV cache 等选项，最终生成并保存推理引擎。

## Internal Relationships

- `export/trtllm/trtllm_helper.py` → `export/trtllm/engine_builder/trtllm_engine_builder.py`: TRTLLMHelper 使用 TRTLLMEngineBuilder 来构建和保存引擎。
- `export/trtllm/trtllm_helper.py` → `export/trtllm/model_to_trllm_mapping/default_conversion_dict.py`: TRTLLMHelper 使用 DEFAULT_CONVERSION_DICT 作为默认层名称映射。
- `export/trtllm/trtllm_helper.py` → `export/trtllm/trt_model_config.py`: TRTLLMHelper 使用 TRT_MODEL_CONFIG 获取模型对应的 TensorRT-LLM 配置类。
- `export/trtllm/trtllm_helper.py` → `export/trtllm/trt_model_type.py`: TRTLLMHelper 使用 TRT_MODEL_TYPE_STRING 获取模型类型字符串。
- `export/trtllm/trtllm_helper.py` → `export/trtllm/trtllm_layers.py`: TRTLLMHelper 使用 TRTLLMLayers 枚举进行层名称映射。
- `export/trtllm/trtllm_helper.py` → `export/trtllm/trtllm_weights_converter/distributed_trtllm_model_weights_converter.py`: TRTLLMHelper 在分布式场景下使用 DistributedTRTLLMModelWeightsConverter 进行权重转换。
- `export/trtllm/trtllm_helper.py` → `export/trtllm/trtllm_weights_converter/single_device_trtllm_model_weights_converter.py`: TRTLLMHelper 在单设备场景下使用 SingleDeviceTRTLLMModelWeightsConverter 进行权重转换。
- `export/trtllm/trtllm_layers.py` → `export/trtllm/model_to_trllm_mapping/default_conversion_dict.py`: DEFAULT_CONVERSION_DICT 引用 TRTLLMLayers 枚举值作为映射目标。
- `export/trtllm/trtllm_weights_converter/distributed_trtllm_model_weights_converter.py` → `export/trtllm/trtllm_layers.py`: 分布式转换器使用 TRTLLMLayers 枚举和辅助函数进行层名称处理。
- `export/trtllm/trtllm_weights_converter/single_device_trtllm_model_weights_converter.py` → `export/trtllm/trtllm_layers.py`: 单设备转换器使用 TRTLLMLayers 枚举和辅助函数进行层名称处理。
