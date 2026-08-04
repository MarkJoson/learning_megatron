# inference

> 提供 GPU 优化的 Transformer 模型推理组件，包括请求调度、文本生成控制、模型封装和并行通信支持。

该模块是 Megatron-Core 库的推理子系统，支持 GPT 和 T5 等 Transformer 模型的文本生成。它包含请求调度器（Scheduler）管理推理请求的生命周期，文本生成控制器（TextGenerationController）负责 tokenize、采样和 detokenize，模型推理封装器（ModelInferenceWrapper）准备模型输入并执行前向传播，以及通信工具（communication_utils）处理流水线并行下的张量广播和点对点通信。此外，模块还提供与 NVIDIA ModelOpt 的集成支持，用于模型量化和 TensorRT-LLM 导出。

## Files

### `inference/__init__.py`

模块初始化文件，仅包含版权声明。

### `inference/ammo_support/__init__.py`

弃用的 ammo_support 模块，发出弃用警告并引导用户使用 modelopt_support。

### `inference/ammo_support/gpt/model_specs.py`

从 modelopt_support 重新导出 GPT 模型规格函数，以保持向后兼容。

- `get_gpt_layer_modelopt_spec` (function) - 返回用于 ModelOpt 的 GPT 层规格，实际实现位于 modelopt_support 模块。

### `inference/ammo_support/gpt/state_dict_hooks.py`

从 modelopt_support 重新导出状态字典钩子函数，用于加载旧版或 TE 版模型权重。

- `mcore_gpt_load_legacy_state_dict_pre_hook` (function) - 加载旧版 Megatron-LM 权重时修正键名。
- `mcore_gpt_load_te_state_dict_pre_hook` (function) - 加载 Transformer-Engine 权重时修正键名。

### `inference/common_inference_params.py`

定义推理参数的数据类，如温度、top-k、top-p 等。

- `CommonInferenceParams` (class) - 包含温度、top_k、top_p、return_log_probs 和 num_tokens_to_generate 等字段，并提供 add_attributes 方法动态添加属性。

### `inference/communication_utils.py`

提供流水线并行下的通信辅助函数，包括广播和点对点发送/接收。

- `broadcast_from_last_pipeline_stage` (function) - 从最后一个流水线阶段向所有 rank 广播张量。
- `recv_from_prev_pipeline_rank_` (function) - 从上一个流水线阶段接收张量并原地更新缓冲区。
- `send_to_next_pipeline_rank` (function) - 向下一个流水线阶段发送张量。

### `inference/engines/__init__.py`

引擎子模块初始化文件。

### `inference/engines/abstract_engine.py`

定义推理引擎的抽象基类，要求实现 generate 方法。

- `AbstractEngine` (class) - 抽象引擎类，定义 generate 静态抽象方法。

### `inference/engines/mcore_engine.py`

实现基于 Megatron-Core 的推理引擎，负责调度请求并运行生成循环。

- `MCoreEngine` (class) - 接受文本生成控制器和最大批大小，提供 generate 方法处理请求并返回结果。
- `generate` (method) - 将提示词 tokenize 后加入调度器，运行引擎并返回完成请求列表。
- `run_engine` (method) - 循环处理待处理请求，调用控制器生成输出并更新调度器。

### `inference/inference_request.py`

定义推理请求的数据结构和状态枚举。

- `Status` (enum) - 请求状态：等待队列、活跃生成中、活跃未生成、已完成。
- `InferenceRequest` (class) - 包含请求 ID、提示词、推理参数、token、时间戳、状态及生成结果。

### `inference/model_inference_wrappers/__init__.py`

模型封装器子模块初始化文件。

### `inference/model_inference_wrappers/abstract_model_inference_wrapper.py`

定义模型推理封装器的抽象基类，提供模型准备和前向传播的通用逻辑。

- `AbstractModelInferenceWrapper` (class) - 抽象类，包含 prep_model_for_inference、get_batch_for_context_window 抽象方法，以及 forward_pass_without_pipeline_parallel 等具体方法。
- `prep_model_for_inference` (method) - 将模型设为 eval 模式，初始化推理参数。
- `forward_pass_without_pipeline_parallel` (method) - 执行简单前向传播并收集张量并行输出。

### `inference/model_inference_wrappers/gpt/__init__.py`

GPT 封装器子模块初始化文件。

### `inference/model_inference_wrappers/gpt/gpt_inference_wrapper.py`

实现 GPT 模型的推理封装器，构建注意力掩码和位置 ID。

- `GPTInferenceWrapper` (class) - 继承 AbstractModelInferenceWrapper，实现 prep_model_for_inference 和 get_batch_for_context_window。
- `_build_attention_mask_and_position_ids` (method) - 构建下三角注意力掩码和位置 ID 张量。
- `get_batch_for_context_window` (method) - 根据上下文窗口提取 tokens、位置 ID 和注意力掩码切片。

### `inference/model_inference_wrappers/inference_wrapper_config.py`

定义模型推理封装器的配置数据类。

- `InferenceWrapperConfig` (class) - 包含 hidden_size、params_dtype、padded_vocab_size 等配置，并提供 add_attributes 方法。

### `inference/model_inference_wrappers/t5/__init__.py`

T5 封装器子模块初始化文件。

### `inference/model_inference_wrappers/t5/t5_inference_wrapper.py`

实现 T5 模型的推理封装器，处理编码器提示词和掩码。

- `T5InferenceWrapper` (class) - 继承 AbstractModelInferenceWrapper，实现 T5 特有的 prep_model_for_inference 和 get_batch_for_context_window。
- `tokenize_encoder_prompt` (method) - 对编码器提示词进行 tokenize。
- `pad_encoder_prompts_tokens` (method) - 将编码器提示词 token 填充到相同长度。

### `inference/modelopt_support/__init__.py`

ModelOpt 集成模块的初始化文件，提供模块说明。

### `inference/modelopt_support/gpt/__init__.py`

ModelOpt GPT 子模块初始化文件。

### `inference/modelopt_support/gpt/model_specs.py`

定义用于 ModelOpt 的 GPT 层规格，使用 Transformer-Engine 的 Norm 和注意力。

- `get_gpt_layer_modelopt_spec` (function) - 返回 ModuleSpec，配置 TransformerLayer 的子模块，支持可选 MoE 和 QK LayerNorm。

### `inference/modelopt_support/gpt/state_dict_hooks.py`

提供状态字典预钩子，用于加载旧版或 TE 版权重时修正键名。

- `mcore_gpt_load_legacy_state_dict_pre_hook` (function) - 将旧版 Megatron-LM 的键名映射到新格式。
- `mcore_gpt_load_te_state_dict_pre_hook` (function) - 将 TE 融合层的键名映射到原生格式。

### `inference/scheduler.py`

实现请求调度器，管理活动、等待和完成请求池。

- `Scheduler` (class) - 维护三个请求池，提供添加请求、检查待处理、更新池状态等方法。
- `add_request` (method) - 根据批大小将请求放入活动或等待池。
- `have_requests_pending` (method) - 检查是否有活动或等待请求。
- `update_requests_pools` (method) - 将完成请求移到完成池，并补充活动池。

### `inference/text_generation_controllers/__init__.py`

文本生成控制器子模块初始化文件。

### `inference/text_generation_controllers/encoder_decoder_text_generation_controller.py`

实现编码器-解码器架构的文本生成控制器，处理编码器提示词。

- `EncoderDecoderTextGenerationController` (class) - 继承 SimpleTextGenerationController，重写 prep_model_for_inference 以传递编码器提示词。

### `inference/text_generation_controllers/simple_text_generation_controller.py`

实现基础文本生成控制器，负责 tokenize、采样和 detokenize。

- `SimpleTextGenerationController` (class) - 包含 tokenize_prompt、sample_from_logits、generate_all_output_tokens_static_batch 等方法。
- `tokenize_prompt` (method) - 将提示词字符串转换为 token 列表。
- `sample_from_logits` (method) - 根据 top-k、top-p 和温度采样生成 token。
- `generate_all_output_tokens_static_batch` (method) - 为静态批处理生成所有输出 token。

### `inference/utils.py`

提供简单的计数器工具类。

- `Counter` (class) - 用于生成递增的请求 ID，支持重置。

## Key Concepts

- **请求调度**: Scheduler 管理推理请求的生命周期，包括活动池、等待池和完成池，支持动态批处理。
- **模型封装器**: AbstractModelInferenceWrapper 及其子类（GPT、T5）负责准备模型输入、执行前向传播，并处理流水线并行通信。
- **文本生成控制**: SimpleTextGenerationController 和 EncoderDecoderTextGenerationController 负责 tokenize、采样（top-k、top-p、温度）和 detokenize。
- **ModelOpt 集成**: modelopt_support 提供与 NVIDIA TensorRT Model Optimizer 的集成，支持模型量化和导出，包括状态字典键名修正。
- **流水线并行通信**: communication_utils 提供广播和点对点通信函数，用于在流水线并行阶段间传输张量。

## Internal Relationships

- `inference/engines/mcore_engine.py` → `inference/scheduler.py`: MCoreEngine 使用 Scheduler 管理请求池。
- `inference/engines/mcore_engine.py` → `inference/text_generation_controllers/simple_text_generation_controller.py`: MCoreEngine 使用 SimpleTextGenerationController 处理 tokenize 和生成。
- `inference/text_generation_controllers/simple_text_generation_controller.py` → `inference/model_inference_wrappers/abstract_model_inference_wrapper.py`: 控制器使用模型封装器执行前向传播。
- `inference/model_inference_wrappers/gpt/gpt_inference_wrapper.py` → `inference/model_inference_wrappers/abstract_model_inference_wrapper.py`: GPT 封装器继承抽象封装器。
- `inference/model_inference_wrappers/t5/t5_inference_wrapper.py` → `inference/model_inference_wrappers/abstract_model_inference_wrapper.py`: T5 封装器继承抽象封装器。
- `inference/ammo_support/gpt/model_specs.py` → `inference/modelopt_support/gpt/model_specs.py`: ammo_support 重新导出 modelopt_support 的函数。
- `inference/ammo_support/gpt/state_dict_hooks.py` → `inference/modelopt_support/gpt/state_dict_hooks.py`: ammo_support 重新导出 modelopt_support 的钩子函数。
- `inference/communication_utils.py` → `inference/model_inference_wrappers/abstract_model_inference_wrapper.py`: 抽象封装器使用通信工具进行流水线并行通信。
- `inference/scheduler.py` → `inference/inference_request.py`: 调度器使用 InferenceRequest 和 Status 枚举。
- `inference/text_generation_controllers/encoder_decoder_text_generation_controller.py` → `inference/text_generation_controllers/simple_text_generation_controller.py`: 编码器-解码器控制器继承简单控制器。
