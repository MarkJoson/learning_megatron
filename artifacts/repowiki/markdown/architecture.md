# Architecture

**Type:** framework

Megatron-Core 是一个基于 PyTorch 的深度学习框架，提供模块化、可组合的 API，用于构建和训练大规模 Transformer 模型。它包含模型定义、数据集处理、分布式训练、检查点、推理和导出等核心组件，并支持多种并行策略（如张量、序列、流水线和专家并行）。

## Component Diagram

```mermaid
graph TD
  A[models] --> B[transformer]
  C[datasets] --> D[models]
  E[distributed] --> F[dist_checkpointing]
  G[inference] --> H[export]
  I[fusions] --> B
  B --> J[training loop]
  C --> K[retro]
  K --> L[index]
  K --> M[db]
  K --> N[query]
```

## Components

### models

定义各种 Transformer 模型架构（GPT、BERT、T5、Mamba、多模态等）及其层规格。

Files: `models/gpt/gpt_model.py`, `models/bert/bert_model.py`, `models/T5/t5_model.py`, `models/mamba/mamba_model.py`, `models/multimodal/llava_model.py`

### transformer

提供 Transformer 核心构建块（注意力、MLP、MoE 层等）及配置类。

Files: `transformer/transformer_config.py`, `transformer/attention.py`, `transformer/mlp.py`, `transformer/moe/`

### datasets

处理数据加载、预处理、混合数据集、索引数据集以及 Retro 检索增强数据集。

Files: `datasets/gpt_dataset.py`, `datasets/bert_dataset.py`, `datasets/blended_dataset.py`, `datasets/retro/`

### distributed

实现数据并行、分布式数据并行、参数梯度缓冲等分布式训练支持。

Files: `distributed/distributed_data_parallel.py`, `distributed/param_and_grad_buffer.py`, `distributed/torch_fully_sharded_data_parallel.py`

### dist_checkpointing

提供分布式检查点保存和加载功能，支持多种存储策略。

Files: `dist_checkpointing/core.py`, `dist_checkpointing/serialization.py`, `dist_checkpointing/strategies/`

### inference

提供推理引擎、模型包装器、文本生成控制器等推理相关功能。

Files: `inference/engines/mcore_engine.py`, `inference/model_inference_wrappers/gpt/gpt_inference_wrapper.py`, `inference/text_generation_controllers/simple_text_generation_controller.py`

### export

支持将模型导出为 TensorRT-LLM 引擎等格式。

Files: `export/trtllm/engine_builder/trtllm_engine_builder.py`, `export/trtllm/trtllm_weights_converter/`

### fusions

提供融合内核（如 bias dropout、layer norm、softmax 等）以提升性能。

Files: `fusions/fused_bias_dropout.py`, `fusions/fused_layer_norm.py`, `fusions/fused_softmax.py`

## Sequence Diagram

```mermaid
sequenceDiagram
  participant User
  participant Trainer
  participant Model
  participant Dataset
  participant Checkpointer
  User->>Trainer: 启动训练
  Trainer->>Dataset: 获取批次数据
  Dataset->>Model: 提供输入张量
  Model->>Trainer: 返回损失和梯度
  Trainer->>Checkpointer: 定期保存检查点
  Checkpointer->>Trainer: 确认保存完成
```

## Data Flow

数据从数据集组件加载并预处理，然后输入到模型组件进行前向和反向传播。分布式组件处理梯度同步和并行化，检查点组件定期保存模型状态。推理时，模型通过推理引擎和包装器生成文本，并可导出为 TensorRT-LLM 格式。
