# Architecture

**Type:** framework

该代码库是一个模块化深度学习模型框架，提供多种模型架构（如T5、BERT、GPT、Mamba、Retro、多模态LLaVA和视觉模型）的组件化实现。各模型通过共享的配置类（如TransformerConfig）和通用模块（如嵌入、语言模块、视觉模块）进行构建，支持灵活组合与扩展。整体采用分层设计，顶层模型定义依赖底层规格和通用组件。

## Component Diagram

```mermaid
graph TD
  T5[T5模型模块] --> COMMON[通用组件]
  BERT[BERT模型模块] --> COMMON
  GPT[GPT模型模块] --> COMMON
  MAMBA[Mamba模型模块] --> COMMON
  RETRO[Retro模型模块] --> COMMON
  MULTI[多模态模型模块] --> COMMON
  VISION[视觉模型模块] --> COMMON
  COMMON --> EMB[通用嵌入模块]
  COMMON --> LANG[语言模块]
  COMMON --> VIS[视觉模块]
```

## Components

### T5模型模块

实现T5模型及其规格定义

Files: `T5/t5_model.py`, `T5/t5_spec.py`, `T5/__init__.py`

### BERT模型模块

实现BERT模型、层规格、语言模型头和池化器

Files: `bert/bert_model.py`, `bert/bert_layer_specs.py`, `bert/bert_lm_head.py`, `bert/pooler.py`

### GPT模型模块

实现GPT模型及其层规格

Files: `gpt/gpt_model.py`, `gpt/gpt_layer_specs.py`, `gpt/__init__.py`

### Mamba模型模块

实现Mamba模型及其层规格

Files: `mamba/mamba_model.py`, `mamba/mamba_layer_specs.py`, `mamba/__init__.py`

### Retro模型模块

实现Retro模型，包含配置、编码器/解码器注意力及规格

Files: `retro/model.py`, `retro/config.py`, `retro/encoder_attention.py`, `retro/decoder_attention.py`, `retro/encoder_spec.py`, `retro/decoder_spec.py`, `retro/base_attention.py`, `retro/utils.py`, `retro/__init__.py`

### 多模态模型模块

实现LLaVA多模态模型及其规格

Files: `multimodal/llava_model.py`, `multimodal/llava_spec.py`, `multimodal/__init__.py`

### 视觉模型模块

实现CLIP ViT视觉模型、多模态投影仪和ViT层规格

Files: `vision/clip_vit_model.py`, `vision/multimodal_projector.py`, `vision/vit_layer_specs.py`

### 通用嵌入模块

提供语言模型嵌入、旋转位置编码等通用嵌入组件

Files: `common/embeddings/language_model_embedding.py`, `common/embeddings/rope_utils.py`, `common/embeddings/rotary_pos_embedding.py`, `common/embeddings/yarn_rotary_pos_embedding.py`, `common/embeddings/__init__.py`

### 语言模块

定义语言模块基类

Files: `common/language_module/language_module.py`

### 视觉模块

定义视觉模块基类

Files: `common/vision_module/vision_module.py`

## Sequence Diagram

```mermaid
sequenceDiagram
  participant User
  participant Model as 模型模块
  participant Config as 配置类
  participant Common as 通用组件
  User->>Model: 实例化模型
  Model->>Config: 读取配置
  Config->>Common: 使用通用嵌入/模块
  Common-->>Model: 返回组件
  Model-->>User: 返回模型实例
```

## Data Flow

数据流从用户输入开始，通过模型模块（如GPT、BERT等）的前向传播，模型内部调用通用嵌入模块和层规格进行特征计算。对于Retro模型，数据流涉及检索邻居和编码器-解码器注意力。多模态模型则结合视觉和语言特征。最终输出预测结果。
