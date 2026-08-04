# Reading Guide

本代码库是一个基于 Megatron-Core 的多模型训练框架，包含 GPT、BERT、T5、Retro、Mamba 等模型。建议从配置和模型入口开始，理解模型如何组装，再深入核心模块（如嵌入层、位置编码），最后通过对比不同模型的 spec 文件掌握扩展方式。阅读时重点关注模型如何复用 common 模块，以及各模型特有的层规格（spec）如何定义。

## Step 1: 从配置入口开始：理解模型构建的全局配置 (~5 min)

**Files:** `retro/config.py`

这是唯一一个 config 文件，定义了 Retro 模型的核心配置项（如 hidden_size、num_layers 等）。阅读时注意配置如何被传递到模型构造函数，以及是否有默认值或条件分支，这会影响后续所有模型组件的初始化。

## Step 2: 查看模型包入口：了解各模型的导出接口 (~3 min)

**Files:** `T5/__init__.py`, `gpt/__init__.py`

这两个 __init__.py 文件虽然简短，但明确了模型包的公开 API。查看它们导出了哪些类或函数，有助于建立模型模块的整体印象，并确认后续要阅读的核心文件是否被正确暴露。

## Step 3: 深入 GPT 模型：理解 Transformer 层规格与模型组装 (~15 min)

**Files:** `gpt/gpt_model.py`

GPT 模型是基础架构，阅读此文件时重点关注：1) 模型如何调用 TransformerBlock 或类似层；2) 如何配置注意力头数、层数等；3) 是否有自定义的 forward 逻辑（如输入嵌入、位置编码的叠加）。这是理解其他模型（如 T5、Retro）的基石。

## Step 4: 对比 T5 模型：理解编码器-解码器架构的差异 (~20 min)

**Files:** `T5/t5_model.py`, `T5/t5_spec.py`

T5 模型与 GPT 不同，包含编码器和解码器。阅读 t5_model.py 时注意编码器和解码器如何共享或分离参数，以及 t5_spec.py 如何定义各自的层规格（如 attention 类型、feed-forward 结构）。对比 GPT 的 spec，理解 Megatron-Core 中如何通过 spec 灵活配置模型。

## Step 5: 理解 BERT 模型：检索增强中的编码器角色 (~15 min)

**Files:** `bert/bert_model.py`, `bert/bert_layer_specs.py`

BERT 模型在 Retro 中作为编码器使用。阅读 bert_model.py 时关注其与 GPT 的异同（如是否使用双向注意力），以及 bert_layer_specs.py 如何定义 Transformer 层的细节。注意 BERT 特有的 pooler 和 lm_head 如何与主模型连接。

## Step 6: 探索 Retro 模型：检索增强如何集成 (~20 min)

**Files:** `retro/model.py`, `retro/decoder_spec.py`

Retro 模型是核心创新点。阅读 model.py 时看它如何组合编码器（BERT）和解码器（GPT 风格），以及检索结果如何注入（如通过 attention 机制）。decoder_spec.py 定义了解码器的层规格，注意与普通 GPT 的差异（如是否增加检索交叉注意力层）。

## Step 7: 掌握 Mamba 模型：混合架构的实现 (~15 min)

**Files:** `mamba/mamba_model.py`

Mamba 模型结合了注意力与 MLP 层。阅读时重点关注：1) 如何选择使用注意力还是 MLP 层（可能基于配置或层索引）；2) 与标准 Transformer 的 forward 流程有何不同；3) 是否复用了 common 中的嵌入层。这有助于理解模型架构的多样性。

## Step 8: 深入嵌入层与位置编码：理解公共基础模块 (~20 min)

**Files:** `common/embeddings/language_model_embedding.py`, `common/embeddings/rope_utils.py`, `common/embeddings/rotary_pos_embedding.py`

这些文件是多个模型共用的嵌入和位置编码实现。阅读 language_model_embedding.py 看嵌入层如何构建（词嵌入+位置嵌入+dropout）；rope_utils.py 和 rotary_pos_embedding.py 实现旋转位置编码（RoPE），注意其数学原理和如何应用到 query/key。这是理解模型输入处理的关键。

## Step 9: 查看 YARN 位置编码：扩展上下文长度的变体 (~10 min)

**Files:** `common/embeddings/yarn_rotary_pos_embedding.py`

YARN 是对 RoPE 的改进，用于支持更长上下文。阅读时对比 rotary_pos_embedding.py，理解 YARN 如何调整频率或缩放因子，以及它如何被集成到嵌入层中。这有助于理解模型如何适应不同长度的序列。

## Step 10: 理解语言模块基类：模型公共接口 (~10 min)

**Files:** `common/language_module/language_module.py`, `common/vision_module/vision_module.py`

language_module.py 定义了语言模型的基类，包含 forward 的通用逻辑和可能的状态管理。vision_module.py 虽短但定义了视觉模块的接口。阅读时注意基类如何被子类继承，以及它们如何与嵌入层、输出层交互。这有助于理解模型如何统一处理输入输出。

## Tips

- 阅读时先关注模型如何组装，再深入具体实现，避免陷入细节。
- 对比不同模型的 spec 文件（如 t5_spec.py 与 bert_layer_specs.py），理解 Megatron-Core 的配置驱动模式。
- 注意 common 模块的复用，很多模型共享嵌入层和位置编码，理解一次即可。
- 使用 IDE 的跳转功能追踪类继承关系，例如从 gpt_model.py 跳转到 language_module.py。
- 如果时间有限，优先阅读 GPT 和 Retro 模型，因为它们是核心架构。
