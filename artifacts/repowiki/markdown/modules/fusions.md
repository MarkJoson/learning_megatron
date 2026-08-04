# fusions

> 提供 GPU 优化的 Transformer 训练组件中的融合算子，将多个操作合并为单个 CUDA 内核以提升性能。

该模块包含多种融合操作的实现，用于加速 Transformer 训练中的常见计算模式。每个文件实现一个特定的融合算子，通常结合了 bias 加法、激活函数、dropout、残差连接等操作。这些算子通过 torch.jit 或自定义 autograd.Function 实现，支持自动微分，并针对训练和推理阶段提供不同版本。模块还包含与张量并行和序列并行相关的优化，例如跨熵损失的融合版本和层归一化的融合实现。

## Files

### `fused_bias_dropout.py`

融合 bias 加法、dropout 和残差连接操作，提供训练和推理两种模式。

- `_bias_dropout_add_func` (function) - 核心函数，执行 bias 加法（可选）、dropout 和残差加法，并处理 dtype 转换以避免混合精度问题。
- `bias_dropout_add_unfused` (function) - 返回未融合版本的函数，用于非融合模式。
- `bias_dropout_add_fused_train` (function) - 使用 jit_fuser 装饰的训练阶段融合函数。
- `bias_dropout_add_fused_inference` (function) - 使用 jit_fuser 装饰的推理阶段融合函数。
- `get_bias_dropout_add` (function) - 根据 training 和 fused 标志返回合适的函数。

### `fused_bias_geglu.py`

实现 GEGLU 激活函数的融合版本，包括前向和反向传播，支持可选 bias。

- `geglu` (function) - GEGLU 前向计算，使用 tanh 近似，将输入分块后相乘。
- `bias_geglu` (function) - 带 bias 的 GEGLU 前向。
- `geglu_back` (function) - GEGLU 反向传播计算梯度。
- `bias_geglu_back` (function) - 带 bias 的 GEGLU 反向传播。
- `BiasGeGLUFunction` (class) - 自定义 autograd.Function，封装带 bias 的 GEGLU 前向和反向。
- `GeGLUFunction` (class) - 自定义 autograd.Function，封装不带 bias 的 GEGLU。
- `bias_geglu_impl` (function) - 对外接口，处理输入形状并调用对应的 Function。

### `fused_bias_gelu.py`

实现带 bias 的 GELU 激活函数的融合版本，包括前向和反向。

- `bias_gelu` (function) - 带 bias 的 GELU 前向，使用 tanh 近似。
- `bias_gelu_back` (function) - 带 bias 的 GELU 反向传播。
- `GeLUFunction` (class) - 自定义 autograd.Function，封装 GELU 前向和反向。
- `bias_gelu_impl` (function) - 对外接口，直接调用 GeLUFunction.apply。

### `fused_bias_swiglu.py`

实现 SwiGLU 激活函数的融合版本，支持可选 bias 和 FP8 输入存储。

- `swiglu` (function) - SwiGLU 前向，使用 SiLU 激活。
- `bias_swiglu` (function) - 带 bias 的 SwiGLU 前向。
- `swiglu_back` (function) - SwiGLU 反向传播。
- `bias_swiglu_back` (function) - 带 bias 的 SwiGLU 反向传播。
- `BiasSwiGLUFunction` (class) - 自定义 autograd.Function，支持 FP8 输入存储以节省内存。
- `SwiGLUFunction` (class) - 自定义 autograd.Function，不带 bias 的 SwiGLU。
- `bias_swiglu_impl` (function) - 对外接口，处理输入形状和 FP8 选项。

### `fused_cross_entropy.py`

实现张量并行下的交叉熵损失融合版本，减少通信开销。

- `calculate_logits_max` (function) - 计算每个样本的 logits 最大值，用于数值稳定性。
- `calculate_predicted_logits` (function) - 计算目标 token 的预测 logits 和 exp 和，并打包以便一次 all-reduce。
- `calculate_cross_entropy_loss` (function) - 从打包的预测 logits 和 exp 和计算最终损失。
- `calculate_gradients` (function) - 计算梯度，并转换为 bfloat16。
- `_VocabParallelCrossEntropy` (class) - 自定义 autograd.Function，实现前向和反向，包含 all-reduce 操作。

### `fused_layer_norm.py`

提供融合的 LayerNorm 实现，支持持久化内核和零中心 gamma。

- `FusedLayerNorm` (class) - 继承 torch.nn.Module，封装 LayerNorm 参数和前向逻辑，根据 hidden_size 选择持久化或非持久化内核。

### `fused_softmax.py`

提供多种融合的 softmax 操作，包括缩放、掩码和 softmax 的组合。

- `ScaledUpperTriangMaskedSoftmax` (class) - 融合缩放、上三角掩码和 softmax，用于 GPT 模型。
- `ScaledMaskedSoftmax` (class) - 融合缩放、任意掩码和 softmax。
- `ScaledSoftmax` (class) - 融合缩放和 softmax。
- `FusedScaleMaskSoftmax` (class) - 高层模块，根据配置选择融合或非融合路径，支持 fp16/bf16 和不同掩码类型。

## Key Concepts

- **JIT 融合**: 通过 torch.jit.script 或自定义 CUDA 内核将多个操作合并，减少内核启动开销和内存访问。
- **autograd.Function**: 自定义 PyTorch 自动微分函数，允许手动实现前向和反向，以便融合操作并优化内存。
- **张量并行**: 将模型参数和计算分布到多个 GPU 上，需要跨 GPU 通信（如 all-reduce）来同步结果。
- **FP8 存储**: 在反向传播时以 FP8 格式保存输入，减少内存占用，但需要转换回原始精度进行梯度计算。
- **持久化 LayerNorm**: 使用 Apex 的持久化内核，支持特定 hidden size，提供更快的归一化计算。
- **掩码 Softmax**: 在 softmax 前应用掩码（如因果掩码或填充掩码），并融合缩放操作，提升注意力计算效率。

## Internal Relationships

- `fused_bias_dropout.py` → `megatron.core.jit`: 使用 jit_fuser 装饰器进行 JIT 融合。
- `fused_bias_geglu.py` → `megatron.core.jit`: 使用 jit_fuser 装饰器。
- `fused_bias_gelu.py` → `megatron.core.jit`: 使用 jit_fuser 装饰器。
- `fused_bias_swiglu.py` → `megatron.core.jit`: 使用 jit_fuser 装饰器。
- `fused_cross_entropy.py` → `megatron.core.parallel_state`: 获取张量模型并行组和 rank 信息。
- `fused_cross_entropy.py` → `megatron.core.tensor_parallel.cross_entropy`: 复用 VocabParallelCrossEntropy 的静态方法。
- `fused_cross_entropy.py` → `megatron.core.tensor_parallel.utils`: 使用 VocabUtility 计算 vocab 分区范围。
- `fused_layer_norm.py` → `megatron.core.transformer`: 使用 TransformerConfig 获取配置。
- `fused_softmax.py` → `megatron.core.transformer.enums`: 使用 AttnMaskType 枚举。
- `fused_softmax.py` → `megatron.core.transformer.utils`: 使用 get_default_causal_mask 生成因果掩码。
