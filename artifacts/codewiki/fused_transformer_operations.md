# 融合 Transformer 操作（Megatron Core v0.10）

`fused_transformer_operations` 汇集 Megatron Core（MCore）主线中几类高频、带宽受限或 kernel-launch 密集的局部算子：MLP 的 Bias+Activation、Attention 的 Scale+Mask+Softmax、Apex LayerNorm，以及词表并行 Cross Entropy。它们保持 Transformer、Tensor Parallel（TP）和 Pipeline Parallel（PP）的外部张量契约不变，在算子内部合并逐元素步骤、减少中间张量或压缩 collective 次数。

本文以源码标签 **`core_v0.10.0`** 为基线，只讨论 `megatron/core/fusions` 及其在 `megatron/core` 中的调用关系；不引用或混入 `legacy` 实现。Transformer 层的完整装配参见 [Transformer Core](transformer_core.md)，TP linear、词表切分与基础 Cross Entropy 参见 [张量并行原语](tensor_parallel_primitives.md)。

## 1. 设计动机与模块边界

Transformer 的主计算量来自 GEMM，但 GEMM 之间还夹着大量逐元素与归约操作。若按朴素 PyTorch 图逐步执行，会产生额外的 kernel launch、HBM 读写和临时张量：

```text
FC1 output -> add bias -> activation -> gate multiply -> FC2
QK^T       -> scale    -> apply mask  -> softmax       -> dropout
logits     -> max      -> exp         -> sum           -> NLL
```

本模块针对四类瓶颈采用不同策略：

| 类别 | 设计手段 | 主要收益 | 不负责的事情 |
|---|---|---|---|
| Bias+GELU/GeGLU/SwiGLU | `jit_fuser` + 手写 `autograd.Function` | 合并加法、激活、门控及其 backward；减少保存张量与 launch | 不执行 FC1/FC2 GEMM，不发起 TP collective |
| Scale+Mask+Softmax | 运行时选择专用 CUDA extension 或 torch fallback | 合并 attention score 的缩放、mask、softmax | 不计算 `QK^T`、dropout 或 `PV`，不发起通信 |
| LayerNorm | Apex persistent/non-persistent CUDA kernel | 合并均值、方差、归一化和 affine；persistent 路径减少访存 | 不创建 SP group；参数梯度同步由外层运行时处理 |
| Vocab-parallel Cross Entropy | JIT 局部计算 + 合并两个 SUM tensor | 不 gather `[S,B,V]`；把两次 TP SUM 合为一次 collective | 不做 DP/PP/CP 通信，不支持完整 logits 输出 |

这里的“fused”有三种不同含义：JIT 图融合、外部 CUDA kernel 融合、collective 批处理。不能据名称推断所有入口都使用同一种后端，也不能假定一次 Python 调用一定只生成一个 GPU kernel；实际结果仍受 PyTorch 版本、编译器、形状和 extension 安装状态影响。

## 2. 入口符号与建议阅读顺序

### 2.1 公共入口

| 文件 | 入口符号 | 输入 → 输出 | 主要上游 |
|---|---|---|---|
| `fusions/fused_bias_gelu.py` | `bias_gelu_impl = GeLUFunction.apply` | `input, bias -> GELU(input+bias)` | `MLP.forward`、MoE expert/shared expert |
| `fusions/fused_bias_geglu.py` | `bias_geglu_impl()` | `[...,2D], [2D] -> [...,D]` | gated GELU MLP |
| `fusions/fused_bias_swiglu.py` | `bias_swiglu_impl()` | `[...,2D], [2D] -> [...,D]` | gated SiLU MLP |
| `fusions/fused_cross_entropy.py` | `fused_vocab_parallel_cross_entropy()` | `[L,B,V/T], [L,B] -> [L,B]` | `LanguageModule.compute_language_model_loss()` |
| `fusions/fused_layer_norm.py` | `FusedLayerNorm` | `[...,H] -> [...,H]` | GPT/BERT/T5/ViT 等 local `ModuleSpec` |
| `fusions/fused_softmax.py` | `FusedScaleMaskSoftmax` | `[B,N_h/T,S_q,S_k] ->` 同形状 | `DotProductAttention` |
| 同上 | `ScaledSoftmax`、`ScaledMaskedSoftmax`、`ScaledUpperTriangMaskedSoftmax` | CUDA extension 的 autograd 包装 | 仅由 `FusedScaleMaskSoftmax` 分派 |

`GeLUFunction`、`GeGLUFunction`、`BiasGeGLUFunction`、`SwiGLUFunction`、`BiasSwiGLUFunction` 和 `_VocabParallelCrossEntropy` 是实现级 autograd 入口。上游模块应优先调用表中的 wrapper，以保留 reshape、可选 bias、FP8 保存和后端选择逻辑。

### 2.2 建议阅读顺序

1. `megatron/core/jit.py`：先确认当前 PyTorch 版本下 `jit_fuser` 是 `torch.jit.script` 还是 `torch.compile`；
2. `transformer/mlp.py::MLP.forward`：理解 `bias_activation_fusion` 如何选择 GELU、GeGLU 或 SwiGLU；
3. 三个 `fused_bias_*` 文件：核对 GLU 拆分轴、输出宽度和手写 backward；
4. `transformer/dot_product_attention.py` 与 `fused_softmax.py`：从 score 形状进入 fused/torch 分派；
5. `fused_layer_norm.py`：比较 persistent 与 non-persistent Apex 路径，并理解 viewless 输出；
6. `tensor_parallel/cross_entropy.py::VocabParallelCrossEntropy`，再读 `fused_cross_entropy.py`：先理解数学，再看 collective batching；
7. 最后读 `pipeline_parallel/schedules.py::deallocate_output_tensor`，把单算子保存状态放回 microbatch 的 1F1B 时序中。

## 3. 系统位置、依赖与组件关系

```mermaid
flowchart TB
    CFG["ModelParallelConfig / TransformerConfig<br/>融合开关、精度、结构参数"]
    SPEC["ModuleSpec<br/>local / TE 后端装配"]
    STATE["parallel_state<br/>TP ProcessGroup / rank / world size"]
    JIT["jit_fuser<br/>torch.jit.script 或 torch.compile"]

    MLP["MLP / MoE experts"]
    ATTN["DotProductAttention"]
    NORM["Transformer Layer/Block norms"]
    LM["LanguageModule loss"]

    BIASACT["Bias + GELU/GeGLU/SwiGLU"]
    SOFTMAX["Scale + Mask + Softmax"]
    LN["FusedLayerNorm"]
    CE["Fused vocab-parallel CE"]

    APEX["Apex CUDA extensions"]
    TPHELP["tensor_parallel.cross_entropy<br/>VocabUtility"]
    PIPE["Pipeline schedule<br/>P2P + output pseudo-deallocation"]
    TE["Transformer Engine alternatives"]

    CFG --> MLP
    CFG --> ATTN
    CFG --> NORM
    CFG --> LM
    SPEC --> NORM
    SPEC -. "可替换 local attention/norm/linear" .-> TE

    MLP --> BIASACT --> JIT
    ATTN --> SOFTMAX --> APEX
    NORM --> LN --> APEX
    LM --> CE
    CE --> JIT
    CE --> TPHELP
    STATE --> CE
    LN -. "make_viewless_tensor" .-> PIPE
```

核心调用关系如下：

```text
TransformerLayer.forward
  ├─ input/pre-MLP LayerNorm
  │    └─ FusedLayerNorm.forward                    # local spec + Apex
  ├─ SelfAttention
  │    └─ DotProductAttention.forward
  │         └─ FusedScaleMaskSoftmax.forward
  │              ├─ forward_fused_softmax           # CUDA extension
  │              └─ forward_torch_softmax           # 形状/后端不满足时
  └─ MLP.forward 或 MoE expert/shared-expert path
       └─ bias_gelu_impl / bias_geglu_impl / bias_swiglu_impl

GPTModel / LanguageModule（仅 post_process stage）
  └─ compute_language_model_loss
       ├─ fused_vocab_parallel_cross_entropy         # 配置开启
       └─ tensor_parallel.vocab_parallel_cross_entropy
```

后端边界需要特别注意：

- GPT local spec 在 Apex 可用时把 norm 插槽设为 `FusedLayerNorm`，否则回退到 `WrappedTorchNorm`；TE spec 通常使用 `TENorm` 和 `TEDotProductAttention`，因此会绕过本文的 local LayerNorm/Softmax 路径。详见 [Transformer Engine 集成](transformer_engine_integration.md)。
- MLP 的融合激活位于 `MLP.forward`，即使 FC1/FC2 由不同 `ModuleSpec` 注入，也仍由这里根据返回的 `(output, bias)` 契约选择激活路径。
- Cross Entropy 复用 [张量并行原语](tensor_parallel_primitives.md) 的 `VocabParallelCrossEntropy` 静态 helper，只改变若干局部步骤的 JIT 边界和 collective 编排。
- MoE `SequentialMLP`/shared expert 也复用 Bias+Activation；路由与 token dispatch 不在本文重复，参见 [混合专家](mixture_of_experts.md) 与 [MoE 专家计算](mixture_of_experts_expert_compute.md)。

## 4. 统一符号、张量布局与进程组

### 4.1 符号

| 符号 | 含义 |
|---|---|
| `T` | tensor model parallel world size |
| `B` | micro-batch size |
| `S` | 当前 Transformer 层处理的完整 sequence 长度 |
| `S_l` | 当前布局的本地 sequence 长度；SP 时常为 `S/T` |
| `L` | 传给 loss 的本地 token-axis 长度；常等于 `S`，若上游另有序列分区则是其本地长度 |
| `H` | `hidden_size` |
| `F` | `ffn_hidden_size`；GLU 的 FC1 全局输出宽度为 `2F` |
| `N_h` | 全局 attention head 数；本 TP rank 持有 `N_h/T` 个 query heads |
| `D_h` | 每个 attention head 的维度 |
| `S_q`, `S_k` | query/key sequence 长度 |
| `V` | padded global vocabulary size |
| `V_p` | 每个 TP rank 的词表分片宽度，通常 `V/T` |
| `N` | 展平 token 数，dense MLP 常为 `S*B`，expert MLP 为路由后的本地 token 数 |

Transformer hidden state 采用 sequence-major 约定：

```text
hidden_states : [S or S_l, B, H]
attention     : [B, N_h/T, S_q, S_k]
local logits  : [L, B, V_p]
labels        : [L, B]
```

### 4.2 通信归属

| 操作 | 算子内部 ProcessGroup | 通信原语 | 说明 |
|---|---|---|---|
| Bias+Activation | 无 | 无 | 在 FC1 的 local feature shard 上计算 |
| Fused Softmax | 无 | 无 | 每个 TP rank 独立处理自己的 attention head shard |
| Fused LayerNorm forward/backward kernel | 无 | 无 | SP 参数梯度的同步发生在外层梯度收尾逻辑 |
| Fused Vocab CE forward | `get_tensor_model_parallel_group()` | `all_reduce(MAX)` + `all_reduce(SUM)` | 同一 PP stage、相同 DP/CP 坐标内的 TP ranks |
| Fused Vocab CE backward | 无 | 无 | 保存的 local softmax shard 足以生成 local logits gradient |
| Pipeline stage 之间 | PP group，由 schedule 管理 | `send/recv` 及其组合 | 不由 `megatron/core/fusions` 直接调用 |

因此，只有 fused Cross Entropy 自己发起 collective。“activation fusion”和“softmax fusion”不会隐藏 TP/PP 通信；其输入布局已经由 [张量并行原语](tensor_parallel_primitives.md) 或 Transformer 层准备好。

## 5. 配置开关与构造约束

| 配置字段 | v0.10 默认值 | 控制路径 | 关键约束 |
|---|---:|---|---|
| `bias_activation_fusion` | `False` | MLP Bias+Activation | 激活只能是 `F.gelu` 或 gated `F.silu`；普通 GELU 要求 `add_bias_linear=True` |
| `gated_linear_unit` | `False` | GeGLU/SwiGLU 与 FC1 宽度翻倍 | FC1 最后一维必须可均分成两半 |
| `activation_func_fp8_input_store` | `False` | SwiGLU backward 保存 FP8 输入 | 只允许 `F.silu` + `gated_linear_unit=True` |
| `masked_softmax_fusion` | `False` | Softmax CUDA/fallback 分派 | 还必须满足 dtype、形状和 batch-per-block 约束 |
| `attention_softmax_in_fp32` | `True` | torch fallback 精度 | `scale` 非 `None` 时必须为 `True` |
| `apply_query_key_layer_scaling` | `False` | layer-number 缩放 | 开启时强制 `attention_softmax_in_fp32=True` |
| `persist_layer_norm` | `False` | Apex persistent LN | hidden size 必须在白名单且 `FastLayerNormFN` 可导入 |
| `memory_efficient_layer_norm` | `False` | 传给支持该参数的 Apex API | 旧版 Apex 签名没有此参数时自动省略 |
| `layernorm_zero_centered_gamma` | `False` | LN 参数化 | 参数保存为零中心，forward 使用 `weight + 1` |
| `normalization` | `"LayerNorm"` | `FusedLayerNorm` 构造 | local Apex 实现不支持 `RMSNorm` |
| `cross_entropy_loss_fusion` | `False` | `LanguageModule` loss | fused API 无 `label_smoothing` 参数，backward 固定转为 BF16 |

`FusedLayerNorm.__init__` 的 `persist_layer_norm` 和 `zero_centered_gamma` 形参是为了接口兼容，但 v0.10 实现会分别用 `config.persist_layer_norm` 与 `config.layernorm_zero_centered_gamma` 覆盖它们。贡献代码或单测不要只修改位置参数而忽略 `config`。

## 6. JIT 融合公共机制

`megatron/core/jit.py` 对版本差异做了很薄的一层抽象：

```text
PyTorch < 2.2  -> jit_fuser = torch.jit.script
PyTorch >= 2.2 -> jit_fuser = torch.compile
```

Bias+Activation 的前向/反向算术，以及 fused Cross Entropy 的局部阶段，都使用 `@jit_fuser`。其设计含义是：

- Python 层保持可读的张量表达式，由当前编译后端决定怎样成图和融合；
- 手写 `torch.autograd.Function` 明确保存哪些张量，并避免让 autograd 为整串原语构造通用 backward；
- 分布式 collective 留在 Python autograd wrapper 外围，避免把 ProcessGroup 语义交给 JIT 编译；
- `torch.compile` 可能因为版本、动态形状或不支持的 dtype 产生不同编译结果，性能验收必须以 profiler 为准。

新增 JIT fusion 时应保持 helper 为纯张量计算；不要把 rank 查询、ProcessGroup 创建、CUDA extension import 或带副作用的调度逻辑塞入 `@jit_fuser` 函数。

## 7. Bias+Activation 融合

### 7.1 MLP 数据流与形状

Dense MLP 的 local TP 路径为：

```mermaid
flowchart LR
    X["hidden_states<br/>SP off: [S,B,H]<br/>SP on: [S/T,B,H]"]
    FC1["ColumnParallel FC1<br/>local output"]
    Z["non-GLU: [S,B,F/T]<br/>GLU: [S,B,2F/T]"]
    BA["Bias + Activation fusion"]
    A["activated shard<br/>[S,B,F/T]"]
    FC2["RowParallel FC2"]
    Y["SP off: [S,B,H]<br/>SP on: [S/T,B,H]"]

    X --> FC1 --> Z --> BA --> A --> FC2 --> Y
```

开启 SP 时，ColumnParallel FC1 通常先在 TP group 上 all-gather sequence shard，所以 fusion 看到的仍是完整 token 轴与 local feature shard；RowParallel FC2 再以 reduce-scatter 恢复 `[S/T,B,H]`。这些 collective 属于 linear，不属于 fusion。Expert 路径常传入二维 `[N,D]`，其中 `N` 是分发后属于本 rank 的 token 数。

`bias_geglu_impl()` 与 `bias_swiglu_impl()` 接受二维或三维输入：先用 `view(-1, last_dim)` 展平，再在结束时恢复三维前两轴。这要求输入的 stride 与 `view` 兼容；若上游产生非 contiguous tensor，应在调用边界明确 `contiguous()` 或调整布局，不能依赖 wrapper 自动复制。

### 7.2 GELU：`bias_gelu_impl`

设 `x = input + bias`，实现使用 tanh 近似：

```text
GELU_tanh(x) = 0.5*x*(1 + tanh(sqrt(2/pi)*(x + 0.044715*x^3)))
```

```text
MLP.forward
  -> bias_gelu_impl(input, bias)
     -> GeLUFunction.forward
        -> bias_gelu(bias, input)
     <- save(input, bias)
backward
  -> bias_gelu_back(grad_output, bias, input)
  -> 同一个局部导数返回给 input 与 broadcast bias
```

输入/输出最后一维均为 `F/T`。`GeLUFunction` 实际执行 `bias + input`，所以 `bias` 必须存在且可广播；虽然注释称 bias optional，入口本身没有 `None` 分支。`TransformerConfig.__post_init__` 因而要求普通 fused GELU 配合 `add_bias_linear=True`。

### 7.3 GeGLU：`bias_geglu_impl`

设 FC1 输出与 bias 相加后沿最后一维二等分：

```text
[u, v] = chunk(input + bias, 2, dim=-1)
output = GELU_tanh(u) * v

input : [N, 2F/T] 或 [S,B,2F/T]
bias  : [2F/T]，也可为 None
output: [N, F/T]  或 [S,B,F/T]
```

backward 同时计算激活支路 `dGELU(u)` 与 gate 支路 `v` 的梯度，再用 `cat(..., dim=-1)` 恢复 FC1 local 输出的 `2F/T` 宽度。无 bias 时走 `GeGLUFunction`；有 bias 时走 `BiasGeGLUFunction`，bias 梯度由广播语义归约到原 bias 形状。

最后一维必须为偶数。更强的系统约束是：全局 `2F` 经 TP 切分后，每个 rank 的 local 布局必须仍按 `[u_local, v_local]` 成对组织；checkpoint 对 GLU 权重的特殊分片工厂也依赖这一布局，详见 [Transformer Core](transformer_core.md) 与 [分布式检查点](distributed_checkpointing.md)。

### 7.4 SwiGLU 与 FP8 保存：`bias_swiglu_impl`

```text
[u, v] = chunk(input + bias, 2, dim=-1)
SiLU(u) = u * sigmoid(u)
output  = SiLU(u) * v
```

形状与 GeGLU 相同。backward 使用：

```text
d/du SiLU(u) = sigmoid(u) * (1 + u * (1 - sigmoid(u)))
dinput = concat(grad * v * dSiLU(u), grad * SiLU(u), dim=-1)
```

当 `fp8_input_store=True` 时，forward 把未加 bias 的 `input` 转为 `torch.float8_e4m3fn` 后保存，同时以原 dtype 计算输出；backward 再转回原 dtype、加 bias并计算梯度。这样减少 saved activation 显存，但会把 FP8 量化误差引入 activation 和 bias 梯度。它不是“整个 SwiGLU 以 FP8 计算”，也不保存 FP8 bias。

### 7.5 前向/反向交互时序

```mermaid
sequenceDiagram
    participant FC1 as ColumnParallel FC1
    participant F as Fusion autograd.Function
    participant J as jit_fuser helper
    participant FC2 as RowParallel FC2

    FC1->>F: local output + optional bias
    F->>F: save input/bias（SwiGLU 可用 FP8 保存 input）
    F->>J: fused forward
    J-->>FC2: activated local shard
    FC2-->>F: backward grad dA
    F->>J: fused hand-written backward
    J-->>FC1: dFC1_output, dbias
```

所有步骤都发生在当前 rank。若 FC1/FC2 的 TP communication 与 GEMM overlap，通信时序仍由 TP layer 控制；fusion 不能自行等待或重排这些 handle。

## 8. Scale+Mask+Softmax 融合

### 8.1 Attention 中的位置

`DotProductAttention` 先在每个 TP rank 上计算 local heads 的 scores：

```text
query : [S_q, B, N_h/T, D_h]
key   : [S_k, B, N_h/T, D_h]
QK^T  : [B, N_h/T, S_q, S_k]
probs : [B, N_h/T, S_q, S_k]
```

```mermaid
flowchart LR
    QK["Q,K local head shards"]
    BMM["baddbmm<br/>alpha=softmax_scale"]
    Scores["scores<br/>[B,N_h/T,S_q,S_k]"]
    FSM["FusedScaleMaskSoftmax"]
    Probs["probabilities<br/>same shape"]
    Drop["attention dropout"]
    PV["P @ V"]

    QK --> BMM --> Scores --> FSM --> Probs --> Drop --> PV
```

基础 `1/sqrt(D_h)` 缩放在 `baddbmm(alpha=self.softmax_scale)` 中完成。若 `apply_query_key_layer_scaling=True`，构造器还把 layer-number coefficient 传给 softmax，并强制 FP32 softmax；不要在调用方再次手工乘相同 scale。

local `DotProductAttention` 明确要求 `context_parallel_size == 1`，也不支持 sliding-window attention、packed sequence 或 attention bias；这些能力走 `TEDotProductAttention`，参见 [Transformer Engine 集成](transformer_engine_integration.md) 和 [模型执行参数](model_execution_parameters.md)。

### 8.2 运行时分派流程

```mermaid
flowchart TD
    IN["input [B,N_h/T,S_q,S_k]"]
    CHECK{"is_kernel_available?"}
    CAUSAL{"AttnMaskType.causal?"}
    MASK{"mask is None?"}
    UPPER["reshape [B*N_h/T,S_q,S_k]<br/>ScaledUpperTriangMaskedSoftmax"]
    EXPLICIT["ScaledMaskedSoftmax"]
    NOMASK["ScaledSoftmax"]
    TORCH["FP32 cast if requested<br/>scale -> mask_func -> torch.softmax"]
    OUT["probabilities，恢复输入 dtype/shape"]

    IN --> CHECK
    CHECK -- 否 --> TORCH --> OUT
    CHECK -- 是 --> CAUSAL
    CAUSAL -- 是 --> UPPER --> OUT
    CAUSAL -- 否 --> MASK
    MASK -- 否 --> EXPLICIT --> OUT
    MASK -- 是 --> NOMASK --> OUT
```

专用 kernel 可用的必要条件为：

```text
masked_softmax_fusion == True
input dtype flag is fp16 or bf16
16 < S_k <= 4096
S_q % 4 == 0
S_k % 4 == 0
(B * N_h/T) % 4 == 0
```

随后还会查询 `scaled_masked_softmax_cuda.get_batch_per_block()`：causal 路径要求 attention batch 数可被 `batch_per_block` 整除；其他 mask 类型要求 `S_q` 可被它整除。满足开关但不满足任一形状约束时会静默走 torch fallback，这不是配置错误。

### 8.3 三个 CUDA autograd wrapper

| wrapper | forward 操作 | mask 来源 | 输入形状 |
|---|---|---|---|
| `ScaledUpperTriangMaskedSoftmax` | scale + upper-triangular mask + softmax | kernel 内隐式生成 | `[B*N_h/T,S_q,S_k]`，且 `S_q == S_k` |
| `ScaledMaskedSoftmax` | scale + explicit mask + softmax | 调用方 `mask` | `[B,N_h/T,S_q,S_k]` |
| `ScaledSoftmax` | scale + softmax | 无 | `[B,N_h/T,S_q,S_k]` |

三个 wrapper 都保存 `softmax_results` 与标量 `scale_t`，backward 由对应 CUDA extension 从输出概率和上游梯度恢复 score gradient。extension 在 `forward()` 内延迟 import，因此模块可先被导入；真正走 fused path 时仍必须安装/编译相应 `scaled_*_softmax_cuda` 模块。

### 8.4 mask、精度与推理语义

- explicit `attention_mask` 使用布尔语义，`True` 表示该 score 被屏蔽；其形状必须能广播到 `[B,N_h/T,S_q,S_k]`，常见布局是 `[B,1,S_q,S_k]` 或 `[1,1,S_q,S_k]`。torch fallback 通过 `masked_fill_(mask, -10000.0)` 应用它；专用 masked CUDA extension 则直接接收该 tensor。
- causal fused path 忽略传入 mask 的具体内容，始终使用上三角 causal 语义；不要用 `AttnMaskType.causal` 搭配定制的稀疏/窗口 mask 并期待它被 kernel 消费。
- torch fallback 在 causal、`mask is None` 且 `S_q > 1` 时通过 `get_default_causal_mask(S_q)` 生成 mask，并要求 `S_q == S_k`。
- 当 `S_q == 1` 时不会生成 causal mask，这是 KV-cache decode 或单 token context 的预期路径；通常也因 `S_q % 4 != 0` 而避开 fused causal kernel。
- 如果输入是 FP16/BF16 且 `softmax_in_fp32=True`，fallback 先转 FP32，完成 scale/mask/softmax 后再转回输入半精度。
- `scale` 非 `None` 时构造器要求 `softmax_in_fp32=True`，避免在低精度中应用额外缩放。

一个需要回归测试覆盖的 v0.10 源码审查点是：`ScaledSoftmax.forward()` 有两个输入 `(inputs, scale)`，而其 `backward()` 返回 `(input_grads, None, None)` 三项。若启用“非 causal、无 mask、fused”训练分支，应验证所用 PyTorch/extension 组合的 autograd 行为；修改时应让 backward 返回值数量与 forward 输入数量严格一致。

## 9. `FusedLayerNorm`

### 9.1 张量与参数契约

对输入 `x[...,H]`，LayerNorm 沿最后一维计算：

```text
mean = mean(x, dim=-1)
var  = mean((x-mean)^2, dim=-1)
y    = (x-mean) / sqrt(var+eps) * gamma + beta

input/output : [..., H]
weight/bias  : [H]
```

常见 dense 布局为 `[S,B,H]`；开启 sequence parallel 时为 `[S/T,B,H]`。kernel 内不发起 collective。`weight` 和 `bias` 会被标记 `sequence_parallel=config.sequence_parallel`，让外层梯度收尾逻辑识别这些在 TP ranks 上复制、但消费不同 sequence shard 的参数。相关同步责任参见 [并行运行时配置](parallel_runtime_configuration.md) 和 [分布式数据并行](distributed_data_parallel.md)。

### 9.2 后端选择

```mermaid
flowchart TD
    INIT["FusedLayerNorm(config,H)"]
    TYPE{"config.normalization == LayerNorm?"}
    PERSIST{"config.persist_layer_norm<br/>且 H 在白名单<br/>且 FastLayerNormFN 可用?"}
    FAST["FastLayerNormFN.apply<br/>persistent kernel"]
    VIEWLESS["make_viewless_tensor<br/>keep_graph=True"]
    FUSED{"FusedLayerNormAffineFunction 可用?"}
    AFFINE["FusedLayerNormAffineFunction.apply"]
    ERROR["ValueError: Apex required"]

    INIT --> TYPE
    TYPE -- 否 --> ERROR
    TYPE -- 是 --> PERSIST
    PERSIST -- 是 --> FAST --> VIEWLESS
    PERSIST -- 否 --> FUSED
    FUSED -- 是 --> AFFINE
    FUSED -- 否 --> ERROR
```

Persistent kernel 的 hidden-size 白名单为：

```text
1024, 1536, 2048, 2304, 3072, 3840, 4096, 5120, 6144, 8192,
10240, 12288, 12800, 15360, 16384, 18432, 20480, 24576, 25600,
30720, 32768, 40960, 49152, 65536
```

请求 persistent 但 hidden size 或 Apex 能力不匹配时，会回退到 non-persistent fused affine kernel，而不是报错；只有两种 Apex 实现都不可用时才报错。GPT local spec 的更外层装配还可在 Apex 整体不可导入时改用 `WrappedTorchNorm`。

实现用 `inspect.getfullargspec()` 检查当前 Apex `forward` 是否支持 `memory_efficient`，从而兼容不同 Apex 版本。贡献时不要假定所有部署环境具有相同 extension 签名。

### 9.3 zero-centered gamma

```text
config.layernorm_zero_centered_gamma=False:
  parameter weight 初始化为 1，forward gamma = weight

config.layernorm_zero_centered_gamma=True:
  parameter weight 初始化为 0，forward gamma = weight + 1
```

两种模式初始有效 `gamma` 都为 1，但 state dict 中保存的参数语义不同。跨实现、跨配置加载 checkpoint 时必须保持该字段一致或显式转换；只比较初始 forward 数值无法发现参数化不兼容。

### 9.4 为什么 persistent 输出必须 viewless

Apex `FastLayerNormFN` 返回的 tensor 可能有非空 `._base`，即它是另一个 tensor 的 view。PP schedule 在把 stage 输出发给下游后可执行：

```text
deallocate_output_tensor(out)
  assert out._base is None
  out.data = empty([1])
```

这是“伪释放”：只丢弃不再需要的 data storage，保留 `grad_fn` 以便稍后 backward。对 view 修改 `.data` 既不能可靠释放底层 storage，也可能破坏别名关系，所以 schedule 明确拒绝 view。Persistent LN 路径因此调用：

```text
make_viewless_tensor(output, requires_grad=input.requires_grad, keep_graph=True)
```

`keep_graph=True` 保留到 Apex backward 的 autograd 边。这个转换不是数值计算，也不是为了 contiguous；它是 FusedLayerNorm 与 pipeline memory optimization 之间的接口契约。

## 10. Fused Vocab-parallel Cross Entropy

### 10.1 正确的张量契约

每个 TP rank 持有连续词表区间：

```text
rank r range : [r*V_p, (r+1)*V_p)
local logits : [L, B, V_p]
target       : [L, B]，值为 global vocab id
loss         : [L, B]
```

源码 wrapper docstring 把 local logits 最后一维写成 `hidden_size`，这是文档笔误；实现通过 `partition_vocab_size = logits.size(-1)` 和 `VocabUtility.vocab_range_from_per_partition_vocab_size()` 明确把它当作 vocab shard。

`LanguageModule.compute_language_model_loss()` 接收 labels `[B,L]`，先转置为 `[L,B]`；loss 返回后再转回 `[B,L]`。GPT 的 output layer 与最后阶段 loss 装配参见 [GPT 语言模型](gpt_language_model.md)。

### 10.2 前向数据流与 collective 批处理

```mermaid
sequenceDiagram
    participant R as 每个 TP rank
    participant G as TP ProcessGroup
    participant A as autograd ctx

    R->>R: logits shard [L,B,V_p] 转 FP32
    R->>R: local max [L,B]
    R->>G: all_reduce(MAX, logits_max)
    G-->>R: global max [L,B]
    R->>R: logits -= max；定位本 rank target
    R->>R: predicted [L,B]；sum_exp [L,B]
    R->>R: cat -> [2L,B]
    R->>G: all_reduce(SUM, cat tensor)
    G-->>R: global predicted + global sum_exp
    R->>R: loss = log(sum_exp)-predicted
    R->>R: local exp shard /= global sum_exp
    R->>A: save softmax shard、target_mask、masked_target
```

普通 vocab-parallel 实现依次执行 `MAX(logits_max)`、`SUM(predicted_logits)` 和 `SUM(sum_exp_logits)` 三次 TP all-reduce。融合版本把两个同形状的 SUM 张量沿第 0 维拼接，只发起一次 SUM，因此总 collective 次数从三次减为两次；传输的 SUM 元素总量没有减少。

前向数学为：

```text
m       = max over all TP vocab shards(logits)
z_r     = logits_r - m
picked_r= z_r[target] if target in rank r's range else 0
denom_r = sum(exp(z_r), dim=-1)

picked  = TP_SUM(picked_r)
denom   = TP_SUM(denom_r)
loss    = log(denom) - picked
softmax_r = exp(z_r) / denom
```

先做全局 MAX 保证数值稳定；target 只落在一个词表分片上，其他 rank 以 mask 把 `picked_r` 置零，SUM 后得到正确的全局 target logit。整个过程从不 all-gather `[L,B,V]`。

### 10.3 backward

```text
grad_r = softmax_r
if target in rank r:
    grad_r[target_local] -= 1
grad_r *= grad_output[..., None]
grad_r = grad_r.to(torch.bfloat16)
```

backward 只操作 local vocab shard，不需要 collective；每个 rank 返回 `[L,B,V_p]` 的 local logits gradient，target 没有梯度。

v0.10 fused 路径有两个需要显式记录的限制：

- `calculate_gradients()` 无条件把 gradient 转为 `torch.bfloat16`。它不是保持输入 dtype 的通用实现；使用 FP16/FP32 logits 前必须验证训练栈的 dtype 契约，不能把该开关视为无条件等价替换。
- 公共入口没有 `label_smoothing` 参数；基础 `tensor_parallel.vocab_parallel_cross_entropy()` 支持该参数，但 fused wrapper 不支持。需要 label smoothing 时应使用基础实现或扩展 fused API、数学和 backward。

此外，所有 TP ranks 必须以相同 microbatch 顺序进入两次 all-reduce；某个 rank 因空 batch、条件分支或异常跳过调用会造成 collective hang。target 必须是合法 global vocab id，当前入口也没有 `ignore_index` 语义。

## 11. Pipeline Parallel 时序

融合算子不直接发送 PP tensor，但它们处在每个 microbatch 的 forward/backward 临界路径中。以稳态 1F1B 为例：

```mermaid
sequenceDiagram
    participant Pk as PP stage k
    participant Pn as PP stage k+1
    participant Plast as 最后 PP stage

    Pk->>Pk: microbatch i<br/>LN -> Attention Softmax -> Bias+Activation
    Pk->>Pn: send_forward(activation_i)
    Pk->>Pk: 可选 pseudo-deallocate output.data
    Pn->>Plast: 后续 stage forward
    Plast->>Plast: output logits -> fused vocab CE<br/>TP MAX -> TP SUM
    Plast->>Plast: loss backward<br/>CE local backward
    Plast-->>Pn: send_backward(dActivation_i)
    Pn-->>Pk: send_backward(dActivation_i)
    Pk->>Pk: Softmax/LN/Activation custom backward
```

需要从时序上区分三类状态：

1. Bias+Activation、Softmax 和 LayerNorm 的 `ctx.saved_tensors` 必须跨越该 microbatch 的 forward/backward 间隔；1F1B 或 interleaving 不改变它们的数学含义，只改变驻留时长。
2. stage 输出发送后可以伪释放 data，但必须保留 `grad_fn`；这正是 persistent LayerNorm 输出转为 viewless 的原因。
3. fused Cross Entropy 仅在带 `post_process` 的最后 PP stage 执行。它的 TP collectives 发生在最后 stage 对应的 TP group 内，不跨 PP group。

在 interleaved pipeline 中，每个物理 rank 可能承载多个 virtual model chunks；同一 TP group 的各 rank 必须以一致的 chunk/microbatch 顺序进入 Cross Entropy collective。microbatch 数量与 ramp-up 规则参见 [Microbatch 调度](microbatch_scheduling.md)，PP/TP group 的构造参见 [并行运行时配置](parallel_runtime_configuration.md)。

推理时没有 backward，Bias+Activation 与 Softmax 的 autograd 保存可由 `torch.no_grad()` 消除；KV cache 使 `S_q` 常为 1，从而通常走 softmax fallback。KV cache 与 packed-sequence 参数的生命周期参见 [模型执行参数](model_execution_parameters.md)。

## 12. 关键交互汇总

| 上游组件 | 进入本模块前 | 本模块执行 | 离开本模块后 |
|---|---|---|---|
| TP Column/Row Linear | FC1 产生 feature shard 和可选 bias | Bias+Activation 在 local shard 上逐元素计算 | FC2 消费 `[... ,F/T]`；通信由 FC2 管理 |
| `DotProductAttention` | local heads 完成 `QK^T` 与基础 scale | 选择 CUDA 或 torch softmax | dropout 使用 TP RNG，随后与 local V 相乘 |
| Transformer Layer/Block | `ModuleSpec` 选择 local Apex norm | LN 维持输入形状并保存 backward 状态 | residual/BDA 或 PP stage output 消费 |
| GPT output/loss | output layer 产生 vocab shard，labels 已转置 | 两次 TP all-reduce 得到每-token loss | loss mask/reduction 与 pipeline backward 在外层完成 |
| MoE expert/shared expert | dispatcher 形成 `[N,H]`，FC1 产生 `[N,2F/T_x]` | GeGLU/SwiGLU | FC2 与 token unpermutation；EP 通信不在 fusion 内 |
| TE spec | TE 模块由 `ModuleSpec` 注入 | local LN/attention fusion 可能被绕过 | FP8、CP、packed sequence 由 TE 路径负责 |

## 13. 易错点与诊断建议

| 症状/误区 | 根因 | 建议 |
|---|---|---|
| 开启 `masked_softmax_fusion` 但 profiler 仍显示 torch softmax | dtype、`S_k`、对齐或 batch-per-block 条件不满足 | 记录 `[B,N_h/T,S_q,S_k]` 与 dtype，逐项核对 `is_kernel_available()` |
| causal kernel 得到错误 mask 语义 | fused causal 路径使用隐式上三角 mask，忽略定制 mask 内容 | 定制 mask 使用非 causal 类型/explicit masked path，或禁用 fusion |
| decode 时没有进入 fused causal kernel | `S_q=1` 不满足对齐条件，且 causal fused kernel要求方阵 | 这是预期 fallback；优先验证数值和端到端延迟 |
| `bias_gelu_impl(input, None)` 报错 | GELU helper 直接执行 bias 加法 | 普通 fused GELU 保持 `add_bias_linear=True`，或关闭该 fusion |
| GeGLU/SwiGLU `chunk` 后宽度错误 | FC1 local 最后一维不是偶数，或 checkpoint/TP 布局破坏 `[u,v]` | 构造时校验 `2F/T` 布局，保存/加载时保留 GLU shard 语义 |
| `view()` 报 stride 错误 | GeGLU/SwiGLU wrapper 只接受 view-compatible 2D/3D 输入 | 在明确的布局边界调用 `contiguous()`；不要在 fusion 内静默复制大 tensor |
| 开 FP8 input store 后梯度有偏差 | 保存的是 E4M3 量化 input，backward 再反量化 | 以 BF16 saved-input 作为精度基线，分别测 loss/grad 与显存收益 |
| 请求 persistent LN 却走 non-persistent | hidden size 不在白名单或 Apex persistent extension 不可用 | 检查 `self.persist_layer_norm` 的最终值，而不是只看 config |
| 加载 zero-centered gamma checkpoint 后结果漂移 | 保存参数是 `gamma-1` 而非有效 gamma | 保持配置一致，或在转换脚本中显式加/减 1 |
| PP 伪释放触发 `out._base` 断言 | stage 输出仍是 view | 保留 `make_viewless_tensor(..., keep_graph=True)` 契约，并加 PP 回归测试 |
| fused CE 与基础 CE 梯度 dtype 不同 | v0.10 fused backward 固定转 BF16 | 在启用开关前检查 logits/optimizer 精度；必要时修改为输入 dtype 并做数值测试 |
| TP 训练挂起在 loss | 各 TP rank 的 microbatch/分支顺序不一致 | 保证同一 TP group 对两个 all-reduce 的调用顺序、shape 和次数完全一致 |
| 无 mask fused softmax backward 异常 | `ScaledSoftmax.backward` 返回项数与 forward 输入数存在源码级不一致 | 为该分支加最小 forward+backward 测试，并修正返回 tuple 契约 |

调试性能时应同时查看 kernel 和 collective：Bias+Activation/Softmax/LN 的收益主要来自 launch/HBM；Cross Entropy 的收益主要来自少一次 collective latency。把总 step time 变化简单归因于“融合 kernel 更快”容易误判。

## 14. 贡献与扩展指南

### 14.1 新增或修改 fusion 的最小检查清单

1. **先固定数学契约**：写明输入/输出 shape、dtype、广播轴、in-place 行为和边界条件；GLU 必须写清最后一维减半。
2. **分离局部计算与分布式编排**：纯张量 helper 才使用 `@jit_fuser`；collective 在 wrapper 中显式调用，并注明 ProcessGroup 与调用顺序。
3. **保持 autograd 数量契约**：`backward()` 返回项数必须与 `forward()` 输入数一致；非 tensor/无梯度输入返回 `None`。
4. **最小化 saved tensors**：说明保存原 dtype、FP8 副本还是输出概率；同时评估 recompute 与 PP outstanding microbatches 下的峰值显存。
5. **提供可靠 fallback**：extension 不可用、shape 不支持或精度不匹配时，应有明确 fallback 或构造期错误；不要在首个长任务运行到一半才隐式失败。
6. **把配置校验放在 `TransformerConfig.__post_init__`**：尽早拒绝不支持的 activation/dtype/结构组合，避免各 rank 在不同位置失败。
7. **维护 `ModuleSpec` 边界**：local、Apex 与 TE 实现需共享构造和返回契约；不要让 Transformer Layer 针对某个 kernel 写死分支。
8. **保留 pipeline 兼容性**：任何可能成为 stage 输出的 tensor 都要测试 `._base is None` 与 `deallocate_output_tensor()`；不能通过 detach 修复，因为那会切断 backward。
9. **不混入 `legacy`**：变更、文档和调用者审查都限定 `megatron/core`。相同符号名在 legacy 中可能有不同 kernel 上限和 fallback 行为。

### 14.2 建议测试矩阵

| 维度 | 至少覆盖 |
|---|---|
| dtype | FP32 reference、FP16、BF16；SwiGLU 另测 FP8 saved input |
| activation | GELU、GeGLU、SwiGLU；bias 有/无；2D/3D；非 contiguous 输入的预期行为 |
| Softmax | causal、explicit mask、无 mask；kernel 可用/不可用边界；`S_q=1` decode；forward+backward |
| LayerNorm | persistent 白名单内/外；zero-centered gamma；新旧 Apex `memory_efficient` 签名；无 Apex fallback 装配 |
| CE | `T=1` 与 `T>1`；target 分布在不同 vocab shards；极端 logits；与基础实现逐 token loss/grad 对比 |
| 并行 | SP on/off、PP 1F1B/interleaving、最后 stage loss、collective 次序一致性 |
| 数值 | 输出、input grad、bias/weight grad；容差按 dtype 与 FP8 保存策略分别制定 |

性能测试至少报告 shape、dtype、PyTorch/Apex/TE 版本、warm-up、编译缓存状态、TP world size、kernel 路径命中率与 collective 次数。只报告单次 wall time 无法区分编译开销、fallback 和稳态性能。

## 15. 维护者速查

```text
要改 MLP 激活？
  TransformerConfig validation
    -> MLP.forward dispatch
      -> fused_bias_{gelu,geglu,swiglu}.py forward/backward
        -> dense + MoE callers

要改 Attention softmax？
  DotProductAttention score/scale
    -> FusedScaleMaskSoftmax.is_kernel_available
      -> CUDA wrappers + torch fallback
        -> causal/mask/decode tests

要改 LayerNorm？
  GPT/local ModuleSpec selection
    -> Apex capability detection
      -> persistent/non-persistent forward
        -> SP param attributes + PP viewless output

要改 fused CE？
  LanguageModule config branch
    -> VocabParallelCrossEntropy helpers
      -> TP MAX then batched SUM
        -> local BF16 backward + last-PP-stage schedule
```

相关模块的职责边界：

- 进程组、并行 rank 与 pipeline 配置：[并行运行时配置](parallel_runtime_configuration.md)
- TP linear、collective autograd 与基础词表交叉熵：[张量并行原语](tensor_parallel_primitives.md)
- Transformer 层、Attention/MLP/Block 装配：[Transformer Core](transformer_core.md)
- MoE 路由、token 通信和专家布局：[混合专家](mixture_of_experts.md)
- TE attention/norm/linear 与 FP8：[Transformer Engine 集成](transformer_engine_integration.md)
- GPT output layer、labels 与 loss：[GPT 语言模型](gpt_language_model.md)
- microbatch 数量与 ramp-up：[Microbatch 调度](microbatch_scheduling.md)
- DDP 参数/梯度 bucket：[分布式数据并行](distributed_data_parallel.md)
- GLU sharded state 与参数持久化：[分布式检查点](distributed_checkpointing.md)
