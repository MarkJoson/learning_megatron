# Transformer Core：Attention 与 MLP（Megatron Core v0.10 主线）

`transformer_core_attention_and_mlp` 是 MCore 单层 Transformer 的两条主计算路径：Attention 负责把 hidden state 投影为 Q/K/V、应用位置编码、执行 scaled dot-product attention 并维护推理 KV cache；MLP 负责两次 tensor-parallel linear 之间的 activation 或 gated activation。两者都通过 `ModuleSpec` 注入具体 linear、norm 和 attention backend，因此同一层骨架可以在原生 MCore TP、Transformer Engine（TE）、融合算子和 MoE 之间切换。

本文以源码标签 **`core_v0.10.0`** 为基线，只覆盖以下 MCore 主线文件：

- `megatron/core/transformer/attention.py`
- `megatron/core/transformer/dot_product_attention.py`
- `megatron/core/transformer/mlp.py`

本文不采用 `megatron/legacy` 的 attention、MLP、模型或推理实现。配置与 `ModuleSpec` 机制见 [Transformer Core 配置与组合](transformer_core_configuration_and_composition.md)，外层 `TransformerLayer`/`TransformerBlock` 的 residual、BDA、层分配与完整重计算见 [Transformer Layer 与 Block](transformer_core_layer_and_block.md)。

## 1. 设计动机

### 1.1 把稳定的数据流与可替换的 kernel 分开

Attention 的逻辑顺序长期稳定：QKV projection → RoPE → core attention → output projection；MLP 的逻辑顺序同样稳定：FC1 → activation/GLU → FC2。真正变化频繁的是每个插槽的实现：

- linear 可以是 MCore `ColumnParallelLinear`/`RowParallelLinear`，也可以是 TE wrapper；
- core attention 可以是本地 `DotProductAttention`，也可以是支持 CP、packed sequence 和 sliding window 的 `TEDotProductAttention`；
- Q/K 可以插入独立 norm；activation 可以走普通 PyTorch 或融合 GELU/GeGLU/SwiGLU；
- layer 的 MLP 插槽可以整体替换成 `MoELayer`。

因此三个文件只固定接口与张量契约，具体类型由 `SelfAttentionSubmodules`、`CrossAttentionSubmodules`、`MLPSubmodules` 和 `build_module()` 在构造期注入。贡献新 backend 时，应实现既有插槽协议，而不是在 `forward()` 中按具体类名添加分支。

### 1.2 让大矩阵乘尽量保持本地，让通信停留在线性层边界

标准 TP 组合把 QKV/FC1 做成 column parallel，把 attention output/FC2 做成 row parallel：

- column-parallel 输出直接保留 feature shard，不立即 gather；
- attention score、softmax、dropout、activation/GLU 都在本地 shard 上计算；
- row-parallel linear 在离开子层时合成本地 partial output。

所以 `Attention.forward()`、`DotProductAttention.forward()` 和 `MLP.forward()` 的正常路径都不直接调用 TP collective。通信由注入的 linear 或 TE attention 发起，具体 autograd 与 collective 对偶见 [张量并行原语](tensor_parallel_primitives.md)。

### 1.3 同一组件覆盖训练、重计算和增量推理

Attention 同时承担三种生命周期：

- 普通训练：保存 softmax/dropout 等 activation，供 backward 使用；
- selective recompute：只 checkpoint 内存密集的 core attention，不重复 QKV/output projection；
- 自回归推理：按 `layer_number` 惰性分配 KV cache，区分 prefill 与 decode；可选 flash decoding 将 RoPE、cache 更新和 attention 合并为一次 kernel。

MLP 则需要同时维护运行时高效布局与 checkpoint 的稳定逻辑布局，尤其是 gated FC1 在每个 TP rank 上物理存放 `[W_part; V_part]`，保存时必须重新表达成两组独立 shard。

## 2. 系统位置与模块边界

```mermaid
flowchart TB
    Sched["Pipeline schedule<br/>warmup · 1F1B · cooldown"]
    GPT["GPTModel<br/>embedding · RoPE 生成 · LM head"]
    Block["TransformerBlock<br/>当前 PP stage 的 layer 栈"]
    Layer["TransformerLayer<br/>norm · BDA · residual"]

    Spec["ModuleSpec / *Submodules<br/>构造期依赖注入"]
    Cfg["TransformerConfig<br/>结构 · 精度 · 并行策略"]

    SA["SelfAttention / CrossAttention<br/>QKV · RoPE · KV cache"]
    DPA["DotProductAttention<br/>score · mask · softmax · dropout · PV"]
    MLP["MLP<br/>FC1 · activation/GLU · FC2"]

    TP["TP linear / mappings<br/>AG · RS · AR"]
    TE["Transformer Engine<br/>CP · packed · FP8 · sliding window"]
    Fuse["Fused operations<br/>softmax · GELU · GeGLU · SwiGLU"]
    State["parallel_state<br/>TP · CP · PP · DP groups"]
    Exec["InferenceParams / PackedSeqParams"]

    Sched --> GPT --> Block --> Layer
    Layer --> SA --> DPA
    Layer --> MLP
    Spec -.-> SA
    Spec -.-> DPA
    Spec -.-> MLP
    Cfg --> SA
    Cfg --> DPA
    Cfg --> MLP
    TP --> SA
    TP --> MLP
    TE -. "替换 DPA/linear" .-> SA
    Fuse --> DPA
    Fuse --> MLP
    State --> TP
    State --> TE
    Exec --> SA
```

本模块负责：

- 计算每个 TP rank 的 attention head/query-group/FFN 局部形状；
- 生成 self/cross-attention 的 Q/K/V；
- 编排 RoPE、KV cache、core attention 与 output projection；
- 实现本地 scaled dot-product attention；
- 实现 dense MLP 的 activation/GLU 与 gated checkpoint 映射；
- 保持所有子层返回值与 `TransformerLayer` 的 BDA 接口兼容。

本模块不负责：

- 创建 TP/CP/PP/DP process group；见 [并行运行时配置](parallel_runtime_configuration.md)；
- pipeline activation/gradient 的 `send`/`recv` 与 1F1B 调度；microbatch 数量见 [微批调度](microbatch_scheduling.md)；
- residual、bias-dropout-add 与 final norm；见 [Transformer Layer 与 Block](transformer_core_layer_and_block.md)；
- TE 的 CP、FP8、版本适配与 fused attention；见 [Transformer Engine 集成](transformer_engine_integration.md)；
- DDP 参数梯度 bucket 与同步；见 [分布式数据并行](distributed_data_parallel.md)；
- MoE routing、token dispatch 和 expert collective；见 [混合专家](mixture_of_experts.md)。

## 3. 入口符号与关键调用关系

| 文件 | 入口符号 | 职责 | 主要输出 |
|---|---|---|---|
| `attention.py` | `SelfAttentionSubmodules` | 声明 `linear_qkv`、`core_attention`、`linear_proj`、可选 Q/K norm 插槽 | 构造描述 |
| `attention.py` | `CrossAttentionSubmodules` | 声明 `linear_q`、`linear_kv`、`core_attention`、`linear_proj` 插槽 | 构造描述 |
| `attention.py` | `Attention` | self/cross 共用骨架：RoPE、cache、重计算、core attention、output projection | `(output, bias)` |
| `attention.py` | `SelfAttention` | 从同一 `hidden_states` 生成 Q/K/V，支持 MHA/GQA/MQA 与可选 QK norm | `query, key, value` |
| `attention.py` | `CrossAttention` | 从 decoder state 生成 Q，从 context 生成 K/V | `query, key, value` |
| `dot_product_attention.py` | `DotProductAttention` | 本地 score、mask/softmax、dropout、`P·V` | local context tensor |
| `mlp.py` | `MLPSubmodules` | 声明 `linear_fc1`、`linear_fc2` 插槽 | 构造描述 |
| `mlp.py` | `MLP` | FC1 → activation/GLU → FC2；返回延迟 bias | `(output, output_bias)` |
| `mlp.py` | `apply_swiglu_sharded_factory()` | 把 gated FC1 的两半映射为独立 checkpoint shards | `ShardedTensorFactory` |

运行时主调用链为：

```text
pipeline schedule
  -> GPTModel.forward
     -> TransformerBlock.forward
        -> TransformerLayer.forward
           -> SelfAttention.forward
              -> SelfAttention.get_query_key_value_tensors
              -> Attention._adjust_key_value_for_inference       # 仅推理状态非空
              -> apply_rotary_pos_emb                            # 非 flash-decode
              -> DotProductAttention.forward 或 TEDotProductAttention.forward
              -> linear_proj
           -> self_attn_bda + residual
           -> CrossAttention.forward                             # 可选
           -> cross_attn_bda + residual
           -> MLP.forward 或 MoELayer.forward
              -> linear_fc1
              -> fused/unfused activation 或 GLU
              -> linear_fc2
           -> mlp_bda + residual
```

构造期组件交互如下：

```mermaid
flowchart LR
    LayerSpec["TransformerLayer ModuleSpec"] --> BuildLayer["build_module"]
    BuildLayer --> Layer["TransformerLayer"]
    Layer --> BuildSA["build_module(self_attention)"]
    Layer --> BuildMLP["build_module(mlp)"]

    BuildSA --> SA["SelfAttention"]
    SASub["SelfAttentionSubmodules"] --> SA
    SA --> QKV["linear_qkv"]
    SA --> Core["core_attention"]
    SA --> Proj["linear_proj"]
    SA --> QKNorm["q_layernorm / k_layernorm"]

    BuildMLP --> MLP["MLP"]
    MLPSub["MLPSubmodules"] --> MLP
    MLP --> FC1["linear_fc1"]
    MLP --> FC2["linear_fc2"]
```

## 4. 配置、不变量与统一记号

### 4.1 记号

| 记号 | 含义 |
|---|---|
| `S_q`, `S_k` | query 与 key/value sequence length |
| `B` | 当前 microbatch size |
| `H` | `hidden_size` |
| `H_in` | MLP 的 `input_size`，默认等于 `H` |
| `F` | `ffn_hidden_size` |
| `T` | tensor model parallel world size |
| `C` | context parallel world size |
| `N_h` | `num_attention_heads` |
| `N_g` | `num_query_groups`；MHA 为 `N_g=N_h`，MQA 为 `N_g=1` |
| `D` | `kv_channels`，即每个 Q/K/V head 的宽度 |
| `Q` | query projection 全局宽度，`Q=N_h·D` |
| `K` | 单个 K 或 V projection 的全局宽度，`K=N_g·D` |
| `S_l` | SP/CP 后 layer 边界上的本地 sequence 长度 |
| `N_token` | packed THD 中所有逻辑序列的有效 token 总数 |

除非另有说明，hidden state 使用 sequence-major 布局：

```text
hidden_states : [S_q, B, H]
layer output  : [S_q, B, H]
```

当 SP 开启时，layer 边界常见布局是 `[S_l,B,H]`，其中 TP linear 在内部沿第一维 AllGather/ReduceScatter；当 CP 同时开启时，常见 `S_l=S/(C·T)`。本文 attention core 的形状写逻辑上进入 core attention 后的本地 TP/CP 布局。

### 4.2 关键构造约束

| 约束 | 原因 | 失败位置/表现 |
|---|---|---|
| `N_h % T == 0` | 每个 TP rank 持有整数个 query heads | `divide()` 构造期失败 |
| `N_g % T == 0` | 每个 TP rank 持有整数个 query groups | `divide()` 构造期失败 |
| `N_h % N_g == 0` | 每组必须对应整数个 query heads | QKV reshape/split 无法成立 |
| cross-attention 要求 `N_g == N_h` | v0.10 `CrossAttention` 不支持 GQA | 构造时 `ValueError` |
| local `DotProductAttention` 要求 `C == 1` | CP 通信只在 TE backend 实现 | 构造时 assertion |
| local `DotProductAttention` 要求 `window_size is None` | sliding window 只由 TE backend 支持 | 构造时 assertion |
| packed sequence 不可进入 local DPA | 本地实现没有 THD 边界语义 | forward assertion |
| local DPA 不接受 `attention_bias` | 只实现 mask + scaled softmax | forward assertion |
| `flash_decode` 与 FP8 互斥 | v0.10 配置不支持组合 | `TransformerConfig` 校验失败 |
| fusion 激活只支持 GELU/GeGLU/SwiGLU | 只有对应 fused implementation | `MLP.forward()` 抛 `ValueError` |

完整默认值、精度组合与校验规则见 [Transformer Core 配置与组合](transformer_core_configuration_and_composition.md)。

## 5. Attention 公共骨架

### 5.1 构造期派生量

`Attention.__init__()` 先计算全局和本地宽度：

```text
query_projection_size              = Q = N_h * D
kv_projection_size                 = K = N_g * D
hidden_size_per_attention_head     = D
num_attention_heads_per_partition  = N_h / T
num_query_groups_per_partition     = N_g / T
```

随后构造两个共用插槽：

- `core_attention`：收到 `config`、`layer_number`、`attn_mask_type`、`attention_type` 与 `cp_comm_type`；
- `linear_proj`：逻辑输入 `Q`、输出 `H`，设置 `input_is_parallel=True`、`skip_bias_add=True` 和 `tp_comm_buffer_name='proj'`。

标准 local spec 中 `linear_proj` 是 row-parallel linear。它接收 `[S_q,B,Q/T]` 的 local context，返回 `[S_q,B,H]` 与延迟 bias；SP 开启时，其输出通常是 `[S_l,B,H]`。

### 5.2 `Attention.forward()` 的统一流程

```mermaid
flowchart TD
    In["hidden_states [S_q,B,H]"]
    QKV["get_query_key_value_tensors"]
    Fast{"flash_decode 且<br/>已有本层 cache?"}
    Flash["flash_attn_with_kvcache<br/>RoPE + cache update + attention"]
    Cache["_adjust_key_value_for_inference<br/>分配/追加/切片 cache"]
    Packed{"PackedSeqParams?"}
    THD["squeeze dummy batch<br/>[N_token,heads,D]"]
    Rope["apply_rotary_pos_emb<br/>Q 与 K"]
    Recomp{"selective recompute<br/>且 training?"}
    Ckpt["tensor_parallel.checkpoint(core_attention)"]
    Core["core_attention"]
    Format{"packed 且<br/>qkv_format == thd?"}
    Restore["THD output reshape<br/>[N_token,1,Q/T]"]
    Proj["linear_proj"]
    Out["output [S_q,B,H], bias"]

    In --> QKV --> Fast
    Fast -- 是 --> Flash --> Proj
    Fast -- 否 --> Cache --> Packed
    Packed -- 是 --> THD --> Rope
    Packed -- 否 --> Rope
    Rope --> Recomp
    Recomp -- 是 --> Ckpt --> Format
    Recomp -- 否 --> Core --> Format
    Format -- 是 --> Restore --> Proj
    Format -- 否 --> Proj
    Proj --> Out
```

接口要点：

- `hidden_states` 始终提供 query 来源；`key_value_states` 只供 cross-attention 生成 K/V；
- 普通 RoPE 使用 `rotary_pos_emb`，传入单个 tensor 时 self-attention 会复制为 `(q_pos_emb,k_pos_emb)`；
- `flash_decode=True` 时 `rotary_pos_emb` 被禁用，调用方必须提供预计算 `rotary_pos_cos`/`rotary_pos_sin`；非 flash 路径反过来要求 cos/sin 为 `None`；
- `Attention.forward()` 返回二元组 `(output,bias)`，bias 留给外层 BDA；不能把它当作只返回 tensor 的 `nn.Module`；
- `DotProductAttention.forward()` 只返回 local context tensor，二元组协议由外层 output projection 建立。

## 6. Self-attention：MHA、GQA 与 QK norm

### 6.1 QKV projection 与精确形状

`SelfAttention.linear_qkv` 的逻辑输入/输出宽度为：

```text
H -> Q + 2K = N_h*D + 2*N_g*D
```

标准 column-parallel spec 设置 `gather_output=False`，所以每个 TP rank 得到：

```text
mixed_qkv : [S_q, B, (Q + 2K)/T]
```

代码将最后一维先按 query group 重排，再切成 Q/K/V：

```text
[S_q,B,(Q+2K)/T]
  -> [S_q,B,N_g/T,(N_h/N_g + 2)*D]
  -> query [S_q,B,N_g/T,(N_h/N_g)*D]
     key   [S_q,B,N_g/T,D]
     value [S_q,B,N_g/T,D]
  -> query [S_q,B,N_h/T,D]
```

```mermaid
flowchart LR
    X["hidden_states<br/>[S_q,B,H]"]
    L["linear_qkv<br/>ColumnParallel"]
    M["mixed_qkv<br/>[S_q,B,(Q+2K)/T]"]
    G["view by query group<br/>[S_q,B,N_g/T,(N_h/N_g+2)D]"]
    Split["SplitAlongDim 或 torch.split"]
    Qn["Q<br/>[S_q,B,N_h/T,D]"]
    Kn["K<br/>[S_q,B,N_g/T,D]"]
    Vn["V<br/>[S_q,B,N_g/T,D]"]

    X --> L --> M --> G --> Split
    Split --> Qn
    Split --> Kn
    Split --> Vn
```

若安装 TE，`SplitAlongDim` 可替代 `torch.split`；这只改变切分实现，不改变张量语义。

### 6.2 MHA、GQA、MQA

| 模式 | `N_g` | 每个 TP rank 的 K/V heads | core attention 前处理 |
|---|---:|---:|---|
| MHA | `N_h` | `N_h/T` | K/V 与 Q head 一一对应 |
| GQA | `1 < N_g < N_h` | `N_g/T` | 每个 K/V group 服务 `N_h/N_g` 个 query heads |
| MQA | `1` | `1`；按本实现的 `N_g % T == 0` 约束只能取 `T=1` | 单个 K/V group 服务所有 query heads |

本地 `DotProductAttention` 在 `N_h/N_g > 1` 时用 `repeat_interleave(dim=2)` 扩展 K/V，使其第三维匹配 `N_h/T`。这会简化后续 batched GEMM，但可能产生额外内存流量；不能把 GQA 的 cache 第三维误写成 query head 数，cache 仍只存 `N_g/T` 个 groups。

### 6.3 Q/K LayerNorm 与一致性测试

若 spec 提供 `q_layernorm`/`k_layernorm`，norm 只沿最后的 head dimension `D` 执行：

```text
Q norm input : [S_q,B,N_h/T,D]
K norm input : [S_q,B,N_g/T,D]
```

`config.test_mode=True` 时，`run_realtime_tests()` 会把 Q/K norm 的 weight 和 bias 分别在 DP group、TP group 上执行 `torch.distributed.all_gather`，再做逐元素一致性断言。这是诊断静默硬件/通信错误的测试路径，不属于正常训练通信。自定义 Q/K norm 若没有 `.weight`/`.bias` 属性，会与该测试协议不兼容。

## 7. Cross-attention

v0.10 cross-attention 不支持 GQA，构造期要求 `N_g=N_h`，因此 `Q=K=N_h·D`。

```text
key_value_states [S_k,B,H]
  -> linear_kv: [S_k,B,2Q/T]
  -> view:      [S_k,B,N_h/T,2D]
  -> split: K,V [S_k,B,N_h/T,D]

hidden_states [S_q,B,H]
  -> linear_q: [S_q,B,Q/T]
  -> view: Q   [S_q,B,N_h/T,D]
```

```mermaid
flowchart LR
    H["decoder hidden<br/>[S_q,B,H]"] --> LQ["linear_q"] --> Q["Q [S_q,B,N_h/T,D]"]
    C["context<br/>[S_k,B,H]"] --> LKV["linear_kv"] --> Split["split last dim"]
    Split --> K["K [S_k,B,N_h/T,D]"]
    Split --> V["V [S_k,B,N_h/T,D]"]
    Q --> Core["core_attention"]
    K --> Core
    V --> Core
    Core --> Proj["linear_proj"] --> O["[S_q,B,H], bias"]
```

`key_value_states` 对 cross-attention 是必需输入；传 `None` 通常会在 `linear_kv` 处失败。贡献调用方应在 layer/spec 边界验证上下文，而不要依赖深层 GEMM 错误提示。

## 8. `DotProductAttention` 实现

### 8.1 后端能力边界

| 能力 | local `DotProductAttention` | `TEDotProductAttention` |
|---|---|---|
| MHA/GQA | 支持 | 支持，受 TE 版本约束 |
| Context Parallel | 不支持，要求 `C=1` | 支持 `p2p`、`all_gather`、`a2a`、分层组合 |
| Packed THD | 不支持 | 支持 |
| Sliding window | 不支持 | 支持，受 TE 版本约束 |
| `attention_bias` | 不支持 | 支持 post-scale bias，受 TE 版本约束 |
| fused mask/softmax | 使用 MCore `FusedScaleMaskSoftmax` | 由 TE attention kernel 处理 |

需要右栏能力时，通过 spec 替换 backend；不要绕过 local DPA 的 assertion。TE 的版本门控和 CP 通信方式见 [Transformer Engine 集成](transformer_engine_integration.md)。

### 8.2 Score、softmax 与 context 的形状

若 GQA 已将 K/V 扩展为 query head 数，则：

```text
Q : [S_q,B,N_h/T,D]
K : [S_k,B,N_h/T,D]
V : [S_k,B,N_h/T,D]
```

计算过程为：

```text
Q -> [S_q,B*N_h/T,D]
K -> [S_k,B*N_h/T,D]

scores = Q * K^T * softmax_scale
scores : [B,N_h/T,S_q,S_k]

probs = softmax(mask(scores))
probs : [B,N_h/T,S_q,S_k]

context = probs * V
context : [S_q,B,N_h/T,D]
        -> [S_q,B,Q/T]
```

默认 `softmax_scale=1/sqrt(D)`。如果设置 `apply_query_key_layer_scaling`，构造函数还会按 1-based `layer_number` 调整进入 GEMM 和 `FusedScaleMaskSoftmax` 的 scale 协议；不要在外层再次手工乘 layer number。

```mermaid
flowchart LR
    Q["Q [S_q,B,N_h/T,D]"]
    K["K [S_k,B,N_h/T,D]"]
    Buf["global memory buffer<br/>[B*N_h/T,S_q,S_k]"]
    BMM1["torch.baddbmm<br/>QK^T"]
    Scores["scores<br/>[B,N_h/T,S_q,S_k]"]
    SM["FusedScaleMaskSoftmax"]
    Drop["attention dropout"]
    V["V [S_k,B,N_h/T,D]"]
    BMM2["torch.bmm<br/>P·V"]
    Ctx["context<br/>[S_q,B,Q/T]"]

    Q --> BMM1
    K --> BMM1
    Buf --> BMM1 --> Scores --> SM --> Drop --> BMM2
    V --> BMM2 --> Ctx
```

`parallel_state.get_global_memory_buffer()` 只复用当前进程的临时 score buffer，不是共享内存，也不产生 collective。

### 8.3 Mask、softmax 与 dropout RNG

`FusedScaleMaskSoftmax` 在 `[B,N_h/T,S_q,S_k]` 上组合 scale、mask 和 softmax；根据 dtype、形状和 fusion 配置选择 fused CUDA 或 PyTorch fallback。细节见 [融合 Transformer 操作](fused_transformer_operations.md)。

一个重要的 v0.10 事实是：`DotProductAttention.forward()` 接受运行时 `attn_mask_type`，但本地实现并不使用它；实际 mask type 在构造 `FusedScaleMaskSoftmax` 时由 `self.attn_mask_type` 固定。不要假设推理路径临时传入 `AttnMaskType.no_mask` 会重新配置 local softmax；调用方仍需保证 `attention_mask` 与所选 backend 的 decode 语义一致。

attention dropout 的 RNG 路径为：

- `sequence_parallel=False`：在 `tensor_parallel.get_cuda_rng_tracker().fork()` 中执行，使模型并行 RNG 流受 tracker 管理；
- `sequence_parallel=True`：直接调用 dropout，使用当前 SP 布局对应的 RNG 流。

修改 dropout 位置或重计算边界时，必须验证同一 seed 下 TP/SP 的可复现性；只比较单 rank 输出不足以发现 RNG stream 错位。

## 9. RoPE 与 packed sequence

### 9.1 普通布局

非 flash-decode 时，`Attention.forward()` 对 Q、K 分别调用 `apply_rotary_pos_emb()`，V 不应用 RoPE。普通训练中 Q/K 的位置范围通常分别覆盖 `S_q`/`S_k`；推理 cache 路径会先按 offset 调整位置切片。

### 9.2 Packed THD

当 `packed_seq_params` 非空时，输入通常带 dummy batch 维：

```text
Q : [N_token,1,N_h/T,D] -> squeeze(1) -> [N_token,N_h/T,D]
K/V: [N_token,1,N_g/T,D] -> squeeze(1) -> [N_token,N_g/T,D]
```

RoPE 优先使用 `cu_seqlens_q_padded`/`cu_seqlens_kv_padded`，为空时回退到 `cu_seqlens_q`/`cu_seqlens_kv`。这些 cumulative lengths 防止不同逻辑序列的位置编码和 attention 越界串联。

core attention 必须是支持 THD 的 TE backend。本地 DPA 会立即 assertion。若 `qkv_format == 'thd'`，TE 输出 `[N_token,N_h/T,D]` 后，外层恢复为：

```text
[N_token,N_h/T,D] -> [N_token,1,Q/T] -> linear_proj
```

dummy batch `1` 只是接口占位，不是真实 microbatch size。参数字段与调用方协议详见 [模型执行参数](model_execution_parameters.md)。

## 10. 推理 KV cache 与 flash decoding

### 10.1 Cache 所有权和形状

`InferenceParams.key_value_memory_dict` 以 1-based `layer_number` 为 key。某层第一次收到 `inference_params` 时，在当前 CUDA device 惰性分配：

```text
key_memory   : [S_max,B_max,N_g/T,D]
value_memory : [S_max,B_max,N_g/T,D]
```

单层、单 TP rank 的近似 cache 大小为：

```text
2 * S_max * B_max * (N_g/T) * D * element_size
```

PP rank 只为本 stage 上的层分配 cache；TP rank 只保存自己的 query-group shard；DP replicas 各自维护请求状态。该路径不在 TP/DP/PP group 上同步 cache。

### 10.2 非 flash 路径

设当前输入要写入 `[sequence_start:sequence_end, batch_start:batch_end]`：

```text
sequence_start = inference_params.sequence_len_offset
sequence_end   = sequence_start + current_sequence_length
batch_start    = inference_params.batch_size_offset
batch_end      = batch_start + current_batch_size
```

代码先写入当前 K/V，再返回从位置 0 到 `sequence_end` 的完整 prefix view。非 flash 路径 cache 中保存的是尚未应用 RoPE 的 K；随后：

- Q 的 RoPE 位置切成 `[sequence_start:sequence_end]`；
- K 的 RoPE 位置切成 `[:sequence_end]`；
- 对当前 Q 和完整 cached K 应用 RoPE，再进入 core attention。

当 `sequence_len_offset > 0` 时，公共路径把运行时 `attn_mask_type` 改为 `no_mask`。这假设 prefill 后通常进行单 token decode；若一次追加多个 token，必须重新验证 chunk 内 causal mask，而不能直接套用单 token 语义。

### 10.3 Flash decode 的两阶段行为

```mermaid
sequenceDiagram
    participant Gen as 生成循环
    participant Attn as Attention.forward
    participant Cache as 本层 KV cache
    participant Core as core_attention
    participant Flash as flash_attn_with_kvcache
    participant Proj as linear_proj

    rect rgb(238, 246, 255)
        Note over Gen,Proj: Prefill：cache 中还没有 layer_number
        Gen->>Attn: prompt + cos/sin + InferenceParams(offset=0)
        Attn->>Attn: linear_qkv
        Attn->>Attn: 先对 Q/K 应用 RoPE
        Attn->>Cache: 分配并写入已旋转 K、原始 V
        Attn->>Core: prompt attention
        Core-->>Proj: context
        Proj-->>Gen: output, bias
    end

    rect rgb(255, 246, 235)
        Note over Gen,Proj: Decode：cache 中已有 layer_number
        Gen->>Attn: 新 token + cos/sin + sequence offset
        Attn->>Attn: linear_qkv
        Attn->>Flash: Q/K/V + cache + cache_seqlens
        Flash->>Flash: RoPE + 写 cache + attention
        Flash-->>Proj: context
        Proj-->>Gen: output, bias
    end
```

decode 快速分支在 `_adjust_key_value_for_inference()` 之前返回，因此绕过 `core_attention`。`flash_attn_with_kvcache` 必须来自 `flash-attn` 包；缺失时会 assertion。调用方还必须满足 kernel 对 `sequence_len_offset/cache_seqlens`、dtype、device、连续性和 cos/sin 的要求。

### 10.4 Offset 与容量不变量

- `sequence_end <= S_max`、`batch_end <= B_max`；源码使用 `assert`，生产服务不能把它当作唯一容量保护；
- 调用方负责在每个 decode step 后推进 `sequence_len_offset`，在 batch 分片时正确推进/复位 `batch_size_offset`；
- `layer_number` 必须在同一请求 cache 中唯一，否则两个层会错误共享缓冲区；
- beam reorder 或 batch swap 必须同步重排所有本层 cache，相关协议见 [模型执行参数](model_execution_parameters.md)；
- flash prefill 的 K 已应用 RoPE，而普通 cache 的 K 未应用 RoPE；不能在同一请求中无协议地切换两种缓存格式。

## 11. Selective activation recomputation

当 `config.recompute_granularity == 'selective'` 且模块处于 training 模式时，`Attention` 用 `tensor_parallel.checkpoint()` 包住 `core_attention`：

```text
不在 selective checkpoint 内：QKV projection、Q/K norm、RoPE、output projection
在 selective checkpoint 内：QK^T、mask/softmax、attention dropout、P·V
```

这样避免长期保存 `[B,N_h/T,S_q,S_k]` 级别的 score/prob activation，同时不重复代价较大的 projection GEMM。backward 会按 checkpoint RNG 协议重放 attention dropout。

```mermaid
flowchart LR
    QKV["QKV + RoPE<br/>保留 checkpoint 输入"] --> CP["checkpoint boundary"]
    CP --> Scores["QK^T"] --> Softmax["mask + softmax"] --> Drop["dropout"] --> PV["P·V"]
    PV --> Proj["output projection"]
    Bwd["backward"] -. "重放 boundary 内部" .-> Scores
```

`recompute_granularity='full'` 的整层/层块 checkpoint 属于 `TransformerBlock`，不由这里实现；两种边界不要叠加理解。完整策略见 [Transformer Layer 与 Block](transformer_core_layer_and_block.md)。

## 12. MLP 实现

### 12.1 构造与张量形状

`MLP(input_size=None)` 默认令 `H_in=H`。若 `gated_linear_unit=False`，FC1 全局输出宽度为 `F`；若为 `True`，构造时先把 FC1 宽度扩大到 `2F`，activation 后再恢复为 `F`。

标准 dense TP spec 的形状为：

| 阶段 | non-gated | gated | 关键 linear 参数 |
|---|---|---|---|
| 输入 | `[S,B,H_in]` | `[S,B,H_in]` | — |
| FC1 local 输出 | `[S,B,F/T]` | `[S,B,2F/T]` | `gather_output=False`, `skip_bias_add=True`, buffer `fc1` |
| activation 后 | `[S,B,F/T]` | `[S,B,F/T]` | gated 为 `act(x0)*x1` |
| FC2 local 输入 | `[S,B,F/T]` | `[S,B,F/T]` | `input_is_parallel=True`, buffer `fc2` |
| FC2 逻辑输出 | `[S,B,H]` | `[S,B,H]` | `skip_bias_add=True` |
| 返回 bias | `[H]` 或 `None` | `[H]` 或 `None` | 交给外层 BDA |

```mermaid
flowchart LR
    X["hidden_states<br/>[S,B,H_in]"] --> FC1["linear_fc1<br/>ColumnParallel"]
    FC1 --> Mode{"gated?"}
    Mode -- 否 --> Act["activation<br/>[S,B,F/T]"]
    Mode -- 是 --> Split["split [x0,x1]<br/>各 [S,B,F/T]"]
    Split --> GLU["activation(x0) * x1"]
    Act --> FC2["linear_fc2<br/>RowParallel"]
    GLU --> FC2
    FC2 --> O["output [S,B,H]<br/>output_bias [H] or None"]
```

`is_expert` 只原样传给两个 linear spec，用于切换 expert 参数与通信语义；dense `MLP.forward()` 本身不做 routing 或 AllToAll。MoE 细节应从 [混合专家](mixture_of_experts.md) 继续阅读。

### 12.2 Bias 与 activation 路径

FC1 设置 `skip_bias_add=True`，因此 MLP 必须在 activation 前显式消费 `bias_parallel`：

| 配置 | 执行路径 |
|---|---|
| 非融合、non-gated | 若 bias 非空先相加，再调用 `activation_func` |
| 非融合、gated | 先加 bias，沿最后一维 `torch.chunk(...,2)`，执行 `activation_func(x0)*x1` |
| 融合、GELU、non-gated | `bias_gelu_impl`；要求 `add_bias_linear=True` |
| 融合、GELU、gated | `bias_geglu_impl` |
| 融合、SiLU、gated | `bias_swiglu_impl`，可使用 `activation_func_fp8_input_store` |

其他 `bias_activation_fusion=True` 的 activation 组合会抛 `ValueError`。融合 kernel 的保存张量和 backward 语义见 [融合 Transformer 操作](fused_transformer_operations.md)。

FC2 同样设置 `skip_bias_add=True`。返回的 `output_bias` 不在 `MLP` 内相加，因为外层 `mlp_bda` 可以把 bias、dropout 和 residual add 融合。自定义 FC2 若提前加 bias 但仍返回非空 bias，会造成重复加法。

### 12.3 Gated FC1 的 sharded checkpoint

TP rank 的 gated FC1 本地 axis 0 物理布局是：

```text
[W_part ; V_part]
```

如果直接按每 rank 的连续块保存，全局 shard 顺序会变成 `[W0,V0,W1,V1,...]`，不符合两半分别组成完整逻辑权重的 checkpoint 布局。`MLP.sharded_state_dict()` 因此对 gated `linear_fc1.weight` 和可选 bias 应用 `apply_swiglu_sharded_factory()`。

```mermaid
flowchart LR
    Local["local parameter<br/>[W_part; V_part]"] --> Factory["ShardedTensorFactory"]
    Factory --> Chunk["save build_fn<br/>chunk axis 0"]
    Chunk --> W["W shard<br/>offset = rank_offset"]
    Chunk --> V["V shard<br/>offset = rank_offset + axis_frag"]
    W --> Store["同一 checkpoint key<br/>总 fragmentation = 2*axis_frag"]
    V --> Store
    Store --> Merge["load merge_fn<br/>torch.cat"] --> Local
```

实现还支持 distributed optimizer 只交付一段一维 `flattened_range`：build function 分别计算该 slice 与 W/V 两半的交集，使用 `ShardedTensor.from_rank_offsets_flat()` 创建非空子 shard，并校验输出元素数严格等于输入 slice。修改 gated 参数物理布局时，必须同时更新普通与 flattened save/load 路径。

尽管 helper 名为 `apply_swiglu_sharded_factory`，v0.10 的触发条件是 `config.gated_linear_unit`，因此 GeGLU 等 gated FC1 也使用该布局转换。

## 13. 进程组、通信原语与局部时序

### 13.1 通信职责表

| 并行域 | 本模块如何使用 | 典型原语 | 实际发起者 |
|---|---|---|---|
| TP group | 计算本地 heads/groups/FFN shard；连接 column/row linear | `all_reduce`、第一维 `all_gather`/`reduce_scatter` | MCore TP linear 或 TE linear；DPA/MLP 算术本身不发 collective |
| CP group | 让本地 query 访问全局 K/V context | ring P2P、`all_gather`、`all_to_all`、分层组合 | 仅 `TEDotProductAttention`；local DPA 要求 `C=1` |
| PP group | 决定哪些层在当前 rank，跨 stage 传 activation/gradient | `send`/`recv`、`isend`/`irecv` 等 | pipeline schedule，不是 Attention/MLP |
| DP group | 同步复制参数的梯度 | bucket `all_reduce`/`reduce_scatter` | DDP；正常 forward 不调用 |
| DP + TP 测试组 | 比较 Q/K norm 参数副本 | `all_gather` | `SelfAttention.run_realtime_tests()`，仅 `test_mode` |
| EP/ETP group | expert token/参数布局 | `all_to_all`、AG/RS 等 | MoE dispatcher/expert backend；`MLP` 只传 `is_expert` |

### 13.2 标准 TP/SP forward

不开 SP 时，标准 attention/MLP 组合大致为：

```text
ColumnParallel forward : 输入在 TP ranks 复制，输出保留 feature shard；通常不做 forward gather
local attention/act    : 无 collective
RowParallel forward    : 对 partial output 做 TP AllReduce(SUM)
```

开 SP 时，sequence 轴也由 TP group 分片：

```mermaid
sequenceDiagram
    participant X as local hidden [S/T,B,H]
    participant Col as QKV 或 FC1 ColumnParallel
    participant TP as TP group
    participant Local as Attention core 或 activation
    participant Row as Proj 或 FC2 RowParallel
    participant Y as local output [S/T,B,H]

    X->>Col: sequence shard
    Col->>TP: AllGather(first dim)
    TP-->>Col: [S,B,H] 输入
    Col->>Local: feature shard
    Local->>Row: local context/FFN shard
    Row->>TP: ReduceScatter(first dim, SUM)
    TP-->>Y: sequence shard
```

反向中，collective 与 dgrad/wgrad GEMM 有相应对偶并可异步重叠。具体 handle、CUDA stream、`CUDA_DEVICE_MAX_CONNECTIONS` 和 gradient accumulation fusion 约束见 [张量并行原语](tensor_parallel_primitives.md)。

### 13.3 TP 与 CP 同时开启

此组合必须使用 TE attention。典型 layer 边界为 `[S/(C·T),B,H]`：

1. TP column linear 沿 TP group AllGather 第一维，得到当前 CP rank 的 `[S/C,B,...]` Q/K/V；
2. `TEDotProductAttention` 沿 CP group 移动 K/V 或重排 head/sequence，为本地 `[S/C,...]` query 覆盖全局 context；
3. output projection 沿 TP group ReduceScatter，恢复 `[S/(C·T),B,H]`。

TP group 与 CP group 是两条正交通信轴。不能用 TP AllGather 代替 CP context exchange，也不能让 local DPA 在 `C>1` 时只看局部 K/V。

## 14. Pipeline 与 microbatch 时序

Attention 和 MLP 是 stage-local 计算，不持有 pipeline clock。对一个 microbatch，当前 stage 的顺序是固定的：

```mermaid
sequenceDiagram
    participant Prev as 前一 PP stage
    participant S as 当前 PP stage / schedule
    participant A as Attention
    participant M as MLP
    participant Next as 后一 PP stage

    Prev->>S: recv activation(m)
    S->>A: layer forward(m)
    A-->>S: attention output,bias
    S->>S: BDA + residual
    S->>M: MLP forward(m)
    M-->>S: MLP output,bias
    S->>S: BDA + residual
    S->>Next: send activation(m)
    Note over S: steady 1F1B 中可切换到较早 microbatch 的 backward
    Next-->>S: recv dActivation(k)
    S->>M: backward(k)
    S->>A: backward(k)，selective 模式会重放 core attention
    S-->>Prev: send dActivation(k)
```

时序含义：

- warmup/steady/cooldown、microbatch 编号、virtual pipeline chunk 与 P2P 顺序全部由 schedule 决定；
- `TransformerBlock` 每次调用只处理一个 microbatch；Attention/MLP 不自行推进 microbatch；
- selective recompute 使 core attention 在该 microbatch 的 backward 时再次执行，要求 RNG 和 collective 顺序可重放；
- 普通训练不应传 `InferenceParams`；多个并发训练 microbatches 不能共享推理 cache；
- 1F1B 只改变 forward activation 的驻留时长，不改变单层内部 Attention → residual → MLP 的依赖顺序；
- PP 发送的是 layer/block 输出 tensor，不发送 `InferenceParams`、`PackedSeqParams` 或 Python cache 字典。各 stage 必须获得语义一致的运行时参数。

完整层内 BDA、full recompute 和 block 执行见 [Transformer Layer 与 Block](transformer_core_layer_and_block.md)；pipeline rank 与 schedule 选择见 [并行运行时配置](parallel_runtime_configuration.md)。

## 15. Backend 选择建议

| 需求 | 建议 backend | 原因 |
|---|---|---|
| `C=1`、普通 MHA/GQA、无 packed/sliding/bias | local `DotProductAttention` | 依赖少，路径清晰，复用 MCore fused softmax |
| Context Parallel | `TEDotProductAttention` | CP group 通信只在 TE attention 实现 |
| Packed THD | `TEDotProductAttention` | local DPA 不理解 cumulative sequence boundaries |
| Sliding-window attention | `TEDotProductAttention` | local DPA 构造期拒绝 `window_size` |
| post-scale `attention_bias` | `TEDotProductAttention` | local DPA forward 明确拒绝 |
| 增量 decode 且要融合 RoPE/cache/attention | `flash_decode=True` + `flash-attn` | decode 分支直接使用 `flash_attn_with_kvcache` |
| 易调试、验证数学或新增 mask | 先扩展/测试 local 路径接口，再决定 TE 适配 | local 代码透明，但不能假装支持其能力边界外的功能 |

TE 能力随版本变化；具体最低版本和环境变量不要在本文件复制，统一参考 [Transformer Engine 集成](transformer_engine_integration.md)。

## 16. 常见易错点

1. **把 `H` 与 `Q=N_h·D` 永远视为相等。** 默认配置常相等，但代码允许显式 `kv_channels`；QKV/output projection 的逻辑宽度应使用 `Q`/`K`。
2. **用 query head 数估算 GQA cache。** cache 第三维是 `N_g/T`，不是 `N_h/T`。
3. **让 `N_g<T` 的 MQA 直接运行任意 TP。** `N_g` 必须能被 TP world size 整除；否则构造期失败。
4. **在 cross-attention 中启用 GQA。** v0.10 明确抛 `ValueError`。
5. **把 `linear_qkv`/`linear_fc1` 当作普通 `nn.Linear`。** 它们返回 `(output,bias)`，并可能把 bias 延迟到 fusion；错误解包会破坏整个协议。
6. **FC2/output projection 重复加 bias。** 两者都用 `skip_bias_add=True`，bias 应交给外层 BDA。
7. **认为 `DotProductAttention` 内含 TP 通信。** 它只做进程本地 GEMM/softmax/dropout；collective 位于前后 linear。
8. **给 local DPA 传 packed、sliding window 或 attention bias。** 应通过 `ModuleSpec` 切到 TE backend。
9. **依赖 forward 参数 `attn_mask_type` 动态切换 local DPA。** v0.10 local DPA 不使用该参数，mask type 在构造期固定。
10. **packed 时忘记 dummy batch squeeze/restore。** core attention 接收 THD，projection 前必须恢复 `[N_token,1,Q/T]`。
11. **混用 `rotary_pos_emb` 与 cos/sin。** 普通路径只收前者；flash decode 只收后者。
12. **在 flash 与非 flash cache 格式间切换。** flash prefill cache 的 K 已旋转，普通路径 cache 的 K 尚未旋转。
13. **调用方不推进 inference offsets。** `InferenceParams` 不会自动更新 sequence/batch offset。
14. **多 token decode 仍无条件用 `no_mask`。** 公共分支的优化假设通常是单 token，需要单独验证 chunk causal 语义。
15. **layer number 冲突。** cache 字典按 `layer_number` 索引；PP/VP 层号映射错误会导致 cache 复用和 checkpoint key 同时出错。
16. **修改 GLU 参数布局却只改 forward。** 还必须同步 `apply_swiglu_sharded_factory()` 的 save、load 和 flattened range 映射。
17. **把 `run_realtime_tests()` 当作常规健康检查。** 它在每次调用中执行 DP/TP `all_gather`，成本高，且要求 Q/K norm 暴露 weight/bias。
18. **忽略 output 的 view/contiguous 契约。** flash decode 显式 transpose/contiguous，DPA 在 permute 后 contiguous；更改布局需覆盖 TE、TP linear 与 pipeline output 的要求。

## 17. 贡献与测试指南

### 17.1 新增或替换子模块

- 新 core attention 应接受 `query,key,value,attention_mask` 以及公共骨架传入的 `attn_mask_type`、`attention_bias`、`packed_seq_params`，并返回 local context；
- 新 QKV/FC1 linear 应保持 column-parallel 接口和 `(output,bias)` 返回值；新 projection/FC2 应接受 parallel input 并保持延迟 bias；
- 新 backend 使用 `parallel_state` 中已创建的 process group，不在 layer 构造中创建临时默认组；
- 若支持 CP，明确记录输出仍归属哪个 query sequence shard，并保证所有 ranks 以一致顺序进入 collective；
- 新 gated layout 必须定义运行时参数布局、逻辑 checkpoint 布局和 distributed optimizer flattened slice 的双向映射；
- 所有实现均应留在 `megatron/core` 主线，不导入 `megatron/legacy` 类型来满足接口。

### 17.2 最小测试矩阵

| 维度 | 建议覆盖 |
|---|---|
| Attention 形状 | MHA、GQA、`S_q != S_k` 的 cross-attention、`T=1/2` |
| 并行 | SP on/off；TE 路径的 CP；TP ranks 上输出与梯度对照 |
| Mask/精度 | causal、padding、no-mask；FP16/BF16；softmax FP32；fusion on/off |
| RoPE | 普通训练、packed cumulative lengths、prefill/decode offset 切片 |
| 推理 | 非 flash prefill→单 token decode；batch offsets；cache capacity；flash 与非 flash 分别测试 |
| 重计算 | selective on/off 数值与梯度一致；dropout 固定 seed 重放 |
| MLP | GELU、GeGLU、SwiGLU；bias on/off；fusion on/off；自定义 `input_size` |
| Checkpoint | gated FC1 跨 TP shard round trip；weight/bias；跨越 W/V 边界的 `flattened_range` |
| Pipeline | 多 microbatch 1F1B smoke test；PP/VP 全局 `layer_number` 唯一；无 collective hang |
| 接口 | 所有 linear/attention 返回 shape、dtype、device、bias tuple 与 spec 构造签名 |

分布式测试必须让同一 process group 的 ranks 以相同 microbatch、layer 和 collective 顺序执行；单 rank 单测无法发现 CP/TP deadlock 与 RNG tracker 错位。

## 18. 建议阅读顺序

1. `attention.py::SelfAttentionSubmodules`、`CrossAttentionSubmodules`、`MLPSubmodules`：先理解可替换插槽。
2. [Transformer Core 配置与组合](transformer_core_configuration_and_composition.md) 中的 `TransformerConfig` 与 `build_module()`：确认默认值、合法组合与构造注入。
3. `SelfAttention.__init__()` 和 `get_query_key_value_tensors()`：手算一次 MHA 与 GQA 的 local shape。
4. `Attention.forward()`：按 QKV → inference adjustment → RoPE → core attention → projection 标出公共骨架。
5. `DotProductAttention.forward()`：从 `[B,N_h/T,S_q,S_k]` score 一直跟到 `[S_q,B,Q/T]` context。
6. [张量并行原语](tensor_parallel_primitives.md) 中的 `ColumnParallelLinear`、`RowParallelLinear` 和 SP mappings：补齐 forward 看不到的 TP collective。
7. [模型执行参数](model_execution_parameters.md) 中的 `InferenceParams`/`PackedSeqParams`，再回读 `_adjust_key_value_for_inference()` 与 `flash_decoding()`。
8. `MLP.forward()` 与 [融合 Transformer 操作](fused_transformer_operations.md)：比较 fused/unfused GELU、GeGLU、SwiGLU。
9. `MLP.sharded_state_dict()` 和 `apply_swiglu_sharded_factory()`：理解运行时局部布局如何变成稳定 checkpoint 布局。
10. [Transformer Engine 集成](transformer_engine_integration.md) 的 `TEDotProductAttention` 与 TE linear：理解 CP、packed、sliding window、FP8 和版本门控。
11. 最后进入 [Transformer Layer 与 Block](transformer_core_layer_and_block.md) 和 [GPT 语言模型](gpt_language_model.md)，把这两个子层放回 residual、PP stage、1F1B、prefill/decode 的完整生命周期。

## 19. 相关文档

- [Transformer Core 总览](transformer_core.md)：模块总体边界与单层数据流。
- [Transformer Core 配置与组合](transformer_core_configuration_and_composition.md)：`TransformerConfig`、`ModuleSpec`、`MegatronModule` 与 norm/identity 插槽。
- [Transformer Layer 与 Block](transformer_core_layer_and_block.md)：BDA/residual、PP/VP 层分配、full recompute、FP8/CUDA graph。
- [张量并行原语](tensor_parallel_primitives.md)：column/row linear、autograd、AG/RS/AR 与 RNG tracker。
- [Transformer Engine 集成](transformer_engine_integration.md)：TE attention/linear、CP、FP8、packed 与版本适配。
- [融合 Transformer 操作](fused_transformer_operations.md)：fused softmax、GELU、GeGLU、SwiGLU 的实现边界。
- [模型执行参数](model_execution_parameters.md)：`InferenceParams`、`PackedSeqParams`、KV cache offset 与 THD 协议。
- [并行运行时配置](parallel_runtime_configuration.md)：TP/CP/PP/DP process group、rank 映射和 pipeline schedule。
- [GPT 语言模型](gpt_language_model.md)：RoPE 生成、decoder 调用、LM head 与 PP 首尾 stage。
- [分布式数据并行](distributed_data_parallel.md)：参数梯度 bucket 与 DP collective。
- [混合专家](mixture_of_experts.md)：MLP 插槽替换为 `MoELayer` 后的 routing、dispatch 与 expert compute。
