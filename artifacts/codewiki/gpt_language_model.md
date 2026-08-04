# GPT 语言模型（Megatron Core v0.10）

`gpt_language_model` 是 MCore GPT 的模型装配与语义边界：它把 token/position 输入变成 hidden states，按 `ModuleSpec` 驱动 `TransformerBlock`，在最后一个 pipeline stage 上生成词表并行 logits 或逐 token loss，并处理输入 embedding 与输出投影的权重共享、RoPE、推理参数和分布式 checkpoint。

本文以源码标签 **`core_v0.10.0`** 为基线，只讨论 `megatron/core` 主线中的以下文件：

- `models/common/language_module/language_module.py`
- `models/common/embeddings/language_model_embedding.py`
- `models/common/embeddings/rotary_pos_embedding.py`
- `models/gpt/gpt_model.py`

Transformer layer、attention、MLP 与 MoE 的内部算法分别由 [Transformer Core](transformer_core.md) 和 [混合专家](mixture_of_experts.md) 说明；TP linear、词表分片与并行交叉熵见 [张量并行原语](tensor_parallel_primitives.md)。本文聚焦 GPT 外壳如何组合并驱动这些组件，不采用 `megatron/legacy/` 中的同名实现。

## 1. 设计动机

### 1.1 为什么需要一个薄的 GPT 外壳

GPT 的核心计算是 decoder-only Transformer，但在并行训练中，“模型入口”还必须解决四类不属于单个 Transformer layer 的问题：

1. pipeline 首段是否持有 embedding、末段是否持有 output head；
2. token、learned position 或 RoPE 如何形成 decoder 输入；
3. output head 是否保留词表分片，以及 labels 是否触发 vocab-parallel loss；
4. PP 首尾两份共享权重如何初始化、同步并表达为同一 checkpoint tensor。

`GPTModel` 因此保持为一个编排层，而不是再次实现 attention/MLP。它通过 `TransformerBlock` 与 `ModuleSpec` 注入具体 layer，既能装配纯 MCore 实现，也能装配 Transformer Engine 或 MoE 子模块。

### 1.2 为什么公共语言模型语义放在 `LanguageModule`

词表并行 loss、embedding/output 权重共享和 checkpoint tying 并非 GPT 独有。`LanguageModule` 把这些规则放在 `MegatronModule` 与具体模型之间：

```text
torch.nn.Module
  └─ MegatronModule             # config 与 sharded_state_dict 基础能力
       └─ LanguageModule        # LM loss、首尾权重共享、checkpoint tying
            └─ GPTModel         # GPT 组件装配与 forward
```

这样 GPT 只决定“何时调用”，公共基类决定“共享和保存意味着什么”。修改权重 tying 时，应优先检查 BERT/T5 等其他 `LanguageModule` 子类的兼容性，不能把 GPT 特例直接写进公共方法。

### 1.3 为什么位置编码与 token embedding 分开

`LanguageModelEmbedding` 负责可训练的 token、absolute position 和可选 token-type embedding；`RotaryEmbedding` 只生成供 attention 旋转 Q/K 的频率张量。二者分开有三个原因：

- learned absolute position 在 Transformer 之前与 token embedding 相加；RoPE 必须在 attention 内作用于 Q/K；
- sequence/context parallel 对两类位置编码的切分时机不同；
- 推理和 packed sequence 需要按 KV cache 容量或每条 packed 序列的最大长度生成 RoPE，而不是简单使用当前输入 tensor 的第一维。

### 1.4 并行优先的接口边界

本模块本身不实现训练 schedule，也不直接发送 PP activation。它通过稳定接口把职责交给运行时：

- `pre_process/post_process` 决定一个 PP stage 拥有哪些子模块；
- `set_input_tensor()` 接收 schedule 从前一 stage 收到的 activation；
- TP/SP collective 由 `VocabParallelEmbedding`、`ColumnParallelLinear` 和 vocab-parallel CE 发起；
- CP 通信由 decoder attention 发起，`RotaryEmbedding` 只选择本 CP rank 的位置片段；
- DP 与共享 embedding 梯度收尾由 DDP/`finalize_model_grads()` 完成；
- microbatch 数量、warmup、1F1B 和 flush 由 pipeline schedule 决定。

这些边界是贡献时最重要的不变量：`GPTModel.forward()` 是一次 stage-local forward，不是一次完整分布式训练迭代。

## 2. 系统位置、依赖与总体架构

```mermaid
flowchart TB
    Data["GPT dataset / batch<br/>tokens, labels, position_ids, mask"]
    Sched["microbatch + pipeline schedule"]
    GPT["GPTModel<br/>模型外壳"]
    LM["LanguageModule<br/>loss + weight tying"]
    Emb["LanguageModelEmbedding"]
    Rope["RotaryEmbedding"]
    Block["TransformerBlock"]
    Spec["ModuleSpec<br/>layer implementation"]
    Head["ColumnParallelLinear<br/>output head"]
    CE["vocab-parallel CE"]
    Exec["InferenceParams / PackedSeqParams"]
    PS["parallel_state<br/>TP / CP / PP / embedding groups"]
    DDP["DDP + finalize_model_grads"]
    Ckpt["distributed checkpointing"]

    Data --> Sched --> GPT
    LM -->|base class| GPT
    GPT --> Emb
    GPT --> Rope
    GPT --> Block
    Spec --> Block
    GPT --> Head --> CE
    Exec --> GPT
    PS --> Emb
    PS --> Rope
    PS --> Head
    PS --> LM
    GPT --> DDP
    GPT --> Ckpt
```

### 2.1 直接依赖

| 依赖模块 | 在本模块中的用途 | 进一步阅读 |
|---|---|---|
| `TransformerConfig` / `ModuleSpec` / `TransformerBlock` | 配置 hidden/head/parallel 行为，并构造 decoder layer 栈 | [Transformer Core](transformer_core.md) |
| `parallel_state` | 查询 PP stage、TP/CP world size、embedding group 与含 CP 的 DP replica rank | [并行运行时配置](parallel_runtime_configuration.md) |
| TP embedding/linear/mapping/CE | 词表分片、SP 切分、output projection 与 loss collective | [张量并行原语](tensor_parallel_primitives.md) |
| fused CE | `cross_entropy_loss_fusion=True` 时替代普通 vocab-parallel CE | [融合 Transformer 操作](fused_transformer_operations.md) |
| `InferenceParams` / `PackedSeqParams` | KV cache 容量、decode 路径和 THD packed 元数据 | [模型执行参数](model_execution_parameters.md) |
| TE extension | 可由 `ModuleSpec` 注入 TE linear/attention、FP8 与 CP kernel | [Transformer Engine 集成](transformer_engine_integration.md) |
| DDP / optimizer | microbatch 梯度累积、DP 归约、共享 embedding 梯度收尾与更新 | [分布式数据并行](distributed_data_parallel.md)、[优化器](optimization.md) |
| distributed checkpointing | 表达 TP shard、PP replica、词表 shape mismatch 与 resharding | [分布式检查点](distributed_checkpointing.md) |

### 2.2 模块边界

本模块负责：

- 创建 stage-local embedding、RoPE、decoder 与 output head；
- 维护 sequence-major hidden-state 契约；
- 在 logits 与 loss 返回模式间切换；
- 声明共享 embedding/output 参数的运行时和 checkpoint 语义；
- 把 inference、packed sequence 和额外 block kwargs 透传给 decoder。

本模块不负责：

- dataset sampling、token/label shift 和 causal mask 构造；见 [GPT 数据集流水线](gpt_dataset_pipeline.md)；
- layer 内的 QKV、attention、MLP、MoE routing；
- PP `send/recv`、1F1B 调度和 microbatch ramp-up；
- DP bucket、optimizer step 或参数 all-gather；
- KV cache offset 的推进；调用方必须维护 `InferenceParams`。

## 3. 入口符号与关键调用关系

### 3.1 入口符号

| 文件 | 入口符号 | 职责 |
|---|---|---|
| `models/gpt/gpt_model.py` | `GPTModel.__init__()` | 按 PP 角色装配 embedding/decoder/output，记录位置编码与导出属性 |
| 同上 | `GPTModel.forward()` | GPT stage-local 前向入口；返回 hidden、logits 或 loss |
| 同上 | `GPTModel.set_input_tensor()` | 把 PP 收到的单个 activation 注入 `TransformerBlock` |
| 同上 | `GPTModel.sharded_state_dict()` | 复用语言模型 tying，并移除兼容性 `_extra_state` |
| `language_module.py` | `LanguageModule.compute_language_model_loss()` | `[B,S]` labels 与 `[S,B,V/T]` logits 的 vocab-parallel CE |
| 同上 | `setup_embeddings_and_output_layer()` | 设置参数属性，并同步 PP 首尾共享权重的初值 |
| 同上 | `shared_embedding_or_output_weight()` | 在首段返回 embedding weight，在末段返回 output weight |
| 同上 | `tie_embeddings_and_output_weights_state_dict()` | 把末段 output shard 表达成首段 embedding 的 checkpoint replica |
| `language_model_embedding.py` | `LanguageModelEmbedding.forward()` | token lookup、可选 absolute/token-type 加法、SP 切分和 dropout |
| `rotary_pos_embedding.py` | `RotaryEmbedding.forward()` | 生成并缓存 `[L,1,1,R]` RoPE 频率表示 |
| 同上 | `get_rotary_seq_len()` | 从 packed/inference/stage-local hidden 推导 RoPE 逻辑长度 |
| 同上 | `get_cos_sin()` | 为 flash decode 预计算未重复的 cos/sin |

### 3.2 关键调用树

```text
GPTModel.__init__
  ├─ LanguageModelEmbedding(...)                 # 仅 pre_process
  ├─ RotaryEmbedding(...)                        # rope 且非 MLA
  ├─ TransformerBlock(config, ModuleSpec, ...)
  ├─ ColumnParallelLinear(H, V, ...)              # 仅 post_process
  └─ LanguageModule.setup_embeddings_and_output_layer()

GPTModel.forward
  ├─ LanguageModelEmbedding.forward              # 或使用 decoder_input / PP input_tensor
  ├─ RotaryEmbedding.get_rotary_seq_len
  ├─ RotaryEmbedding.forward / get_cos_sin
  ├─ TransformerBlock.forward
  ├─ ColumnParallelLinear.forward                 # 仅 post_process
  └─ LanguageModule.compute_language_model_loss   # 仅 labels 非 None

GPTModel.sharded_state_dict
  └─ LanguageModule.sharded_state_dict
       ├─ MegatronModule.sharded_state_dict
       └─ tie_embeddings_and_output_weights_state_dict
            └─ make_tp_sharded_tensor_for_checkpoint
```

`TransformerBlock` 再通过 `ModuleSpec` 进入 `TransformerLayer → SelfAttention/MLP`，或进入 MoE layer。这里存在运行时构造分派，维护者不应从 `GPTModel` 直接假定具体 linear/attention 类。

## 4. 统一符号、张量形状与布局

### 4.1 记号

| 符号 | 含义 |
|---|---|
| `B` | 当前 DP replica 的 micro-batch size |
| `S` | 完整上下文的 sequence length |
| `T` | tensor model parallel world size |
| `C` | context parallel world size |
| `P` | pipeline model parallel world size |
| `S_c` | 当前 CP rank 的 token 长度，通常为 `S/C` |
| `S_l` | 同时开启 SP 后的本地长度，通常为 `S/(C*T)` |
| `H` | `hidden_size` |
| `V` | 传入模型的全局 `vocab_size`，通常已按实现要求 padding |
| `V_t` | 每个 TP rank 的词表分片，`V/T` |
| `D` | 每个 attention head 的 `kv_channels` |
| `R` | RoPE 生效宽度，`int(D * rotary_percent)` |
| `N` | THD packed 输入中实际存储的 token 行数 |

本文用 `S_c` 表示调用 `GPTModel` 时本 rank 已持有的 CP-local token 轴。CP batch 切分通常在模型外完成；`GPTModel` 不主动把 `[B,S]` 切成 `[B,S_c]`。

### 4.2 主线形状契约

| 边界 | SP 关闭 | SP 开启 |
|---|---|---|
| `input_ids`, `position_ids`, `labels` | `[B,S_c]` | 输入仍为 `[B,S_c]`；embedding 后才沿 TP/SP 切 token 轴 |
| embedding/decoder hidden | `[S_c,B,H]` | `[S_l,B,H]` |
| PP activation | `[S_c,B,H]` | 通常为同 TP rank 对应的 `[S_l,B,H]` |
| output head 输入 | `[S_c,B,H]` | Column linear 先在 TP group AG 为 `[S_c,B,H]` |
| sharded logits | `[S_c,B,V_t]` | `[S_c,B,V_t]` |
| gathered logits | `[S_c,B,V]` | v0.10 的 `ColumnParallelLinear` 禁止 SP 与 output gather 同时启用 |
| 返回 logits | `[B,S_c,V_t]` 或 `[B,S_c,V]` | `[B,S_c,V_t]`；若要完整 vocab，需关闭 SP 或在模型外按明确协议 gather |
| 返回 loss | `[B,S_c]` | `[B,S_c]` |

THD packed 路径通常使用：

```text
input_ids / embedding 前布局 : [1,N] -> [1,N,H]
decoder hidden               : [N,1,H]
Q/K/V（去 dummy batch 后）   : [N,heads/T,D]
packed 边界                  : cu_seqlens_*，长度 num_sequences+1
```

`attention_mask` 被原样传给 `TransformerBlock`。其具体形状和 bool 极性取决于选中的 attention backend、mask type 与 packed 路径；不要在 GPT 外壳中硬编码为唯一的 `[B,1,S,S]` 形式。

### 4.3 三种返回语义

| 条件 | 返回值 | 典型消费者 |
|---|---|---|
| `post_process=False` | stage-local hidden `[S_c或S_l,B,H]` | pipeline schedule，发送给后一 stage |
| `post_process=True, labels=None` | batch-major logits `[B,S_c,V_t或V]` | 推理、评估、自定义 loss |
| `post_process=True, labels!=None` | token loss `[B,S_c]` | 训练 loss reduction |

函数不会在这里应用 `loss_mask` 或把 token loss归约为标量；这些属于训练 step/loss 函数。调用方若只检查 tensor rank 而不检查最后一维，很容易把 hidden 与 vocab logits 混淆。

## 5. 构造：从配置到 stage-local 模型

### 5.1 组件装配

```mermaid
flowchart TD
    Init["GPTModel.__init__"]
    Pre{"pre_process?"}
    Pos{"position_embedding_type == rope<br/>且非 multi_latent_attention?"}
    Dec["始终创建 TransformerBlock"]
    Post{"post_process?"}
    Emb["创建 LanguageModelEmbedding"]
    Rope["创建 RotaryEmbedding"]
    Buf{"defer_embedding_wgrad_compute?"}
    Bufs["embedding_activation_buffer<br/>grad_output_buffer"]
    Head["创建 ColumnParallelLinear H -> V"]
    Tie["setup_embeddings_and_output_layer"]

    Init --> Pre
    Pre -- 是 --> Emb --> Pos
    Pre -- 否 --> Pos
    Pos -- 是 --> Rope --> Dec
    Pos -- 否 --> Dec
    Dec --> Post
    Post -- 否 --> Tie
    Post -- 是 --> Buf
    Buf -- 是 --> Bufs --> Head --> Tie
    Buf -- 否 --> Head --> Tie
```

`decoder` 在所有 PP stage 上都存在，但它只构造分配给该 stage/model chunk 的 layers。`ModuleSpec` 决定 layer 的具体 submodule；`GPTModel` 不感知内部是原生、TE 还是 MoE 实现。

### 5.2 PP 角色矩阵

| 物理角色 | `pre_process` | `post_process` | 持有组件 |
|---|---:|---:|---|
| 无 PP，单 stage | `True` | `True` | embedding + 全部 decoder layers + output head |
| PP first stage | `True` | `False` | embedding + 本地 decoder layers |
| PP intermediate stage | `False` | `False` | 本地 decoder layers |
| PP last stage | `False` | `True` | 本地 decoder layers + output head |

`pre_process/post_process` 是**模型构造参数**，不是仅用于 forward 的布尔开关。构造后临时修改它们会造成属性不存在、参数集合与 checkpoint key 不一致。

`self.model_type = ModelType.encoder_or_decoder` 是 v0.10 pipeline schedule 的兼容契约。虽然 GPT 是 decoder-only，schedule 仍借该枚举选择单栈模型路径；在移除这一依赖前不要自行改成其他枚举。

### 5.3 Output head 与延迟 wgrad

output head 是 `ColumnParallelLinear(H,V)`：

```text
weight_r : [V_t,H]
input    : [S_c,B,H]       # SP 时先 AG
logits_r : [S_c,B,V_t]
```

- `parallel_output=True` 时设置 `gather_output=False`，保留 `[V_t]` shard；
- `parallel_output=False` 时 gather 成完整 `[V]`；
- `runtime_gather_output` 可在单次 forward 覆盖构造期选择，但不能绕过 SP 与 output gather 不兼容的断言；
- 首尾同 stage 且共享权重时，output layer 跳过自有 weight 分配，forward 显式传入 embedding weight；
- `defer_embedding_wgrad_compute=True` 时，最后一层投影保存所有 microbatch 的 input activation 与 grad output，待 pipeline flush 再计算 weight gradient。

延迟 wgrad 的两个 list 必须保持相同的 microbatch 顺序，并由 schedule 在 optimizer step 前消费。它们不是 KV cache，也不应跨 iteration 复用。

### 5.4 兼容性属性与配置日志

构造函数额外保留四个 TensorRT-LLM 导出所需属性：

```text
max_position_embeddings = max_sequence_length
rotary_percent           = rotary_percent
rotary_base              = rotary_base
rotary_scaling           = rope_scaling
```

它们是导出接口的一部分，即使训练 forward 不直接读取全部字段，重命名或删除也可能破坏外部转换器。`fp16_lm_cross_entropy` 同样被保存为兼容属性，但当前 loss helper 不读取它，具体见第 6.5 节。

启用 config logger 时，构造阶段会记录初始化参数，并在模型完成装配后记录初始 state dict；forward 还会记录输入、`decoder_input` 与 logits。该能力适合复现和诊断，但可能产生体积很大的文件并包含训练样本 token。新增 payload 时要考虑存储、隐私、tensor 生命周期和多 rank 重复写入。

## 6. Forward 数据流与实现细节

### 6.1 主流程

```mermaid
flowchart TD
    IDs["input_ids / position_ids<br/>[B,S_c]"]
    DIN{"decoder_input supplied?"}
    PP{"pre_process?"}
    EMB["LanguageModelEmbedding<br/>[S_c或S_l,B,H]"]
    PIT["decoder.input_tensor<br/>由 PP schedule 注入"]
    RPE{"rope 且非 MLA?"}
    Flash{"eval + flash_decode?"}
    COS["get_cos_sin(Smax)"]
    ROT["get_rotary_seq_len -> RotaryEmbedding"]
    DEC["TransformerBlock.forward"]
    PO{"post_process?"}
    HS["返回 hidden states"]
    HEAD["ColumnParallelLinear<br/>[S_c,B,V_t或V]"]
    LAB{"labels is None?"}
    LOG["transpose -> logits<br/>[B,S_c,V_t或V]"]
    LOSS["vocab-parallel CE<br/>[B,S_c]"]

    IDs --> DIN
    DIN -- 是 --> RPE
    DIN -- 否 --> PP
    PP -- 是 --> EMB --> RPE
    PP -- 否 --> PIT --> RPE
    RPE -- 否 --> DEC
    RPE -- 是 --> Flash
    Flash -- 是 --> COS --> DEC
    Flash -- 否 --> ROT --> DEC
    DEC --> PO
    PO -- 否 --> HS
    PO -- 是 --> HEAD --> LAB
    LAB -- 是 --> LOG
    LAB -- 否 --> LOSS
```

若显式传入 `decoder_input`，`input_ids` 与 `position_ids` 被忽略，即使当前 stage 有 embedding。该入口适合预计算 embedding 或特殊前处理，但调用方必须自行保证 dtype、device、sequence-major/SP 布局和 dropout 语义。

### 6.2 `LanguageModelEmbedding`

#### Token 与位置相加

`VocabParallelEmbedding` 每个 TP rank 只持有 `[V_t,H]`：本地 lookup 后把非本 rank 词表区间的 token 置零，再在 TP group 中合并。learned absolute position 使用复制的 `torch.nn.Embedding(max_sequence_length,H)`；它与 token embedding 在 `[B,S_c,H]` 上相加，之后转成 sequence-major。

GPT 构造 `LanguageModelEmbedding` 时不创建 token-type embedding。该类为其他语言模型保留 `num_tokentypes`，其输入应是与 token ids 同形状的 tensor；源码形参注解为 `int` 不能替代真实 tensor 契约。

#### SP 快路径

直接 embedding ReduceScatter 仅在以下条件同时成立时启用：

```text
position_embedding_type != learned_absolute
num_tokentypes <= 0
config.sequence_parallel == True
scatter_to_sequence_parallel == True
```

此时 vocab lookup 的 TP 求和与 sequence scatter 合并为一次 first-dimension ReduceScatter：

```text
[B,S_c,H] -> transpose -> TP RS -> [S_l,B,H]
```

若还要加 learned position 或 token type，则必须先获得完整 `[B,S_c,H]`，完成逐位置加法，再转置/切分：

```text
TP AR SUM [B,S_c,H]
  -> add position/token type
  -> transpose [S_c,B,H]
  -> scatter_to_sequence_parallel_region [S_l,B,H]
```

后一条路径的 forward scatter 本质是各 TP rank 从相同完整 tensor 选择自己的 token slice；其 autograd 对偶负责 backward gather。具体 mapping 语义见 [张量并行原语](tensor_parallel_primitives.md)。

#### dtype、RNG 与内存

- `fp32_residual_connection=True` 时，在 dropout 前把 embedding 转为 FP32；
- SP 下 dropout 位于 `get_cuda_rng_tracker().fork()` 中，使 TP ranks 的随机流符合 sequence-parallel 约定；
- `clone_scatter_output_in_embedding=True` 会 clone scatter view，便于原完整 tensor 被回收，代价是一次额外 copy；
- `scatter_embedding_sequence_parallel=False` 会保留完整 sequence，调用方必须确认 decoder spec 期待相同布局。

### 6.3 `RotaryEmbedding`

构造时：

```text
R        = int(kv_channels * rotary_percent)
inv_freq : [R/2]
inv_freq[i] = 1 / rotary_base^(2i/R)
```

`forward(L, offset)` 先形成 `freqs=[L,R/2]`，再按 interleaved 选择复制排列，返回：

```text
rotary_pos_emb : [L,1,1,R]
```

`get_cos_sin()` 为 flash decode 返回未重复的 `cos/sin=[L,R/2]`。`seq_len_interpolation_factor` 通过缩小 position 值线性插值上下文；`rope_scaling=True` 使用固定的分段频率缩放策略。两者改变的是频率语义，不能只在加载 checkpoint 后临时切换而期待模型等价。

`forward()` 用 `lru_cache(maxsize=32)` 按 `(max_seq_len, offset, packed_seq)` 缓存结果。若启用 CPU 初始化，`inv_freq` 在第一个 microbatch 首次搬到当前 CUDA device。`inv_freq` 是可重建量，加载 state dict 时同名旧 key 会被丢弃。

#### RoPE 长度决策

```mermaid
flowchart TD
    Start["get_rotary_seq_len"]
    Packed{"packed_seq_params?"}
    Infer{"inference_params?"}
    Pipe{"decoder.input_tensor exists?"}
    PL["max(max_seqlen_q,max_seqlen_kv)<br/>直接返回"]
    IL["L = max_sequence_length"]
    PT["L = decoder.input_tensor.size(0)"]
    AT["L = transformer_input.size(0)"]
    SP{"sequence_parallel?"}
    TP["L *= T"]
    CP["L *= C"]

    Start --> Packed
    Packed -- 是 --> PL
    Packed -- 否 --> Infer
    Infer -- 是 --> IL --> CP
    Infer -- 否 --> Pipe
    Pipe -- 是 --> PT --> SP
    Pipe -- 否 --> AT --> SP
    SP -- 是 --> TP --> CP
    SP -- 否 --> CP
```

packed 的 `max_seqlen_*` 已定义为 TP/CP 切分前的逻辑长度，因此该分支直接返回，不再乘 `T` 或 `C`。普通训练从 `[S_l,B,H]` 恢复 `S`；普通推理按源码把 `InferenceParams.max_sequence_length` 再乘 `C`。调用方必须遵循 [模型执行参数](model_execution_parameters.md) 记录的 local/global 长度约定。

非 packed 且 `C>1` 时，生成完整 RoPE 后由 `get_pos_emb_on_this_cp_rank()` 选出当前 CP rank 的位置片段。这个 helper 与 CP 的前后分块/负载均衡布局一致，不应替换成简单的连续 `rank*S/C` slice。packed THD 则把分段位置重置交给 `apply_rotary_pos_emb` 与 cumulative lengths 处理。

### 6.4 Decoder 与 `extra_block_kwargs`

`TransformerBlock.forward()` 接收：

- `hidden_states` 或先前由 `set_input_tensor()` 注入的 PP activation；
- `attention_mask`；
- 普通 RoPE tensor，或 flash decode 的 cos/sin；
- `InferenceParams` 与 `PackedSeqParams`；
- `extra_block_kwargs` 展开的扩展参数。

不要让扩展 kwargs 覆盖已有显式参数名，也不要假定所有 layer spec 都接受任意 key。新增参数时需要同时验证原生 block、TE spec、MoE spec 和 activation checkpoint wrapper 的透传行为。

### 6.5 Logits 与 loss

共享权重关闭时，output head 使用自己的 `[V_t,H]` weight；共享开启时，forward 显式传入 `shared_embedding_or_output_weight()`。`runtime_gather_output` 决定本次调用是否在 TP group gather vocab shards。

有 labels 时，`compute_language_model_loss()` 执行：

```text
labels [B,S_c] -> transpose/contiguous -> [S_c,B]
logits                                    [S_c,B,V_t]
vocab-parallel CE                         [S_c,B]
loss -> transpose/contiguous              [B,S_c]
```

CE 需要 sharded logits；训练时通常保持 `parallel_output=True`，避免先 gather 完整 vocab 再计算并行 loss。普通实现前向在 TP group 上用 MAX/SUM all-reduce 获得全局 softmax 标量；融合实现的 kernel 与 collective 细节见 [融合 Transformer 操作](fused_transformer_operations.md)。

`fp16_lm_cross_entropy` 在这个 v0.10 `GPTModel` 中被保存为属性，但 `compute_language_model_loss()` 并不读取它。实际分支由 `config.cross_entropy_loss_fusion` 决定，dtype 行为由所选 CE 实现与外围 mixed-precision 路径决定。不要仅切换该构造参数并假定 loss 精度已经变化。

## 7. 进程组与通信原语

### 7.1 通信所有权总表

| 进程组 | 本模块相关对象 | 通信原语 | 目的 |
|---|---|---|---|
| TP group | `VocabParallelEmbedding` | `all_reduce(SUM)` 或 `reduce_scatter(SUM)` | 合并 vocab lookup，并可同时形成 SP shard |
| TP group | output `ColumnParallelLinear` | SP 输入 `all_gather`；可选 vocab 输出 `all_gather` | 恢复 GEMM token 轴；按需拼完整 logits |
| TP group | vocab-parallel CE | `all_reduce(MAX/SUM)` | 获得全局 max、target logit 和 softmax 分母 |
| CP group | decoder attention | P2P、AG、A2A 或组合，依 backend/config | 让 CP-local Q 覆盖全局 K/V |
| PP 相邻 ranks | pipeline schedule，非 `GPTModel` | `send/recv`、`isend/irecv` | 传 activation 与反向 gradient |
| embedding group | `LanguageModule` 与训练收尾 | 初始化 weight `all_reduce(SUM)`；梯度 `all_reduce` | 保持 PP first/last 两个物理副本一致 |
| DP / Expert-DP group | DDP，非本模块 | gradient AR/RS；DistOpt 参数 AG | 跨数据副本同步训练状态 |

SP 没有独立于 TP 的 process group；它复用 TP group，并把 sequence 轴视为分片轴。CP 与 TP 是正交 group，collective 的参与者和顺序不能混用。

### 7.2 一次训练 forward 中的 TP/SP 顺序

```mermaid
sequenceDiagram
    participant E as Embedding
    participant TP as TP group
    participant D as Decoder layers
    participant H as Output head
    participant CE as Vocab CE

    E->>TP: vocab lookup AR<br/>或 fused RS 到 S_l
    TP-->>E: [S_c,B,H] 或 [S_l,B,H]
    loop 每个 Transformer layer
        D->>TP: Column 输入 AG（SP）/ dgrad 对偶
        D->>TP: Row 输出 RS（SP）或 AR
    end
    D->>H: final hidden [S_c 或 S_l,B,H]
    H->>TP: SP AG -> [S_c,B,H]
    H->>H: local GEMM -> [S_c,B,V_t]
    opt 请求完整 logits，且 SP 关闭
        H->>TP: vocab AG -> [S_c,B,V]
    end
    opt labels 存在且 logits 保持分片
        CE->>TP: MAX/SUM reductions
        TP-->>CE: loss [S_c,B]
    end
```

同一 TP group 的所有 ranks 必须对同一 microbatch、model chunk 和分支作相同决定。尤其不能只在部分 rank 设置 `runtime_gather_output=True`、传入 labels 或切换 fused CE，否则 collective 次序会失配并挂起。

### 7.3 CP：本模块只准备位置，attention 才通信

`RotaryEmbedding` 查询 `context_parallel_world_size` 并选择本地位置片段，但不调用 CP collective。真正的 K/V ring P2P、AllGather 或 AllToAll 位于 decoder attention；输出仍属于本 CP rank 的 query chunk。

当 TP+SP+CP 同时启用时，典型局部形状是：

```text
embedding / residual    [S/(C*T),B,H]
QKV Column 前 TP AG     [S/C,B,H]
attention CP 通信       本地 Q [S/C,...] 覆盖逻辑全局 K/V [S,...]
Row projection TP RS    [S/(C*T),B,H]
```

CP communication type、TE 版本约束和 packed THD 行为见 [Transformer Engine 集成](transformer_engine_integration.md)。

### 7.4 PP：模型只暴露边界，不拥有 schedule

`set_input_tensor()` 把非 list 输入包装成单元素 list，并断言长度为 1，再调用 `decoder.set_input_tensor(input_tensor[0])`。GPT/BERT 单栈当前只允许一个 pipeline 输入；如果未来模型产生多路 skip tensor，应扩展 block/schedule 契约，而不是绕过断言。

中间 stage 调用 `forward()` 时通常令 `decoder_input=None`。`TransformerBlock` 从自己的 `input_tensor` 读取 activation。若 schedule 忘记先设置，错误可能在 decoder 深处表现为空 tensor，而不是在 GPT 入口立即失败。

### 7.5 DP 与共享参数梯度

普通参数的 DP 梯度通信不在 `GPTModel.forward()` 中。PP 首尾共享 embedding 还跨越了普通 stage-local DDP group，必须在所有 microbatch backward 后由模型级 `finalize_model_grads()` 在 embedding group 上额外归约。

启用 Distributed Optimizer 时，带 `shared_embedding=True` 的参数会被 DDP 单独分 bucket，以让首尾 stage 的 optimizer shard/collective 顺序对齐。仅等待 DDP bucket handle 不等价于完成共享 embedding 梯度同步，详见 [分布式数据并行](distributed_data_parallel.md)。

## 8. 流水线与组件交互时序

### 8.1 非交错 1F1B 训练

```mermaid
sequenceDiagram
    participant MB as Microbatch scheduler
    participant S0 as PP first<br/>embedding + layers
    participant Si as PP middle<br/>layers
    participant Sn as PP last<br/>layers + head/loss
    participant Fin as Grad finalization

    MB->>S0: microbatch m: ids/positions/mask
    S0->>S0: embedding -> local decoder
    S0->>Si: send activation m
    Si->>Si: set_input_tensor -> decoder
    Si->>Sn: send activation m
    Sn->>Sn: decoder -> vocab head -> token loss
    Sn-->>MB: loss for m

    Note over S0,Sn: warmup 后，不同 stage 对不同 microbatch 执行 1F1B

    Sn->>Si: send dActivation m
    Si->>S0: send dActivation m
    opt defer_embedding_wgrad_compute
        Sn->>Sn: 保存 head activation 与 grad_output
    end
    Note over S0,Sn: flush：完成剩余 backward；可批量计算 deferred head wgrad
    MB->>Fin: 所有 microbatch backward 完成
    Fin->>Fin: DP grad sync + SP norm sync<br/>+ embedding-group grad all-reduce
    Fin-->>MB: optimizer 可安全 step
```

`GPTModel` 每次只看到其中一次 microbatch forward。`M` 的计算、warmup 数量、virtual pipeline 和 forward/backward 排序见 [Microbatch 调度](microbatch_scheduling.md) 与 [并行运行时配置](parallel_runtime_configuration.md)。

### 8.2 推理：prefill 与 decode

```mermaid
sequenceDiagram
    participant Loop as Generation loop
    participant GPT as GPTModel
    participant R as RotaryEmbedding
    participant Dec as TransformerBlock / Attention
    participant KV as InferenceParams KV cache
    participant Head as Output head

    Loop->>GPT: prefill tokens + inference_params(offset=0)
    GPT->>R: 生成覆盖 max_sequence_length 的 RoPE
    GPT->>Dec: hidden + RoPE + inference_params
    Dec->>KV: 写 prompt K/V
    Dec-->>Head: last hidden
    Head-->>Loop: logits
    Loop->>Loop: 推进 sequence_len_offset

    loop 每个 decode step
        Loop->>GPT: next token + updated offset
        alt eval 且 flash_decode
            GPT->>R: get_cos_sin(max_sequence_length)
            GPT->>Dec: cos/sin + inference_params
        else 普通 decode
            GPT->>R: cached rotary_pos_emb
            GPT->>Dec: RoPE + inference_params
        end
        Dec->>KV: 写当前 K/V，读取历史
        Head-->>Loop: next-token logits
    end
```

`GPTModel` 不推进 `sequence_len_offset` 或 `batch_size_offset`。`not self.training and config.flash_decode=True` 的分支会直接读取 `inference_params.max_sequence_length`，因此 flash decode 调用必须提供有效的 `InferenceParams`。KV cache 的本地 head 形状、PP 推理 P2P 和 offset 生命周期见 [模型执行参数](model_execution_parameters.md)。

### 8.3 Packed sequence

packed 路径的关键不是把 padding mask 换一种形状，而是用 `PackedSeqParams` 重新解释 token 轴：

1. 上游把多条变长序列拼成 `N` 个 token，并构造 `cu_seqlens_q/kv`；
2. embedding/decoder 使用 `[N,1,H]` 的 dummy batch 布局；
3. `get_rotary_seq_len()` 使用 `max(max_seqlen_q,max_seqlen_kv)`；
4. `RotaryEmbedding.forward(..., packed_seq=True)` 不在顶层做普通 CP slice；
5. attention 按 cumulative lengths 对每条序列重置位置并执行 THD kernel；
6. output head 恢复词表 shard，loss 的 labels 必须与 packed token 轴严格对齐。

`PackedSeqParams` 必须到达每个含 attention layer 的 PP stage；PP activation P2P 不会自动携带这份 Python 元数据。字段、padded cumulative lengths 和 TE 版本门控见 [模型执行参数](model_execution_parameters.md)。

## 9. Embedding/output 权重共享

### 9.1 单 stage：一个参数，两次使用

当 `P=1` 且 `share_embeddings_and_output_weights=True`：

- `LanguageModelEmbedding.word_embeddings.weight` 是唯一参数；
- output `ColumnParallelLinear` 使用 `skip_weight_param_allocation=True`；
- forward 通过 `weight=output_weight` 把 embedding shard传给 output GEMM；
- 参数标记 `is_embedding_or_output_parameter=True`；
- `zero_out_wgrad=True` 防止 fused/main-grad 累加把未初始化 buffer 垃圾带入共享梯度。

这里没有 embedding-group collective，因为输入和输出引用同一物理 tensor。

### 9.2 多 stage：两个物理副本，一个逻辑参数

PP first 与 last stage 不共享地址空间，因此必须各持有 `[V_t,H]` 的物理副本：

```mermaid
sequenceDiagram
    participant F as PP first stage
    participant G as Embedding group
    participant L as PP last stage

    F->>F: 正常初始化 embedding weight shard
    L->>L: output weight shard fill_(0)
    F->>G: all_reduce SUM(weight)
    L->>G: all_reduce SUM(weight)
    G-->>F: first-stage 初值
    G-->>L: 同一初值
    Note over F,L: 训练中各自参与 forward/backward
    F->>G: accumulated embedding grad
    L->>G: accumulated output grad
    G-->>F: final shared grad
    G-->>L: final shared grad
```

初始化 all-reduce 的 SUM 正确依赖“first 有真实值、last 为零”。`embedding_group` 只包含具有相同其余并行坐标的 PP 首尾 ranks；weight 本身仍是 TP shard，不会在这里拼成完整词表。

若构造模型时 `torch.distributed` 尚未初始化，代码只打印一次 warning，不会同步两份初值。模型检查或离线转换可以接受这一状态；分布式训练若继续运行则必须由调用方在使用前补齐同步，否则首尾权重从第一步就不同。

### 9.3 参数属性是运行时协议

| 属性 | 设置位置/对象 | 消费者语义 |
|---|---|---|
| `is_embedding_or_output_parameter` | 首段 embedding、末段 output | 识别模型首尾特殊参数 |
| `shared_embedding` | PP first/last 的共享副本 | DDP/梯度收尾与 bucket 特殊处理 |
| `shared` | last-stage output 副本 | 表示参数是逻辑 replica，不应重复统计 |
| `zero_out_wgrad` | 单 stage 的共享 weight | 初始化/融合 wgrad 累加前清零 |

替换 parameter、包一层 adapter 或从 tensor 重新构造 `Parameter` 时，必须传播这些属性以及 TP shard 属性；仅复制数值是不够的。

## 10. 分布式 checkpoint 语义

### 10.1 共享 weight 的逻辑 key

`LanguageModule.sharded_state_dict()` 先递归取得默认 sharded state，再处理：

```text
embedding key : <prefix>embedding.word_embeddings.weight
output key    : <prefix>output_layer.weight
output bias   : <prefix>output_layer.bias
```

多 stage 且共享时，last-stage 默认 output entry 被删除，再通过 `make_tp_sharded_tensor_for_checkpoint()` 建立一个使用 **embedding key** 的 TP-sharded replica：

```text
replica_id = (
  1,                                            # first-stage embedding 的副本
  0,
  get_data_parallel_rank(with_context_parallel=True)
)
```

这让保存系统知道两份本地 tensor 属于同一逻辑参数，而不是两个独立权重。`allow_shape_mismatch=True` 支持词表 padding/大小变化后的加载与 resharding。

### 10.2 非共享 weight 与 bias padding

- 未共享且 `post_process=True` 时，output weight shard 同样设置 `allow_shape_mismatch=True`；
- output bias 若存在也允许 shape mismatch；当前 GPT head 用 `bias=False`，公共基类仍为其他语言模型保留该逻辑；
- `LanguageModule` 顶层断言 `sharded_offsets` 为空，PP layer offsets 应在更低层递归时表达；
- `GPTModel.sharded_state_dict()` 删除 `output_layer._extra_state`，并断言其中没有真实 data，以兼容旧 GPT checkpoint 只保存 output weight 的格式。

### 10.3 保存/加载流程

```mermaid
flowchart LR
    Local["各 rank local state<br/>TP/PP shards"]
    Base["MegatronModule.sharded_state_dict"]
    Tie{"共享 input/output?"}
    Replace["last output entry -><br/>embedding logical key + replica_id"]
    Mismatch["标记 vocab shape mismatch"]
    Strip["移除空 output _extra_state"]
    Strategy["distributed checkpoint strategy"]
    Load["加载时按当前 TP/PP 拓扑 reshard"]

    Local --> Base --> Tie
    Tie -- 是 --> Replace --> Mismatch
    Tie -- 否 --> Mismatch
    Mismatch --> Strip --> Strategy --> Load
```

checkpoint tying 只描述保存/加载身份，不会代替运行时初始化同步或梯度同步。三者必须分别正确：初值由 embedding-group all-reduce 对齐，梯度由训练收尾对齐，checkpoint 由 shared key/replica id 去重。

## 11. 配置与运行时决策矩阵

| 配置/参数 | 影响 | 关键约束 |
|---|---|---|
| `pre_process` | 是否创建/执行 embedding | PP first 或无 PP 为 True；其他 stage 从 `input_tensor` 取 activation |
| `post_process` | 是否创建 head、返回 logits/loss | PP last 或无 PP 为 True |
| `position_embedding_type` | `learned_absolute`、`rope`、`none` | `rope` 不与 token embedding 相加；`none` 不创建 position table |
| `config.multi_latent_attention` | 禁止本模块创建/传普通 RoPE | 即使 `position_embedding_type='rope'`，MLA 也拥有自己的位置处理 |
| `parallel_output` | 默认是否保留 `[V_t]` | 训练 CE 通常应保留 shard |
| `runtime_gather_output` | 单次覆盖 logits gather | TP ranks 必须一致；SP 下不支持；有 labels 时不要误传 gathered logits 给 sharded CE |
| `share_embeddings_and_output_weights` | input/output tying | PP 多 stage 需要 distributed 已初始化及 embedding group |
| `config.sequence_parallel` | hidden token 轴按 TP 切分 | output Column 要在 CE 前恢复 `S_c`；所有 TP ranks collective 锁步 |
| `scatter_embedding_sequence_parallel` | embedding 是否形成 SP shard | False 时要确保下游 spec 接受完整 sequence |
| `config.context_parallel_size` | attention 上下文切分和 RoPE 长度 | CP input/labels 的切分在模型外；位置 slice 必须与 CP 布局一致 |
| `config.cross_entropy_loss_fusion` | fused/unfused CE | 两条路径的 shape、数值和 collective 顺序都需验证 |
| `config.defer_embedding_wgrad_compute` | 延迟 output weight gradient | 只在支持的 pipeline flush 流程启用；buffer 必须被消费 |
| `config.flash_decode` | eval 推理改传 cos/sin | 必须提供 `InferenceParams`，训练分支不使用 |
| `rotary_percent/base/interleaved` | RoPE width 与排列 | 有效 `R` 应与 attention kernel 约定一致，通常要求偶数 |
| `seq_len_interpolation_factor` / `rope_scaling` | 长上下文频率变化 | 属于模型语义，必须与训练/checkpoint 配置一致 |
| `config.fp32_residual_connection` | embedding 在 dropout 前转 FP32 | 增加带宽/内存，后续 mixed precision wrapper需匹配 |
| `config.perform_initialization` | 是否初始化位置/token-type表 | 关闭时由外部加载或初始化流程负责 |

## 12. 易错点与排障

### 12.1 构造与属性

- **把 legacy GPT 当作 MCore 参考。** 两者类名相同但装配、loss 和 checkpoint 路径不同；只检查 `megatron/core/models/gpt/gpt_model.py`。
- **PP flags 与 rank 角色不一致。** 典型结果是 first stage 没有 embedding、last stage 没有 output，或中间 stage 意外创建冗余参数。
- **构造后修改 `pre_process/post_process/share_embeddings...`。** 子模块和 state dict 已经定型，修改 flag 不会补建/删除参数。
- **`LanguageModelEmbedding.zero_parameters()` 用在 `rope/none`。** v0.10 方法无条件访问 `self.position_embeddings`；没有 learned absolute table 时会触发属性错误，调用前应检查或修复该 helper。
- **只复制 weight 数值，不复制参数元数据。** TP shard、shared embedding 和 DDP bucket 语义会静默丢失。

### 12.2 形状与布局

- **把 `[S,B,H]` 与 `[B,S,H]` 混用。** embedding 内部会转成 sequence-major；无 labels 的最终 logits 才转回 batch-major。
- **把返回 logits 的最后一维写成 `H`。** 实际为 `V_t` 或 `V`；源码旧注释中的 `[b s h]` 不能作为 vocab shape 契约。
- **SP 下拿局部 `S_l` 当全局 RoPE 长度。** `get_rotary_seq_len()` 会乘 `T` 和 `C`；外部重复乘会生成错误位置。
- **packed 的 `max_seqlen_*` 传局部切分后长度。** 该字段必须是 TP/CP 切分前、单条序列的最大逻辑长度。
- **显式 `decoder_input` 布局错误。** 该路径完全绕过 embedding 的 transpose、SP scatter、dtype cast 和 dropout。
- **CP labels 未与 token chunk 对齐。** loss 只检查张量运算可行性，错位标签可能产生正常数值但错误训练目标。

### 12.3 collective 与进程组

- **某些 TP rank gather logits、另一些不 gather。** 会破坏 collective 次序并导致 hang。
- **把 embedding group 当 TP group。** embedding group连接 PP 首尾的对应 shard；TP group连接同 stage 的不同 vocab/hidden shard。
- **模型在 distributed 初始化前构造后直接训练。** 多 PP stage 的共享 weight 没有完成初值同步。
- **只调用 DDP `finish_grad_sync()`。** PP 共享 embedding 的额外归约位于模型级 gradient finalization。
- **在 GPT 外壳重复 CP 通信。** RoPE slicing 不等于 attention K/V 交换；重复 AG/P2P 会破坏布局或浪费带宽。

### 12.4 loss、推理与缓存

- **labels 存在时先 gather 完整 logits。** vocab-parallel CE 契约是 `[S,B,V_t]`，通常应保持 `parallel_output=True`；完整 `[V]` 会被错误地再次解释为 local vocab shard。
- **误以为 `fp16_lm_cross_entropy` 控制当前实现。** v0.10 公共 loss helper不读取它，应检查实际 CE op 的 dtype。
- **flash decode 未传 `InferenceParams`。** eval 分支会直接解引用 `max_sequence_length`。
- **调用方不推进 cache offset。** 模型不会自动修改 offset，后续 token 会覆盖或读取错误 KV 区间。
- **修改 RoPE 配置后复用已有 module/cache。** `lru_cache` 中 tensor 与旧频率语义绑定，应重建 module。

### 12.5 checkpoint

- **把首尾共享副本保存成两个逻辑 key。** 会使加载/reshard 后两份权重独立漂移。
- **删除 `allow_shape_mismatch`。** padded vocab 或词表变更的 checkpoint 将无法按预期加载。
- **在 `output_layer._extra_state` 填真实数据。** `GPTModel.sharded_state_dict()` 会断言其为空并删除；新状态需设计明确、兼容的保存位置。
- **用 checkpoint tying 代替运行时同步。** tying 不执行任何 all-reduce。

## 13. 贡献与扩展指南

### 13.1 修改 `GPTModel.forward()`

1. 先写清三种返回模式：intermediate hidden、logits、token loss；
2. 对普通/SP/CP/THD 分别标出每条分支的 token 轴；
3. 保证所有 TP ranks 进入相同 collective 分支；
4. 新 runtime 参数通过 decoder、TE/MCore spec 和 checkpoint/recompute wrapper完整透传；
5. 不在模型里推进 inference offset或执行 PP P2P；
6. 保持 `decoder_input` 优先于 token embedding 的既有语义，或显式做兼容迁移；
7. 更新 config logger payload 时避免保存长期引用或巨大中间 tensor。

### 13.2 修改 embedding 或 RoPE

- 改 embedding 计算顺序时，验证 learned position 加法发生在 SP scatter 前；
- 新增 additive embedding 时，重新判断直接 ReduceScatter 快路径是否仍合法；
- dropout/RNG 变更必须验证 TP/SP rank 间可复现性和 activation recompute；
- 新 RoPE scaling 必须定义 `inv_freq` shape、位置单位、长上下文外推和 checkpoint 配置身份；
- CP slice 必须通过现有 helper或等价的负载均衡映射，不能假设连续 chunk；
- packed THD 必须按 `cu_seqlens` 逐序列重置位置；
- 若让 `inv_freq` 进入 state dict，要提供旧 checkpoint 与不同 device 初始化的迁移规则。

### 13.3 修改共享权重或 checkpoint

- 同时审计单 stage“同一 Parameter”和多 stage“两个 replica”两条路径；
- 保留 `is_embedding_or_output_parameter`、`shared_embedding`、`shared`、`zero_out_wgrad` 与 TP metadata；
- 验证初值 all-reduce、最终 gradient all-reduce、DistOpt bucket 和 checkpoint replica 四个生命周期；
- 词表 shard 的 global/local shape 与 `allow_shape_mismatch` 要一起测试；
- `replica_id` 的 DP rank必须使用与 CP 组合后的现有约定，避免保存重复或漏 shard；
- 公共 `LanguageModule` 的修改要运行其他语言模型子类测试。

### 13.4 建议测试矩阵

| 维度 | 至少覆盖 |
|---|---|
| PP | `P=1`；`P=2+` 的 first/middle/last；必要时 VPP model chunks |
| TP/SP | `T=1`、`T=2+`；SP on/off；embedding direct RS 与 AR→scatter 两条路径 |
| CP | `C=1`、`C=2+`；unpacked 与 THD；位置 slice 和 labels 对齐 |
| 位置编码 | `learned_absolute`、`rope`、`none`；partial/interleaved/scaled RoPE |
| 输出 | sharded/gathered；构造期 `parallel_output` 与 runtime override；SP + gather 的预期拒绝路径 |
| loss | labels absent/present；fused/unfused CE；目标边界落在不同 vocab shard |
| sharing | tied/untied；单 stage/PP 首尾；distributed 未初始化 warning |
| 训练 | 多 microbatch 累加；1F1B flush；deferred embedding wgrad on/off |
| 推理 | prefill、单 token decode、flash decode、batch offset、KV cache 容量边界 |
| checkpoint | 同拓扑 round trip；TP/PP reshard；词表 padding变化；旧 `_extra_state` 兼容 |
| dtype/backend | FP32/BF16/FP16；原生与 TE spec；必要时 FP8 |

测试断言不应只比较最终 loss。还应检查：

- 每个边界的 shape、dtype、contiguous/view 状态；
- TP/CP/embedding group 的 collective 数量与顺序；
- PP first/last 初值和 optimizer step 后权重是否一致；
- fused/unfused、sharded/gathered 的数值等价性；
- checkpoint 中逻辑 key、replica id 和 global shape。

## 14. 建议阅读顺序

1. 先读 `models/gpt/gpt_model.py::GPTModel.__init__()`，画出四种 PP 角色的实际子模块。
2. 紧接着读 `GPTModel.forward()`，记住 hidden/logits/loss 三种返回值和 `decoder_input` 优先级。
3. 读 `LanguageModelEmbedding.forward()`，跟踪 `[B,S,H] -> [S,B,H] -> [S/T,B,H]`，再对照 [张量并行原语](tensor_parallel_primitives.md) 的 embedding 与 SP mapping。
4. 读 `RotaryEmbedding.get_rotary_seq_len()` 和 `forward()`，分别验证普通训练、inference、packed 与 CP 分支。
5. 转到 [Transformer Core](transformer_core.md) 的 `TransformerBlock.forward()`、`TransformerLayer.forward()` 和 `SelfAttention.forward()`，观察 RoPE、inference 和 packed 参数如何被消费。
6. 返回 `LanguageModule.compute_language_model_loss()`，再读 TP/fused vocab-parallel CE 的 collective。
7. 阅读 `setup_embeddings_and_output_layer()`，分别模拟 `P=1` 和 `P>1` 的初值同步。
8. 阅读 `LanguageModule.sharded_state_dict()`、`tie_embeddings_and_output_weights_state_dict()` 与 `GPTModel.sharded_state_dict()`，串起运行时共享和 checkpoint replica。
9. 最后读 [模型执行参数](model_execution_parameters.md)、[分布式数据并行](distributed_data_parallel.md) 与 pipeline schedule，把单次 forward 放回 prefill/decode 或 1F1B 生命周期。

## 15. 相关模块文档

- [GPT 数据集流水线](gpt_dataset_pipeline.md)：`tokens/labels/position_ids/attention_mask/loss_mask` 的来源；
- [模型执行参数](model_execution_parameters.md)：`InferenceParams`、KV cache、`PackedSeqParams` 与 THD；
- [并行运行时配置](parallel_runtime_configuration.md)：TP/SP/CP/PP/DP 和 embedding group 的 rank 拓扑；
- [张量并行原语](tensor_parallel_primitives.md)：vocab embedding、Column linear、SP mappings 与 vocab-parallel CE；
- [Transformer Core](transformer_core.md)：decoder block、attention、MLP、`ModuleSpec` 和 shape 保持；
- [融合 Transformer 操作](fused_transformer_operations.md)：fused vocab-parallel CE 与其他融合算子；
- [Transformer Engine 集成](transformer_engine_integration.md)：TE layer spec、FP8、flash attention/decode 与 CP 通信；
- [混合专家](mixture_of_experts.md)：当 decoder spec 选择 MoE layer 时的 routing、dispatch 和 expert compute；
- [Microbatch 调度](microbatch_scheduling.md)：global batch 到 microbatch 数量的映射；
- [分布式数据并行](distributed_data_parallel.md)：梯度 bucket、deferred wgrad 周边时序和共享 embedding 梯度收尾；
- [优化器](optimization.md)：mixed precision 与参数更新；
- [分布式检查点](distributed_checkpointing.md)：sharded state、replica、保存/加载与 resharding。
