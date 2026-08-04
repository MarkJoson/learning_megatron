# 模型执行参数（Megatron Core v0.10）

`model_execution_parameters` 是 Megatron Core（MCore）forward 路径上的轻量“执行数据平面”。它不描述模型结构，也不初始化并行拓扑，而是用两个对象携带一次执行所需的动态状态：`InferenceParams` 保存自回归推理的游标与逐层 KV cache，`PackedSeqParams` 描述 packed sequence 的物理布局和逻辑序列边界。前者让 decode 复用历史 K/V，后者让多个变长样本共享一段紧凑 token 缓冲区且不会发生跨样本 attention。

本文以源码标签 **`core_v0.10.0`** 为基线，只讨论 `megatron/core` 主线。文中不采用 `legacy/` 下的模型、生成器或流水线实现。

## 1. 设计动机

### 1.1 为什么把推理状态放在模型外部

自回归生成在每一步只新增少量 token，但 attention 仍需要此前所有位置的 K/V。如果每一步都从 prompt 开始重新计算，单步计算量会随已生成长度持续增长。`InferenceParams` 将以下易变状态从模型权重和 `TransformerConfig` 中分离出来：

- 本轮请求允许的最大 batch/sequence 容量；
- 当前要写入 cache 的 sequence 与 batch 起点；
- 当前 PP stage 上各层的 K/V 缓冲区；
- beam search 或候选筛选后 batch 维的重排。

这样同一个 `GPTModel` 可服务多轮请求，而请求状态的创建、推进和销毁由 inference wrapper 控制。代价是调用方必须严格维护 offset；`InferenceParams` 本身不会自动判断一次 forward 是 prefill 还是 decode。

### 1.2 为什么 packed sequence 需要独立元数据

对长度分别为 `s₀, s₁, …` 的样本做普通 padding，会把所有样本补到同一长度并浪费 attention 计算。THD 布局把有效 token 串接成一维 token 轴 `t`，Q/K/V 不再保留真实 batch 维。此时 kernel 仅凭张量形状无法知道每个样本的边界，因此必须额外传入 cumulative sequence lengths、最大长度以及可选的物理 padding 边界。

`PackedSeqParams` 只描述布局，不持有 hidden states，也不执行 packing。这个分离使数据整理、RoPE 和 Transformer Engine（TE）attention 可以共享同一份边界定义。

### 1.3 两个对象的边界

| 对象 | 生命周期 | 可变性 | 核心消费者 | 不负责的事项 |
|---|---|---|---|---|
| `InferenceParams` | 一轮生成请求，跨多个 forward step | offset 与 cache 持续变化 | inference wrapper、`GPTModel`、`Attention` | 权重配置、进程组创建、采样策略、cache 跨 rank 同步 |
| `PackedSeqParams` | 一个 batch/microbatch 的 forward | 通常构造后只读；padding 路径可能补写字段 | `GPTModel`、RoPE、`TEDotProductAttention` | token packing、loss mask、数据广播、TE kernel 实现 |

二者都是运行时协议对象，而不是完整配置类。v0.10 中它们几乎不做类型和一致性校验，错误通常在 attention kernel 或切片处才暴露。

## 2. 入口符号与推荐调用链

| 文件 | 入口符号 | 构造/导入方式 | 关键入口 |
|---|---|---|---|
| `megatron/core/inference_params.py` | `InferenceParams` | `from megatron.core import InferenceParams` | `__init__()`、`swap_key_value_dict()`、`__str__()` |
| `megatron/core/packed_seq_params.py` | `PackedSeqParams` | `from megatron.core.packed_seq_params import PackedSeqParams` | dataclass 构造器；无自定义方法 |

两条主调用链如下：

```text
AbstractModelInferenceWrapper.prep_model_for_inference
  └─ InferenceParams(max_batch_size, max_sequence_length)
       └─ GPTModel.forward
            └─ TransformerBlock.forward
                 └─ TransformerLayer.forward
                      └─ Attention.forward
                           ├─ Attention._adjust_key_value_for_inference
                           └─ Attention.flash_decoding          # 可选快速 decode

上游 batch/collator 构造 PackedSeqParams
  └─ GPTModel.forward
       ├─ RotaryEmbedding.get_rotary_seq_len
       └─ TransformerBlock.forward
            └─ TransformerLayer.forward
                 └─ Attention.forward
                      ├─ apply_rotary_pos_emb                   # BSHD/THD 分流
                      └─ TEDotProductAttention.forward
                           └─ Transformer Engine attention kernel
```

`DotProductAttention` 明确断言 `packed_seq_params is None`；packed sequence 必须走 `TEDotProductAttention`。模型装配和 attention 层细节见 [Transformer Core](transformer_core.md)，TE 封装及版本适配见 [Transformer Engine 集成](transformer_engine_integration.md)。

## 3. 系统位置与依赖架构

```mermaid
flowchart TB
    Caller["生成循环 / batch collator"]
    IP["InferenceParams<br/>时间游标 + 每层 cache"]
    PSP["PackedSeqParams<br/>THD 边界 + 最大长度"]
    GPT["GPTModel.forward"]
    RoPE["RotaryEmbedding / apply_rotary_pos_emb"]
    Block["TransformerBlock / TransformerLayer"]
    Attn["Attention"]
    Cache["当前 PP stage 的本地 KV cache"]
    TE["TEDotProductAttention"]
    TP["TP linear / logits gather"]
    CP["TE context-parallel attention"]
    PP["PP stage 间 activation P2P"]

    Caller --> IP
    Caller --> PSP
    IP --> GPT
    PSP --> GPT
    GPT --> RoPE
    GPT --> Block --> Attn
    IP --> Attn --> Cache
    PSP --> RoPE
    PSP --> TE
    Attn --> TE
    Attn --> TP
    TE --> CP
    GPT --> PP
```

依赖方向有两个重要约束：

1. `InferenceParams` 和 `PackedSeqParams` 都不依赖 `parallel_state`，因此对象本身与进程组无关；真正的并行语义由消费者解释。
2. PP 的 P2P 只传 activation tensor，不会序列化 Python 参数对象。每个会执行 attention 的 PP rank 都必须在本地拿到语义一致的参数，并以一致时机推进 offset。

进程组构造与 rank 布局见 [并行运行时配置](parallel_runtime_configuration.md)，TP 布局转换与 collective 见 [张量并行原语](tensor_parallel_primitives.md)，GPT 顶层装配见 [GPT 语言模型](gpt_language_model.md)。

## 4. 统一符号、张量布局与并行含义

本文使用以下符号：

| 符号 | 含义 |
|---|---|
| `Smax` | 请求允许的最大 sequence length |
| `Bmax` | 请求允许的最大 batch size |
| `sq`, `skv` | 当前 Q、K/V 的 sequence length |
| `b` | 当前 forward 的局部 batch size |
| `h` | model hidden size |
| `nh` | 全局 attention head 数 |
| `ng` | 全局 query group 数；MHA 时 `ng = nh` |
| `p` | tensor model parallel world size |
| `d` | 每个 attention head 的维度，即 `kv_channels` |
| `tq`, `tkv` | packed Q、K/V 缓冲区中的 token 数 |

普通 attention 在 `Attention.forward()` 中采用 sequence-major 布局：

```text
hidden_states : [sq, b, h]
query         : [sq, b, nh/p, d]
key/value     : [skv, b, ng/p, d]
output        : [sq, b, h]
```

THD packed self-attention 通常以 dummy batch 维进入 MCore：

```text
hidden_states : [t, 1, h]
query         : [t, 1, nh/p, d] --squeeze(1)--> [t, nh/p, d]
key/value     : [t, 1, ng/p, d] --squeeze(1)--> [t, ng/p, d]
TE output     : [t, nh/p, d]
MCore output  : [t, 1, h]       # reshape 后再过 row-parallel projection
```

`qkv_format` 的常见值：

| 值 | Q/K/V 逻辑布局 | 本模块中的用途 |
|---|---|---|
| `'sbhd'` | `[sequence, batch, heads, head_dim]` | TE 的常规默认布局 |
| `'bshd'` | `[batch, sequence, heads, head_dim]` | 开启特定 fused RoPE 路径时由 TE wrapper 采用 |
| `'thd'` | `[total_tokens, heads, head_dim]` | packed sequence 的核心布局；无真实 batch 维 |

## 5. `InferenceParams`：自回归状态与 KV cache

### 5.1 字段契约

```python
InferenceParams(max_batch_size, max_sequence_length)
```

注意构造参数顺序是 **batch 在前、sequence 在后**。

| 字段 | 初值 | 含义 | 更新者 |
|---|---:|---|---|
| `max_sequence_length` | 构造参数 | 每层 cache 的 sequence 容量 `Smax` | 请求创建者；运行中应保持不变 |
| `max_batch_size` | 构造参数 | 每层 cache 的 batch 容量 `Bmax` | 请求创建者；运行中应保持不变 |
| `sequence_len_offset` | `0` | 当前输入应写入 cache 的 sequence 起点 | inference wrapper 在完整 context window 后递增 |
| `batch_size_offset` | `0` | 当前 batch microbatch 应写入 cache 的 batch 起点 | 大 batch PP 推理循环逐 microbatch 递增，窗口结束归零 |
| `key_value_memory_dict` | `{}` | `layer_number -> (key_memory, value_memory)`；部分非 Transformer 消费者也复用此字典 | 各本地层首次 forward 时惰性分配 |

`__str__()` 只显示容量、offset 和字典 keys，不展开 cache tensor，适合日志；它不提供状态校验。

### 5.2 cache 的分配与局部形状

每个 `Attention` 层第一次看到自己的 `layer_number` 时，调用 `_allocate_memory()` 分配：

```text
key_memory   : [Smax, Bmax, ng/p, d]
value_memory : [Smax, Bmax, ng/p, d]
device       : torch.cuda.current_device()
dtype        : 与本次 key/value 相同
```

单层、单 TP rank 的近似 cache 字节数为：

```text
2 * Smax * Bmax * (ng / p) * d * element_size
```

其中因子 `2` 对应 K 和 V。PP 会把不同层放在不同 stage，所以每个进程只持有本 stage 本地层的 cache；TP 则让每个 rank 只持有自己的 `ng/p` query-group shard。DP 副本互不共享请求状态。

对于 MQA/GQA，cache 第三维是 `num_query_groups_per_partition`，不是 `num_attention_heads_per_partition`。估算显存时若仍按 head 数计算会明显高估或低估。

### 5.3 一次 cache 更新

设当前 Q/K/V 的 sequence 长度为 `s`、batch 大小为 `b`：

```text
batch_start    = batch_size_offset
batch_end      = batch_start + b
sequence_start = sequence_len_offset
sequence_end   = sequence_start + s

cache[sequence_start:sequence_end,
      batch_start:batch_end, ...] = current_k_or_v

attention key/value = cache[:sequence_end,
                            batch_start:batch_end, ...]
```

代码用 `assert` 检查 `batch_end <= Bmax` 和 `sequence_end <= Smax`。这些检查在 Python `-O` 下可能被移除，因此生产调用方不能把它们当作容量管理机制。

当 `sequence_len_offset > 0` 时，普通 decode 路径把 `attn_mask_type` 改为 `AttnMaskType.no_mask`。该契约默认 offset 为零的调用完成 prefill，之后的调用是单 token decode；如果调用方用 `sequence_len_offset > 0` 传入多 token 的增量 chunk，应单独验证 causal 语义。

### 5.4 prefill、decode 与 PP 时序

```mermaid
sequenceDiagram
    participant Loop as 生成循环
    participant Wrap as Inference wrapper（每个 rank）
    participant S0 as PP stage 0
    participant Sn as PP stage N
    participant KV as 各 stage 本地 KV cache

    Loop->>Wrap: 创建 InferenceParams(Bmax, Smax)
    Note over Wrap,KV: prefill：sequence_len_offset = 0
    loop 同一 context window 的 batch microbatch
        Wrap->>S0: tokens / position_ids
        S0->>KV: 写 [0:prompt_len, batch_start:batch_end]
        S0->>Sn: isend/irecv activation
        Sn->>KV: 本地层写相同 batch/sequence 区间
        Wrap->>Wrap: batch_size_offset += current_micro_batch_size
    end
    Wrap->>Wrap: sequence_len_offset += prompt_len
    Wrap->>Wrap: batch_size_offset = 0
    Note over Wrap,KV: decode：通常每次输入 1 token
    loop 每个生成 step
        Wrap->>S0: next token
        S0->>KV: 写 [offset:offset+1]，读取 [:offset+1]
        S0->>Sn: 阻塞式 P2P activation
        Sn->>KV: 更新本地层 cache
        Wrap->>Wrap: sequence_len_offset += 1
    end
```

v0.10 的 `AbstractModelInferenceWrapper` 有两种 batch 路径：

- 小输入或无 PP：整批 forward，结束后直接增加 `sequence_len_offset`；
- 大输入且有 PP：沿 batch 切 microbatch，逐个执行 `recv → model forward → send`，每次推进 `batch_size_offset`，所有 microbatch 完成后才推进 `sequence_len_offset` 并把 batch offset 清零。

这里的 P2P 使用 `torch.distributed.P2POp` 包装 `irecv`/`isend`，再由 `torch.distributed.batch_isend_irecv` 提交并等待，之后执行 CUDA synchronize。它是推理专用的顺序 forward 管线，不包含 backward，也不是训练时的 1F1B；该 wrapper 还明确拒绝 interleaved pipeline model chunks。

### 5.5 常规 decode 与 flash decode

常规路径先把当前 K/V 写入 cache，再把 `[:sequence_end]` 的完整历史交给 core attention；随后 RoPE 对 Q 使用 `[sequence_start:sequence_end]`，对 K 使用 `[:sequence_end]`。

`config.flash_decode=True` 时有两段行为：

1. prefill 仍通过 `_adjust_key_value_for_inference()` 建立 cache，并在写入前给 K 应用 RoPE；
2. cache 已存在的后续 decode 直接调用 `flash_attn_with_kvcache`，kernel 负责 RoPE、cache 更新与 attention，并提前返回 output projection 结果。

flash decode 会把本地张量从 `[s, b, groups, d]` 转成 kernel 需要的 `[b, s, groups, d]`，并把 `cache_seqlens` 设为 `sequence_len_offset - 1`。因此不要在外部复制普通路径的 cache 写入逻辑，也不要绕过 wrapper 随意改变 offset 约定。

### 5.6 batch/beam 重排

`swap_key_value_dict(batch_idx)` 对字典中每层的 K/V 执行：

```python
new_key   = key[:, batch_idx]
new_value = value[:, batch_idx]
```

这允许 beam search 重新排序、复制或丢弃候选历史。契约要求：

- cache 已经非空，否则抛 `ValueError`；
- `len(batch_idx) == cache.shape[1]`，即索引长度等于已分配的完整 `Bmax` 维；
- 所有字典项都必须是二元 tensor tuple，且 batch 都在维 `1`；
- 高级索引会产生新的 tensor 并替换字典项，不是原地 view。

MCore 的 Mamba 和多模态路径也会复用 `key_value_memory_dict` 存放不同状态或元数据。若一个请求混合这些 payload，调用 `swap_key_value_dict()` 前必须确认所有条目都满足上述二元 tensor 与维度约定；该方法没有按 key 类型分流。

### 5.7 进程组与通信原语

`InferenceParams` 没有任何 collective。它在并行系统中的实际行为如下：

| 并行维度 | 状态所有权 | 相关通信 |
|---|---|---|
| TP | 每个 rank 保存本地 head/query-group shard | QKV/output linear 的 TP collective 由 [张量并行原语](tensor_parallel_primitives.md) 发起；最终 logits 可做 TP gather |
| PP | 每个 stage 只缓存本地 layers | wrapper 用 `isend`/`irecv` + `batch_isend_irecv` 传 activation；不传 cache 或参数对象 |
| DP | 每个 replica 有独立请求和 cache | 本模块不做 DP broadcast/all-reduce |
| CP | 对象不创建 CP group | 若所选 attention 支持 CP，通信由 TE attention 消费 `cp_group`；v0.10 的 cache 对 CP 组合需按实际 kernel 路径验证 |

## 6. `PackedSeqParams`：THD 布局协议

### 6.1 字段契约

| 字段 | 期望内容 | 典型形状/类型 | 消费位置 |
|---|---|---|---|
| `qkv_format` | Q/K/V 布局标识，packed 主路径应为 `'thd'` | `str` | `Attention`、TE wrapper |
| `cu_seqlens_q` | Q 各逻辑序列长度的前缀和 | `[B+1]`, CUDA `torch.int32` | THD RoPE、TE attention |
| `cu_seqlens_kv` | K/V 各逻辑序列长度的前缀和 | `[B+1]`, CUDA `torch.int32` | THD RoPE、TE attention |
| `cu_seqlens_q_padded` | Q 在物理 padded 缓冲区中的边界 | `[B+1]`, CUDA `torch.int32`，可选 | padding-aware RoPE、较新 TE |
| `cu_seqlens_kv_padded` | K/V 在物理 padded 缓冲区中的边界 | `[B+1]`, CUDA `torch.int32`，可选 | padding-aware RoPE、较新 TE |
| `max_seqlen_q` | batch 中 Q 的最大物理/支持长度 | scalar-like `Tensor`；部分 v0.10 调用点也传 Python `int` | RoPE 长度、TE kernel launch |
| `max_seqlen_kv` | batch 中 K/V 的最大物理/支持长度 | 同上 | RoPE 长度、TE kernel launch |

对 self-attention，Q 与 K/V 的两组字段通常相同；cross-attention 可以不同。dataclass 的默认值全部是 `None`，并且没有 `__post_init__`，所以“成功构造”不代表参数可执行。

必须维持以下基本不变量：

```text
cu_seqlens[0] == 0
cu_seqlens 单调不减
len(cu_seqlens_q) == len(cu_seqlens_kv) == B + 1
cu_seqlens_q[-1]  == Q 的逻辑有效 token 总数
cu_seqlens_kv[-1] == K/V 的逻辑有效 token 总数
max_seqlen_* >= 对应单条序列所需的最大长度
```

TE/Fused RoPE 常要求 cumulative arrays 位于与 Q/K/V 相同的 CUDA device 且 dtype 为 `torch.int32`。不要依赖自动 dtype/device 转换。

### 6.2 逻辑边界与物理 padding 边界

设三条样本的有效长度是 `[3, 2, 4]`：

```text
cu_seqlens = [0, 3, 5, 9]
```

若每条样本在实际存储中分别占 `[4, 4, 4]` 个位置，则：

```text
cu_seqlens_padded = [0, 4, 8, 12]
```

前者告诉 attention 哪些 token 有效并阻止不同样本互相可见；后者告诉 RoPE/kernel 每条序列在物理 tensor 中从哪里开始和结束。二者不能互换。没有额外 per-sequence padding 时，padded 字段可为 `None`，consumer 回退到普通 `cu_seqlens_*`。

### 6.3 packed 数据流

```mermaid
flowchart LR
    Samples["变长样本<br/>长度 s0, s1, ..."]
    Pack["上游拼接有效 token<br/>构造 cumulative lengths"]
    Params["PackedSeqParams<br/>qkv_format='thd'"]
    Hidden["hidden_states<br/>[t, 1, h]"]
    GPT["GPTModel.forward"]
    Len["get_rotary_seq_len<br/>max(max_seqlen_q, max_seqlen_kv)"]
    QKV["SelfAttention Q/K/V<br/>squeeze dummy batch"]
    Rope["THD RoPE<br/>按 cu_seqlens 分段重置位置"]
    TE["TEDotProductAttention<br/>padding/padding_causal"]
    Restore["reshape [t, 1, h]<br/>output projection"]

    Samples --> Pack
    Pack --> Params
    Pack --> Hidden
    Params --> GPT
    Hidden --> GPT
    GPT --> Len
    GPT --> QKV
    Params --> Rope
    QKV --> Rope --> TE --> Restore
    Params --> TE
```

具体执行顺序是：

1. `GPTModel.forward()` 将 `packed_seq_params` 同时传给 `RotaryEmbedding.get_rotary_seq_len()` 和 `TransformerBlock`。
2. RoPE 的全局生成长度取 `max(max_seqlen_q, max_seqlen_kv)`；源码约定这些最大值是 TP/CP 切分前的长度。
3. `Attention.forward()` 在参数非空时对 Q/K/V 执行 `squeeze(1)`，去掉 dummy batch 维。
4. RoPE 优先选择 `cu_seqlens_*_padded`；不存在时使用普通 `cu_seqlens_*`。THD 实现逐序列切分，使每条样本的位置从零重新开始。
5. `TEDotProductAttention.forward()` 用 `dataclasses.asdict()` 将所有字段映射为 TE kwargs，并按 TE 版本删除不支持的字段。
6. THD 输出从 `[t, nh/p, d]` reshape 为 `[t, 1, (nh/p)*d]`，再交给 row-parallel output projection。

### 6.4 TP、SP、CP 与通信

`PackedSeqParams` 自身不通信，但它定义了通信后 tensor 的解释方式：

- **TP**：Q/K/V head 维已按 TP rank 切为 `nh/p` 或 `ng/p`；TE 同时获得 `tp_group`。TP linear 的 collective 由 TP 层执行。
- **SP**：hidden sequence/token 轴可进一步散布到 TP ranks；`max_seqlen_*` 仍表示切分前长度，不能改成本 rank 的局部长度。
- **CP**：TE 获得 `cp_group`、global ranks 与专用 CUDA stream。v0.10 支持的 `cp_comm_type` 包括默认 `p2p`，较新 TE 下还可用分层 `a2a+p2p`。这些 P2P/all-to-all 由 TE kernel 发起，而不是 dataclass 发起。
- **PP**：每个有 attention layer 的 stage 都需要本地 `PackedSeqParams`。PP activation `isend`/`irecv` 不携带 cumulative arrays。

THD 的 unfused RoPE 在 CP 下会按 `cp_size` 调整 cumulative lengths，并按 CP rank 选择序列的前后片段；fused THD RoPE + CP 在此版本代码中要求 TE 版本高于 `1.11.0`（即至少 1.12 系列）。CP rank 与 group 的定义见 [并行运行时配置](parallel_runtime_configuration.md)。

### 6.5 TE 版本门控与 mask 语义

| 条件 | v0.10 wrapper 行为 |
|---|---|
| TE `< 1.3.0` | 从 kwargs 删除 `max_seqlen_q/max_seqlen_kv` |
| TE `< 1.10.0` | 从 kwargs 删除 `cu_seqlens_q_padded/cu_seqlens_kv_padded` |
| THD 且 TE `>= 1.7.0` | `causal` 转为 `padding_causal`，`no_mask` 转为 `padding`，以满足 THD cuDNN/Flash Attention 接口 |
| `apply_rope_fusion` 且常规布局 | wrapper 可能改用 `'bshd'` 并转置 Q/K/V |
| 原生 `DotProductAttention` | 直接拒绝任何非 `None` 的 `packed_seq_params` |

版本门控只是避免把未知 keyword 传给旧 TE；它不能让旧版本正确理解 padded THD。如果 correctness 依赖 `cu_seqlens_*_padded`，删除字段后的旧 TE 路径不应被视为等价实现。

## 7. 组件交互对照

| 上游/下游模块 | 与本模块的关系 | 本文不重复的内容 |
|---|---|---|
| [GPT 数据集流水线](gpt_dataset_pipeline.md) | 产生 token 样本；packing/collation 层据此构造边界元数据 | indexed sample、mask 与 dataset cache |
| [GPT 语言模型](gpt_language_model.md) | `GPTModel.forward()` 是两个对象进入模型的主要入口 | embedding、decoder 装配、logits/loss |
| [Transformer Core](transformer_core.md) | 逐层透传参数，attention 消费 cache 与 THD 元数据 | layer spec、attention/MLP/block 结构 |
| [Transformer Engine 集成](transformer_engine_integration.md) | 将 `PackedSeqParams` 展开为 TE kwargs；执行 THD/CP attention | TE layer 封装、FP8 与版本适配全貌 |
| [张量并行原语](tensor_parallel_primitives.md) | 定义 head/hidden shard 周围的 linear 和 collective | column/row parallel、mapping autograd |
| [并行运行时配置](parallel_runtime_configuration.md) | 提供 TP/PP/CP group 与 rank 查询 | rank 生成、group 初始化、拓扑约束 |

`InferenceParams` 与训练的 microbatch 数计算没有直接依赖。inference wrapper 中为降低单次 activation 体积而做的 batch 切分，是按 `inference_batch_times_seqlen_threshold` 临时计算的，不应与 [Microbatch 调度](microbatch_scheduling.md) 中训练 global batch 的 microbatch calculator 混为一谈。

## 8. 使用示例

### 8.1 手动维护推理 offset

```python
from megatron.core import InferenceParams

params = InferenceParams(max_batch_size=batch_size, max_sequence_length=max_length)

# Prefill: input_ids.shape == [batch_size, prompt_length]
logits = model(
    input_ids,
    position_ids,
    attention_mask,
    inference_params=params,
)
params.sequence_len_offset += input_ids.size(1)

# Decode: 通常每次仅传一个新 token。
for next_token in generated_tokens:
    logits = model(
        next_token,                 # [batch_size, 1]
        next_position_id,
        attention_mask,
        inference_params=params,
    )
    params.sequence_len_offset += 1
```

如果使用 MCore inference wrapper，offset 已由 wrapper 更新，调用方不能再次递增。新请求最稳妥的做法是新建 `InferenceParams`，而不是只把 offset 归零后复用旧 cache。

### 8.2 构造 self-attention THD 参数

```python
import torch
from megatron.core.packed_seq_params import PackedSeqParams

lengths = torch.tensor([6, 13, 3], device="cuda", dtype=torch.int32)
cu_seqlens = torch.cat(
    [torch.zeros(1, device="cuda", dtype=torch.int32), lengths.cumsum(0)]
)
max_seqlen = lengths.max()

packed = PackedSeqParams(
    qkv_format="thd",
    cu_seqlens_q=cu_seqlens,
    cu_seqlens_kv=cu_seqlens,
    max_seqlen_q=max_seqlen,
    max_seqlen_kv=max_seqlen,
)

# packed_hidden.shape == [lengths.sum(), 1, hidden_size]
output = model(
    input_ids=None,
    position_ids=None,
    attention_mask=None,
    decoder_input=packed_hidden,
    packed_seq_params=packed,
)
```

示例只展示参数协议。真实训练还必须让 labels/loss mask 与 token 拼接顺序一致，并确保所选 layer spec 使用 `TEDotProductAttention`。

## 9. 易错点与排查建议

| 症状/错误 | 常见原因 | 建议检查 |
|---|---|---|
| 第二个请求读到上个请求内容 | 复用了旧 `key_value_memory_dict` | 每轮请求新建对象，或同时清空 cache 和两个 offset |
| cache 越界 assert | `Smax/Bmax` 太小，或 offset 更新次数错误 | 打印 `InferenceParams`，核对每个完整 window 只增加一次 sequence offset |
| 大 batch 的样本历史串位 | 在 batch microbatch 循环内错误更新 sequence offset，或未更新 batch offset | batch offset 逐 microbatch 增长；sequence offset 在整批完成后增长 |
| decode 结果与 full forward 不同 | prefill 后 offset 未推进、重复推进，或多 token 增量错误使用 `no_mask` | 先做 `B=1` 的 token-by-token 等价性测试 |
| beam 重排报错或状态损坏 | `batch_idx` 长度不是 `Bmax`，或字典中混入非标准 payload | 检查每项的 tuple 结构和 batch 维；必要时为新状态设计独立重排逻辑 |
| packed 输入仍跨样本 attention | cumulative lengths 不单调/末值错误，或 mask type/kernel 不支持 THD | 对比逐样本独立 forward，验证边界与 TE layer spec |
| RoPE 位置在第二条样本继续累加 | 未传 `cu_seqlens_*`，或误传物理边界 | logical 与 padded cumulative arrays 分开构造 |
| CP+padding 输出错误 | 缺少 padded cumulative arrays，或旧 TE 将字段删除 | 使用支持该字段的 TE，并覆盖 CP correctness 测试 |
| `squeeze(1)` 后 shape 异常 | THD 输入没有 dummy batch `1` | 进入 attention 前保持 hidden shape `[t, 1, h]` |
| `DotProductAttention` 直接 assert | packed sequence 使用了非 TE core attention | layer spec 改用 `TEDotProductAttention` |
| 某些 PP stage 缺字段/挂起 | 只在首 stage 构造了参数；P2P 不传 Python 对象 | 让每个 attention stage 的 forward step 获得一致元数据 |
| 修改字段后旧 TE 报未知 keyword | TE wrapper 会把 dataclass 全量展开 | 新字段必须同步设计版本门控或显式 kwargs 映射 |

不建议默认组合 `InferenceParams` 与 `PackedSeqParams`。v0.10 没有统一校验两者的交互，而 cache offset 是矩形 `[sequence, batch, ...]` 语义，THD 则把多个样本压到一条 token 轴；除非具体模型路径有明确测试，否则应将自回归 cache 和 packed training 视为两种独立执行模式。

## 10. 贡献与测试指南

### 10.1 修改 `InferenceParams`

- 新 cache payload 必须定义所有权：是 per-request、per-layer、per-PP-stage 还是 per-TP-shard。
- 若 payload 需要 beam reorder，明确 batch 维并更新 `swap_key_value_dict()`；不要假定所有状态都能用 `tensor[:, batch_idx]`。
- offset 语义的修改必须同时检查普通 attention、flash decode、无 PP、小 batch PP 和大 batch PP 路径。
- 不要在此对象中隐式创建 process group 或发起 collective；通信应留在知道 tensor layout 的消费者中。
- 容量错误若需要在优化模式下仍可靠失败，应使用显式异常而不是只增加 `assert`。

建议至少覆盖：

1. prefill + N 次单 token decode 与无 cache full forward 等价；
2. `batch_size_offset` 下两个 microbatch 写入不同 cache 区间；
3. `Smax/Bmax` 边界和越界；
4. beam reorder 含重复索引、置换索引；
5. TP>1 时 cache 第三维、PP>1 时本地 layer keys；
6. flash decode 与普通 decode 的数值对照。

### 10.2 修改 `PackedSeqParams`

- 字段名也是传给 TE 的 keyword 名；新增或重命名字段必须同步修改 TE wrapper 和版本门控。
- 明确字段描述的是逻辑长度、物理长度还是 rank-local 长度，避免一个整数承担多种语义。
- cumulative tensors 应测试 dtype、device、首末值、单调性以及 Q/KV 非对称场景。
- 同时检查 fused/unfused RoPE；二者对 CP 与 padded boundaries 的支持版本不同。
- packing correctness 测试应比较“packed batch”与“逐样本独立运行”，只比较 shape 不能发现跨样本泄漏。

建议测试矩阵至少包含：无 padding、per-sequence padding、`B=1`、不同 Q/KV 长度、TP/SP、CP>1、CP+padding，以及当前项目支持的最低/最高 TE 版本。

## 11. 建议阅读顺序

1. `inference_params.py::InferenceParams`：先掌握五个字段和 `swap_key_value_dict()` 的维度假设。
2. `transformer/attention.py::Attention._adjust_key_value_for_inference`：理解 cache 的真实形状、切片与 RoPE 区间。
3. `inference/model_inference_wrappers/abstract_model_inference_wrapper.py`：观察两个 offset 在无 PP、小 batch PP、大 batch PP 中的推进时机。
4. `packed_seq_params.py::PackedSeqParams`：记住 logical 与 padded cumulative lengths 的区别。
5. `models/common/embeddings/rotary_pos_embedding.py` 和 `rope_utils.py`：理解 BSHD/THD、SP/CP 下 RoPE 长度与局部切片。
6. `extensions/transformer_engine.py::TEDotProductAttention`：最后阅读字段展开、TE 版本门控、mask 改写与 CP group 注入。
7. 回到 `models/gpt/gpt_model.py::GPTModel.forward` 与 `transformer/transformer_block.py::TransformerBlock.forward`，串联两个对象从模型入口到每一层的完整透传路径。

