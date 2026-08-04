# Mixture of Experts（MoE）

## 1. 模块定位与设计动机

`megatron/core/transformer/moe` 是 Megatron Core v0.10 中把 Transformer 的稠密 MLP 替换为稀疏专家计算的实现。它的目标不是减少每个 Token 的表达能力，而是在总参数量随专家数 `E` 增长时，让每个 Token 只执行 `top-k` 个专家，从而把“模型容量”与“单 Token 计算量”部分解耦。

该模块解决四个彼此耦合的问题：

1. **选择专家**：`TopKRouter` 将每个 Token 映射到少数专家，并通过辅助损失、Z-Loss 或 Sinkhorn 缓解负载倾斜。
2. **移动 Token**：dispatcher 把 Token 变为“按目标专家连续”的布局，并跨 expert parallel（EP）rank 交换数据。
3. **高效执行专家**：`SequentialMLP`、`GroupedMLP` 和 `TEGroupedMLP` 在可维护性、Grouped GEMM、Transformer Engine/FP8 能力之间取舍。
4. **恢复语义顺序**：dispatcher 按路由概率加权并 scatter-add 回原 Token 顺序；当 `top-k > 1` 时，同一 Token 的多个专家结果在此处求和。

本文只覆盖 MCore v0.10 的 `megatron/core` 主线。不会引用或混入 `megatron/legacy` 目录中的实现。`moe_token_dispatcher_type="alltoall_seq"` 在 `MoELayer` 中仍保留选择分支，但其实现文件不属于本模块树给出的核心组件，因此这里只说明接口差异，不展开内部算法。

与整个系统的关系：

- 并行组如何创建、rank 如何编号，参见 [并行运行时配置](parallel_runtime_configuration.md)。
- `all_to_all`、sequence-parallel all-gather/reduce-scatter 的 autograd 语义，参见 [张量并行原语](tensor_parallel_primitives.md)。
- MoE 参数仍由 DDP/优化器管理；梯度桶机制参见 [分布式数据并行](distributed_data_parallel.md)。

## 2. 入口与总体架构

### 2.1 入口符号

| 层次 | 入口符号 | 责任 |
|---|---|---|
| Transformer 集成 | `TransformerLayer.__init__` / `TransformerLayer.forward` | 通过 `ModuleSpec` 将 `MoELayer` 构建到 `self.mlp`，执行结果进入 MLP 的 bias-dropout-add 残差路径 |
| MoE 门面 | `MoELayer.forward` | 串联 router、dispatch、expert、combine；可对整个 MoE 子图做 activation recompute |
| 路由 | `TopKRouter.forward` | 生成 `probs` 与布尔 `routing_map` |
| 分发 | `MoETokenDispatcher.token_permutation` | 跨 rank 通信并按本地专家分组 |
| 专家 | `SequentialMLP.forward` / `GroupedMLP.forward` / `TEGroupedMLP.forward` | 对连续的专家 Token 分段执行两层 MLP |
| 合并 | `MoETokenDispatcher.token_unpermutation` | 逆通信、路由概率加权、按原 Token 索引累加 |
| 共享专家 | `SharedExpertMLP.forward` 及 overlap 分阶段 API | 为所有 Token 提供稠密共享路径，可与 routed-expert 通信重叠 |
| 辅助梯度 | `MoEAuxLossAutoScaler.apply` | 不改变前向激活，把辅助损失梯度挂接到主图并匹配主损失缩放 |

### 2.2 组件关系

```mermaid
flowchart LR
    TL["TransformerLayer<br/>mlp slot"] --> ML["MoELayer"]
    CFG["TransformerConfig"] --> ML
    PS["parallel_state<br/>EP / expert-TP / CP / PP groups"] --> ML

    ML --> R["TopKRouter"]
    R --> U["moe_utils<br/>top-k / capacity / aux loss / z-loss"]
    ML --> D{"Token dispatcher"}
    D --> AG["MoEAllGatherTokenDispatcher"]
    D --> A2A["MoEAlltoAllTokenDispatcher"]
    ML --> E{"Local experts"}
    E --> SEQ["SequentialMLP"]
    E --> GG["GroupedMLP"]
    E --> TEGG["TEGroupedMLP"]
    ML --> SH["SharedExpertMLP"]

    AG --> TP["tensor_parallel mappings"]
    A2A --> TP
    TEGG --> TE["Transformer Engine integration"]
    E --> CKPT["distributed checkpointing"]
    SH -. "可由 A2A dispatcher 分阶段调度" .-> A2A
```

`MoESubmodules` 是构建边界：`experts` 与 `shared_experts` 由 `ModuleSpec`/子模块 spec 注入，因此 Transformer Layer 不需要知道最终使用原生 Linear、Transformer Engine Linear 还是 grouped kernel。`BaseMoELayer` 根据 EP world size 计算当前 rank 持有的连续全局专家编号：

```text
E_local = E / EP
offset  = ep_rank * E_local
local_expert_indices = [offset, ..., offset + E_local - 1]
```

要求 `E % EP == 0`，并且每个 rank 至少持有一个专家。

## 3. 前向数据流与张量契约

记：

- `S`：全序列长度；开启 sequence parallel 时，本 rank 常见局部序列为 `S_l = S / TP`
- `B`：micro-batch size
- `H`：`hidden_size`
- `F`：`moe_ffn_hidden_size`
- `E`：全局专家数，`E_l = E / EP`
- `K`：`moe_router_topk`
- `T_l = S_l * B`：router 当前看到的局部 Token 数
- `N_e`：本次分到专家 `e` 的 Token 数，`N = Σ_e N_e`

```mermaid
flowchart TD
    X["hidden_states<br/>[S_l, B, H]"] --> G["Router gating<br/>W_g: [E, H]"]
    G --> L["logits<br/>[T_l, E]"]
    L --> K["Top-k + balancing/capacity"]
    K --> P["probs: [T_r, E]<br/>routing_map: bool[T_r, E]"]
    P --> PM["permute + EP/expert-TP communication"]
    PM --> DI["dispatched_input<br/>[N, H]<br/>按 local expert 连续"]
    DI --> EX["Expert MLP<br/>tokens_per_expert: [E_l]"]
    EX --> EO["expert_output<br/>[N, H]"]
    EO --> UP["逆通信 + probability weighting<br/>scatter_add by original token"]
    UP --> O["output<br/>[S_l, B, H]"]
    X -. "可选共享专家" .-> SX["SharedExpertMLP"]
    SX --> ADD["逐元素相加"]
    O --> ADD
```

主要调用链固定为：

```text
TransformerLayer.forward
  -> self.mlp(pre_mlp_layernorm_output)
     -> MoELayer.forward
        -> TopKRouter.forward
        -> token_dispatcher.token_permutation
        -> experts.forward
        -> token_dispatcher.token_unpermutation
        -> SharedExpertMLP（可选，串行或 overlap）
  -> mlp_bda(mlp_output, mlp_bias, residual)
```

形状要点：

| 阶段 | 张量 | 形状与含义 |
|---|---|---|
| 输入 | `hidden_states` | `[S_l, B, H]` |
| gate | `Router.weight` | `[E, H]`；linear 后为 `[S_l, B, E]`，随即展平为 `[T_l, E]` |
| 路由 | `probs` | `[T_r, E]`，仅被选位置非零；`alltoall_seq` 会先跨普通 TP gather logits，故 `T_r` 可能大于 `T_l` |
| 路由 | `routing_map` | `bool[T_r, E]`；无丢弃时每行恰有 `K` 个 `True` |
| 专家输入 | `dispatched_input` | `[N, H]`；按本地专家分段，边界由 CPU 上的 `tokens_per_expert[E_l]` 描述 |
| Grouped FC1 权重 | `w1` | `[E_l, H, F'/TP_x]`，GLU 时 `F'=2F`，否则 `F'=F` |
| Grouped FC2 权重 | `w2` | `[E_l, F/TP_x, H]` |
| 输出 | `output` | 恢复为 `[S_l, B, H]`，与稠密 MLP 插槽兼容 |

这里 `TP_x` 指 expert tensor parallel size，可能与 attention 使用的普通 TP size 不同；不要在 checkpoint 或通信代码中把两者混用。

## 4. 进程组与通信原语

| 进程组 | 获取入口 | MoE 中的用途 | 主要原语 |
|---|---|---|---|
| Expert parallel（EP） | `get_expert_model_parallel_group()` | 将 Token 发送到持有目标专家的 rank | variable-size `all_to_all` |
| Expert tensor parallel（expert TP） | `get_expert_tensor_parallel_group()` | 在一个专家内部切分 FC1/FC2；A2A dispatcher 在 Token 维做 AG/RS 以配合分片 GEMM | `gather_from_sequence_parallel_region`、`reduce_scatter_to_sequence_parallel_region` |
| Expert TP × EP 联合组 | `get_expert_tensor_and_model_parallel_group()` | AllGather dispatcher 复制 Token/路由；A2A 预处理收集全局 Token 计数 | all-gather（包装为 sequence-parallel gather） |
| Tensor × context parallel | `get_tensor_and_context_parallel_group()` | 汇总负载均衡统计，使辅助损失覆盖完整序列分区 | `all_reduce` |
| Context parallel | `get_context_parallel_group()` | `alltoall_seq` 路径的负载均衡统计 | `all_reduce` |
| Pipeline parallel（PP） | `get_pipeline_model_parallel_group()` | 只在 layer-wise MoE 指标汇总时跨 stage reduce；不参与单层 Token dispatch | `all_reduce` |
| Expert data parallel | `get_expert_data_parallel_rank()` | expert checkpoint shard 的 `replica_id` 与专家参数副本语义 | checkpoint 元数据；梯度同步由 DDP/optimizer 层负责 |

### 4.1 AllGather dispatcher

`MoEAllGatherTokenDispatcher` 先在 expert TP × EP 联合组上 all-gather `routing_map`、`probs` 和 Token：

```text
[T_l, H] --AG(TP_x * EP)--> [T_l * TP_x * EP, H]
                         --> 选择当前 rank 的 E_l 个专家
                         --> local permute
experts
                         --> local unpermute + 概率加权
                         --RS(TP_x * EP)--> [T_l, H]
```

优点是控制流简单，缺点是每个 rank 暂时持有联合组的全部 Token，HBM 与通信量随 `TP_x * EP` 增长。bias 会在逆向路径中同样 unpermute；由于 bias 在 TP rank 上重复，reduce-scatter 后还要除以 `tp_size`。

### 4.2 AllToAll dispatcher

`MoEAlltoAllTokenDispatcher` 只把选中 Token 发往目标 EP rank，并用可变 split size 表达负载不均：

```mermaid
sequenceDiagram
    participant C as CUDA compute stream
    participant EP as EP group
    participant TP as expert-TP group
    participant X as Local experts
    participant S as Shared-expert stream

    C->>C: preprocess routing_map / DtoH split metadata
    opt shared expert overlap
        C-->>S: pre_forward_comm
    end
    C->>C: permutation 1（按目标 EP）
    C->>EP: all_to_all(input_splits, output_splits)
    opt shared expert overlap
        EP-->>S: linear_fc1_forward_and_act
    end
    C->>TP: all-gather Token 行
    C->>C: permutation 2（按 local expert）
    C->>X: expert FC1 -> activation -> FC2
    C->>C: inverse permutation 2
    C->>TP: reduce-scatter Token 行并归并 TP 部分和
    C->>EP: reverse all_to_all
    opt shared expert overlap
        EP-->>S: linear_fc2_forward + post_forward_comm
    end
    C->>C: inverse permutation 1 + probability scatter-add
    S-->>C: wait_stream + add shared output
```

`preprocess()` 会把 `input_splits`、`output_splits`、`tokens_per_expert` 等元数据异步拷到 CPU。代码用 `cuda_sync_point` 把同步推迟到真正消费这些值之前（`before_permutation_1`、`before_ep_alltoall` 或 `before_finish`）；修改流程时，不能删除看似多余的 stream synchronization。

## 5. 路由、容量与辅助损失

`TopKRouter` 的 gate 是无 bias 线性层：

```text
logits[t, e] = hidden[t, :] · Router.weight[e, :]
```

支持三种 `moe_router_load_balancing_type`：

- `"aux_loss"`：正常 top-k 路由，并用 Switch Transformer 风格负载均衡损失约束概率质量与 Token 计数。
- `"sinkhorn"`：训练时用 FP32 Sinkhorn 的平衡结果选索引，但用原 logits 的 sigmoid/softmax 生成可导分数；要求 `moe_aux_loss_coeff == 0`。
- `"none"`：只做 top-k 与可选 capacity/drop，不增加负载均衡目标。

`moe_router_pre_softmax` 决定“先对全部专家 softmax 再 top-k”还是“先 top-k 再对选中项 softmax”。当 `K=1` 时必须使用 pre-softmax，否则对单元素 softmax 的梯度为零，代码会直接报错。

`MoEAuxLossAutoScaler` 让主输出前向值保持不变，但在 backward 时为 `aux_loss` 返回与主损失一致的缩放梯度。这对 mixed precision loss scaling 很关键；训练循环必须用 `set_loss_scale()` 保持两者一致。layer-wise tracker 最终先跨 PP 汇总，再按 router 记录的 sequence partition group reduce。

> 版本边界：`MoELayer` 类注释仍写着“currently only supports no token dropping”，但同版本的 `topk_softmax_with_capacity` 与 AllToAll dispatcher 已包含 capacity、drop 和 pad 分支。贡献者不应仅凭注释推断所有组合均受支持；启用 dropping/padding 时必须以 v0.10 对应组合的分布式测试为准，尤其检查 dispatcher 类型、`top-k`、bias 与 FP8 的交叉组合。

## 6. 专家实现选择

| 实现 | 设计目的 | 关键限制 |
|---|---|---|
| `SequentialMLP` | 每个本地专家一个普通 `MLP`，逻辑直观、bias 支持较完整 | 多专家时 Python 循环；要求 `moe_ffn_hidden_size == ffn_hidden_size`；FP8 时每个专家 Token 数 pad 到 16 的倍数 |
| `GroupedMLP` | 用 Grouped GEMM 同时执行多个本地专家 | 依赖 grouped-gemm；不支持 linear bias；GLU 仅支持 SiLU/GELU；权重为适配 kernel 使用非标准转置布局 |
| `TEGroupedMLP` | 通过 Transformer Engine GroupedLinear 获得 fused/FP8 路径 | 依赖注入的 `MLPSubmodules`；FP8 前后需要按专家 padding/unpadding |
| `SharedExpertMLP` | 给所有 Token 增加稠密共享容量，缓解纯路由专家的知识碎片化 | 不支持 bias；overlap 模式有严格的分阶段调用顺序和 CUDA stream 生命周期 |

实现选择发生在 `MoELayer.__init__`：`moe_grouped_gemm=False` 选择 `SequentialMLP`；为真时，若 `submodules.experts` 是 `MLPSubmodules` 则选择 `TEGroupedMLP`，否则选择原生 `GroupedMLP`。

三种 routed expert 的 distributed checkpoint 都努力映射为按“全局专家轴 + expert TP 轴”切分的统一键空间，以便权重在 Sequential 与 Grouped 形式间交换。原生 `GroupedMLP` 的扁平 optimizer state 因权重布局/GLU 交错需要额外 factory 拆并，不能把“权重兼容”误解成“所有 optimizer state 都无条件兼容”。

## 7. Transformer 与流水线时序

MoE 不创建独立 pipeline stage。它作为每个 `TransformerLayer` 的 MLP 子模块，所在 PP rank 只执行分配给自己的层。单个 micro-batch 在该层内的顺序是：

```mermaid
flowchart LR
    A["Self/Cross Attention"] --> N["pre_mlp_layernorm"]
    N --> R["Router"]
    R --> D1["Dispatch"]
    D1 --> E["Routed experts"]
    D1 -. "可重叠" .-> S["Shared expert"]
    E --> D2["Combine"]
    S --> D2
    D2 --> B["mlp_bda<br/>bias + dropout + residual"]
    B --> NEXT["下一 Transformer layer<br/>或 PP send"]
```

关键时序约束：

1. `TransformerLayer.__init__` 在构建 `self.mlp` 后调用 `set_layer_number`，使 router 的辅助指标落到正确的全局层号；PP/virtual-PP offset 已在 Transformer Layer 中处理。
2. dispatcher 在 forward 对象上缓存 permutation map、split size 和原始 shape；同一个模块实例的 permutation/unpermutation 必须成对且按序执行。
3. 开启 `moe_layer_recompute` 时，router、通信、专家与 combine 整段位于 `tensor_parallel.checkpoint` 中；反向重计算会再次执行相应前向通信，容量与随机 jitter 的确定性需要一并测试。
4. shared expert overlap 使用独立 CUDA stream；`get_output()` 负责让当前 stream 等待共享 stream，不能提前读取缓存输出。
5. PP 的 micro-batch 调度在模块外部；MoE 内部 collective 的参与 rank 和调用次序必须对所有同组进程一致，否则某个 micro-batch 会死锁。

## 8. 子模块导航

| 子模块 | 高层职责 | 详细文档 |
|---|---|---|
| 路由与辅助损失 | gate、top-k/capacity、Sinkhorn/aux-loss、Z-Loss，以及辅助损失如何挂入主损失反向图 | [MoE 路由与辅助损失](mixture_of_experts_routing.md) |
| Token 调度 | AllGather/AllToAll 的 permutation、split 元数据、EP/expert-TP collective、概率加权与逆置换 | [MoE Token 调度](mixture_of_experts_token_dispatch.md) |
| 专家计算与共享专家 | Sequential/Grouped/TE Grouped MLP 的权重布局、FP8 与 checkpoint，以及共享专家的 CUDA stream overlap | [MoE 专家计算与共享专家](mixture_of_experts_expert_compute.md) |

三份文档共同遵循同一边界：输入/输出以 `MoELayer` 的五段式调用链为准；并行组定义复用 [并行运行时配置](parallel_runtime_configuration.md)，collective 的 autograd 行为复用 [张量并行原语](tensor_parallel_primitives.md)，不在子文档中复制这些基础模块。

## 9. 配置不变量与常见易错点

- **EP 可整除性**：`num_moe_experts % expert_model_parallel_size == 0`，本地专家编号还假设同一 EP rank 持有连续区间。
- **TP 训练要求**：训练时只要 `tensor_model_parallel_size > 1` 且未开启 `sequence_parallel`，`MoELayer.forward` 会直接抛出 `ValueError`；错误文本虽提到性能下降，实际是硬约束。
- **普通 TP 与 expert TP**：dispatcher 和专家权重使用 expert TP 组；router 的部分统计与 `alltoall_seq` 又会触及普通 TP/CP。新增通信时先明确是哪一条并行轴。
- **bias 组合**：`MoEAlltoAllTokenDispatcher.token_unpermutation` 明确拒绝非 `None` bias，原生 `GroupedMLP` 和 `SharedExpertMLP` 也要求关闭 bias。不要只验证 expert 构造成功，还要验证 dispatcher 的返回契约。
- **空专家输入**：某 rank 的本地专家可能收到 0 Token；`GroupedMLP` 仍通过零行 matmul 把参数留在 autograd 图中。优化时不能把该分支删成常量空张量。
- **CPU 元数据同步**：A2A 的 variable splits 和 grouped kernel 的 Token 计数会落到 CPU；异步 DtoH 后必须在最晚安全点同步。
- **路由概率只加权一次**：AllGather dispatcher 在 local unpermute 前显式乘概率；AllToAll dispatcher把 `probs` 交给 `unpermute`。新增路径不得在 expert 前后重复缩放。
- **状态非重入**：dispatcher/shared expert 通过实例字段缓存本次 forward 中间量。引入并行 forward、CUDA graph 或异步调度时需审计覆盖风险。
- **checkpoint 全局轴**：shard 的专家轴使用 global expert index，副本轴使用 expert-DP rank；不能用 local expert index 或普通 DP rank替代。
- **注释与实现漂移**：capacity/drop 的支持边界存在文档与代码不完全一致，改动前应检查 v0.10 测试矩阵与目标 dispatcher。

## 10. 贡献与验证建议

修改 MoE 时优先维护下列接口不变量：

```text
router:      [S_l,B,H] -> (probs[T_r,E], routing_map[T_r,E])
dispatcher:  + hidden_states -> (tokens[N,H], counts[E_l])
experts:     (tokens[N,H], counts[E_l]) -> (tokens[N,H], optional_bias)
combine:     -> (output[S_l,B,H], optional_bias[S_l,B,H])
```

建议的最小验证矩阵：

| 维度 | 至少覆盖 |
|---|---|
| dispatcher | `allgather`、`alltoall` |
| 并行度 | EP=1/多 rank，expert-TP=1/多 rank，TP+SP |
| 路由 | top-1 pre-softmax、top-2，`aux_loss`/`none`；若改相关代码再覆盖 Sinkhorn |
| 负载 | 均衡、单专家过载、本地 0 Token、capacity drop/pad |
| expert | Sequential、Grouped、TE Grouped（环境可用时） |
| 数值路径 | BF16/FP16；相关改动再覆盖 FP8、bias fusion、GLU |
| 执行 | forward/backward、activation recompute、shared expert overlap |
| checkpoint | 保存/加载、不同 expert-TP size、Sequential ↔ Grouped 权重兼容 |

分布式测试除比较输出外，还应验证每个 collective 的 split 总和、`tokens_per_expert.sum()`、逆置换后的 shape、router/专家参数梯度是否存在，以及 auxiliary loss 在 PP/TP/CP 归约后是否只计一次。

## 11. 建议阅读顺序

1. `transformer/moe/moe_layer.py::MoELayer`：先掌握稳定的五段式主链。
2. 路由与辅助损失子文档：理解 `probs`/`routing_map` 的语义和梯度如何进入主图。
3. Token 调度子文档：沿 permutation → collective → inverse collective → unpermute 阅读，并手工跟踪一个 Token。
4. 专家计算子文档：对照 `tokens_per_expert` 理解 Sequential、Grouped、TE Grouped 的权重布局。
5. `transformer/moe/shared_experts.py::SharedExpertMLP`：最后阅读 overlap 状态机与 stream 依赖。
6. [并行运行时配置](parallel_runtime_configuration.md) 和 [张量并行原语](tensor_parallel_primitives.md)：需要修改进程组或 collective autograd 行为时再下钻。
