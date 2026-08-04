# Mixture of Experts Token Dispatch（Megatron Core v0.10）

`mixture_of_experts_token_dispatch` 是 MCore MoE 的数据面：router 已经决定“哪些 Token 去哪些全局专家”之后，本模块负责把 Token 按专家重排、跨 expert parallel（EP）与 expert tensor parallel（expert TP）进程组通信、为本地专家形成连续输入，并在专家计算结束后执行完全对偶的逆通信、路由概率加权与原序恢复。

本文以源码标签 **`core_v0.10.0`** 为基线，只覆盖 `megatron/core/transformer/moe/token_dispatcher.py` 中的 `MoETokenDispatcher`、`MoEAllGatherTokenDispatcher` 和 `MoEAlltoAllTokenDispatcher`。不引入 `legacy` 目录或 `legacy_a2a_token_dispatcher.py` 的实现。路由算法见 [MoE Routing](mixture_of_experts_routing.md)，专家 MLP、Transformer Layer 集成与整体配置背景见 [Mixture of Experts 总览](mixture_of_experts.md)。

## 1. 设计动机

稀疏 MoE 的计算优势来自每个 Token 只执行 `top-k` 个专家，但专家权重分布在不同设备上。仅有 expert id 还不足以执行 GEMM；运行时还要解决以下问题：

1. **所有权转换**：router 使用全局 expert id，实际 GEMM 只能由持有该专家的 EP rank 执行。
2. **内存布局转换**：router 输出是 Token-major 的 `[T, E]` 映射，Grouped/Sequential expert 需要 expert-major 的连续 Token 段。
3. **专家内部并行**：当单个专家再由 expert TP 切分时，各 TP rank 必须看到正确的 Token 行，并在 FC2 后归并部分结果。
4. **可逆合并**：`top-k > 1` 时一个 Token 有多个专家副本；结果必须乘路由概率并按原 Token id 做 `scatter_add`。
5. **通信与计算重叠**：AllToAll 路径可把 shared expert 的 FC1/FC2 安排到独立 CUDA stream，与 routed-expert 通信交叠。

因此 dispatcher 不是简单的 `torch.distributed` 包装器，而是“**布局变换 + collective + 可逆索引 + autograd 对偶**”的组合协议。它不决定路由策略，也不执行 routed expert GEMM；这两个职责分别属于 [MoE Routing](mixture_of_experts_routing.md) 和 [Mixture of Experts 总览](mixture_of_experts.md) 中的 expert compute 部分。

## 2. 系统位置与组件关系

### 2.1 架构

```mermaid
flowchart LR
    TL["TransformerLayer<br/>MLP 插槽"] --> ML["MoELayer.forward"]
    R["TopKRouter<br/>probs + routing_map"] --> ML
    ML --> D{"运行时选择 dispatcher"}
    D --> AG["MoEAllGatherTokenDispatcher"]
    D --> A2A["MoEAlltoAllTokenDispatcher"]

    AG --> U["moe_utils<br/>permute / unpermute"]
    A2A --> U
    A2A --> SC["sort_chunks_by_idxs"]

    AG --> PS["parallel_state<br/>TP×EP group"]
    A2A --> PS
    AG --> TP["tensor_parallel mappings<br/>AG / RS / A2A"]
    A2A --> TP

    D --> EX["Local experts<br/>[N,H] -> [N,H]"]
    A2A -. "可选 overlap" .-> SH["SharedExpertMLP"]
    EX --> D
    D --> OUT["原顺序 output<br/>[S_l,B,H]"]
```

依赖方向保持单向：router 产生全局路由，dispatcher 消费路由并产生本地专家批次，expert 只消费按专家连续的二维张量。dispatcher 通过缓存索引和 split 元数据把 expert 输出恢复到源 rank；expert 不需要理解 EP 拓扑。

### 2.2 入口符号

| 文件 | 入口符号 | 责任 |
|---|---|---|
| `transformer/moe/moe_layer.py` | `MoELayer.__init__` | 根据 `moe_token_dispatcher_type` 构造 dispatcher；必要时把 shared expert 注入 AllToAll dispatcher |
| 同上 | `MoELayer.forward` | 固定调用顺序：router → `token_permutation` → experts → `token_unpermutation` |
| `transformer/moe/token_dispatcher.py` | `MoETokenDispatcher` | 定义统一协议与 EP、expert-TP、TP×EP 进程组访问器 |
| 同上 | `MoEAllGatherTokenDispatcher` | 在 TP×EP 联合域复制全部 Token，再筛选当前 rank 的本地专家 |
| 同上 | `MoEAlltoAllTokenDispatcher.preprocess` | 计算容量、可变大小 split、每个本地专家的全局 Token 计数和延迟同步点 |
| 同上 | `MoEAlltoAllTokenDispatcher.token_permutation` | local permute → EP AllToAll → expert-TP AllGather → local-expert sort |
| 同上 | `MoEAlltoAllTokenDispatcher.token_unpermutation` | inverse sort → expert-TP ReduceScatter → reverse EP AllToAll → probability-weighted unpermute |
| `transformer/moe/moe_utils.py` | `permute` / `unpermute` | 构造 expert-major 索引；用 `scatter_add_` 恢复并合并 top-k 副本 |
| 同上 | `sort_chunks_by_idxs` | 不改变 Token 内容，只重排由通信来源和本地专家定义的连续 chunk |

### 2.3 核心调用关系

```text
MoELayer.forward(hidden_states)
  -> TopKRouter.forward(hidden_states)
       -> probs, routing_map
  -> token_dispatcher.token_permutation(hidden_states, probs, routing_map)
       -> dispatched_input, tokens_per_expert
  -> experts.forward(dispatched_input, tokens_per_expert)
       -> expert_output, mlp_bias
  -> token_dispatcher.token_unpermutation(expert_output, mlp_bias)
       -> output, output_bias
  -> SharedExpertMLP(hidden_states)                    # 非 overlap
     或 dispatcher 内部分阶段调度 SharedExpertMLP     # overlap，仅 AllToAll
```

`self.token_dispatcher` 是运行时属性，因此静态调用图会在 `MoELayer.forward` 的动态分派处断开；实际类型由 `TransformerConfig.moe_token_dispatcher_type` 决定。`"allgather"` 和 `"alltoall"` 是本文的两条主线。源码还保留 `"alltoall_seq"` 选择分支，但它不属于本文组件边界，本文不展开其实现。

## 3. 张量与并行记号

### 3.1 记号

| 记号 | 含义 |
|---|---|
| `S_l` | 当前 rank 输入的局部 sequence 长度 |
| `B` | micro-batch size |
| `H` | `hidden_size` |
| `T = S_l * B` | 当前 dispatcher 调用的本地 Token 行数；实现以 `hidden_states.view(-1, H)` 得到 |
| `E` | `num_moe_experts`，全局专家数 |
| `K` | `moe_router_topk` |
| `Q` | `expert_model_parallel_size`，即 EP size |
| `P` | `expert_tensor_parallel_size`，即 expert TP size |
| `E_l = E / Q` | 当前 EP rank 持有的本地专家数 |
| `N_e` | 本次送给本地专家 `e` 的 Token 行数 |
| `N = Σ_e N_e` | 当前 rank 进入本地专家计算的总行数 |
| `C` | 启用 capacity 时每个来源 rank、每个全局专家的容量 |

源码注释把典型 SP 输入写为 `[S/P, B, H]`，此时 `T=S*B/P`。实现真正依赖的是运行时的 `hidden_states.shape` 和相应进程组，而不是在 Python 中重新计算 `S`；在普通 TP 与 expert TP 解耦的配置中，贡献者应优先沿用这个运行时形状契约。

### 3.2 公共接口契约

```text
token_permutation(
    hidden_states: [S_l, B, H] 或等价的 [..., H],
    probs:         [T, E],
    routing_map:   bool[T, E],
) -> (
    dispatched_input: [N, H],
    tokens_per_expert: CPU int64[E_l],
)

token_unpermutation(
    expert_output: [N, H],
    bias:           [N, H] 或 None,
) -> (
    output:      [S_l, B, H],
    output_bias: [S_l, B, H] 或 None,
)
```

路由端输出的是稠密 `[T,E]`：`routing_map[t,e]` 表示是否生成 `(token t, expert e)` 这一行，`probs[t,e]` 是该行最终合并时的权重。capacity/drop/pad 如何改变这两个张量，见 [MoE Routing 的 capacity 章节](mixture_of_experts_routing.md#6-top-ksoftmax-与-capacity)。

### 3.3 本地布局原语

`permute(tokens, routing_map)` 先把 mask 转置为 expert-major `[E,T]`，再按 `masked_select` 生成 `sorted_indices`：

```text
routing_map: [T,E]
    --transpose--> [E,T]
    --masked_select(arange(T))--> sorted_indices: [R]

tokens.index_select(0, sorted_indices) -> permuted_tokens: [R,H]
```

因此输出天然按全局 expert id 排序，同一专家的 Token 连续；同一 Token 若选中 `K` 个专家，它的行号会在 `sorted_indices` 中出现最多 `K` 次。

`unpermute` 执行相反语义，但不是普通 inverse permutation：它可先把每个专家副本乘以相应概率，再用 `scatter_add_` 按原 Token id 累加。

```text
weighted[r,:] = permuted_tokens[r,:] * probs[token(r), expert(r)]
output[token(r),:] += weighted[r,:]
```

`sort_chunks_by_idxs` 的输入已经由 collective 划分成多个连续 chunk。它用 `torch.split` 和 `torch.cat` 交换 chunk 次序，不在 chunk 内重排 Token。split 长度、chunk 数和排序索引必须严格一致；元数据错误常表现为 shape 正确但专家边界错位。

> v0.10 细节：`permute` 的签名接收 `num_out_tokens`，但该版本函数体没有读取它；实际输出行数完全由 `routing_map` 中的 `True` 数决定。AllToAll dispatcher 仍维护 `num_out_tokens` 和相应同步点，这是演进中的保守状态。修改时应同时检查 capacity 路径、异步 DtoH 元数据和分布式测试，不能只删除一个字段或同步点。

## 4. 进程组与通信原语

### 4.1 rank 坐标

可把参与一个 MoE 通信域的 rank 写为二维坐标 `(p,q)`：`p∈[0,P)` 是 expert-TP 坐标，`q∈[0,Q)` 是 EP 坐标。

```mermaid
flowchart TB
    subgraph J["expert TP × EP 联合组：所有 (p,q)"]
        R00["(p0,q0)"] --- R01["(p0,q1)"]
        R10["(p1,q0)"] --- R11["(p1,q1)"]
    end
    EP0["EP group：固定 p，变化 q"] -.-> R00
    EP0 -.-> R01
    TP0["expert-TP group：固定 q，变化 p"] -.-> R00
    TP0 -.-> R10
```

图以 `P=Q=2` 为例。实际 rank 编号和组创建规则见 [并行运行时配置](parallel_runtime_configuration.md)。dispatcher 只通过 accessor 取组，不自行创建进程组。

### 4.2 组与原语

| dispatcher 属性 | group accessor | 通信域 | 使用点 |
|---|---|---|---|
| `ep_group` | `get_expert_model_parallel_group()` | 固定 expert-TP 坐标，跨 EP rank | AllToAll 正向发送 Token、反向送回源 rank |
| `tp_group` | `get_expert_tensor_parallel_group()` | 固定 EP 坐标，跨 expert-TP rank | AllToAll 正向 AllGather Token 行、逆向 ReduceScatter 部分输出 |
| `tp_rank` | `get_expert_tensor_parallel_rank()` | 当前 expert-TP 坐标 | 从全局计数矩阵选择本 rank 的 `output_splits` |
| `tp_ep_group` | `get_expert_tensor_and_model_parallel_group()` | `P×Q` 联合域 | AllGather dispatcher 的完整复制/归并；AllToAll `preprocess` 收集计数 |

使用的 autograd-aware 原语：

| 前向原语 | 前向效果 | backward 对偶 |
|---|---|---|
| `gather_from_sequence_parallel_region` | 沿第 0 维 all-gather，可接受 variable output split | 对同一 group 做 reduce-scatter |
| `reduce_scatter_to_sequence_parallel_region` | 沿第 0 维求和并切分，可接受 variable input split | 对同一 group 做 all-gather |
| `all_to_all` | `all_to_all_single`，支持不等长 input/output split | 交换 input/output split 后再次 AllToAll |

这些包装器的详细 autograd 语义见 [张量并行原语](tensor_parallel_primitives.md)。PP、DP 和 CP 组不参与单层 Token dispatch；PP 只决定该层在哪个 stage 执行，DP/optimizer 负责专家参数梯度和状态管理。

## 5. `MoETokenDispatcher`：公共状态与协议

`MoETokenDispatcher.__init__` 保存 `config`、`P`、`Q` 和可选 `shared_experts`。四个 property 每次从 `parallel_state` 读取进程组/rank，避免在 dispatcher 内复制组生命周期。

两个抽象方法定义了必须成对的协议：

- `token_permutation` 把源布局转换为 expert-major 布局，并缓存逆变换所需状态；
- `token_unpermutation` 消费刚才的缓存，恢复源布局。

虽然方法使用 `@abstractmethod`，该类本身没有继承 `ABC`；这里的抽象性主要是接口约定，不能依赖 Python 在实例化时替你拒绝缺失实现。新增 dispatcher 时应显式覆盖两个方法。

`set_shared_experts()` 只是依赖注入。v0.10 只有 AllToAll dispatcher 实际调用分阶段 shared-expert API，并且配置层要求 `moe_shared_expert_overlap=True` 时 dispatcher 类型必须为 `"alltoall"`。

## 6. `MoEAllGatherTokenDispatcher`

### 6.1 为什么先复制再筛选

AllGather 方案把联合组中的全部 Token、路由 mask 和概率复制到每个 rank。这样每个持有本地专家的 rank 都能直接从全局视图筛出属于自己的行，控制流简单，不需要可变 AllToAll split 元数据。

代价是通信与峰值 HBM 随 `P×Q` 增长：每个 rank 暂时持有整个联合域的 Token。配置层因此不允许 `allgather` 配合 variable sequence length，也不允许 capacity factor；它适合简单、规模较小或作为正确性基线的配置。

### 6.2 正向分发

```mermaid
flowchart TD
    X["hidden_states<br/>[S_l,B,H]"] --> F["view<br/>[T,H]"]
    M["routing_map<br/>bool[T,E]"] --> AGM["AG over TP×EP<br/>[T*P*Q,E]"]
    P0["probs<br/>[T,E]"] --> AGP["AG over TP×EP<br/>[T*P*Q,E]"]
    F --> AGX["AG over TP×EP<br/>[T*P*Q,H]"]
    AGM --> SL["slice local expert columns<br/>local_map [Tg,E_l]"]
    AGP --> SLP["local_probs [Tg,E_l]"]
    AGX --> PM["permute by local_map"]
    SL --> PM
    PM --> DI["dispatched_input<br/>[N,H], expert-major"]
    SL --> C["sum dim=0<br/>tokens_per_expert [E_l] CPU"]
```

其中 `Tg=T*P*Q`。步骤如下：

1. 保存 `hidden_shape`，把输入展平为 `[T,H]`。
2. 当 `P>1` 或 `Q>1` 时，在 `tp_ep_group` 上分别 gather `routing_map`、`probs` 和 Token；对布尔 map 的 gather 放在 `torch.no_grad()` 中，概率仍保留 gate 梯度路径。
3. 用 `local_expert_indices[0]:local_expert_indices[-1]+1` 截取当前 rank 的 `E_l` 个专家列。
4. `local_map.sum(dim=0).long().cpu()` 形成 expert compute 使用的 CPU 计数。
5. `permute` 形成 `[N,H]` 的本地 expert-major 输入，并保存 `reversed_local_input_permutation_mapping`。

`local_expert_indices` 实际上必须是连续区间。`BaseMoELayer` 正常构造时满足该条件，但 AllGather 构造函数只检查列表非空，没有像 AllToAll 那样逐项断言连续；自定义构造时不能传稀疏专家编号列表。

### 6.3 逆向合并

```mermaid
flowchart TD
    EO["expert_output<br/>[N,H]"] --> W["按 expert-major 顺序乘 local_probs"]
    LP["local_probs.T masked_select local_map.T"] --> W
    W --> UP["unpermute / scatter_add<br/>[Tg,H]"]
    UP --> RS["RS over TP×EP<br/>[T,H]"]
    RS --> O["view hidden_shape<br/>[S_l,B,H]"]
```

`permuted_probs` 使用与 `permute` 完全相同的 expert-major mask 顺序，因此能逐行对齐 expert 输出。`unpermute` 先合并当前 rank 上同一 Token 的多个本地专家结果；联合组 ReduceScatter 再完成两件事：

- 对 EP rank 求和，合并位于其他 rank 的专家贡献；
- 对 expert-TP rank 求和并切回源 Token 分区，归并专家权重分片产生的部分输出。

AllGather 是两个实现中唯一支持 dispatcher-level output bias 的路径。bias 使用相同概率、索引与 ReduceScatter；由于 bias 在 expert-TP rank 上是复制而非分片的，ReduceScatter 后必须除以 `P`，否则 bias 会被重复累加。

### 6.4 状态与复杂度

单次 forward 缓存：

- `hidden_shape`：最终恢复三维/原始形状；
- `hidden_shape_before_permute=[Tg,H]`：本地 unpermute 的目标形状；
- `local_map`、`local_probs`：本地专家列；
- `reversed_local_input_permutation_mapping`：expert-major 行到原 Token 行的映射。

通信量和临时内存都包含完整 `[Tg,H]` 激活，以及 `[Tg,E]` 的 map/probs。`E` 或 `P×Q` 较大时，路由矩阵和激活复制都会成为瓶颈。

## 7. `MoEAlltoAllTokenDispatcher`

### 7.1 为什么拆成 EP AllToAll 与 expert-TP AG/RS

AllToAll 方案只把被选中的 Token 送到持有目标专家的 EP rank，不在每个设备复制全部 Token。之后再在该专家的 expert-TP 组内复制 Token 行，使各权重分片执行各自 GEMM；FC2 结束后用 ReduceScatter 归并部分输出，再用反向 AllToAll 送回 Token 的源 EP rank。

```text
源布局
  -> permute：按全局 expert id 连续
  -> A2A(EP)：移动到专家所有者
  -> AG(expert TP)：让专家权重各分片看到 Token
  -> chunk sort：按本地 expert 连续
  -> expert compute
  -> inverse chunk sort
  -> RS(expert TP)：归并分片结果并切回 TP 来源
  -> reverse A2A(EP)：送回 Token 来源
  -> probability-weighted unpermute：恢复并合并 top-k
```

### 7.2 `preprocess()`：通信控制面

令 `c_local[e] = routing_map[:,e].sum()`，形状为 `[E]`。全局专家编号按 EP rank 的连续专家块排列，因此当前源 rank 发往目的 EP rank `q` 的行数为：

```text
input_splits[q]
  = sum(c_local[q*E_l : (q+1)*E_l])
```

当 `P>1` 或 `Q>1` 时，代码在 `tp_ep_group` 上 gather `[E]` 计数并重排为：

```text
global_counts: [P, Q_source, E]
local_counts:  [P, Q_source, E_l]   # 只取当前目的 EP rank 的专家列
```

由此派生：

| 元数据 | 形状 / 类型 | 语义 |
|---|---|---|
| `input_splits` | NumPy int array `[Q]` | 当前 rank 分别发给各目的 EP rank 的行数 |
| `output_splits` | NumPy int array `[Q]` | 当前 rank 从各源 EP rank 接收的行数；只取当前 `tp_rank` 的计数平面 |
| `output_splits_tp` | NumPy int array `[P]` | EP A2A 后，各 expert-TP 来源坐标拥有的行数；供 variable AG/RS 使用 |
| `num_global_tokens_per_local_expert_cpu` | CPU int64 `[P*Q,E_l]` | 每个 `(TP 来源, EP 来源, local expert)` chunk 长度 |
| `tokens_per_expert` | CPU int64 `[E_l]` | 汇总所有 TP/EP 来源后，每个本地专家实际处理的行数 |

关键守恒关系：

```text
sum(input_splits)       == 第一次 local permute 的输出行数
sum(output_splits)      == EP AllToAll 后本 rank 的行数
sum(output_splits_tp)   == expert-TP AllGather 后每个专家分片看到的总行数
sum(tokens_per_expert)  == 送入本地 expert compute 的总行数 N
```

### 7.3 capacity 的三种元数据路径

| 模式 | `num_out_tokens` | split 处理 | `tokens_per_expert` |
|---|---|---|---|
| drop + pad | `C*E` | 每个来源、每个专家固定 `C` 行，使用等长 collective，split 可保持 `None` | 每个本地专家固定 `C*P*Q` |
| drop、不 pad | capacity mask 后的 `True` 总数异步 DtoH | 按实际不等长计数生成 split | 汇总实际保留行数 |
| dropless | `T*K` | 按实际路由分布生成 split | 汇总全部 top-k 行 |

在 drop + pad 模式中，padding 行对应的 `probs` 为零，所以它们会占用通信/GEMM 固定槽位，但在最终加权时不改变输出。具体 capacity 公式与 drop policy 见 [MoE Routing](mixture_of_experts_routing.md#6-top-ksoftmax-与-capacity)。

### 7.4 正向分发的数据流

```mermaid
sequenceDiagram
    participant M as Main CUDA stream
    participant EP as EP group
    participant TP as expert-TP group
    participant E as Local experts

    M->>M: preprocess routing_map
    M->>M: permute 1 by global expert id
    M->>EP: all_to_all(output_splits, input_splits)
    EP-->>M: rows for local expert block
    M->>TP: variable all-gather along dim 0
    TP-->>M: rows from every expert-TP source
    M->>M: sort chunks by local expert
    M->>E: dispatched_input [N,H] + counts [E_l]
    E-->>M: expert_output [N,H]
```

逐步形状：

| 步骤 | 张量形状 | 布局含义 |
|---|---|---|
| 输入展平 | `[T,H]` | 源 Token 顺序 |
| permutation 1 | `[R,H]` | 按全局 expert id；`R=count_nonzero(routing_map)` |
| EP AllToAll 后 | `[N_ep,H]` | 只含当前 EP rank 的 `E_l` 个专家，但先按源 EP/专家交错 |
| expert-TP AllGather 后 | `[N,H]` | 汇集所有 expert-TP 来源行；各专家分片拥有相同逻辑 Token 集 |
| permutation 2 后 | `[N,H]` | 按 local expert 连续，可由 `tokens_per_expert[E_l]` 切分 |

第一次 `permute` 的 expert-major 顺序同时满足 EP 目的 rank 连续，因为全局专家编号以每个 EP rank 的连续 `E_l` 块分配。若改变专家到 rank 的映射，就必须同时重写 `input_splits` 的计算和 chunk 排序索引。

expert-TP AllGather 之后的 chunk 顺序近似为 `(TP 来源, EP 来源, local expert)`。`sort_input_by_local_experts` 把它变为 `(local expert, TP 来源, EP 来源)`，使专家边界连续。`num_local_experts==1` 时无需第二次排序。

### 7.5 逆向合并的数据流

```mermaid
sequenceDiagram
    participant E as Local experts
    participant M as Main CUDA stream
    participant TP as expert-TP group
    participant EP as EP group

    E-->>M: expert_output [N,H]
    M->>M: inverse chunk sort
    M->>TP: variable reduce-scatter along dim 0
    TP-->>M: partial outputs summed, TP source partition restored
    M->>EP: reverse all_to_all(input_splits, output_splits)
    EP-->>M: rows returned to original source rank
    M->>M: multiply local probs + scatter_add by source token id
    M->>M: view hidden_shape [S_l,B,H]
```

逆路径严格交换正向的 split 参数：

```text
forward  A2A: output_splits, input_splits
reverse  A2A: input_splits,  output_splits
```

`restore_output_by_local_experts` 先把 expert-major chunk 恢复为通信来源顺序；expert-TP ReduceScatter 再把各权重分片的 FC2 输出求和，并按 `output_splits_tp` 切回原 expert-TP 来源。反向 EP AllToAll 返回后，行顺序与源 rank 保存的 `reversed_local_input_permutation_mapping` 对齐。

与 AllGather 不同，AllToAll 不发送 `probs`。源 rank 一直保存本地 `self.probs` 和 `self.routing_map`，等专家结果回到源端后，`unpermute(..., probs=..., routing_map=...)` 才执行概率加权和 top-k `scatter_add`。这样避免了额外的概率通信，同时保留 gate 的 autograd 路径。

AllToAll dispatcher 明确断言 `bias is None`。因此使用 `"alltoall"` 时，expert 实现必须返回 `None` bias；Grouped expert 本身要求 `add_bias_linear=False`，但 Sequential expert 配置不会由 `TransformerConfig` 自动替 dispatcher 检查，错误组合会在 `token_unpermutation` 运行时失败。

## 8. 异步 DtoH 与 `cuda_sync_point`

AllToAll 的 split 和 `tokens_per_expert` 最终要由 CPU/Python 或 collective API 消费。`preprocess()` 使用 `to(cpu, non_blocking=True)` 发起多个 GPU→CPU 拷贝，并通过 `cuda_sync_point` 尽量延后显式同步：

| 值 | 典型场景 | 同步位置 | 要保护的消费方 |
|---|---|---|---|
| `before_permutation_1` | capacity drop、不 pad | 第一次 `permute` 前 | `num_out_tokens` 及同时发起的 split DtoH |
| `before_ep_alltoall` | dropless 且 EP>1 或本地专家数>1 | EP AllToAll 前 | `input_splits`、`output_splits` 与后续 chunk 元数据 |
| `before_finish` | 无 EP 且单本地专家等简化情况 | 返回专家输入前 | CPU `tokens_per_expert` |
| `no_sync` | drop + pad 固定容量 | 无显式同步 | 元数据可直接在 CPU 固定构造 |

时序意图是让 GPU 上的第一次 permutation 与 DtoH 尽可能重叠，而不是让 CPU 过早阻塞。贡献者修改预处理时应逐个标出“哪个 CPU 值在何处第一次被读取”，再选择同步点；不能仅依据赋值顺序判断异步拷贝已经完成。

同时要注意上一节指出的 v0.10 事实：`permute()` 当前未使用 `num_out_tokens`。这使 `before_permutation_1` 分支带有演进痕迹，但 split 和计数仍可能被后续路径消费。任何同步优化都必须覆盖多 rank、零 Token 专家、不等长 split 和 backward，而不能只验证单卡 forward。

## 9. Shared Expert overlap 时序

未开启 overlap 时，`MoELayer.forward` 在 routed expert 的完整 dispatch/compute/combine 之后直接调用 `SharedExpertMLP(hidden_states)` 并相加。开启 `moe_shared_expert_overlap` 时，`MoELayer.__init__` 把 shared expert 注入 AllToAll dispatcher，后者把计算拆到独立 stream：

```mermaid
sequenceDiagram
    participant M as Main stream
    participant S as Shared-expert stream
    participant EP as EP collective
    participant TP as expert-TP collective
    participant RE as Routed experts

    M->>S: pre_forward_comm(original hidden_states)
    Note over S: gate + SP AG / TP copy
    M->>M: permutation 1
    M->>EP: forward AllToAll
    M->>S: linear_fc1_forward_and_act(A2A output marker)
    M->>TP: expert-TP AllGather
    M->>RE: routed expert FC1/FC2
    M->>TP: expert-TP ReduceScatter
    M->>EP: reverse AllToAll
    M->>S: linear_fc2_forward(reverse A2A marker)
    M->>S: post_forward_comm
    Note over S: SP RS / TP reduce
    M->>M: weighted unpermute
    M->>S: get_output and wait_stream
    S-->>M: shared output
    M->>M: routed output + shared output
```

这里传给 `linear_fc1_forward_and_act(global_input_tokens)` 和 `linear_fc2_forward(permutated_local_input_tokens)` 的通信输出主要用于设置 backward 顺序标记；shared expert 真正计算的是 `pre_forward_comm` 缓存的原始 Token 路径。不要把 routed Token 当作 shared expert 的数值输入。

缓存生命周期严格为：

```text
cached_fc1_input
  -> cached_fc2_input
  -> cached_fc2_output
  -> cached_output
  -> get_output() 后清空
```

`get_output()` 负责让主 stream 等待 shared stream。跳过、提前或重复调用某一阶段会触发断言、读取陈旧缓存，或破坏 backward collective 顺序。shared expert 的结构和门控细节见 [Mixture of Experts 总览](mixture_of_experts.md)。

## 10. 两种 dispatcher 的选择

| 维度 | `MoEAllGatherTokenDispatcher` | `MoEAlltoAllTokenDispatcher` |
|---|---|---|
| 核心策略 | TP×EP 域复制全部 Token，再筛本地专家 | 只把路由命中的 Token 发给专家所有者 |
| EP 通信 | 联合组 AllGather / ReduceScatter | EP 组 variable AllToAll / reverse AllToAll |
| expert-TP 通信 | 与 EP 合并在联合组 AG/RS | 单独的 expert-TP AG/RS |
| split 元数据 | 不需要 | 需要 `input_splits`、`output_splits`、`output_splits_tp` |
| 第二次 chunk sort | 不需要 | `E_l>1` 时需要 |
| 概率加权 | 本地 expert 输出后、联合 RS 前 | 结果返回源 rank 后、最终 unpermute 中 |
| output bias | 支持；TP RS 后除以 `P` | 不支持，必须为 `None` |
| capacity/drop/pad | 配置层不允许 | 支持 |
| variable sequence length | 不支持 | 支持可变 split |
| shared-expert overlap | 不支持 | 支持 |
| 峰值激活内存 | 高，含联合域全部 Token | 通常较低，近似只保留命中本地专家的 Token |
| 调试复杂度 | 较低，适合作为语义基线 | 较高，涉及二维来源计数、可变 collective 和 stream 时序 |

AllToAll 通常更适合大 EP 和大 Token 规模；AllGather 的价值是实现与检查更直接。最终选择仍需以目标网络拓扑、Token 负载偏斜、expert TP、capacity 与通信库性能实测为准。

## 11. Transformer、Pipeline 与 backward 时序

dispatcher 不创建 pipeline stage。它位于当前 PP rank 所持有的 `TransformerLayer` MLP 分支内，对每个 micro-batch 完整执行一次 dispatch → expert → combine：

```mermaid
flowchart LR
    RECV["PP receive<br/>或本 stage 上一层"] --> ATT["Attention"]
    ATT --> N["pre_mlp_layernorm"]
    N --> R["Router"]
    R --> D1["Token dispatch collectives"]
    D1 --> E["Expert compute"]
    E --> D2["Inverse collectives + combine"]
    D2 --> BDA["MLP bias-dropout-add"]
    BDA --> SEND["下一层或 PP send"]
```

关键时序约束：

1. 同一 EP/expert-TP/TP×EP 组的所有 rank 必须按相同 micro-batch 顺序进入 collective；某个 rank 条件性跳过 MoE 会死锁。
2. dispatcher 把本次调用的 shape、routing map、概率、split 和 permutation index 存在实例属性中；`token_permutation` 与 `token_unpermutation` 必须在同一个 MoE forward 内立即成对，接口不是可交错、可重入的队列。
3. `moe_layer_recompute=True` 时，整个 router → dispatch → expert → combine 被 `tensor_parallel.checkpoint` 包裹。backward 重计算会再次执行相同 forward collective 顺序；jitter、top-k tie、capacity 选择和通信元数据必须可重放。
4. collective wrapper 自身定义 backward 对偶：AllGather↔ReduceScatter，AllToAll↔交换 split 的 AllToAll。不要在 dispatcher 外再手写一次逆通信。
5. micro-batch 数量和 PP schedule 在模块外决定，参见 [Microbatch 调度](microbatch_scheduling.md)。MoE 参数的梯度同步仍由 [分布式数据并行](distributed_data_parallel.md) 与 optimizer 层处理。

## 12. 配置与不变量

| `TransformerConfig` 字段 | dispatcher 影响 | 关键约束 |
|---|---|---|
| `num_moe_experts` | `E`、全局列数和专家到 EP rank 的映射 | 必须可被 `expert_model_parallel_size` 整除 |
| `expert_model_parallel_size` | `Q`、EP AllToAll 域 | 每个 EP rank 至少一个本地专家 |
| `expert_tensor_parallel_size` | `P`、专家内部 AG/RS 域 | 不能与普通 TP 概念混用 |
| `moe_router_topk` | 每个 Token 最大副本数 | dropless 时 `R=T*K` |
| `moe_token_dispatcher_type` | 选择 `allgather` 或 `alltoall` | 不支持的字符串在 `MoELayer.__init__` 抛 `ValueError` |
| `moe_expert_capacity_factor` | AllToAll capacity/drop | 非 `None` 时配置层拒绝 `allgather` |
| `moe_pad_expert_input_to_capacity` | 固定每专家 `C` 行 | 必须同时设置 capacity factor |
| `add_bias_linear` | expert output bias | AllGather 支持；AllToAll 要求最终 bias 为 `None` |
| `variable_seq_lengths` | 不同 rank 的 Token 数 | AllGather 被配置层拒绝，AllToAll 用 variable split 支持 |
| `moe_shared_expert_overlap` | 注入分阶段 shared expert | 只允许 `alltoall`，且 shared expert 要求无 linear bias |
| `sequence_parallel` | 输入 Token 分区与训练约束 | MoE+普通 TP 训练时必须开启，否则 `MoELayer.forward` 抛错 |

专家所有权还依赖连续编号：

```text
E_l    = E / Q
offset = ep_rank * E_l
local_expert_indices = [offset, ..., offset + E_l - 1]
```

AllGather 的列切片、AllToAll 的 `reshape(Q,E_l)` 与两套 chunk 排序都依赖这一不变量。

## 13. 常见易错点与诊断

### 13.1 语义错误

- **把 `probs` 当 `[T,K]`**：v0.10 dispatcher 消费稠密 `[T,E]`；只有选中位置非零。
- **把 `tokens_per_expert` 留在 CUDA**：expert API 期望 CPU 计数；AllToAll 还依赖延迟 DtoH 与同步点。
- **用普通 inverse index 替代 `scatter_add`**：`top-k>1` 时一个 Token 有多个返回行，必须累加。
- **在 AllToAll 前乘 `probs` 后又在 `unpermute` 乘一次**：会把 gate 权重平方。AllToAll 只在最终源端加权。
- **在 AllGather 中漏乘本地概率**：联合 ReduceScatter 只求和，不替代路由概率加权。
- **认为 padding 行会自动删除**：它们仍参与通信和 GEMM，只因概率为零而不贡献最终输出。

### 13.2 通信与 shape 错误

- **混用 EP、expert TP 与联合组**：EP 负责专家所有权，expert TP 负责同一专家权重分片，联合组只用于 AllGather 全复制或计数收集。
- **split 参数方向写反**：正向和反向 A2A 必须交换 `input_splits`/`output_splits`。
- **假设每个 rank Token 数相等**：AllToAll dropless 也会因路由倾斜产生不等长 split。
- **忽略零长度 chunk**：某专家或某来源 rank 可以发送 0 行；排序、split 和 expert kernel 都要覆盖该情况。
- **传入非连续 `local_expert_indices`**：AllGather 会静默切入不属于本 rank 的中间列；AllToAll 会显式断言失败。
- **对非连续激活直接依赖 `.view(-1,H)`**：标准调用通常满足布局要求；自定义上游若产生不连续 view，应在接口边界确认 contiguous 语义。

### 13.3 配置与时序错误

- **AllToAll 配有 expert bias**：`token_unpermutation` 会断言失败；使用该 dispatcher 时通常设置 `add_bias_linear=False`。
- **删除“看似多余”的 CUDA 同步**：异步 DtoH 值可能尚未可供 NumPy、`.tolist()` 或 expert API 使用。
- **在一个 dispatcher 实例上交错两次 permutation**：第二次会覆盖第一次的缓存，随后无法正确恢复。
- **shared overlap 阶段次序不完整**：独立 stream 缓存必须按 `pre_forward_comm → FC1 → FC2 → post_forward_comm → get_output` 消费。
- **recompute 中路由不可重放**：会使 backward 重计算进入不同 collective split，严重时导致死锁。
- **只看类注释判断 dropping 支持**：v0.10 存在注释与演进实现不完全同步的痕迹，应以配置校验、router map 和分布式测试的组合为准。

诊断 AllToAll 死锁或错位时，建议先在所有参与 rank 验证以下标量，而不是打印完整激活：

```text
count_nonzero(routing_map)
sum(input_splits)
sum(output_splits)
sum(output_splits_tp)
sum(tokens_per_expert)
shape after EP A2A / TP AG / TP RS / reverse EP A2A
```

通信挂起通常来自组成员或 collective 次序不一致；数值正确但专家输出错位通常来自 chunk split/order；输出只差固定倍数则优先检查 expert-TP 求和和 AllGather bias 的 `/P`。

## 14. 贡献与测试指南

### 14.1 新增或修改 dispatcher

保持以下接口和不变量：

1. 输入仍是 `hidden_states[...,H]`、`probs[T,E]`、`routing_map[T,E]`；不要只接受压缩 `[T,K]` 索引，除非同时修改 router 与所有调用方。
2. `token_permutation` 返回二维 expert-major 激活和 CPU `tokens_per_expert[E_l]`。
3. 为每个 forward 保存最小且完整的逆变换状态，并在 `token_unpermutation` 后结束其生命周期。
4. 每个 forward collective 都要有明确的 backward 对偶，并保持 process group 与 split 对称。
5. 概率只能加权一次；明确它发生在专家前、专家后还是返回源 rank 后。
6. 新的专家到 rank 映射必须同步修改列切片、split 计算、chunk 顺序和 checkpoint 的全局 expert id 语义。
7. 若加入异步通信，写清 stream ownership、event/wait 位置、缓存释放点和 recompute 行为。

### 14.2 最小测试矩阵

| 维度 | 至少覆盖 |
|---|---|
| dispatcher | AllGather、AllToAll |
| EP size | `1`、`>1` |
| expert TP size | `1`、`>1` |
| 本地专家数 | `1`、`>1`，以触发/绕过 chunk sort |
| top-k | `1`、`2` 或更高 |
| 负载 | 均匀、极度倾斜、某专家 0 Token |
| capacity | dropless、drop/no-pad、drop+pad |
| bias | AllGather 有/无 bias；AllToAll 验证拒绝非 `None` bias |
| shared expert | 关闭、串行、AllToAll overlap |
| 执行模式 | forward、backward、activation recompute |
| dtype/kernel | 项目支持的 BF16/FP16/FP8 与 Sequential/Grouped expert 组合 |

推荐的 round-trip 测试是让“专家”先做恒等变换：

```text
dispatched, counts = dispatcher.token_permutation(x, probs, routing_map)
restored, bias = dispatcher.token_unpermutation(dispatched, None)
```

期望 `restored[t] = x[t] * sum_e probs[t,e]`；若 post-softmax 且无丢弃，概率和为 `1`，则输出应等于输入。随后对 `restored` 做 backward，检查输入梯度和 gate 概率梯度。真实测试入口可从 `tests/unit_tests/transformer/moe/test_token_dispatcher.py` 阅读，但贡献只应修改 `megatron/core` 主线实现。

### 14.3 性能评审要点

- 分别记录 EP A2A、expert-TP AG/RS、local permutation 和 CPU sync 时间，避免把负载不均误判为 collective 本身慢。
- 同时测平均 Token 数和最慢专家的 `N_e`；MoE step 延迟通常由最重专家决定。
- 观察 AllGather 峰值 `[T*P*Q,H]` 与 `[T*P*Q,E]`，以及 AllToAll 在极端倾斜时的最大 `output_splits`。
- shared overlap 要比较端到端 layer latency，而不只是 shared stream kernel 时间；额外 wait 或错误 backward 顺序可能抵消重叠收益。
- capacity padding 使 shape 稳定但增加零概率 GEMM 行，吞吐收益依赖 kernel 和负载分布。

## 15. 建议阅读顺序

1. 先读 [Mixture of Experts 总览](mixture_of_experts.md)，理解 `MoELayer`、router、dispatcher、expert 和 shared expert 的边界。
2. 再读 [MoE Routing](mixture_of_experts_routing.md)，确认 `probs[T,E]`、`routing_map[T,E]`、top-k 与 capacity 的准确语义。
3. 阅读 `MoETokenDispatcher` 和 `moe_utils.permute/unpermute`，掌握公共接口及 expert-major 索引顺序。
4. 阅读 `MoEAllGatherTokenDispatcher.token_permutation/token_unpermutation`，建立最直接的“复制—筛选—归并”心智模型。
5. 阅读 `MoEAlltoAllTokenDispatcher.preprocess`，手工推导 `input_splits`、`output_splits`、`output_splits_tp` 和 `[P,Q,E_l]` 计数张量。
6. 按正向与逆向成对阅读 AllToAll 的两个公开方法，并对照 [张量并行原语](tensor_parallel_primitives.md) 的 autograd 对偶。
7. 最后回到 `MoELayer.forward` 与 `SharedExpertMLP` 分阶段 API，理解 recompute、pipeline micro-batch 与 overlap 时序。
8. 修改代码前阅读 `tests/unit_tests/transformer/moe/test_token_dispatcher.py`，并把新增组合加入分布式 forward/backward 测试。

## 16. 相关文档

- [Mixture of Experts 总览](mixture_of_experts.md)：MoE 层整体架构、expert 实现、Transformer 集成与 checkpoint 语义。
- [MoE Routing](mixture_of_experts_routing.md)：`probs`/`routing_map`、top-k、capacity、辅助损失与路由进程组。
- [张量并行原语](tensor_parallel_primitives.md)：AllGather、ReduceScatter、AllToAll 的 autograd 包装与张量并行语义。
- [并行运行时配置](parallel_runtime_configuration.md)：EP、expert TP、TP×EP、PP/DP 进程组的创建与 rank 语义。
- [Microbatch 调度](microbatch_scheduling.md)：micro-batch 数量与流水线 schedule 的外部时序。
- [分布式数据并行](distributed_data_parallel.md)：MoE 参数与梯度在 dispatcher 之外的同步和桶管理。
