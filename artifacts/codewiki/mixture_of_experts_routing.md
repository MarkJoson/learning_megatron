# Mixture of Experts Routing（Megatron Core v0.10）

`mixture_of_experts_routing` 是 MCore MoE 层的控制面：它为每个 Token 计算面向全部全局专家的 gate logits，选择 `top-k` 专家，生成 dispatcher 可消费的稀疏概率矩阵与布尔映射，并把负载均衡损失和 Z-Loss 以不改变前向数值的方式接入主训练图。路由本身通常不搬运 Token；跨 expert parallel（EP）rank 的数据交换由 dispatcher 完成，参见 [混合专家总览](mixture_of_experts.md) 的 Token 分发章节。

本文以源码标签 **`core_v0.10.0`** 为基线，只讨论 `megatron/core/transformer/moe/router.py` 与 `megatron/core/transformer/moe/moe_utils.py` 在 MCore 主线中的行为。不会混入 `megatron/legacy` 目录实现；`alltoall_seq` 仅解释路由侧仍存在的兼容分支，不展开其 dispatcher 内部算法。

## 1. 设计动机

稀疏 MoE 希望增加参数容量而不让每个 Token 执行全部专家，但“选择少数专家”会同时引入四个问题：

1. **可导的离散选择**：实际 dispatch 需要离散 expert id，gate 权重却必须从主损失获得梯度。
2. **专家负载倾斜**：纯 top-k 容易让少数专家过热，其余专家几乎得不到训练。
3. **有限容量**：分布不均会造成动态 Token 数、显存峰值和通信尾部延迟；必要时需要限制每个专家的容量。
4. **分布式归一化**：sequence parallel（SP）和 context parallel（CP）让一个序列的 Token 分散在多个 rank；辅助损失不能只按局部 Token 数归一化。

MCore v0.10 的解法是把职责拆开：

- `Router` 只定义 gate 参数和抽象协议；
- `TopKRouter` 负责扰动、Z-Loss、top-k、负载均衡与 capacity；
- `moe_utils.py` 提供无状态选择/损失函数，以及把辅助目标挂到 autograd 图上的 `MoEAuxLossAutoScaler`；
- dispatcher 只消费 `probs` 和 `routing_map`，负责 Token 重排与通信；
- pipeline schedule 在每个 microbatch forward 后设置辅助损失的 backward scale。

MoE 整体结构、专家实现和共享专家路径见 [混合专家总览](mixture_of_experts.md)；并行组的构造方式见 [并行运行时配置](parallel_runtime_configuration.md)。

## 2. 系统位置与模块边界

### 2.1 架构与依赖

```mermaid
flowchart LR
    TL["TransformerLayer<br/>MLP 插槽"] --> ML["MoELayer.forward"]
    ML --> R["TopKRouter"]
    CFG["TransformerConfig<br/>路由策略与系数"] --> R
    PS["parallel_state<br/>TP / CP / PP groups"] --> R
    TP["tensor_parallel mappings<br/>SP all-gather / backward RS"] --> R
    R --> U["moe_utils<br/>top-k / capacity / aux / z-loss"]
    R --> OUT["probs + routing_map"]
    OUT --> D["Token dispatcher"]
    D --> E["Local expert compute"]
    SCHED["pipeline schedule<br/>loss scale"] --> AS["MoEAuxLossAutoScaler"]
    U --> AS
    U --> LOG["layer-wise MoE tracker"]
    LOG --> PP["PP + sequence partition reductions"]
```

依赖方向有两个重要约束：

- router 面向 **全部 `E` 个全局专家** 打分，不关心当前 EP rank 持有哪些专家；全局 expert id 到目的 rank、本地 expert id 的转换由 dispatcher 完成。
- 除 `alltoall_seq` 的 logits gather 外，router 不执行 EP Token 通信。EP `all_to_all`、permutation、combine 与专家 GEMM 参见 [混合专家总览](mixture_of_experts.md) 的分发和专家实现章节。

### 2.2 入口符号

| 文件 | 入口符号 | 责任 |
|---|---|---|
| `transformer/moe/moe_layer.py` | `MoELayer.forward` | 上游入口；依次调用 router、dispatcher、experts、inverse dispatcher |
| `transformer/moe/router.py` | `Router` | gate 权重、`gating()`、抽象 `routing()`/`forward()`、层号传播 |
| 同上 | `TopKRouter.forward` | 路由公开入口；input jitter → gate → 展平 → `routing()` |
| 同上 | `TopKRouter.routing` | Z-Loss、`alltoall_seq` 特殊 gather、三种负载均衡策略分派 |
| 同上 | `TopKRouter.aux_loss_load_balancing` | top-k/capacity 后计算 Switch 风格辅助损失 |
| 同上 | `TopKRouter.sinkhorn_load_balancing` | 用 Sinkhorn 平衡矩阵选择 expert id |
| `transformer/moe/moe_utils.py` | `topk_softmax_with_capacity` | top-k、softmax、capacity、drop/pad，输出稠密概率与布尔映射 |
| 同上 | `switch_load_balancing_loss_func` | 计算带 sequence-partition 归一化的负载均衡损失 |
| 同上 | `z_loss_func` | 约束 `logsumexp(logits)` 的平方均值 |
| 同上 | `MoEAuxLossAutoScaler` | 前向 identity，反向为辅助损失注入与主损失一致的 scale |
| 同上 | `save_to_aux_losses_tracker` / `track_moe_metrics` | 按层累积、跨 rank 归约、写日志并清空 tracker |

核心调用关系是：

```text
TransformerLayer.__init__
  -> build MoELayer
  -> MoELayer.set_layer_number
     -> TopKRouter.set_layer_number

MoELayer.forward
  -> TopKRouter.forward
     -> apply_input_jitter
     -> Router.gating
     -> TopKRouter.routing
        -> apply_z_loss
        -> gather_from_sequence_parallel_region  # 仅 alltoall_seq
        -> sinkhorn_load_balancing
           或 aux_loss_load_balancing
           或 topk_softmax_with_capacity         # routing_type="none"
  -> token_dispatcher.token_permutation
  -> experts.forward
  -> token_dispatcher.token_unpermutation
```

## 3. 张量契约

### 3.1 符号

| 符号 | 含义 |
|---|---|
| `S_l` | 当前 rank 持有的局部 sequence 长度；SP 开启时通常为全长除以 TP size |
| `B` | microbatch size |
| `H` | `hidden_size` |
| `E` | `num_moe_experts`，全局专家数 |
| `K` | `moe_router_topk` |
| `T_l` | gate 的局部 Token 数，通常 `S_l * B` |
| `T_r` | 执行 top-k 时看到的 Token 数；一般为 `T_l`，`alltoall_seq` 下为 TP gather 后的 `T_l * TP` |
| `C` | 启用 capacity 时每个专家的固定上限 |

### 3.2 输入、参数与输出

| 阶段 | 张量 | 形状 | dtype / 语义 |
|---|---|---|---|
| 输入 | `input` | `[S_l, B, H]`，也可接受任意 `[..., H]` | 激活 dtype |
| gate 参数 | `Router.weight` | `[E, H]` | 先以 FP32 创建和初始化，再转为 `config.params_dtype`；无 bias |
| gate 输出 | `logits` | `[S_l, B, E]` | `torch.nn.functional.linear(input, weight)` |
| 展平 logits | `logits` | `[T_l, E]` | 第一维合并所有非 expert 维 |
| 路由输入 | gathered `logits` | `[T_r, E]` | 仅 `alltoall_seq` 扩大第一维 |
| 路由概率 | `scores` / `probs` | `[T_r, E]` | 未选择位置为 `0`；名称在不同函数中不同，但契约相同 |
| 路由映射 | `routing_map` | `bool[T_r, E]` | `True` 表示该 Token/占位行交给该专家 |
| 计数 | `tokens_per_expert` | `[E]` | top-k 初始选择计数；在 capacity 过滤之前计算 |

`Router.weight` 带有动态属性 `sequence_parallel=config.sequence_parallel`。该参数不是按 expert 维切片的本地专家参数；属性用于后续梯度处理识别 SP 下的复制参数语义。普通参数同步与 bucket 行为参见 [分布式数据并行](distributed_data_parallel.md)。

### 3.3 前向数据流

```mermaid
flowchart TD
    X["input<br/>[S_l,B,H]"] --> J{"moe_input_jitter_eps<br/>is not None?"}
    J -->|是| XJ["input * Uniform(1-eps,1+eps)"]
    J -->|否| G
    XJ --> G["linear, W_g: [E,H]"]
    G --> L["logits<br/>[T_l,E]"]
    L --> Z["可选 Z-Loss<br/>训练态挂 autograd 边"]
    Z --> A2AS{"dispatcher == alltoall_seq?"}
    A2AS -->|是| AG["TP all-gather first dim<br/>[T_l*TP,E]"]
    A2AS -->|否| SEL
    AG --> SEL{"routing_type"}
    SEL -->|sinkhorn| SH["平衡选择 + mask"]
    SEL -->|aux_loss| AUX["top-k/capacity<br/>+ load-balancing loss"]
    SEL -->|none| TK["top-k/capacity"]
    SH --> O["scores + routing_map<br/>[T_r,E]"]
    AUX --> O
    TK --> O
    O --> D["dispatcher.token_permutation"]
```

两个顺序细节不能互换：

1. Z-Loss 在 `alltoall_seq` 的 TP gather **之前**按局部 logits 计算。
2. input jitter 在 gate 之前执行，而且代码没有 `self.training` 条件；只要配置非 `None`，评估/推理也会加入随机扰动。

## 4. `Router`：gate 参数与基础协议

`Router` 继承 `MegatronModule` 和 `ABC`，只提供公共状态，不决定选哪个专家：

```text
weight[e, :] : expert e 的 gate 向量
logits[t, e] = input[t, :] dot weight[e, :]
```

构造时的实现顺序为：以 FP32 分配 `[E,H]` → 若 `perform_initialization=True` 则调用 `config.init_method` → 转为 `params_dtype`。如果权重仍在 CPU，第一次 `gating()` 会直接把 `weight.data` 移到当前 CUDA device；这是一条惰性兼容路径，不是常规 TP GPU 初始化路径。

贡献新 router 时应继承 `Router` 并保持下列公共契约：

- `forward(input)` 返回两个 `[T_r,E]` 张量；概率必须能对 gate 建立梯度，映射必须可转换为布尔 mask。
- `routing(logits)` 接收二维 `[T,E]`；如允许更高维输入，应在公开入口统一展平。
- `set_layer_number()` 必须继续有效，否则辅助指标不会落到正确层号。
- dispatcher 接口不能只返回 `[T,K]` 的压缩索引；v0.10 主线消费的是稠密 `[T,E]` `probs` 与 `routing_map`。

## 5. `TopKRouter` 的三种路由策略

### 5.1 共同前处理

`TopKRouter.forward()` 先缓存 `input.shape[-1]` 到 `self.hidden`，应用 jitter，完成 gate 并展平。`routing()` 再次用 `view(-1,E)` 固化二维契约，然后：

1. 训练态按需挂接 Z-Loss；
2. `alltoall_seq` 下对第一维执行 TP `all-gather`；
3. 根据 `moe_router_load_balancing_type` 选择 `"sinkhorn"`、`"aux_loss"` 或 `"none"`。

未知字符串会立即抛出 `ValueError`。

### 5.2 `aux_loss`：可导 top-k + Switch 负载均衡

先调用 `topk_softmax_with_capacity()` 得到 dispatch 概率、映射和专家计数。训练态另外对 **全部 `E` 个 logits** 做 FP32 softmax：

```text
p[t,e] = softmax(logits[t,:])[e]
P_e    = sum_t p[t,e]
n_e    = 分配给 expert e 的 Token 数
```

设 sequence partition group 的 world size 为 `G`，局部 Token 数为 `T`，则 `N=T*G`。`tokens_per_expert` 先在该组执行 `all_reduce(SUM)`，负载均衡损失为：

```text
L_aux = sum_e(P_e * n_e) * E * c_aux / (N^2 * K)
```

这里仅对 `n_e` 做 all-reduce；`P_e` 保持本地且保留梯度，省掉一次对概率和的 collective。`L_aux` 通过 `MoEAuxLossAutoScaler.apply(probs, L_aux)` 挂到返回的概率上，因此主输出不需要显式加上辅助 loss。

### 5.3 `sinkhorn`：平衡矩阵只负责选择

训练态执行：

```text
logits --FP32--> sinkhorn(exp(logits)) --no_grad top-k--> indices
原 logits --sigmoid(K=1) 或 all-expert softmax(K>1)--> 可导 scores
scores * selected_mask --> 输出
```

也就是说，Sinkhorn 结果决定离散 expert id，但不处在梯度路径上；梯度来自原 logits 的 sigmoid/softmax score。评估态不运行 Sinkhorn，而直接在激活后的 logits 上 top-k。该模式要求 `moe_aux_loss_coeff == 0`，并且 capacity/drop 参数不会进入这条实现路径。

### 5.4 `none`：不做负载均衡

`"none"` 仍会调用 `topk_softmax_with_capacity()`，所以仍可使用 capacity、drop 和 padding；只是不会构造 Switch 风格辅助目标。Z-Loss 是独立开关，仍可启用。

### 5.5 策略对照

| 行为 | `aux_loss` | `sinkhorn` | `none` |
|---|---:|---:|---:|
| top-k 离散选择 | 是 | 是 | 是 |
| Switch 辅助损失 | 训练态 | 否 | 否 |
| Sinkhorn 平衡选择 | 否 | 仅训练态 | 否 |
| capacity/drop/pad | 是 | 否 | 是 |
| Z-Loss | 独立配置 | 独立配置 | 独立配置 |
| 推理态随机性 | 仅当 jitter 开启 | 仅当 jitter 开启 | 仅当 jitter 开启 |

## 6. top-k、softmax 与 capacity

### 6.1 pre-softmax 与 post-softmax

`topk_softmax_with_capacity(logits, K, ...)` 支持两种概率语义：

```mermaid
flowchart LR
    L["logits [T,E]"] --> PRE{"moe_router_pre_softmax"}
    PRE -->|true| SA["softmax over E"]
    SA --> TKA["top-k probabilities"]
    PRE -->|false| TKB["top-k logits"]
    TKB --> SB["softmax over K"]
    TKA --> SC["scatter to [T,E]"]
    SB --> SC
    SC --> M["topk_mask + tokens_per_expert"]
```

- **pre-softmax**：概率先在全部专家间归一化，再保留 top-k；保留项之和通常小于 `1`。
- **post-softmax**：先选 top-k logits，再只在这 `K` 项间归一化；每个未丢弃 Token 的保留概率和为 `1`。
- `K=1` 必须使用 pre-softmax。否则单元素 softmax 恒为 `1`，gate 没有有效梯度，代码会抛出 `ValueError`。

函数先构造两个稠密张量：`topk_masked_gates[T,E]` 和 `topk_map[T,E]`。这便于 dispatcher 使用统一 mask，但内存复杂度是 `O(T*E)`，专家数很大时要把 router 的稠密中间量计入显存预算。

### 6.2 capacity 公式

未设置 `moe_expert_capacity_factor` 时不丢 Token。设置因子 `f` 后：

```text
C = ceil((T_r * K / E) * f)
```

对每个专家只保留最多 `C` 行：

- `drop_policy="probs"`：按该专家的非零 route score 保留较高者；
- `drop_policy="position"`：基于布尔 top-k map 选择容量内位置，用于位置优先策略；
- `pad_to_capacity=False`：最终 map 是 `topk_map AND capacity_mask`，超限项被清零；
- `pad_to_capacity=True`：最终 map 直接采用每列恰有 `C` 个位置的 `capacity_mask`。其中原本未选择的占位项概率为 `0`，供后续固定形状计算使用。

需要特别注意：`tokens_per_expert` 在 capacity mask 之前由 `topk_map.sum(dim=0)` 得到。因此 `aux_loss` 使用的是 **丢弃前** 的选择计数，不是实际送入专家的非 padding Token 数。这样负载均衡目标仍惩罚 router 原始拥塞，但不能用该向量推断 capacity 后的真实 GEMM 行数。

### 6.3 v0.10 实现边界

- `deterministic_mode` 被传入 `topk_softmax_with_capacity()`，但该版本函数体未消费它；不要据此承诺并列分数、`topk(sorted=False)` 或 capacity 选择可复现。
- `drop_policy` 的有效字符串是 `"probs"` 和 `"position"`。旧注释中偶见 `"prob"`，不能照抄为配置值。
- 配置层未显式校验 `1 <= K <= E`；非法值最终由 `torch.topk` 在运行时暴露。
- capacity 路径按列调用 `torch.topk(..., k=C)`，因此还需要 `C <= T_r`。配置只处理负因子，不替调用方证明此条件。
- `moe_token_dropping` 在 v0.10 配置注释中仍标为 unsupported；当前生效的容量路径由 `moe_expert_capacity_factor` 驱动，不要混用两个概念。

## 7. Z-Loss 与辅助梯度接入

### 7.1 Z-Loss

训练态且 `moe_z_loss_coeff is not None` 时：

```text
c_z' = moe_z_loss_coeff / world_size(TP x CP)
L_z  = mean_t(logsumexp_e(logits[t,e])^2) * c_z'
```

它抑制 gate logits 的整体尺度，降低 softmax 数值过大带来的训练不稳定。`MoEAuxLossAutoScaler.apply(logits, L_z)` 返回数值完全相同的 logits，但把 `L_z` 的梯度边挂到后续主图。

禁用 Z-Loss 应使用 `None`，不要设置 `0.0`：代码以 `is not None` 判断是否启用，记录指标时又计算 `z_loss / moe_z_loss_coeff`，零系数会导致除零结果。

### 7.2 `MoEAuxLossAutoScaler`

该自定义 autograd Function 的前向与反向契约为：

```text
forward(output, aux_loss):
    save(aux_loss)
    return output                 # 前向数值不变

backward(grad_output):
    return grad_output, ones_like(aux_loss) * main_loss_backward_scale
```

因此总梯度等价于主损失梯度加上被正确缩放的辅助损失梯度，而调用方无需改变模型输出或 loss API。pipeline `forward_step` 在每个 microbatch forward 完成后设置：

```text
main_loss_backward_scale = loss_scale / num_microbatches
```

其中 `loss_scale` 来自 `config.grad_scale_func(ones)`，未配置时为 `1`。除以 microbatch 数是为了匹配主损失在梯度累积窗口中的平均方式。若自定义训练循环绕过 MCore pipeline schedule，必须在 backward 前显式调用 `MoEAuxLossAutoScaler.set_loss_scale()`，并确保尺度与主损失完全一致。

### 7.3 前向、反向与日志时序

```mermaid
sequenceDiagram
    participant P as Pipeline forward_step
    participant R as TopKRouter
    participant A as MoEAuxLossAutoScaler
    participant T as Aux loss tracker
    participant B as Autograd backward
    participant G as Process groups

    P->>R: forward(hidden_states)
    R->>R: logits / top-k / aux and z losses
    R->>A: apply(activation, aux_loss)
    A-->>R: identity activation
    R->>T: save detached per-layer metric
    R-->>P: probs + routing_map
    P->>A: set_loss_scale(scale / microbatches)
    P->>B: backward(main loss)
    B->>A: backward(grad_output)
    A-->>B: main grad + scaled aux-loss seed
    P->>T: track_moe_metrics at reporting point
    T->>G: PP all-reduce
    T->>G: optional sequence-group all-reduce
    T->>T: write metrics, then clear
```

指标路径与梯度路径是分离的：tracker 保存 `loss.detach()`，只用于观测；真正训练梯度来自 `MoEAuxLossAutoScaler` 保存的 `aux_loss`。

## 8. 进程组与通信原语

### 8.1 路由阶段使用的组

| 场景 | group API | collective | 目的 |
|---|---|---|---|
| 普通 `allgather` / `alltoall` dispatcher 的负载均衡 | `get_tensor_and_context_parallel_group()` | `all_reduce(SUM)` on `[E] tokens_per_expert` | 让统计覆盖被 TP/SP 与 CP 切开的完整 Token 集合 |
| `alltoall_seq` 的 logits | 默认 `get_tensor_model_parallel_group()` | forward `all-gather` first dim；backward `reduce-scatter` first dim | 在 top-k 前恢复 TP 域完整序列 logits |
| `alltoall_seq` 的负载均衡 | `get_context_parallel_group()` | `all_reduce(SUM)` on `[E] tokens_per_expert` | TP Token 已 gather，只需再覆盖 CP 分区 |
| Z-Loss 系数归一化 | `get_tensor_and_context_parallel_world_size()` | 无显式 collective | 用 `TP*CP` world size 缩放每个 rank 挂入的损失 |
| layer-wise 指标 | `get_pipeline_model_parallel_group()` | `all_reduce(SUM)` on `[num_layers]` | 收集不同 PP stage 持有的层指标 |

`alltoall_seq` 下 `moe_aux_loss_coeff` 还会先除以普通 TP world size。这是因为 TP gather 后各 TP rank 看到相同的路由 Token 集，必须避免同一辅助目标按 TP 副本重复计权。其他 dispatcher 不做这一步，而是让 TP×CP sequence partition group 参与归一化。

`gather_from_sequence_parallel_region()` 是 autograd-aware wrapper：forward 沿第一维 all-gather，backward 默认沿第一维 reduce-scatter。详细对偶与形状限制见 [张量并行原语](tensor_parallel_primitives.md)。router 本身不调用 EP `all_to_all`。

### 8.2 指标归约并不等同于训练归约

`save_to_aux_losses_tracker()` 以 `[num_layers]` tensor 保存每层值，并在 `layer_number-1` 位置累加。`reduce_aux_losses_tracker_across_ranks()` 总是先跨 PP group 求和，再按记录的 `reduce_group` 求和，最后才可按 `avg_group` 取平均。

- load-balancing loss 记录了相应 sequence partition group，因此日志会额外在该组归约；
- Z-Loss 的保存调用没有传 `reduce_group`/`avg_group`，此 utility 内只会执行 PP 归约；
- `layer_number is None` 时跳过日志，但辅助损失仍然参与 autograd；
- `track_moe_metrics()` 即使没有 writer，最终也会清空 tracker。调用频率必须与 iteration/reporting 生命周期一致。

## 9. 与 Pipeline、recompute 和 mixed precision 的时序

Router 不创建 pipeline stage。它位于当前 PP rank 所持 `TransformerLayer` 的 MLP 分支内，每个 microbatch 的局部顺序为：

```mermaid
flowchart LR
    RECV["PP receive activation"] --> ATTN["Attention"]
    ATTN --> NORM["pre_mlp_layernorm"]
    NORM --> ROUTE["Router<br/>jitter / gate / top-k"]
    ROUTE --> DISP["Dispatch collectives"]
    DISP --> EXP["Expert GEMM"]
    EXP --> COMB["Inverse dispatch + combine"]
    COMB --> BDA["MLP bias-dropout-add"]
    BDA --> SEND["next layer or PP send"]
```

关键约束：

1. `TransformerLayer.__init__` 计算包含 PP/virtual-PP offset 的层号，并通过 `MoELayer.set_layer_number()` 传给 router；修改构造 spec 时不要丢失这一步。
2. `moe_layer_recompute=True` 时，router、dispatch、expert 和 combine 整段位于 `tensor_parallel.checkpoint()` 中。反向会重新执行路由与相同顺序的 collectives；jitter RNG、top-k tie 和 capacity 选择必须能重放，否则前后映射不一致。
3. mixed precision 下辅助损失不经过普通“把标量加到 main loss”路径，必须依赖 schedule 设置的 scale。漏设会导致动态 loss scaling 时辅助梯度与主梯度量级不一致。
4. PP 只参与指标汇总，不参与单层 expert 选择；真正的 Token dispatch 组由 dispatcher 决定。
5. 同一通信组内所有 rank 必须以相同 microbatch 顺序进入 router/dispatcher collective。某个 rank 因条件分支跳过 MoE 会造成死锁。

Microbatch 数量如何确定见 [Microbatch 调度](microbatch_scheduling.md)；Transformer Layer 的残差集成、activation recompute 和专家路径见 [混合专家总览](mixture_of_experts.md)；主损失 scaling 后的梯度同步见 [分布式数据并行](distributed_data_parallel.md)。

## 10. 配置表与有效组合

| `TransformerConfig` 字段 | v0.10 默认值 | 路由侧含义 / 约束 |
|---|---:|---|
| `num_moe_experts` | `None` | `E`；启用 MoE 后必须为正，EP>1 时不能为 `None` |
| `moe_router_topk` | `2` | `K`；实践中需满足 `1 <= K <= E` |
| `moe_router_load_balancing_type` | `"aux_loss"` | `"aux_loss"`、`"sinkhorn"` 或 `"none"` |
| `moe_router_pre_softmax` | `False` | `K=1` 时必须为 `True` |
| `moe_aux_loss_coeff` | `0` | Switch 辅助损失系数；Sinkhorn 要求为 `0` |
| `moe_z_loss_coeff` | `None` | `None` 才是禁用；建议不要用 `0.0` |
| `moe_input_jitter_eps` | `None` | 乘法均匀噪声范围 `[1-eps,1+eps]`；训练和评估都生效 |
| `moe_token_dispatcher_type` | `"allgather"` | 主线还识别 `"alltoall"` 与 `"alltoall_seq"`；影响路由进程组 |
| `moe_expert_capacity_factor` | `None` | 非 `None` 时仅允许 `alltoall`/`alltoall_seq` 且路由类型为 `aux_loss`/`none`；负值会被改为 `None` |
| `moe_pad_expert_input_to_capacity` | `False` | 只有 capacity factor 已设置时可开启 |
| `moe_token_drop_policy` | `"probs"` | `"probs"` 或 `"position"` |
| `sequence_parallel` | `False` | MoE+TP 训练要求开启；影响 gate 参数元数据与 Token 分区 |
| `deterministic_mode` | `False` | 传给 top-k helper，但 v0.10 helper 未实际使用 |

另有两个跨字段约束：`alltoall_seq` 要求普通 TP size 与 expert TP size 相同；`allgather` 和 `alltoall_seq` 不支持 variable sequence length。完整并行配置含义参见 [并行运行时配置](parallel_runtime_configuration.md)。

## 11. 常见易错点

- **把 `probs` 当成 `[T,K]`**：公开契约是稠密 `[T,E]`；只有选中位置非零。
- **假定每行始终有 `K` 个 `True`**：capacity dropping 后可能少于 `K`；padding 模式又可能加入零概率占位项。
- **用 `tokens_per_expert` 表示实际专家输入行数**：它在 capacity 之前计算；dispatcher 可能重新计算或转换真实分段。
- **`K=1` 仍使用 post-softmax**：会被显式拒绝，因为单元素 softmax 无有效路由梯度。
- **把 `moe_z_loss_coeff=0.0` 当成关闭**：会进入启用分支并在日志归一化时除零。
- **期望 `deterministic_mode=True` 自动稳定 tie-break**：该版本 top-k helper 没有使用这个参数。
- **在推理时保留 jitter**：代码不会自动关闭；确定性推理必须将 `moe_input_jitter_eps=None`。
- **为 `alltoall_seq` 重复 gather hidden states**：router 只 gather logits，dispatcher 负责与 local hidden states 对齐；不要在 router 外额外复制同一操作。
- **把 TP、expert TP、EP 组混用**：router 的特殊 gather 是普通 TP；Token 跨专家 rank 的移动是 EP；专家内部 GEMM 切分属于 expert TP。
- **自定义训练循环未设置 aux scale**：前向看起来正常，但 mixed-precision auxiliary gradient 会被错误缩放。
- **未设置 layer number**：不影响训练梯度，却会静默跳过 per-layer 指标。
- **直接根据类注释判断 dropping 支持**：v0.10 的注释与 capacity 实现存在演进痕迹；必须按 dispatcher、routing type 和 config 校验的组合测试。

## 12. 贡献与测试指南

### 12.1 修改 router 的最小检查清单

1. 保持 `forward(input) -> (probs, routing_map)` 的形状、dtype 和全局 expert id 语义。
2. 明确新增统计覆盖的是局部 Token、TP×CP 完整序列还是 TP gather 后的完整序列，并选择正确 group。
3. collective 前保证同组所有 rank 走相同分支；collective 后检查 backward 对偶是否仍正确。
4. 选择离散 id 时可使用 `no_grad`，但输出 score 必须保留到 gate 参数的可导路径。
5. 新辅助目标必须通过 `MoEAuxLossAutoScaler` 或等价、经过 loss-scale 验证的机制接入。
6. 日志值与训练值分离：tracker 只保存 detached、去系数或适合观测的标量，不能代替训练 loss。
7. 对 FP16/BF16 输入，数值敏感的归一化保持 FP32；返回 score 再按既有契约转换 dtype。
8. 若改变 capacity 语义，同时更新 dispatcher 对 padding、split size 和零 Token 专家的处理。
9. 新配置应在 `TransformerConfig.__post_init__` 尽早校验，避免把错误推迟到分布式 collective 中。

### 12.2 建议测试矩阵

| 维度 | 至少覆盖 |
|---|---|
| 模式 | train、eval；有/无 activation recompute |
| 路由 | `aux_loss`、`sinkhorn`、`none` |
| top-k | `K=1` pre-softmax、`K=2` pre/post-softmax、非法 `K` |
| 容量 | disabled、drop by `probs`、drop by `position`、pad-to-capacity、零 Token expert |
| 并行 | TP=1；TP>1+SP；CP>1；EP>1；`alltoall_seq` 特例 |
| 精度 | FP32、FP16/BF16 + dynamic loss scale |
| 确定性 | 固定 seed 的 jitter/recompute；相同 logits 的 tie 行为 |
| 指标 | layer number、多个 microbatch 累积、PP reduce、tracker clear |

单元测试除比较 expert id 外，还应验证：每行概率和、每列 capacity、被丢 Token 的零概率、gate weight 梯度非零、aux scale 与显式把辅助 loss 加到 main loss 的参考实现一致。分布式测试要给 collective 设置超时，并在失败时记录各 rank 的 `T_l`、`T_r`、group world size 和 `tokens_per_expert`。

## 13. 建议阅读顺序

1. `TopKRouter.forward` 与 `Router.gating`：先建立输入、权重、logits 的形状直觉。
2. `TopKRouter.routing`：理解 Z-Loss、`alltoall_seq` gather 和策略分派的固定顺序。
3. `topk_softmax_with_capacity`：逐行跟踪 pre/post-softmax、mask、capacity 和 drop/pad。
4. `aux_loss_load_balancing` → `apply_load_balancing_loss` → `switch_load_balancing_loss_func`：理解局部概率梯度与全局 Token 计数。
5. `MoEAuxLossAutoScaler`，再看 pipeline `forward_step` 如何设置 loss scale。
6. `save_to_aux_losses_tracker` → `reduce_aux_losses_tracker_across_ranks` → `track_moe_metrics`：区分训练路径与观测路径。
7. 回到 `MoELayer.forward` 看 router 输出如何进入 dispatcher；后续阅读 [混合专家总览](mixture_of_experts.md) 中的 Token 分发与专家计算章节。

这一顺序先建立数学与张量契约，再进入并行通信，能避免把“专家选择”“Token 移动”和“专家计算”三类职责混在一起。
