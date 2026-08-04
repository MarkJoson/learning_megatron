# Mixture of Experts Expert Compute（Megatron Core v0.10）

`mixture_of_experts_expert_compute` 是 MCore MoE 的数据面计算模块：dispatcher 已经把 Token 变为按本地专家连续的二维布局后，本模块负责执行 routed expert 的两层 MLP；它还提供一条作用于所有 Token 的 shared expert 稠密路径，并可把该路径拆到独立 CUDA stream，与 routed Token 的分发通信重叠。

本文以源码标签 **`core_v0.10.0`** 为基线，只讨论 `megatron/core/transformer/moe/experts.py` 与 `megatron/core/transformer/moe/shared_experts.py`。不混入 `megatron/legacy`，也不展开名称中带 `legacy` 的 dispatcher 实现。路由概率、capacity 和 Token 丢弃规则见 [MoE Routing](mixture_of_experts_routing.md)；跨 rank permutation、AllGather/AllToAll 与逆置换见 [MoE Token Dispatch](mixture_of_experts_token_dispatch.md)。

## 1. 设计动机

稀疏 MoE 的专家 MLP 在数学上仍是普通的 `FC1 → activation → FC2`，但不能直接复用单个稠密 MLP 的执行方式，原因有四个：

1. **每个专家的 Token 数动态变化**：路由后专家 `e` 收到 `N_e` 个 Token，`N_e` 可能高度不均，甚至为零。为每个专家单独发起小 GEMM 会造成大量 kernel launch 和低利用率。
2. **专家所有权与专家内分片是两条并行轴**：expert parallel（EP）决定哪个 rank 持有专家；expert tensor parallel（expert TP）决定同一专家的 `FC1`/`FC2` 权重如何切分。它们不能和普通 Transformer TP 混用。
3. **实现可以变，checkpoint 语义不能变**：逐专家 `MLP`、原生 Grouped GEMM 和 Transformer Engine GroupedLinear 的物理权重布局不同，但保存时必须映射到稳定的“全局专家轴 + expert-TP 轴”。
4. **共享容量不应完全串行增加关键路径**：shared expert 对所有 Token 执行稠密 MLP，可缓解 routed expert 的知识碎片化；MCore 将其 TP/SP 通信和两层线性拆开，以便与 EP AllToAll 以及 routed expert 计算重叠。

因此，本模块的核心不是“又一种 MLP”，而是同时稳定以下三类契约：

```text
dispatcher 布局契约:  [N, H] + counts[E_l]
expert 计算契约:      分段 FC1/activation/FC2，输出仍为 [N, H]
checkpoint 契约:      local expert/物理布局 -> global expert/逻辑 MLP 布局
```

MoE 的完整五段式主链和系统边界见 [Mixture of Experts 总览](mixture_of_experts.md)。

## 2. 系统位置、入口与依赖

### 2.1 总体架构

```mermaid
flowchart LR
    TL["TransformerLayer<br/>MLP 插槽"] --> ML["MoELayer.forward"]
    ML --> R["TopKRouter<br/>probs + routing_map"]
    R --> D1["token_permutation<br/>[S_l,B,H] -> [N,H]"]
    D1 --> E{"Routed expert 实现"}
    E --> SQ["SequentialMLP"]
    E --> GG["GroupedMLP"]
    E --> TEG["TEGroupedMLP"]
    SQ --> D2["token_unpermutation<br/>[N,H] -> [S_l,B,H]"]
    GG --> D2
    TEG --> D2

    ML --> SH["SharedExpertMLP<br/>所有 Token"]
    SH --> ADD["逐元素相加"]
    D2 --> ADD
    ADD --> BDA["bias-dropout-add / residual"]

    PS["parallel_state<br/>EP / expert-TP / TP / expert-DP"] --> D1
    PS --> E
    PS --> SH
```

Routed expert **不负责选择专家、不负责搬运 Token，也不乘路由概率**。它只消费 dispatcher 已经排好序的 Token；概率加权和 `top-k > 1` 的多专家结果累加发生在 `token_unpermutation()`。这一职责边界可避免重复缩放。

### 2.2 文件与入口符号

| 文件 | 入口符号 | 责任 |
|---|---|---|
| `transformer/moe/experts.py` | `SequentialMLP` | 为每个本地专家构建一个普通 `MLP`，按 `tokens_per_expert` 分段顺序执行 |
| 同上 | `GroupedMLP` | 用原生 `grouped_gemm` 一次调度多个本地专家；自行管理连续权重存储 |
| 同上 | `TEGroupedMLP` | 通过注入的 Transformer Engine GroupedLinear 执行多专家，并提供 FP8 padding/fusion 路径 |
| 同上 | `expert_dist_ckpt_decorator` | 生成 expert checkpoint 元数据时，临时把默认 TP 状态切换为 expert-TP 状态 |
| `transformer/moe/shared_experts.py` | `SharedExpertMLP.forward` | 非 overlap 模式下执行普通 shared MLP 与可选 sigmoid gate |
| 同上 | `pre_forward_comm` → `linear_fc1_forward_and_act` → `linear_fc2_forward` → `post_forward_comm` → `get_output` | overlap 模式的严格五阶段状态机 |
| 同上 | `set_tensor_grad_fn_sequence_sr` | 在 PyTorch 2.2+ 调整 backward 节点优先级，帮助通信/计算按期望顺序调度 |

上游实际调用链为：

```text
MoELayer.forward
  -> TopKRouter.forward
  -> token_dispatcher.token_permutation
  -> self.experts(dispatched_input, tokens_per_expert)
       -> SequentialMLP.forward
          或 GroupedMLP.forward
          或 TEGroupedMLP.forward
  -> token_dispatcher.token_unpermutation
  -> SharedExpertMLP                  # 可选；非 overlap 时由 MoELayer 直接调用
     或 dispatcher 分阶段调用 shared expert  # overlap 时
```

### 2.3 依赖方向

```mermaid
flowchart TB
    EX["experts.py"] --> CFG["TransformerConfig"]
    EX --> PST["parallel_state<br/>expert-TP / EP / expert-DP"]
    EX --> MLP["MLP / MLPSubmodules / build_module"]
    EX --> TPINIT["tensor_parallel<br/>权重初始化与 divide"]
    EX --> GGM["grouped_gemm_util"]
    EX --> FUS["GeLU / GEGLU / SwiGLU fusion"]
    EX --> TE["Transformer Engine<br/>GroupedLinear / FP8 pad"]
    EX --> CKPT["distributed checkpointing<br/>ShardedTensorFactory"]

    SH["shared_experts.py"] --> CFG
    SH --> MLP
    SH --> TPMAP["tensor_parallel mappings<br/>copy / AG / reduce / RS"]
    SH --> FUS
    SH --> CKPT

    MOE["MoELayer"] --> EX
    MOE --> SH
    DISP["Token dispatcher"] --> EX
    DISP -. "overlap 分阶段调度" .-> SH
```

普通 TP/SP 映射原语的 autograd 对偶关系见 [Tensor Parallel Primitives](tensor_parallel_primitives.md)；EP、expert-TP 与 expert-DP 组的构造和 rank 坐标见 [Parallel Runtime Configuration](parallel_runtime_configuration.md)。

## 3. 实现选择

`MoELayer.__init__` 根据 `moe_grouped_gemm` 与 `submodules.experts` 的类型选择 routed expert：

```mermaid
flowchart TD
    A["构建 MoELayer"] --> B{"config.moe_grouped_gemm?"}
    B -- "False" --> C{"experts spec 是 MLPSubmodules?"}
    C -- "是" --> S["SequentialMLP"]
    C -- "否" --> X["assert 失败"]
    B -- "True" --> D{"experts spec 是 MLPSubmodules?"}
    D -- "是" --> T["TEGroupedMLP"]
    D -- "否" --> G["GroupedMLP"]
```

选择不是纯性能开关：三条路径在 bias、FP8、依赖、`moe_ffn_hidden_size` 和 checkpoint 的 optimizer state 兼容性上存在不同约束。

| 实现 | 适用目的 | 主要代价或限制 |
|---|---|---|
| `SequentialMLP` | 结构最直观，适合语义基线、调试和逐专家 bias | 多本地专家时有 Python 循环；要求 `moe_ffn_hidden_size == ffn_hidden_size` |
| `GroupedMLP` | 合并多个不等高 GEMM，降低 launch 开销 | 依赖 `grouped_gemm`；不支持 linear bias；GLU 只接受 SiLU/GELU |
| `TEGroupedMLP` | 使用 TE GroupedLinear、fusion 与 FP8 能力 | 依赖正确的 `MLPSubmodules` 注入；FP8 grouped GEMM 要求 TE 版本满足 v0.10 配置检查 |
| `SharedExpertMLP` | 对所有 Token 提供额外稠密容量 | 不支持 linear bias；overlap 只支持 AllToAll dispatcher，且 API 非重入 |

## 4. 张量契约与专家数学

### 4.1 记号

| 符号 | 含义 |
|---|---|
| `S` | 普通 TP/SP 组内的完整 sequence 长度；开启 SP 时通常有 `S = P_tp·S_l` |
| `S_l` | 当前普通 TP/SP rank 的局部 sequence 长度 |
| `B` | micro-batch size |
| `H` | `hidden_size` |
| `F` | routed expert 的 `moe_ffn_hidden_size` |
| `F_s` | shared expert 的 `moe_shared_expert_intermediate_size` |
| `E` | `num_moe_experts`，全局 routed expert 数 |
| `P_ep` | `expert_model_parallel_size` |
| `P_etp` | `expert_tensor_parallel_size`；若未显式设置，默认等于普通 TP size |
| `P_tp` | 普通 `tensor_model_parallel_size`，shared expert 使用该轴 |
| `E_l` | 当前 EP rank 的本地专家数，`E / P_ep` |
| `N_e` | 本次 forward 实际传给本地专家 `e` 的行数；capacity padding 开启时包含 pad 行 |
| `N` | 当前 rank 的专家输入总行数，`Σ_e N_e`；可能为零 |
| `G` | GLU 宽度因子；`gated_linear_unit=True` 时为 2，否则为 1 |

`BaseMoELayer` 要求 `E % P_ep == 0`，并按连续区间给 EP rank 分配全局专家：

```text
E_l    = E / P_ep
offset = ep_rank * E_l
local_expert_indices = [offset, ..., offset + E_l - 1]
```

### 4.2 公共输入/输出

dispatcher 返回：

```text
permuted_local_hidden_states: [N, H]
tokens_per_expert:            [E_l]
sum(tokens_per_expert) == N
```

`[N, H]` 的第 0 维按本地专家连续排列：前 `N_0` 行属于专家 0，随后 `N_1` 行属于专家 1，以此类推。expert compute 返回：

```text
expert_output: [N, H]
output_bias:   None 或与 dispatcher 可恢复为输出布局的 bias
```

```mermaid
flowchart LR
    X["原始 hidden_states<br/>[S_l,B,H]"] --> R["router<br/>[T,E]"]
    R --> D["dispatcher<br/>跨 rank + 按专家排序"]
    D --> P["X_perm<br/>[N,H]"]
    P --> SPLIT["隐式分段<br/>X_0[N_0,H] ... X_e[N_e,H]"]
    SPLIT --> FC1["FC1<br/>[N_e,G·F/P_etp]"]
    FC1 --> ACT["activation / GLU<br/>[N_e,F/P_etp]"]
    ACT --> FC2["FC2 partial<br/>[N_e,H]"]
    FC2 --> CAT["按相同专家顺序拼接<br/>[N,H]"]
    CAT --> U["dispatcher 逆通信<br/>概率加权 + scatter-add"]
    U --> O["[S_l,B,H]"]
```

对本地专家 `e`，逻辑计算为：

```text
Z_e = X_e · W1_e

非 GLU: A_e = activation(Z_e)
GLU:    split(Z_e) = (Z_e^a, Z_e^b)
        A_e = activation(Z_e^a) ⊙ Z_e^b

Y_e_partial = A_e · W2_e
```

`Y_e_partial` 只包含当前 expert-TP rank 的 FFN 分片贡献。完整的 expert-TP 求和/Token 维 reduce-scatter 由 dispatcher 的通信阶段完成，而不是在 `experts.py` 中直接发起。

### 4.3 各实现的形状对照

| 项目 | `SequentialMLP` | `GroupedMLP` | `TEGroupedMLP` |
|---|---|---|---|
| Token 表示 | 每个 `X_e: [N_e,H]` | 拼接 `X: [N,H]` + `counts[E_l]` | 拼接 `X: [N,H]` + Python `counts` |
| FC1 逻辑输出 | `[N_e,G·F/P_etp]` | `[N,G·F/P_etp]`，按 counts 分组 | `[N,G·F/P_etp]`，按 counts 分组 |
| activation 后 | `[N_e,F/P_etp]` | `[N,F/P_etp]` | `[N,F/P_etp]` |
| FC2 输出 | `[N_e,H]` partial | `[N,H]` partial | `[N,H]` partial |
| bias | 支持，逐 Token 展开 | 不支持 | 由注入的 grouped linear 决定；AllToAll combine 不接受非空 bias |

## 5. 并行组与通信责任

### 5.1 进程组

| 并行轴 | 获取入口 | 本模块中的作用 | forward 通信原语 |
|---|---|---|---|
| EP | `get_expert_model_parallel_group()` | 决定本地专家所有权；expert 参数不是跨整个普通 DP 域的同一副本 | routed expert 类本身不通信；dispatcher 做 variable-size `all_to_all` 或联合域 gather |
| expert TP | `get_expert_tensor_parallel_group()` | 切分 routed expert 的 FC1 输出维、FC2 输入维；决定权重初始化与 checkpoint shard | routed expert 类将通信委托给 dispatcher；dispatcher 做 Token 维 AG/RS |
| expert TP × EP | `get_expert_tensor_and_model_parallel_group()` | AllGather dispatcher 的联合通信域 | `gather_from_sequence_parallel_region` / 对偶 reduce-scatter，详见 dispatch 文档 |
| 普通 TP/SP | 默认 tensor-model-parallel group | shared expert 的 Column/Row Parallel MLP 和可选 sequence parallel | `copy`、AG、reduce、RS |
| expert DP | `get_expert_data_parallel_rank()` | 标记 expert shard 的复制维；专家梯度只和相同全局专家副本同步 | forward 无 collective；用于 checkpoint/DDP/optimizer 语义 |
| PP | pipeline group | 决定该 MoE 层由哪个 stage 执行 | expert compute 内无 PP collective；层完成后才进入下一层或 PP send |

### 5.2 为什么 routed expert 不在 Linear 内通信

`SequentialMLP` 和 `TEGroupedMLP` 在构建线性层时传入 `is_expert=True`；原生 `GroupedMLP` 直接持有 expert-TP 分片权重。v0.10 将 routed expert 的 TP/EP 通信显式放在 dispatcher：

```text
dispatch 前/后统一处理 Token 维通信
    -> expert Linear 只做本 rank GEMM
    -> FC2 产生 expert-TP partial output
    -> dispatcher 的 RS/reduce 合并分片贡献
```

这样 AllToAll dispatcher 可以先沿 EP 移动 Token、再沿 expert TP gather 输入，并在返回方向用相反顺序还原；也避免每个小专家 Linear 各自发起 collective。通信的精确 split 与 autograd 对偶见 [MoE Token Dispatch](mixture_of_experts_token_dispatch.md)。

### 5.3 普通 TP 与 expert TP 不可互换

Routed expert 权重、初始化 RNG、dispatcher 和 checkpoint decorator 使用 **expert TP**；shared expert 继承普通 `MLP`，使用 **普通 TP/SP**。`P_etp` 可以与 `P_tp` 不同，因此贡献代码中不能用 `get_tensor_model_parallel_*()` 替代 `get_expert_tensor_parallel_*()`，也不能按普通 TP rank 解释 routed expert shard。

## 6. Routed expert 实现

### 6.1 `SequentialMLP`

#### 设计

`SequentialMLP` 为每个本地专家创建一个 `MLP(config, submodules, is_expert=True)`，保存在 `local_experts: ModuleList` 中。它牺牲多专家 kernel 合并能力，换取最直接的模块边界和最容易检查的逐专家状态。

#### 实现流程

```text
tokens_per_expert.tolist()
  -> torch.split(X_perm, [N_0, ..., N_(E_l-1)])
  -> for expert, X_e in zip(local_experts, tokens_list):
         expert(X_e)
  -> torch.cat(outputs, dim=0)
  -> 如有 bias，先 expand_as(output_e) 再拼接
```

当 `E_l == 1` 时不做 `tolist()`、`split()` 和循环，直接调用唯一专家。关键实现约束：

- `moe_ffn_hidden_size` 必须等于普通 `ffn_hidden_size`；若需要独立 MoE FFN 宽度，应选 `GroupedMLP` 或 `TEGroupedMLP`。
- FP8 时，每个专家的行数单独 pad 到 16 的倍数，计算后再切回 `N_e`。这是 kernel 对齐 padding，不等同于 router 的 expert capacity padding。
- bias 由各 `MLP` 返回；多专家路径把每个专家的 bias 扩展为 `[N_e,H]` 后拼接。最终是否可用仍受 dispatcher 限制，尤其 AllToAll 路径要求 `bias is None`。
- `tokens_per_expert.tolist()` 是 Python 控制流边界；若计数位于 GPU，会引入设备到主机可见性要求。dispatcher 已负责在正确同步点准备计数，不能在 expert 内随意异步化。

### 6.2 `GroupedMLP`

#### 设计

`GroupedMLP` 用 `gg.ops.gmm()` 在一次 grouped kernel 调度中执行 `E_l` 组不同 `M=N_e`、相同特征宽度的 GEMM。`tokens_per_expert` 同时是各组的行边界；不需要先构造 Python `Tensor` 列表。

#### 物理权重布局

由于当前 CUTLASS grouped GEMM 路径不支持所需的转置形式，权重按与普通 `torch.nn.functional.linear` 不同的方向存储：

| 参数 | 连续存储形状 | forward view | 分片轴 |
|---|---|---|---|
| `weight1` | `[H, E_l·G·F/P_etp]` | `[E_l,H,G·F/P_etp]` | FC1 输出维 |
| `weight2` | `[E_l·F/P_etp,H]` | `[E_l,F/P_etp,H]` | FC2 输入维 |

CPU 初始化显式传入 expert-TP `rank/world_size`；GPU 初始化使用 `is_expert=True`，从 expert RNG tracker 初始化对应 shard。参数的 `allreduce` 属性设置为 `not expert_parallel`：EP>1 时不同 EP rank 持有不同专家，不能把它们当作同一普通数据并行参数归约。

#### 前向与零 Token 分支

正常路径：

```text
fc1_output           = gmm(X_perm, w1, tokens_per_expert)
intermediate_parallel = activation_or_glu(fc1_output)
fc2_output           = gmm(intermediate_parallel, w2, tokens_per_expert)
return fc2_output, None
```

若整个 rank 收到 `N=0` 个 Token，代码先断言 `tokens_per_expert` 全零，再用形状为 `[0,H]` 的输入执行两次普通 `matmul`。输出仍为空，但 `weight1`、`weight2` 保留在 autograd 图中，可获得形状正确的零梯度。把该分支优化成常量空张量会使参数出现 `grad is None`，进而破坏 DDP、分布式 optimizer 或 checkpoint 流程。

其他限制：

- `add_bias_linear` 必须为 `False`。
- GLU 只支持 `F.silu` 或 `F.gelu`；实现将最后一维二等分后执行 `activation(first) * second`。
- 构造时会调用 `gg.assert_grouped_gemm_is_available()`；缺少扩展时应在构造阶段失败，而不是静默退回 Sequential。

### 6.3 `TEGroupedMLP`

#### 设计与构造

`TEGroupedMLP` 通过 `build_module()` 构建两层 grouped linear：

```text
linear_fc1(num_experts=E_l, input=H, output=G·F,
           is_expert=True, skip_bias_add=True, tp_comm_buffer_name="fc1")
linear_fc2(num_experts=E_l, input=F, output=H,
           is_expert=True, skip_bias_add=True, tp_comm_buffer_name="fc2")
```

`tokens_per_expert` 会转为 Python list 传给 TE GroupedLinear。`is_expert=True` 让线性层按 expert-TP 尺寸切分权重，并把 TP/EP 通信留给 dispatcher。

#### activation、bias 与 FP8

FC1 返回 `intermediate_parallel, bias_parallel`。有 fusion 时支持：

| `activation_func` | `gated_linear_unit` | fused 实现 |
|---|---:|---|
| `F.gelu` | `False` | `bias_gelu_impl`，要求启用 bias |
| `F.gelu` | `True` | `bias_geglu_impl` |
| `F.silu` | `True` | `bias_swiglu_impl` |

其他组合在 `bias_activation_fusion=True` 时抛出 `ValueError`。未融合时，若 TE 返回逐专家 bias，代码按 `tokens_per_expert` 切分 FC1 输出并给各段加对应 bias，再执行普通 activation 或 GLU。

FP8 路径在 FC1 前调用 `Fp8Padding(E_l)`，使每个专家段满足 TE kernel 的对齐要求；FC2 后用 `Fp8Unpadding(E_l)` 恢复实际 Token 数。这里保存一份 `actual_tokens_per_expert`，后续 split 使用的则是 padding 后计数；两者不可混用。

### 6.4 三条 routed 路径的共同不变量

无论选择哪种实现，都必须保持：

```text
输入顺序 == dispatcher 定义的本地专家连续顺序
输出顺序 == 输入顺序
输出行数 == 输入行数
不在 expert 内乘 routing probability
允许 N_e == 0，且参数仍正确参与 autograd
FC2 输出仍等待 dispatcher 合并 expert-TP partial sum
```

## 7. `SharedExpertMLP`

### 7.1 设计与普通前向

shared expert 不经过 top-k；每个输入 Token 都执行它。构造函数复制 `TransformerConfig`，只把：

```text
config.ffn_hidden_size = config.moe_shared_expert_intermediate_size
```

然后复用普通 `MLP`。复制配置避免修改 routed expert 或其他 Transformer 层看到的全局配置。shared expert 当前要求 `add_bias_linear=False`。

普通路径为：

```text
shared_output, _ = MLP.forward(hidden_states)
if use_shared_expert_gate:
    gate_score = sigmoid(linear(hidden_states, gate_weight))
    shared_output *= gate_score
return shared_output
```

| 张量 | 形状 |
|---|---|
| 输入 `hidden_states` | `[S_l,B,H]` |
| `gate_weight` | `[1,H]` |
| `logits` / `gate_score` | `[S_l,B,1]` |
| shared FC1 本地输出 | 非 GLU 为 `[S,B,F_s/P_tp]`；GLU 投影为 `[S,B,2F_s/P_tp]` |
| activation 后 | `[S,B,F_s/P_tp]` |
| TP/SP 合并后的输出 | `[S_l,B,H]` |

`use_shared_expert_gate` 来自 shared expert `ModuleSpec.params["gate"]`。gate 只调节 shared 分支，不参与 routed expert 选择；它使用原始、未 dispatch 的输入计算。`gate_weight` 当前只显式支持 CPU 方式初始化语义，源码保留了补充 GPU 初始化支持的 TODO。

### 7.2 overlap 为什么要拆开通信

正常 `MLP` 的 Column/Row Parallel Linear 会在内部处理普通 TP/SP 通信。启用 `moe_shared_expert_overlap` 后，构造函数关闭两层 Linear 的内部 TP 通信，由 `SharedExpertMLP` 手动控制：

| 阶段 | sequence parallel 开启 | sequence parallel 关闭 |
|---|---|---|
| `pre_forward_comm(input)` | 普通 TP 组上 AG；forward AG / backward RS | `copy_to_tensor_model_parallel_region`；forward copy / backward all-reduce |
| FC1 + activation | 本地 Column Parallel GEMM，输出 `[S,B,F_s/P_tp]` | 同左 |
| FC2 | 本地 Row Parallel GEMM，得到 `[S,B,H]` partial | 同左 |
| `post_forward_comm()` | 普通 TP 组上 RS；forward RS / backward AG | 普通 TP 组上 reduce；forward all-reduce / backward copy |

注意这里使用的是普通 TP group，因为 shared expert 是稠密 Transformer 路径；routed expert 的 `P_etp` 与 EP group 不参与 shared MLP 的权重分片。

### 7.3 overlap 的严格时序

该模式只允许 `moe_token_dispatcher_type="alltoall"`。`MoELayer.__init__` 将 shared expert 注入 dispatcher，随后 dispatcher 在 routed Token 通信的空隙中调用五个阶段：

```mermaid
sequenceDiagram
    participant M as Main CUDA stream
    participant S as Shared-expert stream
    participant EP as EP group
    participant ETP as expert-TP group
    participant RE as Routed experts

    M->>S: pre_forward_comm(original hidden_states)
    Note over S: optional gate + ordinary TP/SP input communication
    M->>M: permutation 1
    M->>EP: forward variable AllToAll
    M->>S: linear_fc1_forward_and_act(A2A marker)
    M->>ETP: Token AllGather
    M->>RE: routed FC1 -> activation -> FC2
    M->>ETP: Token ReduceScatter
    M->>EP: reverse AllToAll
    M->>S: linear_fc2_forward(reverse A2A marker)
    M->>S: post_forward_comm()
    Note over S: ordinary TP/SP output communication
    M->>M: weighted unpermute routed output
    M->>S: get_output()
    S-->>M: wait_stream + shared output
    M->>M: routed output + shared output
```

传给 `linear_fc1_forward_and_act(overlapped_comm_output)` 和 `linear_fc2_forward(overlapped_comm_output)` 的 routed 通信结果只用于设置 backward 调度标记；shared expert 的数值输入始终来自 `pre_forward_comm(original hidden_states)` 的缓存。更细的 dispatcher 插入点见 [MoE Token Dispatch 的 Shared Expert overlap 时序](mixture_of_experts_token_dispatch.md#9-shared-expert-overlap-时序)。

缓存状态机为：

```mermaid
stateDiagram-v2
    [*] --> Empty
    Empty --> FC1Input: pre_forward_comm
    FC1Input --> FC2Input: linear_fc1_forward_and_act
    FC2Input --> FC2Output: linear_fc2_forward
    FC2Output --> OutputReady: post_forward_comm
    OutputReady --> Empty: get_output / clear cache
```

每阶段消费前一缓存并立即清空，`get_output()` 最终让当前 stream 等待 shared stream。该对象因此不是可重入 forward 状态机：跳过、交换、重复某一步，或在同一实例上交叠两个未完成 forward，都会触发断言、覆盖缓存或造成 collective 次序错误。

### 7.4 backward 调度

`set_tensor_grad_fn_sequence_sr(tensor, torch.iinfo(torch.int).max)` 在 PyTorch 2.2+ 把相关 autograd 节点设为极高 sequence number，使这些节点在 backward 中更早被调度，从而维持通信重叠。旧版 PyTorch 不修改顺序，只发出性能警告；这通常不会改变数值正确性，但可能降低 overlap 效果。

不要把 sequence number 当作数据依赖的替代品：stream 的 `wait_stream()`、collective 的参与顺序以及缓存生命周期仍必须正确。

## 8. activation、bias 与混合精度边界

| 能力 | `SequentialMLP` | `GroupedMLP` | `TEGroupedMLP` | `SharedExpertMLP` |
|---|---|---|---|---|
| 普通 activation | 继承 `MLP` | `config.activation_func` | `config.activation_func` | 继承 `MLP` |
| GLU | 继承 `MLP` | 仅 SiLU/GELU | SiLU/GELU，支持对应 fusion | 继承 `MLP` |
| linear bias | 支持，但受 dispatcher 限制 | 不支持 | 取决于 grouped linear 和 dispatcher | 不支持 |
| bias-activation fusion | 继承 `MLP` | 无 bias，使用 JIT GLU | GeLU/GEGLU/SwiGLU | 非 overlap 与拆分路径均复用同类 fusion |
| FP8 Token padding | 每个专家 pad 到 16 倍数 | 无本地 FP8 padding 类 | `Fp8Padding`/`Fp8Unpadding` | 由普通 MLP/TE 子模块处理 |

配置层的相关硬约束包括：

- MoE FP8 需要 Transformer Engine `>= 1.7.0.dev0`；FP8 grouped GEMM 需要 `>= 1.11.0`。
- `activation_func_fp8_input_store` 只支持 SwiGLU。
- `bias_activation_fusion=True` 时 activation 必须是 GeLU 或 SwiGLU 兼容组合。
- AllToAll dispatcher 的 `token_unpermutation()` 不接受非空 expert bias；不能只依据某个 expert 类“能构造 bias”就认为端到端组合有效。

## 9. Distributed checkpoint 语义

### 9.1 设计目标

checkpoint 希望用户能在不改变逻辑专家权重的前提下切换：

- EP size 与本地专家数；
- 普通 TP size 与 expert-TP size；
- `SequentialMLP`、`GroupedMLP`、`TEGroupedMLP` 的执行实现。

因此保存键不暴露“当前 rank 上第几个 `local_expert`”或 grouped kernel 的连续存储布局，而是映射到全局专家坐标。

```mermaid
flowchart LR
    L1["Sequential<br/>local_experts.i"] --> C["统一逻辑键<br/>experts.linear_fc1/2"]
    L2["Grouped<br/>weight1 / weight2<br/>转置连续布局"] --> C
    L3["TE Grouped<br/>weight0 ... weight(E_l-1)"] --> C
    C --> AX["shard axes<br/>global expert + expert-TP"]
    AX --> RID["replica_id<br/>(PP replica, TP replica, expert-DP replica)"]
```

### 9.2 `expert_dist_ckpt_decorator`

`SequentialMLP.sharded_state_dict`、`GroupedMLP.sharded_state_dict` 和 `TEGroupedMLP.sharded_state_dict` 都由该 decorator 包装。它：

1. 保存全局的默认 TP rank、world size 和 group；
2. 临时替换为 expert-TP rank、world size 和 group；
3. 调用原 `sharded_state_dict()`；
4. 在 `finally` 中恢复原状态。

这样底层 `MLP`/Linear 的通用 sharding 逻辑会把 routed expert 当作 expert-TP 参数处理。`replica_id` 的第三项使用 expert-DP rank；第二项是否为具体 expert-TP rank，取决于对象是否在 TP 轴复制——权重 shard 通常用 0，复制的 `_extra_state` 才需要区分 TP replica。实现直接操作 `parallel_state` 私有全局变量，因此这个过程不是任意并发可重入的；修改 checkpoint 代码时必须保留 `try/finally` 恢复，不应在 decorator 生效期间启动异步的 state-dict 构建。

### 9.3 三种 routed expert 的映射

| 实现 | global expert 映射 | GLU 处理 | 兼容性说明 |
|---|---|---|---|
| `SequentialMLP` | `global_idx = ep_rank·E_l + local_idx`；移除 `local_experts.i` 的物理前缀并增加 expert shard offset | 交给普通 `MLP` sharding | 使用 expert-DP rank 修正 `replica_id` |
| `GroupedMLP` | `ShardedTensorFactory` 将 `weight1/weight2` view、转置并拆成逐全局专家 shard | FC1 把两个 GLU 半区映射到 `2·P_etp` 分片空间；扁平状态用 build/merge factory 拆并 | **权重**可与 Sequential 互换；因物理转置限制，不应假定 optimizer state 也兼容 |
| `TEGroupedMLP` | 子 grouped linear 先生成 state dict，再统一改写为 `experts.linear_fc1/2` 前缀 | 对每个 expert 的 FC1 weight/bias 应用 `apply_swiglu_sharded_factory` | sharded state dict 设计为与 Sequential 可互换 |

`GroupedMLP` 还创建假的 `linear_fc1/linear_fc2._extra_state` sharded object，以兼容 Sequential/TE 的键；加载后 hook 会从 unexpected keys 中移除 `_extra_state`。这类兼容键没有模型数值，不应被当作真实参数。

### 9.4 shared expert checkpoint

`SharedExpertMLP` 复用普通 `MLP.sharded_state_dict()`。若启用 gate，则额外用 `make_sharded_tensor_for_checkpoint()` 保存 `gate_weight [1,H]`。shared gate 不增加 global routed-expert 轴；不要套用 `local_expert_indices` 的映射方式。

## 10. 组件交互、Pipeline 与 recompute 时序

### 10.1 单个 micro-batch

```mermaid
sequenceDiagram
    participant PP as 当前 PP stage
    participant L as TransformerLayer
    participant M as MoELayer
    participant D as Dispatcher
    participant E as Expert compute
    participant S as Shared expert

    PP->>L: 当前 micro-batch hidden states
    L->>M: pre-MLP norm output [S_l,B,H]
    M->>M: router
    M->>D: token_permutation
    D-->>M: [N,H], counts[E_l]
    M->>E: forward
    E-->>M: [N,H] partial, optional bias
    M->>D: token_unpermutation
    D-->>M: [S_l,B,H]
    opt shared expert 串行模式
        M->>S: forward(original hidden states)
        S-->>M: [S_l,B,H]
    end
    M-->>L: routed + shared output
    L->>L: bias-dropout-add / residual
    L-->>PP: 下一层或 pipeline send
```

MoE expert compute 不创建新的 pipeline stage。PP scheduler 仍以整个 `TransformerLayer`/micro-batch 为调度单位；本模块内部的 EP/expert-TP/TP collective 必须在同一 micro-batch 上按所有参与 rank 一致的顺序执行。

### 10.2 recompute 与 backward

`moe_layer_recompute=True` 时，`MoELayer` 用 `tensor_parallel.checkpoint(custom_forward, ...)` 包裹 router、dispatch、expert compute 和 combine。backward 会重放整段前向，包括相关 collective 与 expert FP8 padding；修改随机路由扰动、stream overlap 或缓存时必须验证重计算确定性和 collective 次序。

典型 backward 数据流与 forward 反向：

```text
combine backward
  -> reverse dispatcher collectives
  -> FC2 dgrad/wgrad
  -> activation backward
  -> FC1 dgrad/wgrad
  -> dispatch backward
  -> router/gate gradients
```

shared overlap 的 autograd 图横跨主 stream 和 shared stream；`get_output()` 的等待以及 `set_tensor_grad_fn_sequence_sr()` 共同影响何时启动对应 backward 节点，但不会改变数学梯度。

## 11. 配置不变量与常见易错点

### 11.1 配置不变量

| 配置 | 约束或效果 |
|---|---|
| `num_moe_experts` | 必须为正，且能被 EP size 整除 |
| `expert_tensor_parallel_size` | 未设置时默认为普通 TP size；可以与普通 TP 不同 |
| `moe_ffn_hidden_size` | 未设置时默认为 `ffn_hidden_size`；Sequential 要求二者相等 |
| `moe_grouped_gemm` | 决定 Sequential 与 grouped 路径，再由 submodule spec 区分原生/TE grouped |
| `moe_shared_expert_intermediate_size` | `None` 表示关闭；启用时必须为正 |
| `moe_shared_expert_overlap` | 只支持 `alltoall` dispatcher；shared expert 必须关闭 bias |
| `sequence_parallel` | 训练时普通 TP>1 的 MoE 要开启；EP>1 且普通 TP>1 时配置层也强制要求 |
| `add_bias_linear` | 原生 Grouped 和 Shared 明确不支持；AllToAll 端到端路径也拒绝非空 bias |

### 11.2 易错点

1. **把 Token 行数当成固定值**：`N` 和每个 `N_e` 都由当前路由决定；必须覆盖不均衡与全 rank 零 Token。
2. **混淆三种 padding**：router capacity padding、Sequential 的每专家 16 行 FP8 padding、TE `Fp8Padding` 是不同层次，计数和 unpadding 元数据不可复用。
3. **在 expert 内乘概率**：dispatcher combine 已经加权并对 top-k 分支求和；expert 再乘会导致概率平方。
4. **错误使用普通 TP group**：routed expert 使用 expert TP；只有 shared expert 使用普通 TP/SP。
5. **提前合并 FC2 partial output**：显式 expert 通信模式下，Row Parallel Linear 故意不内部 reduce；dispatcher 必须看到 partial output 才能按既定 AG/RS 时序处理。
6. **删除零 Token matmul**：会让 `GroupedMLP` 参数脱离 autograd 图并出现缺失梯度。
7. **忽略 `.tolist()` 的同步边界**：Sequential 与 TE Grouped 都消费 Python counts；异步 DtoH 是否完成由 dispatcher 时序保证。
8. **误解 checkpoint 兼容性**：统一 sharded key 不代表所有 optimizer state、TE extra state 和不同物理布局都能无条件互换。
9. **复用 shared overlap 实例做交叠 forward**：缓存是实例字段且按阶段清空，状态机不可重入。
10. **把 overlap 当成新的 pipeline 并行**：它只是单层内部两个 CUDA stream 的调度，不改变 PP stage 边界。

### 11.3 诊断顺序

遇到 shape、挂起或数值错误时，按以下顺序缩小范围：

```text
1. 检查 E % P_ep、E_l 和 local_expert_indices
2. 检查 tokens_per_expert.shape == [E_l] 且 sum == N
3. 检查 [N,H] 是否按 expert 连续，零 Token 专家是否保留空段
4. 检查 FC1/FC2 使用 P_etp 而非 P_tp 分片
5. 检查 expert_output 行序未改变、概率只在 combine 乘一次
6. 检查 dispatcher collective split 与逆向顺序
7. overlap 时检查五阶段缓存与 stream wait
8. 最后检查 checkpoint global expert offset 和 replica_id
```

## 12. 贡献与验证指南

### 12.1 修改 routed expert

贡献新 kernel 或修改现有实现时，至少保持以下接口：

```python
forward(
    permuted_local_hidden_states: Tensor[N, H],
    tokens_per_expert: Tensor[E_l],
) -> tuple[Tensor[N, H], Optional[Tensor]]
```

实现检查清单：

- 支持 `N=0`、某些 `N_e=0` 和极端负载倾斜；所有参数都应获得梯度张量。
- 不改变 expert 段顺序，不在类内做 routing probability 加权。
- 使用 expert-TP rank/world size 初始化和标记权重。
- 明确 FC2 返回的是 partial 还是已归约输出；v0.10 dispatcher 期望显式 expert 通信路径的 partial output。
- GLU 时同时检查投影宽度 `2F`、activation 后宽度 `F` 和 checkpoint 两半的 shard 映射。
- 若新增物理布局，提供与逻辑 `experts.linear_fc1/2` 键空间的 build/merge 映射，并分别声明权重和 optimizer state 的兼容范围。

### 12.2 修改 shared expert overlap

- 保持 `pre_forward_comm → FC1+act → FC2 → post_forward_comm → get_output` 顺序。
- 明确每个张量属于主 stream 还是 shared stream；任何跨 stream 读取都需要事件或 `wait_stream` 依赖。
- 保持普通 TP/SP 组，不要改用 expert-TP group。
- 验证 PyTorch 2.2+ 的 backward sequence 调度，也验证旧版路径至少数值正确且只发警告。
- 传入的 `overlapped_comm_output` 是 backward 排序标记，不是 shared expert 数值输入。
- 若要支持并发 forward，必须先把实例缓存改造成按 invocation 隔离的上下文；不能只移除断言。

### 12.3 建议测试矩阵

核心测试入口：

| 关注点 | 测试文件 |
|---|---|
| Sequential 数值、bias、FP8 padding | `tests/unit_tests/transformer/moe/test_sequential_mlp.py` |
| Grouped GEMM 数值/梯度 | `tests/unit_tests/transformer/moe/test_grouped_mlp.py` |
| MoELayer 端到端接口 | `tests/unit_tests/transformer/moe/test_moe_layer.py` |
| shared expert 与 overlap | `tests/unit_tests/transformer/moe/test_shared_experts.py` |
| dispatcher 和不均衡 Token | `tests/unit_tests/transformer/moe/test_token_dispatcher.py`、`test_a2a_token_dispatcher.py` |
| expert checkpoint 转换 | `tests/unit_tests/dist_checkpointing/models/test_moe_experts.py` |

至少覆盖以下维度：

| 维度 | 最小集合 |
|---|---|
| expert 实现 | Sequential、原生 Grouped、TE Grouped（依赖可用时） |
| 并行 | EP=1/多 rank，expert-TP=1/多 rank，`P_etp != P_tp` |
| Token 分布 | 均衡、单专家过载、部分专家 0 Token、整 rank 0 Token |
| activation | GeLU、SwiGLU/GEGLU；fusion 开/关 |
| dtype | BF16/FP16；改动相关时覆盖 FP8 |
| shared expert | 无 gate/有 gate，串行/overlap，SP 开/关 |
| 执行 | forward/backward、`moe_layer_recompute` |
| checkpoint | save/load、改变 EP/expert-TP、Sequential ↔ Grouped 权重加载 |

测试不仅比较输出，还应断言：

- `tokens_per_expert.sum() == expert_output.shape[0]`；
- 每个 expert 参数的 `grad` 存在，零 Token 情况为零而不是 `None`；
- 不同实现使用同一权重时，unpermutation 后数值与梯度一致；
- checkpoint shard 的 global expert index、expert-TP axis 与 expert-DP `replica_id` 正确；
- shared overlap 与非 overlap 路径在容差内一致，且多 micro-batch 不挂起。

## 13. 建议阅读顺序

1. `transformer/moe/moe_layer.py::BaseMoELayer.__init__`：先理解全局专家如何连续分配到 EP rank。
2. `transformer/moe/moe_layer.py::MoELayer.__init__` 与 `forward`：确认实现选择和五段式调用边界。
3. [MoE Token Dispatch](mixture_of_experts_token_dispatch.md) 的公共接口与 AllToAll 数据流：理解 `[N,H]`、`tokens_per_expert` 和 expert-TP AG/RS 从何而来。
4. `transformer/moe/experts.py::SequentialMLP.forward`：用最直观路径建立逐专家分段语义。
5. `GroupedMLP.__init__/forward`：对照权重 view 和 `tokens_per_expert` 阅读两个 `gmm`。
6. `TEGroupedMLP.__init__/forward`：再看 grouped submodule 注入、bias fusion 与 FP8 pad/unpad。
7. 三个 `sharded_state_dict()` 与 `expert_dist_ckpt_decorator`：最后理解执行布局如何归一化为 checkpoint 布局。
8. `transformer/moe/shared_experts.py::SharedExpertMLP.forward`：先读串行语义，再严格按五阶段顺序阅读 overlap API。
9. [Parallel Runtime Configuration](parallel_runtime_configuration.md) 和 [Tensor Parallel Primitives](tensor_parallel_primitives.md)：修改组拓扑或 collective autograd 时再下钻。

## 14. 相关文档

- [Mixture of Experts 总览](mixture_of_experts.md)：MoE 在 Transformer 层中的完整架构、配置与主数据流。
- [Mixture of Experts Routing](mixture_of_experts_routing.md)：`probs`、`routing_map`、top-k、capacity 与辅助损失。
- [Mixture of Experts Token Dispatch](mixture_of_experts_token_dispatch.md)：EP/expert-TP 通信、permutation/unpermutation、split 元数据与 shared overlap 插入点。
- [Parallel Runtime Configuration](parallel_runtime_configuration.md)：EP、expert-TP、TP、DP、PP 组的创建与 rank 语义。
- [Tensor Parallel Primitives](tensor_parallel_primitives.md)：AG/RS、copy/reduce 与 AllToAll 的 forward/backward 对偶。
- [Distributed Data Parallel](distributed_data_parallel.md)：参数 `allreduce` 标记如何影响梯度同步与 bucket 管理。
