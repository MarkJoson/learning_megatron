# 分布式优化器（Megatron Core v0.10）

`optimization_distributed_optimizer` 是 Megatron Core（MCore）中连接 DDP 连续缓冲区与本地 optimizer update 的分片执行层。它让每个数据并行 rank 只保存并更新 bucket 的一个连续 shard，从而按数据并行规模分摊 FP32 main parameter 和 Adam state；更新后再用参数 `all_gather` 恢复下一轮 forward 所需的完整模型权重。

本文先解释为什么需要这种设计，再说明组件关系、数据流、进程组和流水线时序。范围严格限定为 **MCore v0.10 的 `megatron/core` 主线**，不混入 `legacy` 目录实现。

## 1. 目的与设计动机

普通 mixed-precision 数据并行在每个 DP rank 上保存完整低精度模型、完整 FP32 master parameter，以及 Adam 的 `exp_avg`/`exp_avg_sq`。随着模型变大，optimizer 相关状态通常比模型权重本身占用更多显存，而且在 DP replica 之间完全重复。

DistOpt 的基本选择是：

```text
gradient:  all-reduce 完整 [B]       -> reduce-scatter 得到本地 [B/D]
update:    每个 rank 更新完整参数     -> 每个 rank 只更新相交的 local shard
parameter: 本地已有完整更新后参数     -> all-gather [B/D] 重建完整 [B]
```

其中 `B` 是 padding 后的一维 bucket 长度，`D` 是实际分片进程组大小。这样 FP32 main parameter 和 Adam state 的主要存储从每 rank 约 `12P` bytes 降至约 `12P/D` bytes（`P` 为参数元素数；不计模型副本、gradient、padding 与通信 workspace）。

真正困难的部分不是 Adam 公式，而是四个系统约束：

1. **分片边界按 bucket，不按参数**：一个大参数可能横跨多个 DP shard；
2. **模型需要完整权重，optimizer 只拥有局部权重**：本地更新必须先写回连续 `param_data`，再 AG；
3. **通信嵌入训练时序**：gradient RS 要与 backward 重叠，parameter AG 要与 optimizer compute 或下一轮 forward 重叠；
4. **checkpoint 要能重分片**：内部 bucket 布局不能成为永久存储格式的唯一坐标系。

因此，本模块的核心抽象是“**连续 bucket 区间的所有权与生命周期**”，而不是“某个完整参数属于哪个 rank”。

## 2. 在系统中的位置

```mermaid
flowchart LR
    S["Pipeline / microbatch schedule"]
    M["GPT / Transformer / MoE"]
    DDP["DistributedDataParallel"]
    Buf["param_data + grad_data<br/>buckets / bucket groups"]
    Factory["get_megatron_optimizer()"]
    DistOpt["DistributedOptimizer"]
    Adam["Adam on local FP32 shards"]
    PS["parallel_state process groups"]
    Ckpt["Distributed checkpointing"]

    S -->|forward / backward| M
    M --> DDP
    DDP --> Buf
    Factory --> DistOpt
    Buf -->|RS 后 local gradient slice| DistOpt
    DistOpt --> Adam
    Adam -->|更新后的 local parameter slice| Buf
    Buf -->|AG 后完整 parameter views| M
    PS --> DDP
    PS --> DistOpt
    DistOpt <-->|sharded_state_dict| Ckpt
```

职责边界如下：

- `DistributedDataParallel` 分配连续 buffer、安装 backward/forward hook，并真正发起 gradient collective 与 parameter collective；
- `DistributedOptimizer` 解释当前 rank 拥有的 bucket 区间，建立 FP32 local main parameter/state，执行更新并写回 AG 输入；
- `MixedPrecisionOptimizer` 提供 grad copy、unscale、Inf/NaN 一致性、clip/count 和 step 骨架；
- `parallel_state` 提供 dense DP、Expert-DP、partial-DP instance 等进程组；
- distributed checkpointing 把 local optimizer shard 表达为可保存和可重分片的 metadata。

相邻模块的完整说明请直接阅读：

- [优化模块总览](optimization.md)：optimizer factory、参数组、grad scaler、scheduler 与 wrapper 全景；
- [优化器核心](optimization_optimizer_core.md)：`MegatronOptimizer`/`MixedPrecisionOptimizer` 协议；
- [分布式数据并行](distributed_data_parallel.md)：DDP wrapper、hook、buffer 与 collective 基础；
- [并行运行时配置](parallel_runtime_configuration.md)：TP/PP/DP/CP/EP rank 与 process group；
- [Transformer Engine 集成](transformer_engine_integration.md)：FP8 参数表示和 cast；
- [分布式检查点映射与校验](distributed_checkpointing_mapping_and_validation.md)：`ShardedTensor`/`ShardedObject` metadata；
- [分布式检查点策略与 Torch 后端](distributed_checkpointing_strategy_and_torch_backend.md)：保存/加载策略。

## 3. 文件边界与入口符号

| 文件 | 入口符号 | 在本模块中的责任 |
|---|---|---|
| `optimizer/__init__.py` | `get_megatron_optimizer()` | 官方构造入口；拆分 dense/expert 及首 model chunk，传入 buffers/process groups |
| 同上 | `_get_megatron_optimizer_based_on_param_groups()` | 构造 Adam、grad scaler，并按 `use_distributed_optimizer` 选择 wrapper |
| `optimizer/optimizer_config.py` | `OptimizerConfig` | 打开 DistOpt、选择精度/loss scale，并配置首 bucket AG 与 optimizer step overlap |
| `optimizer/optimizer.py` | `MixedPrecisionOptimizer` | `prepare_grads()` 与 `step_with_ready_grads()` 二阶段更新协议 |
| `optimizer/distrib_optimizer.py` | `Range` | 表示半开区间 `[start, end)` 并在坐标系间平移 |
| 同上 | `DistributedOptimizer` | range map、local FP32 shard、copy 路径、FP8 metadata 与 sharded checkpoint |
| `distributed/param_and_grad_buffer.py` | `_ParamAndGradBuffer` | 连续 parameter/gradient storage、padding、bucket 与 parameter view |
| 同上 | `_ParamAndGradBucketGroup` | ready 状态、RS/AR/AG、异步 handle 与链式预取 |
| 同上 | `partition_buckets()` | 普通 dtype/FP8 场景的通信 bucket grouping |

调用关系的主干：

```mermaid
flowchart TD
    Entry["get_megatron_optimizer(config, model_chunks)"]
    Collect["_get_param_groups_and_buffers()"]
    Build["_get_megatron_optimizer_based_on_param_groups()"]
    DO["DistributedOptimizer.__init__()"]
    Ranges["build gbuf range maps"]
    Groups["project optimizer groups to local shards"]
    Main["allocate/view FP32 main shards"]

    Entry --> Collect --> Build
    Build -->|use_distributed_optimizer| DO
    DO --> Ranges --> Groups --> Main
```

不要绕过 `get_megatron_optimizer()` 直接实例化 `DistributedOptimizer`。工厂还负责选择 dense/Expert-DP group、Gloo checkpoint group、grad scaler、`distributed_optimizer_instance_id`，以及需要时返回 `ChainedOptimizer`。

## 4. 子模块导航

本模块按运行时职责拆成两份详细文档：

| 子模块文档 | 高层功能 | 建议何时阅读 |
|---|---|---|
| [分布式优化器分片](optimization_distributed_optimizer_sharding.md) | 解释 `Range`、四套坐标、local FP32 main parameter、Adam state、mixed-precision/FP8 copy 路径，以及三种 checkpoint sharding 表达 | 修改 `DistributedOptimizer`、optimizer state、参数映射或 checkpoint 时 |
| [分布式优化器缓冲区与通信编排](optimization_distributed_optimizer_buffers.md) | 解释 `_ParamAndGradBuffer`、bucket padding/grouping、backward ready 状态、RS/AR/AG、CUDA stream/handle，以及 microbatch/PP/forward overlap 时序 | 修改 DDP buffer、collective、bucket 策略或 overlap 时 |

两者共享同一契约：buffer 文档定义 `[B]` 如何变为当前 rank 的 `[L=B/D]`，分片文档定义 `[L]` 与每个参数 `[s]` 的相交关系。排查数值问题时先读分片文档，排查 hang 或性能问题时先读缓冲通信文档。

## 5. 核心对象与所有权

| 对象 | 典型 dtype / shape | 完整性与 owner |
|---|---|---|
| model parameter `param` | FP16/BF16/FP32/FP8，原始形状 `S_i` | forward 前逻辑完整；通常是 `param_data` 的 view |
| `param.main_grad` | 配置的 grad dtype，形状 `S_i` | `grad_data` 的 view；跨 microbatch 累加 |
| `bucket.grad_data` | 一维 `[B]` | RS 输入；RS 后仅当前 rank 的 `[L=B/D]` 区间有最终归约值 |
| `bucket.param_data` | 一维 `[B]` | AG 输出；仅 DistOpt 分配 |
| model local shard | 一维 `[s]` | 参数 flatten 区间与本 rank bucket shard 的交集 |
| FP32 main shard | FP32 `[s]` | 底层 Adam parameter；当前 rank 独占更新 |
| `exp_avg` / `exp_avg_sq` | FP32 `[s]` | 与 main shard 同形、同 owner |
| loss scale / `found_inf` | CUDA FP32 `[1]` | mixed-precision 溢出判定 |

定义：

```text
B = padded bucket numel
D = intra DistOpt process-group size
L = B / D
n = 一个参数的 numel
s = 该参数与当前 rank 所有 bucket 区间的交集长度，0 <= s <= n
```

`s` 不一定等于 `n`，也不一定等于 `L`。一个 rank 的 `[L]` 可包含多个参数片段；一个参数也可能由多个 rank 分别更新不重叠的 `[s]`。

## 6. 四套分片坐标

`DistributedOptimizer._build_model_gbuf_param_range_map()` 为当前 rank 拥有的每个参数片段保存四个等长 `Range`：

| key | 坐标系 | 主要用途 |
|---|---|---|
| `gbuf_world` | 整个 `_ParamAndGradBuffer` | 全局 buffer 定位 |
| `gbuf_world_in_bucket` | 当前 bucket 起点 | 把 main shard 写回 `bucket.param_data` |
| `gbuf_local` | 当前 rank 的 `[L]` 起点 | contiguous checkpoint state copy |
| `param` | 原参数 flatten 起点 | 从 `param`/`main_grad` 取得本地 slice |

```mermaid
flowchart TB
    Full["完整 buffer 坐标"]
    Bucket["bucket 坐标 [0,B)"]
    Local["rank-local 坐标 [0,L)"]
    Param["parameter 坐标 [0,n)"]
    Slice["同一物理交集，长度 s"]

    Slice --> Full
    Full -->|减 bucket.offset| Bucket
    Full -->|减 rank shard start| Local
    Full -->|减 parameter start| Param
```

四者必须长度相同，并全部遵循 Python slice 的左闭右开语义。详细公式、跨 rank 数值示例和构造不变量放在分片子文档中，主文档不重复展开。

## 7. 一次成功更新的数据流

```mermaid
flowchart TD
    Bwd["backward 累加 param.main_grad"]
    Ready["最后 microbatch: bucket ready"]
    RS["reduce-scatter [B] -> [L]"]
    Inter["可选 inter-instance all-reduce [L]"]
    Copy["参数 local slice -> FP32 main.grad [s]"]
    Check["unscale + found_inf all-reduce(MAX)"]
    Stats["global norm / clip / zero count"]
    Adam["Adam 更新 param + moments [s]"]
    Write["main shard -> param_data local interval"]
    FP8["可选 FP8 scale_inv / amax 更新"]
    AG["all-gather [L] -> [B]"]
    Fwd["下一轮 forward 读取完整参数"]

    Bwd --> Ready --> RS --> Inter --> Copy --> Check
    Check -->|finite| Stats --> Adam --> Write --> FP8 --> AG --> Fwd
    Check -->|Inf/NaN| Skip["所有相关 rank 一致跳过更新"]
```

步骤含义：

1. DDP hook 把每个 microbatch 的 gradient 累加到持久 `main_grad` view；
2. 最后一个 microbatch 的某 bucket group 全部参数 ready 后，发起 RS；
3. `finish_grad_sync()` 保证 optimizer 读取 local gradient 前通信完成；
4. `prepare_grads()` 把参数形状的 local slice 转为 FP32 main-shard `.grad`；
5. 有 grad scaler 时，在 shard 上 unscale，并用 `all_reduce(MAX)` 统一 overflow 决策；
6. 有限 gradient 才进行 norm/clip/count 和 Adam step；
7. 更新后的 FP32 shard cast/copy 到 `bucket.param_data` 的本地区间；
8. AG 将所有本地区间拼回完整 bucket，参数 view 随之恢复完整。

## 8. 进程组与通信原语

| 数据/目的 | process group | collective | shape 语义 |
|---|---|---|---|
| DistOpt gradient shard | intra distributed-optimizer instance group | `reduce_scatter_tensor(SUM/AVG)` | 每 rank 输入 `[B]`，得到 `[L]` |
| 多 DistOpt instances 补充归约 | inter partial-DP instance group | `all_reduce(SUM/AVG)` | `[L] -> [L]` |
| 更新后 parameter 重组 | intra distributed-optimizer instance group | `all_gather_into_tensor` | `[L] -> [B]` |
| Inf/NaN 一致性 | `get_grad_stats_parallel_group()`；DistOpt 返回 `None` 即默认 world group | `all_reduce(MAX)` | `[1] -> [1]` |
| gradient norm / zero count | DistOpt 的默认 world group | `all_reduce(SUM)` | scalar statistic |
| FP8 `amax_history` | optimizer 的 data-parallel group | `all_reduce(MAX)` | 打包 `[n_fp8]` |
| DP-zero 兼容 checkpoint | Gloo data-parallel group | CPU `gather` / `scatter` | bucket-local FP32 state |

必须区分“逻辑 data parallel size”和“本次 shard collective 的 group size”。启用多个 distributed-optimizer instances 时，`D` 是 intra instance size；完整 gradient 语义由 intra RS 后的 inter AR 补齐。

dense 与 expert 参数分别使用普通 DP/CP 域和 Expert-DP 域。不要把一个 optimizer 实例的 group 推导结果复用于另一个实例。

## 9. microbatch、pipeline 与 overlap 时序

### 9.1 gradient overlap

```mermaid
sequenceDiagram
    participant P as Pipeline schedule
    participant H as DDP autograd hooks
    participant BG as Bucket groups
    participant O as DistributedOptimizer

    loop 前 M-1 个 microbatch
        P->>H: backward under no_sync
        H->>H: 只累加 main_grad
    end
    P->>H: 最后一个 microbatch backward
    H->>BG: register_grad_ready(param)
    BG->>BG: bucket ready -> async RS/AR
    P->>BG: finish_grad_sync()
    BG-->>P: local gradients ready
    P->>O: step()
```

`overlap_grad_reduce=False` 时，`finish_grad_sync()` 才同步发起 collective；`overlap_grad_reduce=True` 时，ready hook 尽早派发。前 `M-1` 个 microbatch 不能注册 ready，否则会归约不完整 accumulation。

DDP 通常只在 physical PP rank 0 保留细 bucket；其他 stage 或 `disable_bucketing=True` 的 model chunk 使用单大 bucket。collective 仍然存在，只是失去细粒度重叠。

### 9.2 parameter overlap

非 overlap 路径在 `DistributedOptimizer.step_with_ready_grads()` 后同步调用每个 model chunk 的 `start_param_sync()`，全部参数完整后才返回训练循环。

overlap 路径把 AG 延后并流水化：首 bucket 在 `zero_grad`、显式 dispatch 或首 optimizer 完成后启动；forward pre-hook 等待当前 bucket，随后派发下一 bucket。其可见性规则是：

```text
某模块开始 forward
  => 该模块所在 bucket 的 finish_param_sync() 已完成
  => bucket.param_data 对应区间已经包含所有 intra-group rank 的新 shard
```

`overlap_param_gather_with_optimizer_step=True` 还会让工厂拆出首 model chunk。`ChainedOptimizer` 更新第一个 optimizer 后立即 `force_dispatch` 参数 AG，使其与后续 optimizer 的本地计算重叠。若改变 optimizer 顺序或 model chunk 顺序，必须同步调整派发链。

## 10. 配置职责

### 10.1 `OptimizerConfig`

| 字段 | 影响 |
|---|---|
| `use_distributed_optimizer` | 选择 `DistributedOptimizer`，要求 DDP 提供 `param_data` 和可分片 bucket |
| `fp16` / `bf16` / `params_dtype` | 决定模型/main parameter dtype 路径 |
| `loss_scale` / dynamic-scale 字段 | 决定 scaler 与 overflow 跳步行为 |
| `clip_grad` / `log_num_zeros_in_grad` | local shard 上统计、默认 world group 归约 |
| `overlap_param_gather_with_optimizer_step` | 拆首 model chunk，并在 chained optimizer step 中提前 AG |
| Adam fields | 底层 local-shard Adam 超参数；MCore v0.10 DistOpt 当前只支持 Adam |

### 10.2 DDP 配置

`overlap_grad_reduce`、`overlap_param_gather`、`bucket_size`、`grad_reduce_in_fp32`、`average_in_collective`、`num_distributed_optimizer_instances` 和 NaN 检查属于 DDP 配置。optimizer config 决定“是否分片优化”，DDP config 决定“buffer 如何通信与重叠”。

常见组合：

| 配置 | gradient | parameter | 主要目的 |
|---|---|---|---|
| DistOpt on，两个 overlap off | 同步 RS | step 后同步 AG | 最易调试的基线 |
| gradient overlap on | backward ready 后异步 RS | 同步 AG | 隐藏梯度通信 |
| parameter overlap on | 任选 | forward pre-hook 流水 AG | 隐藏参数通信 |
| optimizer-step overlap on | 任选 | 首 optimizer 后提前首 chunk AG | 隐藏 AG 与其余 optimizer compute |
| 多 DistOpt instances | intra RS + inter AR | intra AG | partial-DP 域下保持完整 gradient 语义 |

## 11. checkpoint 集成

`DistributedOptimizer.state_dict()` 只保存不依赖 DP rank 的 optimizer param-group metadata 与 grad-scaler state；FP32 main shard 和 Adam moments 通过 parameter-state 路径保存。

`sharded_state_dict(..., sharding_type=...)` 支持：

- `fully_sharded_model_space`：默认/推荐；把 `fp32_param`、`exp_avg`、`exp_avg_sq` 关联到模型 `ShardedTensor`/factory metadata，并设置 `flattened_range`；支持改变 TP/PP 后重分片；
- `fully_sharded_bucket_space`：按内部 bucket 保存，无 gather/copy，但在 v0.10 主线中已标记弃用；
- `dp_zero_gather_scatter`：在 DP rank 0 用 Gloo gather/scatter 连续 CPU state，便于兼容旧式保存格式，但存在 rank 0 内存与通信瓶颈。

checkpoint 的关键不变量是每个 optimizer tensor 与 local main shard 同形。为 optimizer 增加 per-parameter state 字段时，必须同时更新保存、加载、初始化和三种 sharding path；只改 `state_dict()` 不足以保证分布式恢复。

## 12. 易错点

1. **把 shard 当完整参数**：optimizer state 的 shape 是 `[s]`，不是原始 `S_i`；
2. **按参数边界切 DP ownership**：正确边界来自 padded bucket 的等分；
3. **step 前未等待 RS**：optimizer 会读取仍在通信中或未完整归约的 local gradient；
4. **forward 前未等待 AG**：模型可能读取新旧 shard 混合的 `param_data`；
5. **进程组混用**：dense、expert、intra instance、inter instance 与 Gloo checkpoint group 含义不同；
6. **重复平均 gradient**：`AVG` collective 与 `gradient_scaling_factor` 不能重复除以 world size；
7. **只清 `.grad` 不清 `grad_data`**：DDP 连续 buffer 会保留上一迭代 accumulation；
8. **遗漏 TP/shared metadata**：新建 shard view/clone 后必须复制 tensor-parallel 与共享属性；
9. **FP8 逻辑 dtype 等同 storage dtype**：FP8 parameter buffer 实际为 `uint8`；
10. **把 bucket-space checkpoint 当稳定模型坐标**：改变 bucket 拓扑后优先使用 model-space metadata；
11. **启用 DistOpt + SGD**：`OptimizerConfig` 虽允许 SGD，MCore v0.10 的 `DistributedOptimizer` 构造器因 checkpoint 要求只接受 Adam；
12. **随意改变 model chunk 顺序**：会破坏 optimizer-step/forward AG 链的对应关系。

## 13. 贡献与修改指南

| 修改区域 | 必须联动检查 |
|---|---|
| buffer padding / bucket boundary | RS/AG 可整除性、range map、checkpoint numel、shared embedding |
| 新 dtype 或 FP8 storage | DDP dtype grouping、parameter view、copy-back cast、checkpoint split |
| optimizer state 字段 | state 初始化、local shape、三种 checkpoint sharding/loading |
| gradient overlap | ready 集合、microbatch `no_sync`、handle/stream wait |
| parameter overlap | 首 bucket dispatch、forward pre-hook、next-group 链、model chunk 顺序 |
| partial-DP groups | intra RS/AG、inter AR、group-local rank 与 instance id |
| parameter-group 排序 | model-to-gbuf map、group/order/state order、checkpoint 恢复 |

建议至少覆盖以下测试矩阵：DP size 1/多 rank，TP/PP 变化，virtual pipeline，dense + MoE expert，FP16/BF16/FP32/FP8，gradient/parameter overlap 四种组合，单/多 DistOpt instances，以及 save/load 前后参数与 Adam moments 校验。

性能验证除 step time 外，还应记录 bucket 数与大小、RS/AR/AG 发起顺序、计算/通信 stream overlap、padding 比例和峰值显存。只观察最终 loss 无法发现 overlap 被意外串行化。

## 14. 建议阅读顺序

1. `optimizer/__init__.py::get_megatron_optimizer()`：先看 wrapper、process group 与 model chunk 如何进入模块；
2. `_ParamAndGradBuffer.__init__()`：理解 dtype 分组后的连续 storage、reverse order、padding 和 parameter view；
3. `_ParamAndGradBucketGroup.start_grad_sync()/finish_grad_sync()`：连接 backward 与 RS/AR；
4. `DistributedOptimizer.__init__()` 的 `_build_*range*`：理解 bucket ownership 如何投影到参数 slice；
5. `MixedPrecisionOptimizer.step()` 与 `DistributedOptimizer._copy_*`：跟踪 local gradient、Adam state 与参数回写；
6. `_ParamAndGradBucketGroup.start_param_sync()/finish_param_sync()`：连接 optimizer step 与下一次 forward；
7. `DistributedOptimizer.sharded_state_dict()`：最后理解运行时 shard 如何转换为持久化表达。

完成此顺序后，再按修改目标进入本页的两个细分文档或相邻模块文档，能避免在 DDP、optimizer 和 checkpoint 三套坐标之间来回跳读。
