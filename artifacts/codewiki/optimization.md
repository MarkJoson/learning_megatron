# 优化与参数更新（Megatron Core v0.10）

`optimization` 是 Megatron Core（MCore）的训练状态更新层：它把模型产生的梯度转换为优化器可消费的 FP32 梯度，统一处理 loss scaling、非有限值检测、全局梯度裁剪、Adam/SGD 更新、分布式参数分片、参数回填，以及 learning-rate/weight-decay 调度。

本文以 **MCore v0.10** 为基线，范围限定在 `megatron/core` 主线；不引用或混入 `legacy` 目录实现。模块的核心入口是 `optimizer.get_megatron_optimizer()` 与 `OptimizerParamScheduler`。

## 1. 设计动机

大模型训练中的“执行一次 `optimizer.step()`”并不是单个本地算子，而是精度、并行和训练时序的交汇点：

1. **低精度计算与高精度更新要解耦**：模型权重可用 FP16/BF16，Adam 状态和 master parameter 通常保留 FP32，避免小更新在低精度权重中消失。
2. **FP16 溢出必须让所有相关 rank 作出同一决定**：任一 rank 发现 Inf/NaN，整个更新都必须跳过，否则模型副本会分叉。
3. **梯度统计必须避免重复计数**：共享参数、tensor-parallel replica 及数据并行分片都影响 global norm 的归约域。
4. **优化器状态不能在每个 DP rank 完整复制**：`DistributedOptimizer` 让每个 rank 只更新连续 buffer 的 (1/D) 分片，再用参数 `all_gather` 恢复下一轮 forward 所需的完整权重。
5. **通信要嵌入流水线时序**：梯度 `reduce_scatter` 可与 backward 重叠，参数 `all_gather` 可与 optimizer step 或下一轮 forward 重叠。
6. **超参数必须按参数组动态更新**：embedding/output、norm/bias、expert 参数和 finetuning head 可能使用不同的 LR、最小 LR 与 weight decay multiplier。

因此，本模块不是 DDP 的替代品：DDP 负责产生连续 `main_grad` buffer 并完成梯度归约；优化模块消费这些 buffer、更新本 rank 拥有的状态，并触发参数同步。连续 buffer 与 collective 的实现见 [分布式数据并行](distributed_data_parallel.md)。

## 2. 系统位置

```mermaid
flowchart LR
    Sched["Pipeline / microbatch schedule"]
    Model["GPT / Transformer / MoE"]
    DDP["DistributedDataParallel<br/>main_grad + buckets"]
    Factory["get_megatron_optimizer()"]
    Opt["MegatronOptimizer hierarchy"]
    DistOpt["DistributedOptimizer"]
    ParamSched["OptimizerParamScheduler"]
    Ckpt["Distributed checkpointing"]
    PS["parallel_state<br/>TP/PP/DP/CP/EP groups"]

    Sched -->|forward/backward| Model
    Model --> DDP
    DDP -->|finish_grad_sync| Opt
    Factory --> Opt
    Factory --> DistOpt
    DDP <-->|RS gradients / AG params| DistOpt
    Opt -->|updated parameters| Model
    DistOpt -->|updated parameter shards| DDP
    ParamSched -->|mutate param_groups| Opt
    Opt <-->|sharded_state_dict| Ckpt
    PS --> Factory
    PS --> DDP
    PS --> Opt
```

相关模块只通过链接引用，不在本文重复其内部实现：

- TP/PP/DP/CP/EP rank 与进程组生成：见 [并行运行时配置](parallel_runtime_configuration.md)；
- DDP 连续 buffer、backward hook、`reduce_scatter` 与参数 `all_gather`：见 [分布式数据并行](distributed_data_parallel.md)；
- Transformer 参数、mixed precision 与 model chunk：见 [Transformer Core](transformer_core.md)；
- expert 参数分组与 Expert-DP 域：见 [混合专家](mixture_of_experts.md)；
- FP8 参数元数据与 cast：见 [Transformer Engine 集成](transformer_engine_integration.md)；
- microbatch 数量变化：见 [Microbatch 调度](microbatch_scheduling.md)；
- optimizer state 的 `ShardedTensor`/`ShardedObject` 表达：见 [分布式检查点](distributed_checkpointing.md)。

## 3. 文件边界、入口符号与子模块

| 文件 | 入口符号 | 责任 |
|---|---|---|
| `optimizer/__init__.py` | `get_megatron_optimizer()` | 按参数属性、dense/expert 域和 overlap 策略构造一个或多个优化器 |
| `optimizer/optimizer_config.py` | `OptimizerConfig` | 聚合算法、精度、loss scale、分布式与诊断配置 |
| `optimizer/grad_scaler.py` | `MegatronGradScaler`、`ConstantGradScaler`、`DynamicGradScaler` | 管理 CUDA 标量 loss scale 及动态增长/回退状态 |
| `optimizer/optimizer.py` | `MegatronOptimizer`、`MixedPrecisionOptimizer`、`FP32Optimizer`、`Float16OptimizerWithFloat16Params`、`ChainedOptimizer` | 定义公共 step 协议、本地精度路径和多优化器组合 |
| `optimizer/distrib_optimizer.py` | `Range`、`DistributedOptimizer` | 将 DDP bucket 切成 DP-local shard，更新并重新聚合参数 |
| `optimizer/clip_grads.py` | `get_grad_norm_fp32()`、`clip_grad_by_total_norm_fp32()`、`count_zeros_fp32()` | 过滤重复参数、归约梯度统计并就地裁剪 |
| `optimizer_param_scheduler.py` | `OptimizerParamScheduler` | 按计数器更新每个 parameter group 的 LR 与 weight decay |

详细实现按职责拆分如下：

| 子模块文档 | 内容 | 建议阅读场景 |
|---|---|---|
| [优化器核心](optimization_optimizer_core.md) | `get_megatron_optimizer()`、`OptimizerConfig`、grad scaler、FP32/FP16/BF16 wrapper、`ChainedOptimizer` 与 checkpoint protocol | 修改参数组、精度路径、overflow/clip 或新增 optimizer wrapper |
| [分布式优化器](optimization_distributed_optimizer.md) | DistOpt 总览、DDP buffer 契约、进程组、collective、更新与 checkpoint 主线 | 理解或修改分布式 optimizer 的整体行为 |
| [分布式优化器分片](optimization_distributed_optimizer_sharding.md) | `Range`、四套坐标、local FP32 parameter/Adam state、FP8 copy 和三种 sharding 表达 | 排查数值、切片、状态保存或跨 TP/PP 恢复问题 |
| [分布式优化器缓冲区与通信](optimization_distributed_optimizer_buffers.md) | 连续 buffer、padding、bucket group、RS/AR/AG、CUDA stream/handle 与 forward/backward overlap | 排查通信 hang、参数可见性或性能问题 |

推荐先读“优化器核心”，再读“分布式优化器”；需要下钻时，按问题类型进入“分片”或“缓冲区与通信”。

`OptimizerParamScheduler` 只有一个实现文件，直接在本文第 10 节说明；跨模块的 DDP 与 checkpointing 机制请使用上面的模块链接。

## 4. 构造架构：从参数到优化器

### 4.1 参数组

`get_megatron_optimizer()` 先调用 `_get_param_groups()`。每个 `requires_grad=True` 参数按四元组分组：

```text
(wd_mult, lr_mult, is_expert_parallel, is_decoupled_lr)
```

- `wd_mult=0`：默认用于 `.bias` 和一维参数（通常是 norm scale），也可由 `no_weight_decay_cond` 覆盖；
- `lr_mult`：由 `scale_lr_cond` 决定，常用于 finetuning head；
- `is_expert_parallel=True`：参数的 `allreduce` 属性为 `False`，后续走 Expert-DP 进程组；
- `is_decoupled_lr=True`：启用 `decoupled_lr` 后，标记为 `is_embedding_or_output_parameter` 的参数采用独立 `max_lr/min_lr`。

`OptimizerParamScheduler` 不重新分类参数，只读取这些 group 字段，并写入实际的 `lr` 与 `weight_decay`。

### 4.2 实现选择

```mermaid
flowchart TD
    Entry["get_megatron_optimizer(config, model_chunks)"]
    Group["构造 parameter groups<br/>dense 与 expert 分开"]
    Algo{"config.optimizer"}
    Adam["Adam / FusedAdam"]
    SGD["SGD"]
    MP{"fp16 或 bf16<br/>或 distributed optimizer?"}
    Dist{"use_distributed_optimizer?"}
    DO["DistributedOptimizer"]
    F16["Float16OptimizerWithFloat16Params"]
    F32["FP32Optimizer"]
    Many{"dense/expert/首 chunk<br/>产生多个 optimizer?"}
    Chain["ChainedOptimizer"]
    One["返回单个 optimizer"]

    Entry --> Group --> Algo
    Algo -->|adam| Adam --> MP
    Algo -->|sgd| SGD --> MP
    MP -->|否| F32 --> Many
    MP -->|是| Dist
    Dist -->|是| DO --> Many
    Dist -->|否| F16 --> Many
    Many -->|是| Chain
    Many -->|否| One
```

关键约束：

- `DistributedOptimizer` 当前因 checkpoint state 约束只支持 Adam；
- `config.fp16=True` 时必须有 grad scaler；
- BF16 可使用 constant scaler，也可在 `loss_scale=None` 时完全不缩放；
- FP32 路径的 loss scale 固定为 CUDA 上的 `[1.0]`；
- dense 参数使用 DP+CP/partial-DP 相关组，expert 参数使用 Expert-DP 及 expert tensor-model-pipeline group；
- 当 `overlap_param_gather_with_optimizer_step=True` 时，第一个 model chunk 被拆成独立优化器，最终由 `ChainedOptimizer` 编排。

## 5. 类关系与职责边界

```mermaid
classDiagram
    class MegatronOptimizer {
        <<abstract>>
        +prepare_grads() bool
        +step_with_ready_grads() bool
        +step()
        +zero_grad()
        +get_loss_scale() Tensor
        +sharded_state_dict()
    }
    class MixedPrecisionOptimizer {
        +grad_scaler
        +found_inf Tensor
        +prepare_grads()
        +step_with_ready_grads()
    }
    class FP32Optimizer
    class Float16OptimizerWithFloat16Params {
        +float16_groups
        +fp32_from_float16_groups
        +fp32_from_fp32_groups
    }
    class DistributedOptimizer {
        +gbuf_ranges
        +shard_fp32_from_float16_groups
        +data_parallel_group
        +step_with_ready_grads()
    }
    class ChainedOptimizer {
        +chained_optimizers
        +state ProxyDict
    }
    class MegatronGradScaler {
        <<abstract>>
        +scale Tensor
        +inv_scale Tensor
        +update(found_inf)
    }
    class ConstantGradScaler
    class DynamicGradScaler
    class OptimizerParamScheduler

    MegatronOptimizer <|-- MixedPrecisionOptimizer
    MegatronOptimizer <|-- FP32Optimizer
    MixedPrecisionOptimizer <|-- Float16OptimizerWithFloat16Params
    MixedPrecisionOptimizer <|-- DistributedOptimizer
    MegatronOptimizer <|-- ChainedOptimizer
    MegatronGradScaler <|-- ConstantGradScaler
    MegatronGradScaler <|-- DynamicGradScaler
    MixedPrecisionOptimizer --> MegatronGradScaler
    OptimizerParamScheduler --> MegatronOptimizer
    ChainedOptimizer o-- MegatronOptimizer
```

`prepare_grads()` 与 `step_with_ready_grads()` 是最重要的扩展缝：前者把 DDP/model gradient 转成可更新的 main gradient 并决定是否溢出；后者只在梯度已经合法且完成裁剪后执行真实更新。自定义 optimizer wrapper 应保持这个二阶段协议。

## 6. 张量表示与形状

设单个参数形状为 (P=(p_0,ldots,p_k))，元素数为 (n=prod_i p_i)，数据并行域大小为 (D)。

| 对象 | dtype / shape | 所有权与用途 |
|---|---|---|
| model parameter | FP16/BF16/FP32/FP8，形状 (P) | forward/backward 直接读取 |
| `param.main_grad` | 通常 FP32 或配置的 grad dtype，逻辑形状 (P)，底层是一维 buffer view | DDP hook 跨 microbatch 累加 |
| 本地 mixed-precision master parameter | FP32，形状 (P) | 非分布式低精度优化器完整复制并更新 |
| DDP bucket | 一维 ([N_{padded}]) | padding 后保证可被 (D) 整除 |
| DistOpt local shard | 一维 ([N_{padded}/D]) 中与参数相交的区间 ([s]) | 当前 DP rank 更新；参数边界不保证与 shard 边界对齐 |
| Adam `exp_avg` / `exp_avg_sq` | FP32，非分布式为 (P)，DistOpt 为 ([s]) | 与 master parameter 同构 |
| loss scale / `found_inf` | CUDA FP32 ([1]) | loss 缩放与跨 rank 溢出判定 |
| gradient norm / zero count accumulator | CUDA FP32 ([1]) | collective 后转为 Python scalar |

`DistributedOptimizer._build_model_gbuf_param_range_map()` 为每个本 rank 拥有的参数片段维护四种坐标：

- `gbuf_world`：整个连续 buffer 中的绝对区间；
- `gbuf_world_in_bucket`：当前 bucket 内的区间，用于把更新后的 shard 写回 `bucket.param_data`；
- `gbuf_local`：当前 rank 的 ([N_{padded}/D]) local shard 坐标；
- `param`：原参数 flatten 后的子区间。

这些区间均为左闭右开 `[start, end)`。一个参数可能横跨两个 DP rank；每个 rank 的 optimizer 只看到自己的扁平片段，而不是完整参数。

```mermaid
flowchart LR
    Full["bucket.grad_data / param_data<br/>[N_padded]"]
    R0["rank 0 shard<br/>[N_padded/D]"]
    R1["rank 1 shard<br/>[N_padded/D]"]
    RD["rank D-1 shard<br/>[N_padded/D]"]
    Param["parameter flatten<br/>[n]"]
    Slice["local param slice<br/>[s]"]
    Main["FP32 main shard<br/>[s]"]
    State["Adam states<br/>2 × [s]"]

    Full --> R0
    Full --> R1
    Full --> RD
    Param --> Slice --> Main --> State
```

## 7. 一次成功更新的数据流

### 7.1 普通 FP32

`FP32Optimizer.prepare_grads()` 将存在的 `param.main_grad` 绑定到 `param.grad`；随后计算/裁剪全局 norm，调用底层 optimizer，并返回 `(success, grad_norm, num_zeros_in_grad)`。此路径不做 loss scaling，`success` 恒为真。

### 7.2 本地 FP16/BF16 master parameter

```mermaid
sequenceDiagram
    participant T as Training loop
    participant D as DDP/main_grad
    participant M as MixedPrecisionOptimizer
    participant S as GradScaler
    participant O as torch optimizer
    participant P as model params

    T->>D: finish_grad_sync()
    T->>M: step()
    M->>M: model/main_grad → FP32 main.grad
    M->>M: unscale + foreach non-finite check
    M->>M: all_reduce(found_inf, MAX)
    M->>S: update(found_inf)
    alt 任一 rank 溢出
        M-->>T: False, None, None
    else 梯度有限
        M->>M: global norm / clip / zero count
        M->>O: optimizer.step()
        O-->>M: 更新 FP32 main params
        M->>P: FP32 main → FP16/BF16 model params
        M-->>T: True, grad_norm, zero_count
    end
```

`torch._amp_foreach_non_finite_check_and_unscale_` 同时完成逆 loss scale 与非有限值检查。检测结果通过 `get_grad_stats_parallel_group()` 上的 `all_reduce(MAX)` 达成一致；因此不能在不同 rank 上独立决定是否跳步。

`DynamicGradScaler` 的状态机：

- 发现 Inf/NaN：`growth_tracker=0`，`hysteresis_tracker-=1`；耗尽 hysteresis 后 scale 乘 `0.5`，且不低于 `min_loss_scale`；
- 无 Inf/NaN：增长计数加一；达到 `loss_scale_window` 后 scale 乘 `2.0`，并重置两个 tracker；
- 只有达到成功窗口时才重置 hysteresis，因此一次有限梯度不会立即“补满”已消耗的 hysteresis。

### 7.3 分布式优化器

DistOpt 的更新对象不是完整参数，而是与 DDP bucket 对齐的 local shard：

```mermaid
flowchart TD
    Bwd["backward 产生 main_grad"]
    RS["DP reduce_scatter<br/>[N] → [N/D]"]
    CopyG["local grad slice → FP32 main.grad [s]"]
    Check["unscale + found_inf MAX all_reduce"]
    Clip["global norm / clip"]
    Adam["Adam 更新 param/exp_avg/exp_avg_sq [s]"]
    Write["main shard → bucket.param_data 对应区间"]
    AG["DP all_gather<br/>[N/D] → [N]"]
    Fwd["完整参数供下一轮 forward"]

    Bwd --> RS --> CopyG --> Check
    Check -->|finite| Clip --> Adam --> Write --> AG --> Fwd
    Check -->|overflow| Skip["跳过更新与参数 AG"]
```

普通低精度 optimizer 在更新后将完整 FP32 master parameter copy 回模型；DistOpt 则先把本 rank 的 FP32 shard 写进 `bucket.param_data` 的对应片段，再由 DDP 参数同步恢复完整 buffer。

## 8. 进程组与通信原语

| 数据/目的 | 进程组 | collective | 形状语义 |
|---|---|---|---|
| 非 DistOpt 梯度同步 | dense DP 或 Expert-DP group | `all_reduce(SUM/AVG)` | ([N]
ightarrow[N]) |
| DistOpt 梯度同步 | intra partial-DP/DP group | `reduce_scatter(SUM/AVG)` | ([N]
ightarrow[N/D]) |
| 多 DistOpt instance 补充归约 | inter partial-DP group | `all_reduce` | local shard ([N/D]) |
| DistOpt 参数同步 | intra partial-DP/DP group | `all_gather` | ([N/D]
ightarrow[N]) |
| Inf/NaN 一致性 | `get_grad_stats_parallel_group()` | `all_reduce(MAX)` | 标量 ([1]) |
| L2 norm / zero count | 普通 optimizer 为 model-parallel group；DistOpt 为默认 world group | `all_reduce(SUM)` | 标量 ([1]) |
| FP8 `amax_history` | DistOpt data-parallel group | `all_reduce(MAX)` | 打包后的 ([n_{fp8}]) |
| 旧式 DP-zero checkpoint 保存/加载 | Gloo data-parallel group | CPU `gather/scatter` | 每 bucket 的 FP32 contiguous shard |

注意：

- `DistributedOptimizer.get_grad_stats_parallel_group()` 返回 `None`，在 PyTorch collective 中表示默认 world group；因为每个 DP rank 只持有不重叠 shard，global norm 必须覆盖整个 world。
- 普通 optimizer 先过滤 shared parameter 和 tensor-parallel duplicate，再在 model-parallel group 上归约，避免重复计数。
- `data_parallel_group_gloo` 只用于 CPU checkpoint gather/scatter；训练关键路径的 RS/AG 使用设备通信组。
- dense 与 expert optimizer 可能处于不同进程组，`ChainedOptimizer` 先分别计算 norm，再用平方和开根得到统一裁剪范数。

## 9. 流水线与 microbatch 时序

优化器不直接调度 1F1B，但依赖流水线在正确时点关闭梯度累加并完成通信。

```mermaid
sequenceDiagram
    participant PP as Pipeline schedule
    participant DDP as DDP bucket groups
    participant O as Optimizer
    participant AG as Param all-gather
    participant NF as Next forward

    loop 前 N-1 个 microbatch
        PP->>DDP: no_sync / 本地累加 main_grad
    end
    PP->>DDP: 最后一个 microbatch backward
    DDP->>DDP: bucket ready → async RS/AR
    PP->>DDP: finish_grad_sync()
    PP->>O: step()
    alt overlap_param_gather = false
        O->>AG: 同步 all_gather 全部参数
        AG-->>PP: 参数完整
    else overlap_param_gather = true
        O-->>PP: shard 更新完成
        PP->>AG: zero_grad/forward pre-hook 按 bucket 派发或等待
        AG-->>NF: 当前模块参数就绪
    end
```

当 `overlap_param_gather_with_optimizer_step=True` 时，`get_megatron_optimizer()` 把首个 model chunk 拆为独立 optimizer。此后 `ChainedOptimizer.step_with_ready_grads()`：

1. 先更新第一个 optimizer；
2. 立即对其唯一 model chunk 调用 `start_param_sync(force_dispatch=True)`；
3. 在首 chunk 参数 AG 进行时，继续更新链中其余 optimizer。

这是一种 optimizer-compute 与 param-communication 重叠，不等同于 DDP 的 backward/gradient overlap。若启用该选项，第一个 optimizer 必须只对应一个 model chunk。

scheduler 与 microbatch 数量没有内建耦合：`OptimizerParamScheduler.step(increment)` 只累加调用者传入的计数。训练循环应在 optimizer 更新成功后推进它；FP16 overflow 跳步时不应推进，否则参数未更新而 LR 时间轴前进。

## 10. Learning rate 与 weight decay 调度

`OptimizerParamScheduler` 在构造时执行 `step(0)`，立即把初始 LR/WD 写入所有 parameter groups。

### 10.1 LR 分段

设当前计数为 (t)：

1. **warmup**：当 (0le tle T_w) 时，从 `init_lr` 线性升到 group 的 `max_lr`；
2. **constant**：始终保持 `max_lr`；
3. **linear/cosine**：在 warmup 后到 `lr_decay_steps` 之间衰减至 `min_lr`；
4. **inverse-square-root**：按 (  ext{max_lr}sqrt{T_w/t}) 衰减，并以 `min_lr` 截断；
5. **WSD**：前段保持 `max_lr`，最后 `wsd_decay_steps` 用 linear/cosine/exponential 系数衰减；
6. 超过 `lr_decay_steps` 后固定为 `min_lr`。

每组最终值为：

```text
param_group["lr"] = scheduled_lr * param_group.get("lr_mult", 1.0)
```

group 自带的 `max_lr/min_lr` 优先于 scheduler 全局值，这正是 `decoupled_lr` 的落点。

### 10.2 Weight decay

WD 在 `start_wd` 到 `end_wd` 间按 constant、linear 或 cosine 增长，超过 `wd_incr_steps` 后保持 `end_wd`：

```text
param_group["weight_decay"] = scheduled_wd * param_group.get("wd_mult", 1.0)
```

因此 norm/bias 的 `wd_mult=0` 始终不会被 weight decay，即使全局 WD 在增长。

### 10.3 恢复策略

`load_state_dict()` 支持三种语义：

- `override_opt_param_scheduler=True`：保留当前运行配置，忽略 checkpoint 对应值；
- `use_checkpoint_opt_param_scheduler=True`：采用 checkpoint 值；
- 两者都为假：要求当前配置与 checkpoint 完全一致，否则 assertion。

它还兼容 `start_lr`、`warmup_iter`、`end_iter`、`num_iters` 等旧 key。需要注意，v0.10 的 scheduler `state_dict()` 未保存 WSD 专用的 `wsd_decay_steps` 和 `lr_wsd_decay_style`；跨配置恢复 WSD 时应由上层配置明确提供并测试时间轴。

## 11. Checkpoint 与参数重载

### 11.1 非分布式 optimizer

- `FP32Optimizer`：直接把底层 optimizer state 映射成 sharded optimizer tensor；
- `Float16OptimizerWithFloat16Params`：除 Adam/SGD state 外，还保存 `fp32_from_fp16_params`；
- 每参数 `step` 被抽取成共享的 `common_step`；MCore 不支持同一 optimizer 内不同参数拥有不同 step；
- 只加载 model、不加载 optimizer 后，低精度路径必须调用 `reload_model_params()`，将新模型权重刷新到 FP32 master parameter。

### 11.2 DistributedOptimizer

DistOpt 将“非参数元数据”和“参数相关状态”分开：

- `state_dict()`：保存 parameter group 超参数和 grad scaler，不放 `param/exp_avg/exp_avg_sq`；
- `sharded_state_dict()`：增加参数状态，默认使用 `fully_sharded_model_space`；
- `fully_sharded_model_space`：把本地 optimizer shard 复用模型 `ShardedTensor`/`ShardedTensorFactory` 的 TP/PP metadata，可在改变 TP/PP 时重分片；
- `fully_sharded_bucket_space`：直接按内部 bucket 表达，已弃用；
- `dp_zero_gather_scatter`：在 DP rank 0 聚合 CPU world buffer，简单但有额外通信与内存峰值。

主线实现保留旧 checkpoint 格式的加载/转换入口，但这属于兼容逻辑，不代表应采用 `legacy` 训练实现。新代码应优先生成 `fully_sharded_model_space`。

## 12. 易错点

1. **先同步梯度，再 step**：在 overlap 模式下仍必须保证 `finish_grad_sync()` 在 optimizer 消费 bucket 前完成。
2. **overflow 必须全局一致**：不要绕过 `prepare_grads()` 直接调用底层 `torch.optim.Optimizer.step()`。
3. **不要混淆 `param.grad` 与 `param.main_grad`**：DDP 长期累加目标是连续 `main_grad`；wrapper 在 step 前才建立底层 optimizer 需要的 `.grad`。
4. **DistOpt shard 会切开参数**：checkpoint、统计或自定义 state 不能假设一个参数完全归某个 DP rank。
5. **FP16 和 BF16 的 scaler 规则不同**：FP16 无静态 scale 时使用动态 scaler；BF16 无 scale 时允许 `grad_scaler=None`。
6. **裁剪对象是 FP32 main gradient**：扩展算法若产生低精度 optimizer gradient，会违反 `clip_grad_by_total_norm_fp32()` 的 dtype 假设。
7. **共享/TP replica 不能重复计数**：自定义 norm 实现应复用 `get_main_grads_for_grad_norm()` 的过滤规则。
8. **dense 与 expert 的通信域不同**：给 expert 参数错误设置 `allreduce` 会造成错误归约或多份 optimizer state。
9. **scheduler 的 increment 单位由调用者定义**：恢复 checkpoint 和 ramp-up batch size 时必须保持同一计数语义。
10. **`ChainedOptimizer.get_loss_scale()` 取第一个子优化器**：链内 optimizer 必须共享同一 `OptimizerConfig` 和 loss-scale 语义。
11. **外部修改模型参数后要 reload**：例如只恢复 model checkpoint 或手工替换权重，否则 FP32 master shard 仍是旧值。
12. **FP8 参数同步还有 metadata 更新**：DistOpt step 后不仅 cast shard，还会更新 `scale_inv`、归约 `amax_history` 并清 transpose cache。

## 13. 贡献与扩展指南

### 新增 optimizer 算法

- 在构造工厂中创建底层 optimizer，并提供惰性 `init_state_fn`；
- 若要支持 DistOpt，state tensor 必须能与 parameter shard 同形映射，并补齐 sharded checkpoint 转换；
- 不要改变 `step()` 的三元返回约定；
- 保持 overflow 时不修改参数、不推进 optimizer state；
- 测试 FP32、FP16 dynamic scale、BF16 no-scale 及 checkpoint round trip。

### 新增 parameter-group 策略

- 优先增加显式 parameter attribute 或传入 predicate，不要根据脆弱的完整模块路径硬编码；
- 同时验证 `wd_mult`、`lr_mult`、`is_expert_parallel` 与 decoupled LR 的笛卡尔组合；
- 确保 dense/expert 分组后没有参数丢失或重复。

### 修改 DistOpt buffer 映射

必须验证以下不变量：

```text
bucket.numel % dp_world_size == 0
local shard size == bucket.numel / dp_world_size
Range.size == 对应 tensor.numel()
所有参数片段与 padding 完整覆盖 checkpoint global shape
```

并覆盖参数跨 shard 边界、多 bucket、多 model chunk、FP8/non-FP8 分 buffer，以及改变 TP/PP 后加载 checkpoint 的场景。

### 建议测试矩阵

| 维度 | 最小覆盖 |
|---|---|
| precision | FP32、FP16 dynamic/static scale、BF16 no-scale |
| optimizer | Adam、SGD（非 DistOpt）、Adam DistOpt |
| parallel | 单 rank、TP+DP、PP+DP、CP、MoE Expert-DP |
| overlap | grad reduce on/off、param gather on/off、optimizer-step overlap |
| checkpoint | 普通 sharded、fully-sharded model space、只加载 model 后 reload |
| failure | 单 rank 注入 Inf/NaN、空梯度、shared parameter、跨 shard 参数 |

## 14. 建议阅读顺序

1. `OptimizerConfig`：建立开关到运行路径的映射；
2. `optimizer/__init__.py::_get_param_groups()` 与 `get_megatron_optimizer()`：理解参数组、进程组和实现选择；
3. `MegatronOptimizer`：掌握公共协议与梯度统计；
4. `FP32Optimizer.step()`：先读最短的更新路径；
5. `MixedPrecisionOptimizer.prepare_grads()` 与 `Float16OptimizerWithFloat16Params`：理解 loss scaling 和 FP32 master parameter；
6. `DynamicGradScaler.update()`：补上 overflow 状态机；
7. [分布式数据并行](distributed_data_parallel.md) 的 buffer 与 RS/AG 路径；
8. `DistributedOptimizer.__init__()` 的 range map，再读 `_copy_model_grads_to_main_grads()`、`step_with_ready_grads()`；
9. DistOpt 的 `sharded_state_dict()` 与三种参数状态表示；
10. `ChainedOptimizer` 与 `OptimizerParamScheduler`：最后理解多优化器编排和训练时间轴。
