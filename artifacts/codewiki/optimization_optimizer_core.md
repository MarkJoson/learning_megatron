# 优化器核心（Megatron Core v0.10）

`optimization_optimizer_core` 是 Megatron Core（MCore）优化栈的控制与抽象层：它把模型参数划分为可调度的 parameter groups，选择 Adam/SGD 与 FP32、混合精度或分布式包装器，统一 loss scaling、Inf/NaN 判定、全局梯度裁剪、参数更新、master parameter 回填以及 optimizer checkpoint 接口。

本文以 **MCore v0.10** 为基线，范围严格限定为 `megatron/core/optimizer/{__init__.py,optimizer_config.py,grad_scaler.py,optimizer.py}`；不混入 `legacy` 目录。分布式 optimizer 的 shard/range 算法不在本模块内，见 [分布式优化器](optimization_distributed_optimizer.md)；训练优化栈的全景和 LR scheduler 见 [优化模块总览](optimization.md)。

## 1. 设计动机

大模型训练不能直接把一组参数交给 `torch.optim.Optimizer` 后结束，原因包括：

1. **计算精度与更新精度不同**：forward/backward 常用 FP16/BF16，更新需要 FP32 master parameter 与 FP32 optimizer state，避免小增量在低精度表示中消失。
2. **一次更新必须跨 rank 原子化**：任一相关 rank 出现 Inf/NaN，所有 dense/expert 子优化器都必须跳过该次更新，不能让副本分叉。
3. **参数并非同质集合**：bias/norm 通常不做 weight decay，finetuning head 可缩放 LR，embedding/output 可使用独立 LR，MoE expert 又属于不同复制域。
4. **梯度统计有去重与归约语义**：共享权重和 TP replica 不能重复计入 global norm；dense 与 expert 参数还可能使用不同的 model-parallel group。
5. **通信必须进入 pipeline 时序**：分布式 optimizer 更新首个 model chunk 后，可立即发起参数 `all_gather`，同时继续更新其余 chunk。
6. **checkpoint 必须继承模型分片语义**：FP32 master parameter 与 Adam state 要映射到模型的 `ShardedTensor`，同时保持所有参数共享的 optimizer step。

因此该模块提供的不是一种新优化算法，而是一层 **MCore optimizer protocol**：底层算法仍是 Adam/SGD，上层训练循环只面对一致的 `step()`、`zero_grad()`、loss scale、参数同步和 sharded state 接口。

## 2. 系统位置与依赖边界

```mermaid
flowchart LR
    Train["Pipeline / training loop"]
    Model["MegatronModule model chunks"]
    DDP["DistributedDataParallel<br/>main_grad + contiguous buffers"]
    Factory["get_megatron_optimizer()"]
    Core["MegatronOptimizer hierarchy"]
    Torch["FusedAdam / FusedSGD<br/>or torch optimizer"]
    Dist["DistributedOptimizer"]
    Groups["parallel_state / mpu<br/>DP·CP·TP·PP·EP groups"]
    Ckpt["Distributed checkpointing"]
    Sched["OptimizerParamScheduler"]

    Train -->|forward / backward| Model
    Model --> DDP
    DDP -->|param.main_grad| Core
    Factory --> Core
    Factory --> Dist
    Core --> Torch
    Dist --> Torch
    Groups --> Factory
    Groups --> DDP
    Core <-->|sharded_state_dict| Ckpt
    Sched -->|写 param_groups| Core
    Core -->|更新后参数| Model
```

职责边界如下：

- 本模块负责 optimizer 构造、精度路径、梯度统计、overflow 决策与组合编排；
- DDP 负责把 autograd gradient 累积为连续 `param.main_grad`，并完成梯度 `all_reduce`/`reduce_scatter`，见 [分布式数据并行](distributed_data_parallel.md)；
- `DistributedOptimizer` 负责 DP-local parameter/state shard 与参数 `all_gather`，见 [分布式优化器](optimization_distributed_optimizer.md)；
- TP/PP/DP/CP/EP 组的生成与 rank 语义见 [并行运行时配置](parallel_runtime_configuration.md)；
- model chunk、共享参数及 tensor-parallel 参数属性见 [Transformer Core](transformer_core.md)；
- `param.allreduce=False` 的 expert 参数来源见 [混合专家](mixture_of_experts.md)；
- optimizer state 的 `ShardedTensor` 表达见 [分布式检查点](distributed_checkpointing.md)；
- microbatch 数量与 1F1B 调度见 [Microbatch 调度](microbatch_scheduling.md)。

## 3. 文件、入口符号与关键调用关系

| 文件 | 入口符号 | 主要职责 | 关键调用关系 |
|---|---|---|---|
| `optimizer/__init__.py` | `get_megatron_optimizer()` | 总工厂；拆分 dense/expert 与首个 model chunk，选择通信域并组合 optimizer | `_get_param_groups_and_buffers()` → `_get_param_groups()`；`_get_megatron_optimizer_based_on_param_groups()` → wrapper；多个结果 → `ChainedOptimizer` |
| `optimizer/optimizer_config.py` | `OptimizerConfig` | 算法、精度、loss scale、裁剪、分布式与 timer 配置 | 由工厂和所有 wrapper 只读消费；scheduler 使用 parameter group 中的派生字段 |
| `optimizer/grad_scaler.py` | `MegatronGradScaler` | loss scale 抽象，值为 CUDA FP32 标量 tensor | `scale_loss()` 读取 `scale`；`prepare_grads()` 读取 `inv_scale` 并调用 `update()` |
| 同上 | `ConstantGradScaler` | 固定 loss scale，不保存动态状态 | 工厂在 `config.loss_scale` 非空时构造 |
| 同上 | `DynamicGradScaler` | 根据 Inf/NaN 与成功窗口增长/回退 scale | 工厂在 `fp16=True` 且无固定 scale 时构造 |
| `optimizer/optimizer.py` | `MegatronOptimizer` | 公共 optimizer protocol、梯度去重、norm/zero 统计和 checkpoint 抽象 | 子类实现 `prepare_grads()`、`step_with_ready_grads()`、`step()` |
| 同上 | `MixedPrecisionOptimizer` | model/main gradient 转换、unscale、全局 overflow 判定、更新后回填 | `prepare_grads()` → `_copy_model_grads_to_main_grads()` → `_unscale_main_grads_and_check_for_nan()`；`step_with_ready_grads()` → base optimizer → copy-back |
| 同上 | `FP32Optimizer` | 无 loss scaling 的最短更新路径 | `param.main_grad` → `param.grad` → clip → base `step()` |
| 同上 | `Float16OptimizerWithFloat16Params` | 为 FP16/BF16 参数建立完整 FP32 master parameter | model grad → FP32 main grad；FP32 main param → model param |
| 同上 | `ProxyDict` | 将多个 optimizer state 暴露成单个 tuple-key 映射 | `(optimizer_index, inner_key)` → 对应子字典 |
| 同上 | `ChainedOptimizer` | dense/expert/分 chunk optimizer 的原子 overflow、统一裁剪、顺序更新与 checkpoint 聚合 | 所有 `prepare_grads()` → global norm 合成 → 所有 `step_with_ready_grads()` |

下划线开头的 helper 与容器是内部实现，不应被外部训练代码视作稳定 API。外部首选入口是 `get_megatron_optimizer()`，而不是直接实例化 wrapper。

## 4. 构造阶段：从参数到 optimizer

### 4.1 参数分组的四维键

`_get_param_groups()` 遍历所有 `model_chunks[*].named_parameters()`，跳过 `requires_grad=False` 的参数，并按以下键聚合：

```text
(wd_mult, lr_mult, is_expert_parallel, is_decoupled_lr)
```

| 维度 | 判定 | 写入 parameter group 的语义 |
|---|---|---|
| `wd_mult` | `no_weight_decay_cond(name, param)`；未提供时 `.bias` 或一维参数不衰减 | `0.0` 或 `1.0`，供 scheduler 乘到实际 `weight_decay` |
| `lr_mult` | `scale_lr_cond(name, param)` | 命中时取工厂参数 `lr_mult`，否则为 `1.0` |
| `is_expert_parallel` | `not getattr(param, "allreduce", True)` | `False` 进入 dense optimizer，`True` 进入 expert optimizer |
| `is_decoupled_lr` | 配置了 `decoupled_lr`，且参数属性 `is_embedding_or_output_parameter=True` | 使用 embedding/output 专属 `max_lr/min_lr` |

`_update_min_and_max_lr_in_param_groups()` 随后为每组写入：

```text
dense/default group: max_lr = config.lr, min_lr = config.min_lr
embedding/output:    max_lr = config.decoupled_lr
                     min_lr = config.decoupled_min_lr or config.min_lr
```

这里保存的是调度边界，不是最终每步 `lr`。`OptimizerParamScheduler` 才会将 schedule 值与 `lr_mult`、`wd_mult` 合成为底层 optimizer 实际读取的 `lr` 和 `weight_decay`；详见 [优化模块总览](optimization.md)。

### 4.2 dense、expert 与 model chunk 拆分

```mermaid
flowchart TD
    Entry["get_megatron_optimizer(config, model_chunks)"]
    Split{"overlap_param_gather_<br/>with_optimizer_step?"}
    Chunk0["dense chunk 0<br/>独立 optimizer"]
    Rest["其余 dense chunks<br/>另一个 optimizer"]
    All["所有 dense chunks<br/>一个 optimizer"]
    Expert["所有 expert parameter groups"]
    Build["创建底层 Adam/SGD<br/>并选择 wrapper"]
    Count{"optimizer 数量"}
    One["返回单个 MegatronOptimizer"]
    Chain["返回 ChainedOptimizer"]

    Entry --> Split
    Split -->|是| Chunk0 --> Build
    Split -->|是| Rest --> Build
    Split -->|否| All --> Build
    Entry --> Expert --> Build
    Build --> Count
    Count -->|1| One
    Count -->|大于 1| Chain
```

启用 `overlap_param_gather_with_optimizer_step` 时，第一个 model chunk 必须能单独构造 optimizer，且后续至少应有一个有效 dense chunk；`ChainedOptimizer` 依赖首个 optimizer 只绑定一个 model chunk，才能在它更新后立即派发参数同步。

`_get_param_groups_and_buffers()` 还从每个 model chunk 收集 DDP buffer：dense 使用 `model_chunk.buffers`，expert 使用 `model_chunk.expert_parallel_buffers`。这些 buffer 只传给 `DistributedOptimizer`；本地 FP32/FP16 wrapper 不消费它们。

### 4.3 算法与 wrapper 选择

底层算法的导入优先级为 Transformer Engine fused optimizer → Apex fused optimizer → `torch.optim.AdamW`/`SGD`。因此配置名 `adam` 在 fallback 路径上对应 AdamW 的 decoupled weight-decay 语义。

```mermaid
flowchart TD
    PG["parameter groups"] --> Algo{"config.optimizer"}
    Algo -->|adam| Adam["FusedAdam / AdamW"]
    Algo -->|sgd| SGD["FusedSGD / SGD"]
    Adam --> MP{"fp16 or bf16 or<br/>use_distributed_optimizer?"}
    SGD --> MP
    MP -->|否| FP32["FP32Optimizer"]
    MP -->|是| Dist{"use_distributed_optimizer?"}
    Dist -->|否| F16["Float16OptimizerWithFloat16Params"]
    Dist -->|是| DO["DistributedOptimizer"]
```

Adam 路径额外提供 `init_state_fn`，在 checkpoint loading 需要提前物化 state 时为每个参数创建同形状的 `exp_avg` 与 `exp_avg_sq`。SGD 不需要该初始化函数。

### 4.4 loss scaler 选择

| 配置 | scaler | 结果 |
|---|---|---|
| `loss_scale` 为非零值 | `ConstantGradScaler(loss_scale)` | FP16/BF16 均可固定缩放 |
| `loss_scale=None` 且 `fp16=True` | `DynamicGradScaler(...)` | 动态增长/回退，FP16 必须有 scaler |
| `loss_scale=None` 且 `bf16=True` | `None` | loss scale 为 CUDA `[1.0]`，不执行显式 unscale/Inf 检查 |
| 纯 FP32 | wrapper 内部 CUDA `[1.0]` | 不缩放，不存在 overflow 跳步路径 |

`config.fp16` 与 `config.bf16` 应由配置装配端保证互斥；该 dataclass 本身没有 `__post_init__()` 做完整交叉校验。

## 5. 类架构与扩展协议

```mermaid
classDiagram
    class MegatronOptimizer {
        <<abstract>>
        +prepare_grads() bool
        +step_with_ready_grads() bool
        +step() tuple
        +zero_grad(set_to_none)
        +get_loss_scale() Tensor
        +scale_loss(loss) Tensor
        +reload_model_params()
        +sharded_state_dict(model_state)
    }
    class MixedPrecisionOptimizer {
        +grad_scaler
        +found_inf Tensor
        +prepare_grads() bool
        +step_with_ready_grads() bool
    }
    class Float16OptimizerWithFloat16Params {
        +float16_groups
        +fp32_from_float16_groups
        +fp32_from_fp32_groups
    }
    class FP32Optimizer
    class ChainedOptimizer {
        +chained_optimizers
        +state ProxyDict
    }
    class DistributedOptimizer
    class MegatronGradScaler {
        <<abstract>>
        +scale Tensor
        +inv_scale Tensor
        +update(found_inf)
    }
    class ConstantGradScaler
    class DynamicGradScaler

    MegatronOptimizer <|-- MixedPrecisionOptimizer
    MegatronOptimizer <|-- FP32Optimizer
    MegatronOptimizer <|-- ChainedOptimizer
    MixedPrecisionOptimizer <|-- Float16OptimizerWithFloat16Params
    MixedPrecisionOptimizer <|-- DistributedOptimizer
    MegatronGradScaler <|-- ConstantGradScaler
    MegatronGradScaler <|-- DynamicGradScaler
    MixedPrecisionOptimizer --> MegatronGradScaler
    ChainedOptimizer o-- MegatronOptimizer
```

核心扩展缝是两阶段更新协议：

1. `prepare_grads()` 只准备 optimizer 可消费的 FP32 `.grad`，执行 unscale/Inf 检查，并返回本轮是否应跳过；
2. `step_with_ready_grads()` 假定梯度已准备且已裁剪，执行底层 `optimizer.step()` 与必要的参数回填；
3. `step()` 编排两者，并保持统一返回 `(success, grad_norm, num_zeros_in_grad)`。

`ChainedOptimizer` 正是借此先准备所有子 optimizer 的梯度，确认无一溢出后再更新任何参数。新增 wrapper 时若绕过该协议，会破坏 dense/expert 更新的原子性。

## 6. 张量、dtype 与形状不变量

设某参数逻辑形状为 `P = (p0, p1, ..., pk)`，元素数 `n = product(P)`；本模块的非分布式 wrapper 始终保留完整形状 `P`。

| 对象 | dtype / shape | 生命周期与所有权 |
|---|---|---|
| model parameter | FP16、BF16 或 FP32；`P` | forward/backward 读取；低精度路径在 step 后由 master parameter 回填 |
| `param.main_grad` | 通常 FP32；逻辑 `P`，常为一维连续 grad buffer 的 view | DDP 跨 microbatch 累积，optimizer step 前仍归 DDP buffer 所有 |
| `param.grad`（低精度 model param） | autograd 临时 tensor，可为空 | 拷入 master grad 后立即置 `None`；不是长期梯度存储 |
| FP32 master parameter | FP32；`P` | 从 FP16/BF16 parameter `detach().clone().float()` 创建，替换底层 optimizer 的参数引用 |
| FP32 master `.grad` | FP32；`P` | 从 `main_grad.float()` 或 model `.grad.float()` 得到，供 unscale、clip 与底层 optimizer 消费 |
| 原生 FP32 parameter `.grad` | FP32；`P` | 直接绑定到同一参数的 `main_grad`，不额外复制 master parameter |
| Adam `exp_avg` / `exp_avg_sq` | 通常 FP32；与其 optimizer parameter 同形 `P` | 由底层 optimizer 或 `init_state_fn` 创建 |
| `scale` / `inv_scale` | CUDA FP32；`[1]` | 用于 loss scaling 与 fused foreach unscale |
| `found_inf` | CUDA FP32；`[1]` | 本 rank 检测后在统计进程组上 `all_reduce(MAX)` |
| grad norm accumulator | CUDA FP32；`[1]`，最后转 Python float | 对局部 FP32 gradients 求范数后做跨组归约 |

`Float16OptimizerWithFloat16Params` 为每个底层 parameter group 保存三份平行列表：

```text
float16_groups             model FP16/BF16 parameters
fp32_from_float16_groups   与上一列表一一对应的完整 FP32 master parameters
fp32_from_fp32_groups      原生 FP32 parameters，无额外 master copy
```

创建 master parameter 时会复制 tensor-parallel attributes 以及可选的 `shared` 标记。不能只复制数值而丢失这些元数据，否则梯度 norm 去重和 sharded checkpoint 映射会失真。

当使用 [分布式优化器](optimization_distributed_optimizer.md) 时，master parameter/state 的形状不再是完整 `P`，而是与 DDP 一维 bucket 相交的 local slice `[s]`；该分片规则不属于本文四个核心文件。

## 7. 一次更新的数据流

### 7.1 混合精度路径

```mermaid
sequenceDiagram
    participant L as Training loop
    participant D as DDP / main_grad
    participant M as MixedPrecisionOptimizer
    participant S as GradScaler
    participant G as grad stats group
    participant O as Adam/SGD
    participant P as model params

    L->>D: finish_grad_sync()
    L->>M: step()
    M->>M: model/main grads → FP32 main .grad
    opt scaler exists
        M->>M: foreach unscale + non-finite check
        M->>G: all_reduce(found_inf, MAX)
        M->>S: update(found_inf)
    end
    alt 任一 rank 发现 Inf/NaN
        M-->>L: (False, None, None)
    else gradients finite
        M->>G: global norm / optional zero count
        M->>M: clip FP32 main grads in place
        M->>O: optimizer.step()
        O-->>M: updated FP32 main params
        M->>P: FP32 main → FP16/BF16 model params
        M-->>L: (True, grad_norm, zero_count)
    end
```

`torch._amp_foreach_non_finite_check_and_unscale_()` 在一次调用中把所有 FP32 main gradient 乘以 `inv_scale` 并设置 `found_inf`。随后 `all_reduce(MAX)` 让进程组内任一 rank 的非有限值传播到所有 rank。

若 `bf16=True` 且没有 scaler，`prepare_grads()` 不进入这段 foreach 检查，直接返回 `False`；因此“BF16 无 scaling”也意味着本 wrapper 不提供显式 overflow 跳步。

### 7.2 FP32 路径

`FP32Optimizer.prepare_grads()` 仅把存在的 `param.main_grad` 绑定到 `param.grad`。随后 `step()` 计算/裁剪 norm、可选统计零值并调用底层 optimizer。其 loss scale 固定为 `[1.0]`，`success` 始终为真。

### 7.3 梯度选择、norm 与裁剪

`MegatronOptimizer.get_main_grads_for_grad_norm()` 只选择同时满足以下条件的 `.grad`：

- gradient 非 `None`；
- `param_is_not_shared(param)`，避免 tied/shared 参数重复计数；
- `tensor_parallel.param_is_not_tensor_parallel_duplicate(param)`，避免 TP replica 重复计数。

`get_grad_norm_fp32()` 在局部对 FP32 gradient 求 L2 norm，再在 `get_grad_stats_parallel_group()` 上做 `all_reduce(SUM)`；`clip_grad_by_total_norm_fp32()` 使用：

```text
clip_coeff = clip_grad / (total_norm + 1e-6)
```

只有 `clip_coeff < 1` 时才用 multi-tensor scale 就地修改全部 FP32 `.grad`。`count_zeros_fp32()` 使用相同的统计进程组做零值总数归约。

## 8. loss scale 状态机

`MegatronGradScaler` 的 `scale` 与 `inv_scale` 都是 CUDA 上形状 `[1]` 的 FP32 tensor；`inv_scale` 先转 double 求倒数再转回 float，以降低倒数计算误差。

```mermaid
stateDiagram-v2
    [*] --> Tracking
    Tracking --> Overflow: found_inf = true
    Overflow --> Tracking: growth_tracker = 0<br/>hysteresis_tracker -= 1
    Overflow --> Backoff: hysteresis_tracker <= 0
    Backoff --> Tracking: scale = max(scale × 0.5, min_scale)
    Tracking --> Success: found_inf = false
    Success --> Tracking: growth_tracker += 1
    Success --> Growth: growth_tracker == growth_interval
    Growth --> Tracking: scale = scale × 2<br/>reset trackers
```

实现细节需要特别注意：

- `ConstantGradScaler.update()` 是 no-op，且 `state_dict()` 为空；固定 scale 本身来自当前配置而非 checkpoint payload；
- dynamic scaler 的默认工厂参数为 growth `2.0`、backoff `0.5`；
- scale 不会低于 `min_loss_scale`，但没有最大值；
- 实现只在达到完整成功窗口时重置 `hysteresis_tracker`。单次 finite step 不会立即恢复 hysteresis，因此源码行为比“连续若干次 Inf”这一简化描述更严格；
- dynamic checkpoint 保存 `scale`、`growth_tracker`、`hysteresis_tracker`，加载时把 scale 移到当前 CUDA device。

## 9. 进程组与通信原语

### 9.1 工厂传递的进程组

| 参数集合 | 本地 optimizer 的 gradient statistics group | DistOpt device DP group | Gloo group | group index |
|---|---|---|---|---|
| dense | `mpu.get_model_parallel_group()` | `get_data_parallel_group(with_context_parallel=True, partial_data_parallel=True)` | 对应 `get_data_parallel_group_gloo(...)` | 当前 rank 在 model-parallel group 中的 rank |
| expert | `get_expert_tensor_model_pipeline_parallel_group()` | `get_expert_data_parallel_group()` | `get_expert_data_parallel_group_gloo()` | 当前 rank 在 expert tensor-model-pipeline group 中的 rank |

当完整 DP+CP group 大于 partial-DP group 时，工厂还从 `get_inter_partial_data_parallel_group()` 取得 `distributed_optimizer_instance_id`；否则实例 ID 为 `0`。它用于区分同一完整复制域中的多个 partial distributed-optimizer instance。

表中的 statistics group 只会被写入 `FP32Optimizer` 或 `Float16OptimizerWithFloat16Params`。`DistributedOptimizer` 构造分支不使用该 `model_parallel_group` 参数，而是覆盖 `get_grad_stats_parallel_group()`，使不重叠的 DP-local shards 在更大的统计域内合成 global norm；具体范围见 [分布式优化器](optimization_distributed_optimizer.md)。

### 9.2 本核心层实际发起的通信

| 目的 | 原语 | tensor shape | group |
|---|---|---|---|
| overflow 一致性 | `torch.distributed.all_reduce(MAX)` | CUDA FP32 `[1]` | `get_grad_stats_parallel_group()` |
| L2 norm | `all_reduce(SUM)` | CUDA FP32 `[1]` | 同上 |
| zero count | `all_reduce(SUM)` | CUDA FP32 `[1]` | 同上 |
| 首 chunk 参数同步 | `model_chunk.start_param_sync(force_dispatch=True)` | bucket shard；具体形状由 DDP 决定 | 调用下沉到 DDP/DistOpt group |

梯度 `all_reduce`/`reduce_scatter`、参数 `all_gather` 以及 Gloo checkpoint gather/scatter 都不是本核心层直接实现的 collective。相关 tensor padding、bucket `[N] → [N/D]` 形状与 stream/handle 生命周期见 [分布式数据并行](distributed_data_parallel.md) 和 [分布式优化器](optimization_distributed_optimizer.md)。

## 10. `ChainedOptimizer`：多域更新的一致性

产生多个 optimizer 的常见原因是：dense 与 expert 参数分离，以及为 optimizer-step/parameter-gather overlap 单独拆出首个 model chunk。

```mermaid
flowchart TD
    Start["ChainedOptimizer.step()"]
    Prep["依次 prepare_grads()"]
    Inf{"任一子 optimizer found_inf?"}
    Norm["各子 optimizer get_grad_norm()"]
    Merge["total_norm = sqrt(sum(norm_i²))"]
    Clip["用同一 total_norm 裁剪每组 gradient"]
    Zeros["汇总 zero count"]
    Step["依次 step_with_ready_grads()"]
    Sync["若启用 overlap：首 optimizer 后<br/>start_param_sync(force_dispatch=True)"]
    Return["返回 success, total_norm, zeros"]

    Start --> Prep --> Inf
    Inf -->|是| Skip["所有参数均不更新"]
    Inf -->|否| Norm --> Merge --> Clip --> Zeros --> Step --> Sync --> Return
```

关键不变量：

- 所有子 optimizer 必须持有相等的 `OptimizerConfig`；
- `get_loss_scale()` 只返回第一个子 optimizer 的 scale，因此链内必须共享 loss-scale 语义；
- 必须先完成全部 `prepare_grads()`，再进行任何底层 step；
- 每个子 optimizer 的 norm 已在各自统计组中归约，链再以平方和合成 dense+expert 的统一裁剪范数；
- overlap 开启时，首个子 optimizer 必须只含一个 model chunk；参数同步派发后继续计算后续 optimizer step，从而隐藏一部分 `all_gather` 延迟；
- `ProxyDict` 用 `(optimizer_idx, inner_key)` 防止不同子 optimizer 的 state key 冲突。

## 11. 流水线与 microbatch 时序

optimizer core 不调度 1F1B，也不知道某个 gradient 属于哪个 microbatch；它依赖 pipeline schedule 和 DDP 在 step 前完成本轮所有 microbatch 的累积与归约。

```mermaid
sequenceDiagram
    participant PP as Pipeline schedule
    participant DDP as DDP buckets
    participant C as ChainedOptimizer
    participant O0 as First-chunk optimizer
    participant OX as Remaining optimizers
    participant AG as Param all-gather
    participant NF as Next forward

    loop 前 M-1 个 microbatch
        PP->>DDP: no_sync / accumulate main_grad
    end
    PP->>DDP: 最后一个 backward，bucket ready
    DDP->>DDP: async AR or RS
    PP->>DDP: finish_grad_sync()
    PP->>C: step()
    C->>O0: prepare + update
    opt overlap_param_gather_with_optimizer_step
        O0->>AG: start_param_sync(force_dispatch=True)
        C->>OX: 更新其余 dense/expert optimizer
        AG-->>NF: 首 chunk 参数就绪
    end
    C-->>PP: success, norm, zero_count
```

训练循环应只在 `success=True` 时推进 LR scheduler 和全局“已消费样本”计数。FP16 overflow 时参数、optimizer state 和训练时间轴应一起保持不动。下一 iteration 的 forward 在消费某 bucket 前，还必须由 DDP hook/调度确保对应参数 `all_gather` 已完成。

## 12. `OptimizerConfig` 配置映射

### 12.1 算法与学习率

| 字段 | 默认值 | 实现影响 |
|---|---:|---|
| `optimizer` | `'adam'` | 仅接受 `adam` 或 `sgd` |
| `lr` / `min_lr` | `None` | 默认 parameter group 的 `max_lr/min_lr`；实际训练应在构造前给出数值 |
| `decoupled_lr` / `decoupled_min_lr` | `None` | embedding/output parameter 的独立调度边界 |
| `weight_decay` | `0.01` | 传给底层 optimizer，再由 group 的 `wd_mult` 调度 |
| `adam_beta1` / `adam_beta2` | `0.9` / `0.999` | Adam 一、二阶矩系数 |
| `adam_eps` | `1e-8` | Adam 数值稳定项 |
| `sgd_momentum` | `0.9` | SGD momentum |

### 12.2 精度与 loss scaling

| 字段 | 默认值 | 实现影响 |
|---|---:|---|
| `fp16` / `bf16` | `False` | 选择 mixed-precision wrapper；调用方应保证互斥 |
| `params_dtype` | `torch.float32` | 记录参数初始化 dtype；wrapper 最终仍以实际 parameter tensor 类型分类 |
| `loss_scale` | `None` | 非空时使用 constant scaler |
| `initial_loss_scale` | `2**32` | dynamic scaler 初值 |
| `min_loss_scale` | `1.0` | dynamic scaler 下界 |
| `loss_scale_window` | `1000` | 无 Inf/NaN 多少次后增长；尽管注解为 float，scaler 按整数计数语义使用 |
| `hysteresis` | `2` | scale 回退前允许的 overflow 次数预算 |

### 12.3 分布式、裁剪与诊断

| 字段 | 默认值 | 实现影响 |
|---|---:|---|
| `use_distributed_optimizer` | `False` | 选择 `DistributedOptimizer`；即使模型参数是 FP32 也进入 mixed-precision 基类协议 |
| `overlap_param_gather_with_optimizer_step` | `False` | 首 chunk 独立 optimizer，并在其更新后立即派发参数同步 |
| `clip_grad` | `1.0` | 大于 0 时做统一 L2 norm 裁剪 |
| `log_num_zeros_in_grad` | `False` | 是否额外做 zero-count collective；会增加同步成本 |
| `barrier_with_L1_time` | `False` | 一级 timer 是否在计时边界插入 barrier；所有 rank 必须对称调用 |
| `timers` | `None` | timer 工厂，记录 copy、unscale、clip、inner step、copy-back 等阶段 |
| `config_logger_dir` | `''` | 非空且 logger 启用时落盘入口配置 |

## 13. 状态保存、加载与参数重载

### 13.1 FP32 optimizer

`state_dict()` 直接返回底层 optimizer state。`sharded_state_dict()`：

1. 用 model sharded state 与 optimizer parameter 顺序构建 parameter-ID 映射；
2. 抽取所有参数公共的 `step`；若不同参数 step 不一致则报错；
3. 将 `exp_avg`、`exp_avg_sq` 等同形 state 转为沿用模型分片 metadata 的 optimizer `ShardedTensor`；
4. 把公共 step 保存为 `state['common_step']`。

### 13.2 FP16/BF16 optimizer

普通 state 结构包含：

```text
optimizer                 底层 Adam/SGD state_dict
grad_scaler               仅 scaler 非 None 时存在
fp32_from_fp16_params     每个 parameter group 的 FP32 master parameters
```

sharded 转换要求 FP32 master parameter 与相应模型参数逻辑形状一致。加载时兼容旧 key `optimizer_state_dict`、`fp32_from_fp16`，并把 `common_step` 恢复为每参数 step。

若只加载模型而不加载 optimizer，必须调用 `reload_model_params()`：低精度 wrapper 会把新的 model parameter 复制到旧的 FP32 master parameter。漏掉这一步会导致第一次 `step()` 用陈旧 master value 覆盖刚加载的模型权重。

### 13.3 chained state

`ChainedOptimizer.state_dict()` 返回与子 optimizer 顺序一致的列表；sharded 版本为每个子 state 增加 `chained_{idx}.` 前缀。加载时子 optimizer 数量必须完全匹配，dict 格式会按 key 排序后恢复。

完整 checkpoint strategy、异步保存及跨拓扑 resharding 见 [分布式检查点](distributed_checkpointing.md)。

## 14. 易错点与排障清单

1. **不要直接调用底层 `optimizer.step()`**：这会跳过 main-grad 转换、unscale、全局 overflow、裁剪和 model parameter 回填。
2. **step 前必须完成 gradient sync**：在 overlap 模式下也必须先 `finish_grad_sync()`，否则 optimizer 可能读取仍在通信中的 buffer。
3. **`param.grad` 与 `param.main_grad` 不是同一生命周期**：DDP 持久累积后者，wrapper 只在 step 窗口内准备前者。
4. **FP16 必须有 scaler**：`MixedPrecisionOptimizer` 对 `fp16=True, grad_scaler=None` 直接 assertion；BF16 无 scaler 才是合法路径。
5. **BF16 无 scaler 不做显式非有限值跳步**：若需要该保护，应配置 constant scale 或在上层提供额外检测策略。
6. **裁剪 gradient 必须是 CUDA FP32**：`clip_grad_by_total_norm_fp32()` 对 dtype 有 assertion；自定义 wrapper 不应把低精度 `.grad` 直接交给它。
7. **共享参数和 TP replica 必须去重**：自定义 norm/zero 统计应复用基类筛选逻辑，不能简单遍历全部 `.grad`。
8. **expert 判定依赖 `param.allreduce`**：属性缺失默认属于 dense；错误标记会把参数放入错误的 optimizer 与进程组。
9. **decoupled LR 依赖参数属性**：只配置 `decoupled_lr` 不足以生效，embedding/output 参数还必须带 `is_embedding_or_output_parameter=True`。
10. **首 chunk overlap 有结构前提**：第一个 optimizer 必须只有一个 model chunk，且拆分后的每个 optimizer 都应有非空参数组。
11. **链内 scale/config 必须一致**：`ChainedOptimizer` 只公开第一个 scale，并断言所有子 optimizer 的 config 相等。
12. **overflow 后不要推进 scheduler**：返回 `False` 表示整次更新被跳过；参数和学习率时间轴必须保持一致。
13. **dynamic hysteresis 不是每次 finite 都重置**：只有完成 growth window 才恢复；排查 scale 连续下降时要按源码状态机判断。
14. **checkpoint model state 必须保留 parameter identity**：构造 sharded optimizer 映射时应使用 `keep_vars=True` 语义，否则 parameter-ID 映射可能为空。
15. **外部改权重后要 reload master params**：不仅是 checkpoint load，手工替换/修改低精度参数后也同样需要。

## 15. 贡献与扩展指南

### 15.1 新增底层 optimizer

- 在 `_get_megatron_optimizer_based_on_param_groups()` 中集中构造，不要绕过 parameter-group metadata；
- 为惰性 checkpoint loading 提供 state 初始化函数；state tensor 应与 optimizer parameter 同形；
- 明确 fallback optimizer 的 weight-decay 语义；
- 保持 `step()` 三元返回值和 overflow 时“零参数修改、零 state 推进”的约定；
- 若支持 distributed optimizer，还要在 [分布式优化器](optimization_distributed_optimizer.md) 中实现 shard state 映射。

### 15.2 新增 wrapper

- 实现 `prepare_grads()` 与 `step_with_ready_grads()`，让 `ChainedOptimizer` 可以保持跨域原子性；
- `get_parameters()` 应返回真正被底层 optimizer 更新的参数，通常是 FP32 main parameters；
- 正确实现 `reload_model_params()`、普通和 sharded checkpoint round trip；
- 不要在 wrapper 内自行重算 rank 拓扑，使用 `parallel_state/mpu` 提供的 group。

### 15.3 修改参数分组

- 优先使用显式 parameter attribute 或调用方 predicate，避免依赖易变的完整模块路径；
- 覆盖 `wd_mult × lr_mult × dense/expert × decoupled_lr` 的组合；
- 检查每个 `requires_grad=True` parameter 恰好出现一次；
- 同时验证 model chunk buffer 索引与 `model_chunk_offset`，否则 DistOpt checkpoint/通信会绑定错误 buffer。

### 15.4 建议测试矩阵

| 维度 | 最小覆盖 |
|---|---|
| precision | FP32；FP16 dynamic/static；BF16 no-scale/static |
| algorithm | Adam；SGD；fused backend 不可用时 torch fallback |
| grouping | bias/norm no-WD；scaled-LR head；decoupled embedding/output；dense+expert |
| parallel | 单 rank；TP+DP；PP+DP；CP；MoE Expert-DP；partial-DP instances |
| overflow | 单个 rank 注入 Inf/NaN；跨 chained optimizer 原子跳步；dynamic hysteresis/growth |
| overlap | 关闭；首 chunk update 与 param gather overlap；多个 model chunks |
| checkpoint | FP32/FP16 sharded round trip；common step；旧 key 兼容；model-only load 后 reload |
| gradient edge | `grad=None`；shared parameter；TP duplicate；空 parameter group；zero-count 开关 |

## 16. 建议阅读顺序

1. `optimizer_config.py::OptimizerConfig`：先建立配置开关到执行路径的映射；
2. `optimizer/__init__.py::_get_param_groups()`：理解 weight decay、LR、dense/expert 的分类；
3. `optimizer/__init__.py::get_megatron_optimizer()`：追踪 model chunk 拆分、进程组选择和 `ChainedOptimizer` 形成；
4. `optimizer.py::MegatronOptimizer`：掌握公共 protocol、梯度筛选与统计组；
5. `optimizer.py::FP32Optimizer`：先读最短的 `prepare → clip → step` 路径；
6. `optimizer.py::MixedPrecisionOptimizer.prepare_grads()`：理解 unscale、Inf/NaN `all_reduce(MAX)` 与跳步；
7. `optimizer.py::Float16OptimizerWithFloat16Params`：理解完整 FP32 master parameter、gradient copy 与 copy-back；
8. `grad_scaler.py::DynamicGradScaler.update()`：核对 growth/hysteresis 的实际状态机；
9. `optimizer.py::ChainedOptimizer.step()`：理解 dense/expert 的统一 norm 与原子更新；
10. [分布式数据并行](distributed_data_parallel.md) → [分布式优化器](optimization_distributed_optimizer.md)：最后补齐 gradient RS/AR、parameter AG、local shard 与 overlap 的实现。

阅读时始终把训练关键路径记作：

```text
DDP main_grad ready
  → optimizer.prepare_grads()
  → global overflow decision
  → global norm / clip
  → optimizer.step_with_ready_grads()
  → model parameter copy-back or distributed param sync
```
