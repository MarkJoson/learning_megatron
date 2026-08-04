# 分布式优化器分片（Megatron Core v0.10）

`optimization_distributed_optimizer_sharding` 解释 MCore `DistributedOptimizer` 如何把 DDP 连续 bucket 按数据并行 rank 等分，并把可能跨越参数边界的本地片段转换为 FP32 main parameter 与 Adam state。它解决的是 **optimizer state 的 DP 分片、模型/缓冲区坐标转换、更新后参数重组以及 checkpoint 重分片**，而不是发明新的优化算法；底层更新仍由 Adam 完成。

本文以源码标签 **`core_v0.10.0`** 为基线，范围严格限定为 `megatron/core/optimizer/{distrib_optimizer.py,optimizer.py,optimizer_config.py}` 及其直接依赖的 `megatron/core/distributed/param_and_grad_buffer.py`。不混入 `legacy` 目录；文中出现的 `load_parameter_state_from_dp_zero_legacy()` 只是 MCore 主线中的旧 checkpoint **格式转换入口**，不是 legacy 模型实现。

通用 optimizer protocol、loss scaling 和参数组构造见 [优化器核心](optimization_optimizer_core.md)；DDP buffer、bucket 划分、梯度 `reduce_scatter` 与参数 `all_gather` 的实现见 [分布式数据并行](distributed_data_parallel.md)。本文只在理解分片契约所必需处复述它们。

## 1. 设计动机

标准数据并行会在每个 DP rank 上复制完整模型、FP32 master parameter 和 Adam 的两个一阶/二阶矩状态。模型越大，`param`、`exp_avg`、`exp_avg_sq` 的重复越昂贵。设低精度模型参数总元素数为 `P`、数据并行分片组大小为 `D`，仅考虑参数相关存储：

```text
普通混合精度：model 约 2P bytes + FP32 main 4P + Adam states 8P
DistOpt：      model 约 2P bytes + (FP32 main 4P + Adam states 8P) / D
```

实际峰值还包含 gradient、padding、通信 workspace 和框架元数据，但核心收益是 FP32 main parameter 与 optimizer state 随 `D` 分摊。

难点不在“把每个参数分给一个 rank”，而在以下约束同时成立：

1. **通信按 bucket 工作**：DDP 对连续的一维 `bucket.grad_data[B]` 做 `reduce_scatter`，参数边界不能决定 collective 的切分点。
2. **一个参数可能横跨多个 DP shard**：rank 只更新参数扁平区间的一部分，不能假设完整参数归属于单一 rank。
3. **forward 仍需要完整权重**：本地 shard 更新后必须先写回 `bucket.param_data`，再通过 `all_gather` 重建 `[B]`。
4. **混合精度需要 FP32 更新副本**：FP16/BF16/FP8 模型 shard 对应一个 FP32 main shard；Adam state 与该 shard 同形。
5. **checkpoint 必须脱离当前 bucket 拓扑**：若状态只按内部 bucket 保存，改变 TP、PP 或 bucket 划分后很难恢复；默认路径因此映射回模型 `ShardedTensor` 元数据。
6. **通信需与 backward、optimizer compute 和下一轮 forward 重叠**：所有权、handle 与参数可见性的时序必须明确。

因此，`DistributedOptimizer` 的核心抽象不是 parameter ownership，而是 **bucket interval ownership**。

## 2. 系统位置与依赖

```mermaid
flowchart LR
    Train["Pipeline / training loop"]
    Factory["get_megatron_optimizer()"]
    Config["OptimizerConfig"]
    DDP["DistributedDataParallel"]
    Buffer["_ParamAndGradBuffer<br/>bucket.grad_data / param_data"]
    BG["_ParamAndGradBucketGroup"]
    DistOpt["DistributedOptimizer"]
    MP["MixedPrecisionOptimizer"]
    Adam["FusedAdam / AdamW"]
    Groups["parallel_state<br/>DP·CP·TP·PP·EP groups"]
    Ckpt["Distributed checkpointing<br/>ShardedTensor metadata"]
    Model["MegatronModule chunks"]

    Config --> Factory
    Factory -->|构造| Adam
    Factory -->|包装| DistOpt
    MP -->|基类协议| DistOpt
    DDP --> Buffer --> BG
    Buffer -->|range metadata + local shard| DistOpt
    DistOpt -->|local FP32 shards| Adam
    DistOpt -->|写本地 param shard| Buffer
    BG -->|RS / AG| Groups
    Train -->|backward / step| DDP
    Train --> DistOpt
    Model --> DDP
    DistOpt -->|start_param_sync| Model
    DistOpt <-->|sharded_state_dict| Ckpt
```

模块边界：

- `DistributedDataParallel` 分配连续 buffer、将 `param.main_grad` 映射到 `grad_data`，并真正发起梯度 RS 与参数 AG；
- `DistributedOptimizer` 解释 RS 后哪个区间属于当前 rank，建立 local FP32 parameter/state，并在 Adam 更新后写回 AG 输入区；
- `MixedPrecisionOptimizer` 提供 `prepare_grads()`、unscale/Inf 检查、clip/count 与 `step()` 骨架；
- `OptimizerConfig` 选择算法、精度和分布式 wrapper，但 `overlap_grad_reduce`、`overlap_param_gather`、bucket 大小等通信策略属于 DDP 配置；
- 进程组的 rank 构造见 [并行运行时配置](parallel_runtime_configuration.md)，完整训练优化栈见 [优化模块总览](optimization.md)。

## 3. 入口符号、文件与关键调用关系

| 文件 | 入口符号 | 职责 | 关键调用关系 |
|---|---|---|---|
| `optimizer/__init__.py` | `get_megatron_optimizer()` | 外部工厂入口；收集 dense/expert buffers 与 parameter groups | `get_megatron_optimizer()` → `_get_param_groups_and_buffers()` → `_get_megatron_optimizer_based_on_param_groups()` |
| 同上 | `_get_megatron_optimizer_based_on_param_groups()` | 构造 Adam/SGD、grad scaler 和 wrapper | `config.use_distributed_optimizer` → `DistributedOptimizer(...)`；否则选择本地 mixed-precision/FP32 wrapper |
| `optimizer/distrib_optimizer.py` | `Range` | 表示半开区间 `[start, end)`，在四种坐标系之间平移 | `normalize()` 保持长度、改变坐标原点 |
| 同上 | `DistributedOptimizer` | 建立 bucket shard 映射、local main parameter、训练 copy 路径与 sharded checkpoint | 继承 `MixedPrecisionOptimizer`；消费 `_ParamAndGradBuffer`；驱动 model chunk 参数同步 |
| `optimizer/optimizer.py` | `MixedPrecisionOptimizer` | 执行 grad copy、unscale/Inf 检查、底层 step 与 copy-back | `step()` → `prepare_grads()` → `step_with_ready_grads()` |
| `optimizer/optimizer_config.py` | `OptimizerConfig` | 精度、Adam、loss scale、clip 和 DistOpt 开关 | 工厂和 wrapper 只读消费 |
| `distributed/param_and_grad_buffer.py` | `_ParamAndGradBuffer` | 保存完整 dtype buffer、bucket、参数索引和 offset | DDP 构造；DistOpt 读取 `param_index_map`、`buckets`、dtype |
| 同上 | `_ParamAndGradBucketGroup` | 聚合 bucket collective、维护异步 handle | backward ready → `start_grad_sync()`；forward pre-hook → `finish_param_sync()` |
| 同上 | `partition_buckets()` | 将内存 bucket 组织为通信 bucket group | DistOpt 构造时为每个 model chunk 建立 `per_model_bucket_groups` |

外部代码不应直接实例化 `DistributedOptimizer`：工厂还负责 loss scaler、dense/expert 进程组、model chunk 拆分和 `ChainedOptimizer` 组合。

## 4. 类关系与状态所有权

```mermaid
classDiagram
    class MegatronOptimizer {
        <<abstract>>
        +prepare_grads() bool
        +step_with_ready_grads() bool
        +step() tuple
        +state_dict()
        +sharded_state_dict()
    }
    class MixedPrecisionOptimizer {
        +grad_scaler
        +found_inf
        +prepare_grads() bool
        +step_with_ready_grads() bool
    }
    class DistributedOptimizer {
        +buffers
        +gbuf_ranges
        +model_param_gbuf_map
        +model_param_group_index_map
        +shard_fp32_from_float16_groups
        +shard_fp32_groups
        +step_with_ready_grads() bool
    }
    class Range {
        +start int
        +end int
        +size int
        +normalize(start) Range
    }
    class ParamAndGradBuffer {
        +param_index_map
        +buckets
        +param_data
        +grad_data
    }
    class BucketGroup {
        +start_grad_sync()
        +finish_grad_sync()
        +start_param_sync()
        +finish_param_sync()
    }
    class Adam {
        +param_groups
        +state
        +step()
    }

    MegatronOptimizer <|-- MixedPrecisionOptimizer
    MixedPrecisionOptimizer <|-- DistributedOptimizer
    DistributedOptimizer *-- Range
    DistributedOptimizer --> ParamAndGradBuffer
    DistributedOptimizer --> BucketGroup
    DistributedOptimizer --> Adam
```

最容易混淆的所有权如下：

| 状态 | 完整还是分片 | 主要持有者 | dtype |
|---|---|---|---|
| 模型 `param` | forward 时逻辑完整；AG 未完成窗口内不可安全读取全部位置 | `bucket.param_data` 上的参数 view | FP16/BF16/FP32/FP8 storage |
| `param.main_grad` | buffer 中逻辑完整，但 RS 后仅本 rank local slice 有最终归约值 | `bucket.grad_data` 上的参数 view | 通常 FP32；由 DDP 配置决定 |
| `shard_model_param` | 本 rank 的参数扁平 slice | model parameter view | 模型 dtype |
| `shard_main_param` | 本 rank 的参数扁平 slice | 底层 Adam parameter group | FP32 |
| `exp_avg`、`exp_avg_sq` | 与 `shard_main_param` 同形 | Adam state | FP32 |

## 5. 构造流程

### 5.1 从工厂到 wrapper

```mermaid
sequenceDiagram
    participant T as Training setup
    participant F as get_megatron_optimizer
    participant G as _get_param_groups_and_buffers
    participant B as _get_megatron_optimizer_based_on_param_groups
    participant A as Adam
    participant D as DistributedOptimizer
    participant P as _ParamAndGradBuffer

    T->>F: config, model_chunks
    F->>G: 划分 dense/expert groups<br/>收集 per_model_buffers
    G-->>F: param_groups + buffer map
    F->>B: config.use_distributed_optimizer=True
    B->>A: Adam(param_groups, lr, betas, eps, wd)
    B->>B: 选择 Constant/Dynamic/None grad_scaler
    B->>D: Adam + config + scaler + model_chunks + groups + buffers
    D->>P: 读取 buckets / param_index_map / dtype / offsets
    D->>D: 建 range map → local groups → FP32 shards
    D->>A: 用 local FP32 shards 替换 param_groups
    D-->>T: MegatronOptimizer 或 ChainedOptimizer
```

当前 MCore v0.10 的 `DistributedOptimizer` 因 checkpoint state 结构约束断言底层 optimizer 是 Adam。虽然 `OptimizerConfig.optimizer` 允许 `sgd`，启用 `use_distributed_optimizer=True` 时不能把这理解为已支持分布式 SGD。

### 5.2 `DistributedOptimizer.__init__()` 的阶段

构造器按依赖顺序完成：

1. 校验所有 `model_chunks` 使用相同 `ddp_config`；
2. 将 `per_model_buffers: Dict[model_idx, List[buffer]]` 展平成 `self.buffers`，并建立 `gbuf_idx_to_model_idx_map`；
3. 调用 `partition_buckets(buffers)`，保留各 model chunk 的通信 bucket-group 结构；
4. 记录每个 bucket 的 padded `numel` 与 `numel_unpadded`，供 checkpoint 完整性校验；
5. 对每个 buffer 构造 `gbuf_ranges`，只保留当前 DP rank 拥有的参数交集；
6. 建立 `model_param_gbuf_map[param] = (gbuf_idx, dtype_pair, bucket_idx)` 反向索引；
7. 把原始 optimizer parameter groups 投影为当前 rank 的 local 参数集合；
8. 为低精度参数 clone FP32 main shard，为 FP32 参数建立原位 shard view；
9. 将底层 Adam 的 `param_groups[*]["params"]` 替换为 local FP32 shards；
10. 通过 `load_state_dict(state_dict())` 让底层 optimizer 对已存在 state 做类型/引用重绑定。

这些步骤的顺序是实现契约。尤其不能在 range map 建好之前改写底层 parameter groups，否则模型参数身份与 optimizer 参数身份之间的交叉索引会丢失。

## 6. 分片坐标系与张量形状

### 6.1 bucket 等分

对某个 bucket 定义：

```text
B = bucket.grad_data.numel()       # padding 后长度
D = data_parallel_group.size()     # 分片组大小
L = B / D                          # 每 rank local shard 长度
o = bucket.offset                  # bucket 在完整 buffer 中的起点
r = 当前 group-local DP rank
```

必须满足 `B % D == 0`。rank `r` 在 bucket 坐标中拥有：

```text
[rL, (r+1)L)
```

在整个 grad buffer 坐标中拥有：

```text
[o + rL, o + (r+1)L)
```

`Range` 一律使用 Python slice 风格的半开区间 `[start, end)`；`size=end-start`，`normalize(new_start)` 只改变坐标原点，不改变长度。

### 6.2 参数与本地 shard 的交集

设参数 `p` 在完整 buffer 中占据 `[p_s, p_e)`，元素数 `n=p_e-p_s`。当前 rank 真正更新的交集为：

```text
i_s = max(p_s, o + rL)
i_e = min(p_e, o + (r+1)L)
I   = [i_s, i_e)
s   = max(0, i_e - i_s)
```

仅当 `s > 0` 时，该参数进入当前 rank 的 `param_map`。一个参数不会跨 DDP bucket，但完全可能跨多个 DP shard；因此不同 rank 可各自持有同一 `torch.nn.Parameter` 的不重叠 slice。

### 6.3 四种 `Range`

`_build_model_gbuf_param_range_map()` 为每个本地参数片段保存四个等长区间：

| key | 坐标原点 | 区间 | 用途 |
|---|---|---|---|
| `gbuf_world` | 整个 `_ParamAndGradBuffer` | `[i_s, i_e)` | buffer 全局定位与 state 长度计算 |
| `gbuf_world_in_bucket` | 当前 bucket 起点 `o` | `[i_s-o, i_e-o)` | 将更新后的 main shard 写入 `bucket.param_data` |
| `gbuf_local` | 当前 rank shard 起点 `o+rL` | `[i_s-(o+rL), i_e-(o+rL))` | local contiguous checkpoint buffer 的 copy 区间 |
| `param` | 参数扁平起点 `p_s` | `[i_s-p_s, i_e-p_s)` | 从完整 `model_param.view(-1)` 取得本地 slice |

四个区间必须满足：

```text
len(gbuf_world)
  == len(gbuf_world_in_bucket)
  == len(gbuf_local)
  == len(param)
  == s
```

```mermaid
flowchart TB
    W["完整 buffer 坐标<br/>bucket o..o+B"]
    BS["bucket 坐标<br/>0..B"]
    LS["rank r local 坐标<br/>0..L"]
    PS["parameter 坐标<br/>0..n"]
    I["同一物理交集 I，长度 s"]

    W -->|减 bucket.offset| BS
    W -->|减 o+rL| LS
    W -->|减 param_world_start| PS
    I --> W
    I --> BS
    I --> LS
    I --> PS
```

### 6.4 数值示例：参数跨 shard 边界

设 `B=32`、`D=4`，则 `L=8`。bucket 位于完整 buffer 的 `[100,132)`；某参数位于 `[106,117)`，参数自身长度为 `11`。

| rank | rank 的 `gbuf_world` 所有权 | 与参数交集 | `gbuf_world_in_bucket` | `gbuf_local` | `param` |
|---|---|---|---|---|---|
| 0 | `[100,108)` | `[106,108)` | `[6,8)` | `[6,8)` | `[0,2)` |
| 1 | `[108,116)` | `[108,116)` | `[8,16)` | `[0,8)` | `[2,10)` |
| 2 | `[116,124)` | `[116,117)` | `[16,17)` | `[0,1)` | `[10,11)` |
| 3 | `[124,132)` | 空 | — | — | — |

该参数由三个 rank 更新。checkpoint 或调试工具若按“参数属于哪个 rank”建表会得到错误模型；正确问题是“参数的哪个扁平区间属于哪个 rank”。

## 7. 参数组与 dtype 路径

### 7.1 五组内部列表

`_build_model_and_main_param_groups()` 为每个原始 optimizer group 建立：

| 列表 | 内容 | 是否是底层 Adam 参数 |
|---|---|---|
| `model_float16_groups` | 原始 FP16/BF16/FP8 model parameter 引用 | 否 |
| `model_fp32_groups` | 原始 FP32 model parameter 引用 | 否 |
| `shard_float16_groups` | 低精度 model parameter 的 local view | 否，用于 model/main 对齐 |
| `shard_fp32_groups` | FP32 model parameter 的 local view | 是 |
| `shard_fp32_from_float16_groups` | 从低精度 local view clone 的 FP32 main shard | 是 |

底层 `optimizer.param_groups` 最终只包含后两类 FP32 shard。`model_param_group_index_map` 保存 `(group_index, group_order)`，既用于训练期找到 main parameter，也用于 checkpoint 恢复 Torch optimizer 的扁平 state 顺序。

### 7.2 形状关系

对某参数本地片段长度 `s`：

```text
model_param.shape                         = S_i
model_param.view(-1).shape                = [n_i]
shard_model_param.shape                   = [s]
shard_main_param.shape                    = [s]
shard_main_param.grad.shape               = [s]
optimizer.state[main]["exp_avg"].shape    = [s]
optimizer.state[main]["exp_avg_sq"].shape = [s]
```

参数的原始多维形状只由模型保留；optimizer 内部统一使用一维 shard。这也是 checkpoint 的 `flattened_range` 必不可少的原因。

### 7.3 TP 属性与共享参数

新建 view/clone 后，代码通过 `tensor_parallel.copy_tensor_model_parallel_attributes()` 复制 TP metadata，并传播可选的 `shared` 属性。缺失这些属性会影响 shared/TP duplicate 过滤、checkpoint metadata 或梯度 norm 去重。新增参数 wrapper 时不能只复制数值。

## 8. 一次训练更新的数据流

### 8.1 端到端过程

```mermaid
sequenceDiagram
    participant S as Pipeline schedule
    participant A as Autograd / DDP hook
    participant BG as BucketGroup
    participant O as DistributedOptimizer
    participant M as MixedPrecisionOptimizer
    participant Adam as Adam local shards
    participant F as Next forward

    loop 前 M-1 个 microbatch
        S->>A: backward under no_sync
        A->>A: param.grad 累加到 main_grad
    end
    S->>A: 最后一个 microbatch backward
    A->>BG: register_grad_ready(param)
    BG->>BG: reduce_scatter [B] → [L]
    S->>BG: finish_grad_sync() / wait
    S->>O: step()
    O->>M: prepare_grads()
    M->>O: local main_grad slice → FP32 shard.grad [s]
    M->>M: unscale + found_inf all_reduce(MAX)
    alt 出现 Inf/NaN
        M-->>S: 跳过 Adam 与参数同步
    else 梯度有限
        M->>M: global norm / clip / zero count
        M->>Adam: step() 更新 param + moments [s]
        Adam-->>O: updated FP32 main shards
        O->>BG: main shard → bucket.param_data local interval
        O->>O: FP8 scale_inv / amax（若存在）
        alt overlap_param_gather = false
            O->>BG: 同步 all_gather [L] → [B]
        else overlap_param_gather = true
            O-->>S: 延迟或显式派发 AG
            F->>BG: forward pre-hook 等待当前 bucket<br/>并预取下一 bucket
        end
        BG-->>F: 完整参数可读
    end
```

### 8.2 梯度 copy：`_copy_model_grads_to_main_grads()`

梯度 RS 由 DDP 完成，不在 optimizer 中完成。RS 后：

```python
model_grad = model_param.main_grad
shard_model_grad = model_grad.view(-1)[param_range.start:param_range.end]
shard_main_param.grad = shard_model_grad.float()
```

这里使用 `param` 坐标，而不是 `gbuf_local`：`model_param.main_grad` 已是参数形状 view。对 FP32 参数也建立同样的 `.grad` 引用；它们不是完整 gradient。

### 8.3 mixed-precision 预处理

`MixedPrecisionOptimizer.prepare_grads()` 在 local shard 上执行：

1. model gradient → FP32 main shard gradient；
2. 若存在 grad scaler，调用 fused foreach op 做 unscale 与非有限检查；
3. 对 `found_inf[1]` 执行 `all_reduce(MAX)`；
4. 更新 constant/dynamic scaler；任一相关 rank 发现 Inf/NaN 时所有 rank 一致跳步。

`DistributedOptimizer.get_grad_stats_parallel_group()` 返回 `None`，PyTorch 将其解释为默认 world group。因为每个 DP rank 持有不重叠 shard，而 TP/PP/EP 维度也参与全局训练，norm、zero count 与 overflow 决策不能只在 local DP shard 内独立完成。

### 8.4 Adam 更新与参数回写

底层 Adam 只看到 `[s]` FP32 main shard。更新后 `_copy_main_params_to_model_params()`：

1. 用 `gbuf_world_in_bucket` 定位 `bucket.param_data` 中的本地所有权区间；
2. 把 FP32 main shard cast/copy 到模型 dtype；
3. 对 FP8 参数调用 `cast_to_fp8(..., out=shard_model_param.view(1,-1))`；
4. DDP 参数 AG 将各 rank 的 `[L]` 拼成完整 `[B]`；
5. 因模型参数是 `param_data` 的 view，AG 完成后无需逐参数二次 copy。

`_copy_model_params_to_main_params()` 则用于只加载模型权重或 finetuning 重载：它绕过 buffer，直接按 `param` range 将模型 slice 刷新到 FP32 main shard。

## 9. 进程组与通信原语

| 目的 | 进程组 | 原语 | 输入 → 输出形状 | 发起方 |
|---|---|---|---|---|
| dense/expert 梯度分片 | 对应 buffer 的 intra DistOpt DP group | `reduce_scatter(SUM/AVG)` | 每 rank `[B]` → `[L=B/D]` | `_ParamAndGradBucketGroup.start_grad_sync()` |
| partial DistOpt 多实例补充归约 | inter-instance group | `all_reduce` | `[L]` → `[L]` | bucket group；仅多实例路径 |
| 更新后参数重组 | intra DistOpt DP group | `all_gather_into_tensor` | `[L]` → `[B]` | `_ParamAndGradBucketGroup.start_param_sync()` |
| Inf/NaN 一致性 | 默认 world group | `all_reduce(MAX)` | `[1]` → `[1]` | `MixedPrecisionOptimizer` |
| global norm / zero count | DistOpt 默认 world group | `all_reduce(SUM)` | 标量统计 | optimizer clip/stats helper |
| FP8 `amax_history` | `DistributedOptimizer.data_parallel_group` | `all_reduce(MAX)` | `[n_fp8]` → `[n_fp8]` | `_update_fp8_scale_inv_and_amax()` |
| DP-zero checkpoint 保存 | Gloo DP group | CPU `gather` 到 group rank 0 | `D × [L]` → `[B]`，再去 padding | `get_parameter_state_dp_zero()` |
| DP-zero checkpoint 加载 | Gloo DP group | CPU `scatter` | padding 后 `[B]` → `[L]` | `load_parameter_state_from_dp_zero()` |

必须区分三类 rank：

- **global rank**：进程在整个 job 中的编号；
- **process-group local rank**：`torch.distributed.get_rank(group)`，用于选择 bucket 的第 `r` 个 shard；
- **`data_parallel_group_idx` / `distributed_optimizer_instance_id`**：checkpoint key 与 replica metadata 的逻辑编号，不是 slice 起点。

不要用 global rank 代替 group-local rank 计算 `[rL,(r+1)L)`。dense、expert、CP-inclusive DP 和 partial DistOpt 的成员集合可能不同，组语义见 [并行运行时配置](parallel_runtime_configuration.md)。

## 10. bucket、流水线与通信时序

### 10.1 backward 与 microbatch 累加

前 `M-1` 个 microbatch 通常位于 DDP `no_sync()` 中，只累加 `param.main_grad`。最后一个 microbatch 使 bucket group 的参数全部 ready，才可异步 RS。pipeline 在进入 optimizer 前必须调用 `finish_grad_sync()`；否则 `_copy_model_grads_to_main_grads()` 可能读取尚未完成的 local shard。

具体的 autograd hook、`no_sync()`、shared embedding bucket 与 PP/VPP 顺序见 [分布式数据并行](distributed_data_parallel.md)，这里的 optimizer 契约只有一条：

```text
finish_grad_sync happens-before DistributedOptimizer.step
```

### 10.2 参数 AG 不重叠

`ddp_config.overlap_param_gather=False` 时，`DistributedOptimizer.step_with_ready_grads()` 在 Adam update 与 local shard 回写后，对每个 model chunk 调用 `model_chunk.start_param_sync()`。该调用同步完成所有必要 AG，`step()` 返回时模型参数已经完整。

```text
RS 完成 → copy grad → Adam → local param write → blocking AG → next forward
```

### 10.3 参数 AG 与下一轮 forward 重叠

`overlap_param_gather=True` 时，optimizer step 不做 bulk synchronous AG。参数可通过以下入口派发：

- DDP forward pre-hook 在模块即将读取参数时调用 `finish_param_sync()`；尚未派发则先派发当前 bucket，等待后链式预取下一 bucket；
- pipeline 或包装层可显式调用 `start_param_sync()` 对齐时序；
- 若同时启用 `overlap_param_gather_with_optimizer_step`，工厂把首个 model chunk 拆成独立 optimizer，`ChainedOptimizer.step_with_ready_grads()` 更新它后立即 `start_param_sync(force_dispatch=True)`，再继续更新其余 optimizer。

最后一种路径形成：

```mermaid
sequenceDiagram
    participant O0 as Optimizer(chunk 0)
    participant AG as Param AG(chunk 0)
    participant OR as Remaining optimizers
    participant F as Next forward

    O0->>O0: Adam 更新 + 写 local shard
    O0->>AG: start_param_sync(force_dispatch=True)
    par 通信
        AG->>AG: async all_gather
    and 计算
        O0->>OR: 继续 Adam 更新其余 chunks/expert
    end
    F->>AG: pre-hook 等待当前 bucket
    AG-->>F: 参数完整
```

这与 backward 的 `overlap_grad_reduce` 是两套独立 overlap。一个控制 gradient RS 与 backward 重叠，另一个控制 parameter AG 与 optimizer/next forward 重叠。

### 10.4 参数可见性规则

启用 param-gather overlap 后，在 pre-hook 确认当前 bucket 完成前，外部代码不应随意读取完整 `model_param.data`。安全访问完整权重的代码应进入 DDP 提供的同步/禁用 forward-hook 生命周期，而不是仅凭 optimizer `step()` 已返回来判断参数完整。

## 11. FP8 参数路径

FP8 不改变 range 算法，但改变 storage、初始化与回写：

1. DDP 为 FP8 参数使用真实 storage dtype `torch.uint8` 建 `param_data`，而参数对象可能暴露 BF16 等“假 dtype”；
2. 若参数保留 `get_high_precision_init_val()`，构造 FP32 main shard 时优先从高精度初始化值切片，避免训练开始时先经 FP8 量化造成精度损失；
3. 更新后 FP32 main shard 可 cast 到 FP8 并直接写入 bucket local slice；
4. `_update_fp8_scale_inv_and_amax()` 打包所有 scale/amax，更新 reciprocal `scale_inv`，并在 DP group 上对 amax 做 `MAX`；
5. 参数 transpose cache 会被 reset，避免继续使用更新前缓存；
6. `--fp8-param-gather` 会把 FP8 weight 与 BF16/FP16 bias 放进不同 buffer。加载旧的合并 checkpoint 时，`split_state_dict_if_needed()` 按原参数次序拆分 `param`、`exp_avg`、`exp_avg_sq`。

FP8 cast 输入/输出均临时视为 `[1,s]`，但 optimizer state 仍是 FP32 `[s]`。Transformer Engine 算子和 metadata 的更完整说明见 [Transformer Engine 集成](transformer_engine_integration.md)。

## 12. checkpoint 架构

### 12.1 common state 与 parameter state 分离

`DistributedOptimizer.state_dict()` 只保存 DP-rank 无关状态：

- 底层 optimizer parameter-group 超参数，不保存其中的 `params` index；
- grad scaler state；
- native PyTorch fallback 所需的共享 `step`。

它不保存 `param`、`exp_avg`、`exp_avg_sq`，因为这些 tensor 的长度和内容取决于当前 DP rank 的 bucket slice。参数相关状态由 `sharded_state_dict()` 按 `sharding_type` 追加。

加载 common state 时，如果底层 Adam 尚未物化 state，`load_state_dict()` 会根据每个 local range 的 `numel=s` 先分配空的 FP32 `exp_avg[s]` 与 `exp_avg_sq[s]`，恢复 Torch optimizer 的 `group_index/group_order/state_order`，随后再由 parameter-state loader 覆盖真实数据。这样可以避免重复重新分配造成显存碎片。

### 12.2 三种 `sharding_type`

```mermaid
flowchart TD
    E["DistributedOptimizer.sharded_state_dict()"]
    T{"sharding_type"}
    M["fully_sharded_model_space<br/>默认、推荐"]
    B["fully_sharded_bucket_space<br/>已弃用"]
    Z["dp_zero_gather_scatter<br/>兼容/简单路径"]
    MM["复用 model ShardedTensor metadata<br/>支持 TP/PP reshard"]
    BB["直接保存 local bucket slices<br/>零额外通信"]
    ZZ["Gloo gather 到 DP rank 0<br/>保存 CPU world buffers"]

    E --> T
    T --> M --> MM
    T --> B --> BB
    T --> Z --> ZZ
```

| 类型 | checkpoint 坐标系 | 保存时通信 | TP/PP 变化 | 状态 |
|---|---|---|---|---|
| `fully_sharded_model_space` | 模型参数全局形状 + `flattened_range` | 无额外 DP gather | 支持，交由分布式 checkpoint 重分片 | 默认、推荐 |
| `fully_sharded_bucket_space` | DistOpt bucket local shard | 无额外通信 | 强依赖相同 bucket/layout | 已弃用 |
| `dp_zero_gather_scatter` | DP rank 0 上去 padding 的 buffer world tensor | CPU Gloo gather/scatter | 固定结构、转换成本较高 | 兼容路径 |

### 12.3 `fully_sharded_model_space`

`sharded_param_state_fs_model_space()` 先从 `model_sharded_state_dict` 建立：

```text
model_param object identity → ShardedTensor / ShardedTensorFactory metadata
```

然后为每个 local shard 的 `fp32_param`、`exp_avg`、`exp_avg_sq` 复制模型 metadata，并替换：

```text
key             = optimizer.state.<state_key>.<model_sharded_key>
data            = local state tensor [s]
flattened_range = slice(param_range.start, param_range.end)
replica_id      = (model PP replica, model TP replica, distributed_optimizer_instance_id)
```

全局 shape 与 axis fragmentation 继承模型参数，因此 checkpoint planner 能把 optimizer shard 当作模型参数同构的 FP32 字段处理。加载时按生成时完全相同的 `param_idx` 遍历顺序，把 state tensor copy 回当前 local Adam shard。

该路径依赖 **模型参数对象身份**：传入的 `model_sharded_state_dict` 必须由当前 model parameters 生成；复制或替换 parameter 对象却仍传旧 metadata 会触发 “param not in model_sharded_state_dict”。

### 12.4 `fully_sharded_bucket_space`

这一表示直接暴露内部 bucket：对每个 `gbuf_idx/dtype/bucket_idx/state_key` 构造全局一维 `ShardedTensor`。

设 local bucket 长度为 `L`：

```text
local_shape       = [L]
global_shape      = [D * L] = [B]
global_offset     = [r * L]
flattened_range   = slice(gbuf_local_start, gbuf_local_end)
axis_fragmentation = (D,)
```

参数 slice 之间及 bucket 尾部会插入临时 padding tensor，保证 checkpoint 全局 `[B]` 被完整覆盖；`padding` 标志用 `LocalNonpersistentObject` 保存，不作为持久 tensor。加载时去掉 padding，再按 bucket 中的相同参数顺序 copy。

优点是无 gather、无额外中间 buffer；缺点是 checkpoint 与当前 bucket 大小、参数顺序和 padding 强耦合，因此 v0.10 已标记弃用。

### 12.5 `dp_zero_gather_scatter`

保存时，每个 rank 为每个 bucket 和 state key 建 CPU `[L]`：

```text
param[L], exp_avg[L], exp_avg_sq[L]
```

使用 `gbuf_local` 把参数 state 填入对应 local 区间，然后 Gloo `gather` 到 DP group rank 0，按 rank 顺序拼成 `[B]`，裁掉 bucket padding，再把所有 bucket 合并成 buffer 级 `[numel_unpadded]`。

加载执行逆过程：rank 0 从 coalesced world tensor 取当前 bucket 的 unpadded 区间，在尾部补到 `[B]`，切成 `D` 个 `[L]` 后 `scatter`；各 rank 再用 `gbuf_local` copy 到本地 main parameter 和 Adam state。

这条路径简单且便于旧格式转换，但 rank 0 有 CPU 内存峰值，保存/加载还有额外 gather/scatter。生产新 checkpoint 应优先 `fully_sharded_model_space`。

### 12.6 旧格式边界

`load_parameter_state_from_dp_zero_legacy()` 与 `_update_legacy_world_tensors()` 仅把 2024-02-13 之前的旧 bucket 表达重排为当前格式。它们属于 `megatron/core` 的兼容代码，可以用于 checkpoint 转换；不要据此引用或复用 `legacy` 目录的 optimizer、model 或 pipeline 实现。

## 13. `OptimizerConfig` 与 DDP 配置的职责

本模块直接关心的 `OptimizerConfig` 字段：

| 字段 | 对分片路径的影响 |
|---|---|
| `optimizer` | 工厂选择 Adam/SGD；v0.10 DistOpt 实际要求 Adam |
| `use_distributed_optimizer` | 选择 `DistributedOptimizer` wrapper |
| `fp16` / `bf16` / `params_dtype` | 决定模型 dtype、main parameter clone 与 scaler 规则 |
| `loss_scale` / dynamic-scale 字段 | 决定 unscale、Inf/NaN 与跳步 |
| `adam_beta1/2`、`adam_eps`、`weight_decay`、`lr` | 传给底层 Adam，作用于 local shard |
| `clip_grad` / `log_num_zeros_in_grad` | 在 FP32 local main gradients 上做全局统计 |
| `overlap_param_gather_with_optimizer_step` | 触发首 model chunk optimizer 拆分和 optimizer-compute/AG overlap |
| `timers` / `barrier_with_L1_time` | 为 copy、unscale、step、AG 等阶段计时 |

以下关键开关来自 `DistributedDataParallelConfig`，不是本 dataclass：

- `overlap_grad_reduce`：backward 时异步启动 gradient collective；
- `overlap_param_gather`：参数 AG 与下一轮 forward 重叠；
- `bucket_size`：影响 bucket 数量、range map 与通信粒度；
- `grad_reduce_in_fp32`：决定 grad buffer dtype；
- `num_distributed_optimizer_instances`：决定 intra/inter instance 通信；
- `average_in_collective`：决定 RS/AR 的 `SUM`/`AVG` 与预缩放。

不要只检查 `OptimizerConfig` 就推断完整通信路径。两类配置在工厂与 DDP 包装阶段汇合，详见 [分布式数据并行](distributed_data_parallel.md)。

## 14. 关键不变量

修改实现时至少保持以下条件：

```text
1. bucket.grad_data.numel() % shard_group_size == 0
2. 每个 model_param 只属于一个 bucket
3. 同一 model_param 可出现在多个 DP rank 的 param_map，但 slice 不重叠
4. 四种 Range 长度相同，且都位于各自容器边界内
5. local main parameter、gradient 和所有 per-param optimizer state 同形 [s]
6. 底层 Adam param_groups 的 group 顺序与 model_param_group_index_map 一致
7. finish_grad_sync 在 optimizer 读取 local gradient 前完成
8. local main shard 在 param AG 启动前写入 bucket.param_data
9. forward 读取参数前，对应 param AG 已完成
10. checkpoint 的 unpadded numel 与当前 buffer 相符，或由 model-space reshard 明确转换
```

调试时建议对每个本地 param slice 打印以下最小元组，而不是打印完整 tensor：

```text
(global_rank, group_local_rank, gbuf_idx, bucket_idx,
 gbuf_world, gbuf_world_in_bucket, gbuf_local, param,
 model_shape, local_numel, dtype)
```

## 15. 易错点与排障

### 15.1 range 与形状

1. **把 `end` 当闭区间**：所有 range 都是 `[start,end)`；多加一个元素会造成 shard 重叠或越界。
2. **混用 bucket/world/local/param 坐标**：gradient slice 通常用 `param`，checkpoint local buffer 用 `gbuf_local`，写 AG 输入用 `gbuf_world_in_bucket`。
3. **假设参数不能跨 DP shard**：大参数常跨 rank；state schema 必须支持 `flattened_range`。
4. **按 `numel_unpadded` 做 RS**：collective 使用 padded `B`；只有 checkpoint coalescing 才去 padding。
5. **改变 bucket 顺序却不更新 map**：`param_index_map`、`bucket.offset`、`gbuf_ranges` 和 checkpoint 遍历顺序必须同步改变。

### 15.2 进程组与 collective

1. **用 global rank 计算 local shard**：必须使用 ownership process group 的 local rank。
2. **把 Gloo checkpoint group 用到训练关键路径**：RS/AG 应使用设备通信组；Gloo 仅承载 CPU gather/scatter。
3. **遗漏 `finish_grad_sync()`**：async RS handle 未收口会产生旧/部分 gradient。
4. **参数 AG 重复派发**：bucket group 维护 `param_gather_dispatched` 与 handle；绕过其状态机会 assertion 或覆盖通信。
5. **混淆 partial DistOpt 两级通信**：实例内 RS 只完成分片，多个 optimizer instance 还需实例间 AR。

### 15.3 optimizer 与精度

1. **绕过 wrapper 调底层 `optimizer.step()`**：会跳过 model→main grad copy、unscale、global overflow、copy-back 与 AG。
2. **FP16 无 grad scaler**：`MixedPrecisionOptimizer` 明确断言 FP16 必须有 scaler；BF16 才允许 `None`。
3. **给 Adam 完整参数和 local state 混用**：底层 parameter 与两个 moment tensor 必须全部是同一 `[s]`。
4. **只复制数值、不复制 TP/shared 属性**：会破坏去重和 checkpoint 语义。
5. **将 optimizer 选成 SGD**：v0.10 `DistributedOptimizer` 构造会因 Adam-only 断言失败。

### 15.4 checkpoint

1. **默认使用已弃用 bucket-space**：新 checkpoint 使用 `fully_sharded_model_space`。
2. **模型 state dict 与 optimizer 参数对象不一致**：model-space 通过对象 identity 匹配 metadata。
3. **加载时 group/order 改变**：Torch optimizer 的 integer state index 需要 `model_param_group_index_map` 重建，不能按字典偶然顺序猜测。
4. **忽略 padding metadata**：DP-zero 加载前必须恢复 `[B]` 再 scatter；bucket-space 必须完整覆盖 padding。
5. **把旧格式兼容代码当新格式规范**：legacy loader 只用于转换，不能作为新保存路径。

## 16. 贡献与修改指南

### 16.1 修改 range 或 buffer 布局

先明确修改发生在哪个坐标系，再同步检查：

1. `_ParamAndGradBuffer.param_index_map` 和 `bucket.offset`；
2. `_build_model_gbuf_range()` 的 `[B/D]` 所有权；
3. `_build_model_gbuf_param_range_map()` 的四坐标转换；
4. model/main grad copy 与 main/model param copy；
5. 三种 checkpoint 表达中的 `flattened_range`、offset 与 padding；
6. shared embedding、FP8 weight/bias 分 buffer 和 expert buffer。

不要让 optimizer 自己重新推导 DDP 的参数排列；应保持 DDP buffer metadata 是唯一布局来源。

### 16.2 新增 optimizer state 字段

若为 Adam 增加逐参数 state，例如额外统计量 `x`：

- 其 local shape 必须是 `[s]`，或明确声明为 common/non-parameter state；
- `get_parameter_state_dp_zero()`、DP-zero load、bucket-space 和 model-space 都要成对保存/加载；
- common scalar state 不应被错误复制到每个 flattened shard；
- native PyTorch fallback 的 `step` 仍需保持所有参数共享；
- 测试空 state 的 lazy allocation 与已初始化 state 的无重分配路径。

当前代码若新增任意 per-param tensor key，不能只依赖 `**optim_state` 自动传播：DP-zero 路径显式枚举 `param/exp_avg/exp_avg_sq`，需要同步扩展。

### 16.3 修改 overlap

任何新的提前派发点都要证明 happens-before：

```text
gradient RS complete
  → Adam reads grad
  → Adam writes local main param
  → local param copied/cast into bucket.param_data
  → AG reads local_data_view
  → forward reads full param
```

同时验证 `param_gather_handle`、`param_gather_dispatched`、`next_param_gather_bucket_group` 和 CUDA stream wait。不能仅凭 `async_op` 的值推断是否存在 stream overlap。

### 16.4 建议测试矩阵

| 维度 | 至少覆盖 |
|---|---|
| DP shard group | `D=1,2,4`；参数完全位于、跨越、完全不位于当前 shard |
| bucket | 单 bucket、多 bucket、尾部 padding、参数间 alignment、shared embedding 独立 bucket |
| dtype | FP32、FP16+dynamic scale、BF16 无 scaler、FP8 param gather on/off |
| overlap | grad reduce on/off × param gather on/off × optimizer-step overlap on/off |
| 模型结构 | 单 chunk、PP、多 VPP chunk、dense+expert `ChainedOptimizer` |
| partial DistOpt | 单实例、多实例的 intra RS + inter AR |
| overflow | 任一 rank Inf/NaN 时所有 optimizer 一致跳步且参数不分叉 |
| checkpoint | 三种 sharding type save/load；默认 model-space 改 TP/PP 后 reshard |
| 恢复 | state 未初始化/已初始化、只加载 model 后 `reload_model_params()`、旧 DP-zero 格式转换 |

数值测试除最终 loss 外，还应逐项比较：local main shard、`exp_avg`、`exp_avg_sq`、AG 后完整参数，以及 padding 区域是否被误当成真实参数。

## 17. 建议阅读顺序

按“布局 → 更新 → 通信 → checkpoint”阅读最容易建立完整模型：

1. `Range`：确认半开区间和 `normalize()`；
2. `DistributedOptimizer._build_model_gbuf_range()`：理解 bucket 如何按 group-local rank 等分；
3. `_build_model_gbuf_param_range_map()`：掌握四种坐标；
4. `_build_model_param_gbuf_map()` 与 `_build_optimizer_group_ranges()`：看模型参数身份如何映射到 local optimizer order；
5. `_build_model_and_main_param_groups()`：看 dtype 分支和 FP32 main shard；
6. `_copy_model_grads_to_main_grads()`、`_copy_main_params_to_model_params()`：连接 RS、Adam 与 AG；
7. `MixedPrecisionOptimizer.prepare_grads()`、`step()`、`step_with_ready_grads()`：理解 overflow、clip 与更新骨架；
8. `_ParamAndGradBucketGroup.start/finish_grad_sync()` 和 `start/finish_param_sync()`：理解 collective 与 handle；
9. `DistributedOptimizer.step_with_ready_grads()`：理解同步/异步 param gather 分支；
10. `sharded_state_dict()` 与三个 `sharded_param_state_*()`：最后阅读 checkpoint 坐标转换。

如果先读 checkpoint 而没有四坐标模型，`flattened_range`、padding 和 replica metadata 会显得无规律；先手算第 6.4 节的跨边界例子更高效。

## 18. 相关模块文档

- [优化模块总览](optimization.md)：optimizer、scheduler 与训练更新全景；
- [优化器核心](optimization_optimizer_core.md)：工厂、parameter groups、mixed precision、grad scaler 与 `ChainedOptimizer`；
- [分布式数据并行](distributed_data_parallel.md)：连续 buffer、bucket、autograd hook、RS/AG、forward pre-hook 与 PP/VPP 时序；
- [并行运行时配置](parallel_runtime_configuration.md)：DP/CP/TP/PP/EP、partial DistOpt process-group 构造与 rank 语义；
- [Transformer Core](transformer_core.md)：`MegatronModule`、model chunk 与参数属性；
- [Transformer Engine 集成](transformer_engine_integration.md)：FP8 tensor、scaling metadata 与 cast 算子。
