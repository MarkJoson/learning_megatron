# Microbatch 数量调度（Megatron Core v0.10）

`microbatch_scheduling` 负责把“本次 optimizer step 希望覆盖多少全局样本”转换为“每个 data-parallel replica 需要顺序执行多少个 microbatch”。模块的核心输出是整数 `M = num_microbatches`；训练循环把 `M` 交给 MCore 的 forward/backward schedule，后者才真正执行无流水线、非交错 1F1B 或交错 1F1B。

本文以源码标签 **`core_v0.10.0`** 为基线，只讨论 `megatron/core/num_microbatches_calculator.py` 及其进入 MCore 训练、流水线主线的调用关系。名称中的 “scheduling” 指 batch size 与 microbatch 数量规划；pipeline 时序实现位于 `megatron/core/pipeline_parallel/schedules.py`，本文只解释 `M` 如何驱动它，不混入 `megatron/legacy/` 的实现。

## 1. 设计动机

### 1.1 为什么需要 microbatch

一次性把 global batch 放入单个设备通常会超过显存。Megatron 将一个 optimizer step 拆成 `M` 个较小的 microbatch，在每个 data-parallel（DP）replica 内依次 forward/backward 并累积梯度，最后只执行一次参数更新。这样可以独立调节：

- `micro_batch_size`：单次 forward/backward 的局部 batch 维，直接影响激活显存；
- `num_microbatches`：梯度累积次数，影响一个 optimizer step 覆盖的样本数和 pipeline bubble；
- `data_parallel_size`：同时处理不同样本的 replica 数，影响全局吞吐与梯度通信规模。

设：

- `m` = `micro_batch_size`；
- `D` = `data_parallel_size`；
- `M` = `num_microbatches`；
- `G_run` = 当前真正执行的 global batch size。

核心不变量是：

```text
G_run = m × D × M
M     = G_run / (m × D)
```

每个 DP replica 在一个 optimizer step 内处理 `m × M` 个样本；同一 replica 内的 TP、PP、CP、EP ranks 是协作计算同一批样本，**不能再次乘入 global batch size**。

### 1.2 为什么要集中计算 `M`

训练循环、学习率/样本数调度、loss 归一化和 pipeline schedule 必须看到相同的 `M`。若各调用点各自计算，容易出现以下不一致：

- pipeline 执行了 `M₁` 个 microbatch，但 optimizer scheduler 按 `M₂` 个样本推进；
- 某些 rank 因配置差异采用不同 `M`，P2P send/recv 次数不对称而挂起；
- batch-size ramp-up 后 loss 缩放、checkpoint 边界和已消费样本数不同步。

因此 v0.10 使用一个进程内全局 calculator，并通过薄封装 getter/update 函数提供单一事实来源。它不通过 collective 自动同步；所有 ranks 仍必须以相同参数初始化，并传入相同的 `consumed_samples`。

### 1.3 为什么区分名义 batch 与实际 batch

严格模式要求 `G % (m × D) == 0`。兼容模式 `decrease_batch_size_if_needed=True` 则把不能整除的名义值向下取整：

```text
G_run = floor(G / (m × D)) × (m × D)
```

模块同时保存：

- `current_global_batch_size`：ramp schedule 当前要求的**名义**值；
- `current_running_global_batch_size`：本 step 真正能执行的值；
- 两者之差：训练循环记入 `skipped_train_samples`。

这个区分避免了半个 microbatch 或不同 DP replica 样本数不等的情况，但意味着监控和停止条件必须明确使用哪一种口径。

## 2. 系统位置与依赖架构

```mermaid
flowchart TB
    Args["训练参数<br/>global_batch_size / micro_batch_size<br/>data_parallel_size / rampup_batch_size"]
    GV["training.global_vars<br/>set_global_variables()"]
    Calc["num_microbatches_calculator.py<br/>进程内全局 calculator"]
    State["M, G_current, G_run, m"]
    Loop["training.train() / train_step()"]
    Selector["get_forward_backward_func()"]
    NoPP["forward_backward_no_pipelining"]
    PP1["non-interleaved 1F1B"]
    PPV["interleaved 1F1B"]
    P2P["PP activation / gradient P2P"]
    DDP["DP gradient all-reduce<br/>或 reduce-scatter"]
    Opt["optimizer.step()<br/>参数调度器按样本数推进"]
    PS["parallel_state<br/>D、P、rank、process groups"]
    MPC["ModelParallelConfig<br/>pipeline dtype / overlap / SP"]

    Args --> GV --> Calc --> State --> Loop
    Loop --> Selector
    Selector -->|P = 1| NoPP
    Selector -->|P > 1, V is None| PP1
    Selector -->|P > 1, V > 0| PPV
    PP1 --> P2P
    PPV --> P2P
    NoPP --> DDP
    PP1 --> DDP
    PPV --> DDP
    DDP --> Opt
    PS --> GV
    PS --> Selector
    PS --> P2P
    MPC --> PP1
    MPC --> PPV
    MPC --> P2P
```

依赖边界：

- calculator 只依赖 Python 标准库，不导入 `torch.distributed` 或 `parallel_state`；`data_parallel_size` 以普通整数传入。
- `parallel_state` 决定 `D`、物理 PP size `P`、virtual PP size `V` 及 PP process group。拓扑创建见 [并行运行时配置](parallel_runtime_configuration.md)。
- pipeline schedule 消费 `M`，并通过相邻 stage P2P 传 activation/gradient；相关 `ModelParallelConfig` 字段也见 [并行运行时配置](parallel_runtime_configuration.md)。
- DP wrapper 在 microbatch 累积阶段抑制或延迟梯度通信，末尾完成 all-reduce/reduce-scatter。buffer 与 bucket 细节见 [分布式数据并行](distributed_data_parallel.md)。
- optimizer 每个 step 只更新一次，参数 scheduler 按实际处理样本数推进，详见 [优化器](optimization.md)。
- 数据集负责提供样本，不决定梯度累积次数；数据构建链见 [GPT 数据集流水线](gpt_dataset_pipeline.md)。

## 3. 入口符号与组件关系

唯一实现文件是 `megatron/core/num_microbatches_calculator.py`。

| 组件 | 入口符号 | 职责 | 关键调用关系 |
|---|---|---|---|
| 全局生命周期 | `init_num_microbatches_calculator()` | 首次构造全局 calculator；重复初始化会断言 | `set_global_variables()` → `init_*()` → `_configure_*()` → `_build_*()` |
| 重新配置 | `reconfigure_num_microbatches_calculator()` | 用新参数直接替换全局 calculator | `reconfigure_*()` → `_configure_*(init=False)` |
| 查询 API | `get_num_microbatches()` | 返回当前 `M` | getter → 全局实例 `.get()` |
| 查询 API | `get_current_global_batch_size()` | 返回当前名义 `G_current` | getter → 对象字段 |
| 查询 API | `get_current_running_global_batch_size()` | 返回可执行 `G_run` | getter → 对象字段 |
| 查询 API | `get_micro_batch_size()` | 返回固定的 `m` | getter → 对象字段 |
| 动态更新 | `update_num_microbatches()` | 根据累计样本更新 ramp 状态 | `train()` / checkpoint restore → `update_*()` → 多态 `.update()` |
| 清理 | `destroy_num_microbatches_calculator()`、`unset_num_microbatches_calculator()` | 将全局引用设为 `None`，便于测试或多次运行 | 训练 teardown / 测试 fixture → 清理函数 |
| 抽象基类 | `NumMicroBatchesCalculator` | 统一四个状态字段与 getter，声明 `update()` | 两个具体 calculator 继承 |
| 常量策略 | `ConstantNumMicroBatchesCalculator` | 构造时计算一次 `M`，之后 `update()` 无操作 | `_build_*()` 在 `rampup_batch_size is None` 时构造 |
| Ramp 策略 | `RampupBatchsizeNumMicroBatchesCalculator` | 依据 `consumed_samples` 阶梯增加 `G_current` 与 `M` | `_build_*()` 解析三元组后构造；构造器调用 `update(0)` |

内部 `_GLOBAL_NUM_MICROBATCHES_CALCULATOR` 是**每个 Python 进程各自一份**的 singleton，而不是跨 rank 共享对象。`rank` 参数只控制 rank 0 日志，不参与数值计算或同步。

```mermaid
classDiagram
    class NumMicroBatchesCalculator {
        <<abstract>>
        num_micro_batches
        current_global_batch_size
        micro_batch_size
        current_running_global_batch_size
        get()
        get_current_global_batch_size()
        get_micro_batch_size()
        get_current_running_global_batch_size()
        update(consumed_samples, consistency_check, verbose)
    }
    class ConstantNumMicroBatchesCalculator {
        update(...)
    }
    class RampupBatchsizeNumMicroBatchesCalculator {
        global_batch_size
        data_parallel_size
        start_global_batch_size
        batch_size_increment
        ramup_samples
        rampup_samples_per_increment
        update(...)
    }
    NumMicroBatchesCalculator <|-- ConstantNumMicroBatchesCalculator
    NumMicroBatchesCalculator <|-- RampupBatchsizeNumMicroBatchesCalculator
```

## 4. 常量 global batch 的实现

当 `rampup_batch_size is None` 时，工厂构造 `ConstantNumMicroBatchesCalculator`。令除数：

```text
Q = micro_batch_size × data_parallel_size = m × D
```

### 4.1 严格模式

`decrease_batch_size_if_needed=False` 时：

```text
assert global_batch_size % Q == 0
G_current = G_run = global_batch_size
M = global_batch_size // Q
assert M >= 1
```

这使“配置值”“实际值”和“样本计数值”完全一致，适合正式训练。

### 4.2 向下取整模式

`decrease_batch_size_if_needed=True` 时：

```text
G_current = global_batch_size
G_run     = _round(global_batch_size, Q)
          = (global_batch_size // Q) * Q
M         = G_run // Q
assert M >= 1
```

例如 `global_batch_size=1000`、`m=8`、`D=16`，则 `Q=128`、`G_run=896`、`M=7`，每一步有 `104` 个名义样本不会执行。

```mermaid
flowchart TD
    In["G, m, D"] --> Q["Q = m × D"]
    Q --> Dec{"decrease_batch_size_if_needed?"}
    Dec -->|否| Div{"G % Q == 0?"}
    Div -->|否| Assert["AssertionError"]
    Div -->|是| Same["G_run = G"]
    Dec -->|是| Round["G_run = floor(G / Q) × Q"]
    Same --> M["M = G_run / Q"]
    Round --> M
    M --> Pos{"M >= 1?"}
    Pos -->|否| Assert
    Pos -->|是| Ready["状态固定；update() 为 no-op"]
```

常量 calculator 的 `update()` 是空实现；传入不同 `consumed_samples` 不会改变任何字段。

## 5. Batch-size ramp-up 的实现

`rampup_batch_size` 必须是三个整数：

```text
[start_global_batch_size, batch_size_increment, rampup_samples]
```

本文记作 `[G₀, ΔG, R]`，最终目标为构造参数 `G_max = global_batch_size`。

### 5.1 构造期约束

源码检查：

```text
G_max > 0
G₀ > 0
ΔG > 0
R >= 0
G_max - G₀ >= 0
(G_max - G₀) % ΔG == 0
```

随后计算：

```text
N = (G_max - G₀) // ΔG              # 增量次数
r = R / N                            # 每次增量跨越的样本数，Python float
```

构造器最后调用 `update(0, consistency_check=False, verbose=True)` 初始化当前状态。

### 5.2 更新规则

对累计已训练样本 `s = consumed_samples`：

```text
if s > R:
    G_current = G_max
else:
    k = int(s / r)
    G_current = G₀ + k × ΔG

Q = m × D

if decrease_batch_size_if_needed and G_current % Q != 0:
    G_run = floor(G_current / Q) × Q
else:
    G_run = G_current

M = G_run // Q
```

`consistency_check=True` 且未开启向下取整时，会断言当前 `G_current` 可被 `Q` 整除。训练循环先以 `False` 探测 `M` 是否变化并在变化边界保存 checkpoint，再以 `True` 做最终校验。

```mermaid
flowchart TD
    S["update(s)"] --> Done{"s > R?"}
    Done -->|是| Target["G_current = G_max"]
    Done -->|否| Step["k = int(s / r)<br/>G_current = G₀ + kΔG"]
    Target --> Check
    Step --> Check{"consistency_check 且<br/>未允许向下取整?"}
    Check -->|是且不可整除| Error["AssertionError"]
    Check -->|否/可整除| NeedRound{"允许取整且<br/>G_current % Q != 0?"}
    NeedRound -->|是| Running["G_run = floor(G_current / Q) × Q"]
    NeedRound -->|否| Equal["G_run = G_current"]
    Running --> Count["M = G_run // Q"]
    Equal --> Count
```

### 5.3 边界示例

配置：

```text
G₀=256, ΔG=256, G_max=1024, R=1536, m=8, D=8
Q=64, N=3, r=512
```

| `consumed_samples` | `k` / 分支 | `G_current` | `G_run` | `M` |
|---:|---:|---:|---:|---:|
| `0` | `0` | `256` | `256` | `4` |
| `511` | `0` | `256` | `256` | `4` |
| `512` | `1` | `512` | `512` | `8` |
| `1024` | `2` | `768` | `768` | `12` |
| `1536` | `3` | `1024` | `1024` | `16` |
| `1537` | `s > R` | `1024` | `1024` | `16` |

注意条件是 `s > R` 而不是 `s >= R`。在正常的 `R > 0`、`N > 0` 配置中，`s == R` 会由 `k == N` 恰好得到 `G_max`。

## 6. 从初始化到一次训练 step 的数据流

```mermaid
sequenceDiagram
    participant Init as initialize_megatron / global_vars
    participant Calc as 全局 calculator
    participant Train as train()
    participant Sched as MCore forward_backward_func
    participant DP as DDP / grad finalize
    participant Opt as optimizer + param scheduler

    Init->>Calc: init(rank, ramp, Gmax, m, D, decrease)
    Calc->>Calc: 构造 Constant 或 Rampup；计算初始 M
    loop 每个 training iteration
        Train->>Calc: update(consumed_train_samples, check=False)
        alt M 相比上一 iteration 增加
            Train->>Train: 在 ramp 边界保存 checkpoint（若配置 save）
        end
        Train->>Calc: update(consumed_train_samples, check=True)
        Train->>Calc: get_num_microbatches() -> M
        Train->>Sched: forward_backward(..., M, seq_length, m)
        loop M 个 microbatch
            Sched->>Sched: forward / backward，累计参数梯度
        end
        Sched->>DP: finalize_model_grads_func()
        DP-->>Sched: 梯度同步完成或已启动并收尾
        Train->>Opt: optimizer.step() 一次
        Train->>Opt: scheduler.step(increment=M×m×D)
        Train->>Train: consumed_train_samples += M×m×D
        Train->>Train: skipped += G_current-G_run
    end
```

关键事实：

1. `train_step()` 将 `get_num_microbatches()`、`args.seq_length` 和 `args.micro_batch_size` 一起传给 schedule。
2. optimizer 成功更新后，参数 scheduler 的 `increment` 是 `M × m × D`，即实际执行的 `G_run`。
3. `args.consumed_train_samples` 同样只增加 `G_run`；名义值与实际值的差记入 `args.skipped_train_samples`。
4. ramp 导致 `M` 增长时，训练循环在新形状/新累积长度开始前保存 checkpoint，便于恢复时保持 batch schedule 边界。
5. `update_train_iters()` 为 sample-based ramp 预估 iteration 数时使用 `get_current_global_batch_size()`，即名义值；开启向下取整时要特别审计计划 iteration 数与实际消费样本数的差异。

Checkpoint 恢复路径会在恢复 `consumed_train_samples` 后调用 `update_num_microbatches()`，使 calculator 回到相同 ramp 阶段。checkpoint 格式与跨并行度恢复见 [分布式检查点](distributed_checkpointing.md)。

## 7. `M` 如何驱动 MCore pipeline 时序

### 7.1 Schedule 选择

`get_forward_backward_func()` 读取 `parallel_state`：

| 条件 | 被选实现 | 模型表示 |
|---|---|---|
| 物理 PP size `P == 1` | `forward_backward_no_pipelining` | 单个 model chunk |
| `P > 1` 且 virtual PP size 未设置 | `forward_backward_pipelining_without_interleaving` | 每个物理 stage 一个 chunk |
| `P > 1` 且 virtual PP size 已设置 | `forward_backward_pipelining_with_interleaving` | 每个物理 stage 持有多个 chunk |

calculator 不关心上述分支；同一个 `M` 表示每个 pipeline replica 此 step 必须处理的**真实 microbatch 数**。交错 schedule 内部会把它展开为 `M × V` 个 virtual-microbatch/chunk 操作，但样本数仍是 `M × m`，不能再乘 `V`。

### 7.2 无 PP

`P == 1` 时，schedule 顺序处理 `M` 个 microbatch。训练态下每个 microbatch 执行 forward 与 backward；中间 microbatch 通常处于 DDP `no_sync`/延迟同步上下文，最后统一完成梯度同步。它没有 PP activation P2P。

### 7.3 非交错 1F1B

对 PP rank `p`（从 `0` 开始），warmup forward 数量为：

```text
warmup(p)   = min(P - p - 1, M)
steady(p)   = M - warmup(p)
cooldown(p) = warmup(p)       # 训练态 backward flush
```

例如 `P=3, M=4`：rank 0/1/2 分别先 warmup `2/1/0` 个 forward；随后进入 steady 1F1B，最后把尚未 backward 的 `2/1/0` 个 microbatch 排空。越靠前的 stage 需要保留越多尚未回传梯度的 activation。

```mermaid
flowchart LR
    W["Warmup<br/>只推进 forward<br/>填满 pipeline"]
    S["Steady<br/>send F / recv B<br/>计算 B / recv 下一 F"]
    C["Cooldown<br/>recv B / 计算 B / send B<br/>排空 pipeline"]
    G["finalize_model_grads<br/>DP/SP/embedding 同步收尾"]
    W --> S --> C --> G
```

steady phase 的关键组合原语是：

```text
send_forward_recv_backward(output)
backward_step(...)
send_backward_recv_forward(input_grad)
```

最后一个 steady iteration 与 cooldown 使用单向 `send_backward()` / `recv_backward()` 完成排空。v0.10 的非交错实现明确拒绝 `config.overlap_p2p_comm=True`。

### 7.4 交错 1F1B

设置 virtual pipeline 后，每个物理 rank 持有 `V = len(model)` 个 model chunk：

```text
total_virtual_microbatches = M × V
```

schedule 通过 `(microbatch_id, model_chunk_id)` 查找表安排执行。`config.microbatch_group_size_per_vp_stage = N` 控制同一 virtual stage 连续执行多少个 microbatch，并要求：

```text
P <= N <= M
M % N == 0，或余数 >= P
```

否则最后一组会产生 dependency bubble，源码直接报错。训练态 warmup 数为：

```text
warmup_virtual = (P - pipeline_rank - 1) × 2 + (V - 1) × N
warmup_virtual = min(warmup_virtual, M × V)
```

交错模式用更多、更细的 chunk 波次降低 bubble，并可结合 `overlap_p2p_comm`；但它不支持 encoder-decoder model，也不支持与 encoder 不同的 `decoder_seq_length`。`overlap_p2p_comm` 与 `batch_p2p_comm` 不能同时开启。完整配置约束见 [并行运行时配置](parallel_runtime_configuration.md)。

### 7.5 单个 microbatch 的跨 stage 依赖

下面表示依赖方向，而不是要求通信串行；实际 steady phase 会让不同 microbatch 的 forward、backward 和通信重叠。

```mermaid
sequenceDiagram
    participant P0 as PP rank 0
    participant P1 as PP rank 1
    participant P2 as PP rank 2 / last
    P0->>P1: send_forward(activation mb_i)
    P1->>P2: send_forward(activation mb_i)
    P2->>P2: loss + backward(mb_i)
    P2->>P1: send_backward(dActivation mb_i)
    P1->>P1: backward(mb_i)
    P1->>P0: send_backward(dActivation mb_i)
    P0->>P0: backward(mb_i)
```

## 8. 张量形状、进程组与通信原语

### 8.1 数据与 activation 形状

典型 GPT microbatch 的数据入口采用 batch-major：

```text
tokens / labels / loss_mask : [m, S]
position_ids                : [m, S]
```

进入 Transformer 与 PP P2P 的 hidden state 通常为 sequence-major：

```text
activation : [S_local, m, H]
```

其中：

```text
S_local = S / C
若 sequence_parallel=True，再有 S_local = S_local / T
```

- `H` 是完整 hidden size；PP 沿 layer 切分，不沿 hidden 维切这个边界张量。
- `C` 是 context-parallel world size。
- `T` 是 tensor-parallel world size；只有 sequence parallel 路径才在 schedule 的 P2P shape 上再除以 `T`。
- `m` 始终是本 calculator 保存的 `micro_batch_size`，ramp-up 改变 `M`，不会改变单次 P2P tensor 的 batch 维。

对于 `ModelType.encoder_and_decoder`，非交错 schedule 可能传两个张量：decoder activation `[S_dec_local, m, H]` 与供 cross-attention 使用的 encoder activation `[S_enc_local, m, H]`。模型类型枚举与 split rank 语义见 [并行运行时配置](parallel_runtime_configuration.md)。

### 8.2 哪些进程组参与

| 层次 | group / ranks | 本模块的关系 | 主要通信 |
|---|---|---|---|
| Calculator | 单进程 Python 状态 | 每个 global rank 独立计算相同 `M` | **无通信** |
| DP | 相同 TP/PP/CP/EP 坐标、不同 DP rank | `D` 进入公式 `M=G_run/(mD)` | 梯度 all-reduce；distributed optimizer 常用 reduce-scatter |
| PP | 同一 pipeline replica 的相邻 stage | schedule 对每个 step 重复 `M` 次 | activation/activation-gradient P2P |
| TP | 同一层的 tensor-parallel ranks | 不进入 global batch 乘数；SP 时影响 P2P 的 sequence 维 | 层内 all-reduce、all-gather、reduce-scatter |
| CP | 同一 replica 的 context-parallel ranks | 不进入 global batch 乘数；影响 `S_local` | attention 的 K/V 或梯度交换/collective |
| EP | expert-parallel ranks | 不进入 global batch 乘数 | token all-to-all/all-gather，见 [混合专家](mixture_of_experts.md) |

进程组的 rank 生成和 getter 见 [并行运行时配置](parallel_runtime_configuration.md)，TP/SP 原语见 [张量并行原语](tensor_parallel_primitives.md)。

### 8.3 PP 通信原语

`p2p_communication.py` 的 `_communicate()` 面向当前 pipeline group、previous rank 与 next rank。schedule 使用的封装包括：

| 原语 | 方向 | 用途 |
|---|---|---|
| `recv_forward()` | previous → current | 接收本 microbatch 输入 activation |
| `send_forward()` | current → next | 发送 forward 输出 activation |
| `recv_backward()` | next → current | 接收输出 activation 的梯度 |
| `send_backward()` | current → previous | 发送输入 activation 的梯度 |
| `send_forward_recv_backward()` | 双向组合 | steady 1F1B 中发送 forward，同时接收 backward |
| `send_backward_recv_forward()` | 双向组合 | steady 1F1B 中发送 backward，同时接收下一个 forward |

底层按配置选择：

- `torch.distributed.ring_exchange`；
- `torch.distributed.batch_isend_irecv`；
- 独立 `isend`/`irecv`。

接收 tensor 以 `config.pipeline_dtype` 创建并设置 `requires_grad=True`。固定长度模式要求双方预先给出相同 shape；`variable_seq_lengths=True` 时会先交换 shape。错误的 `M` 不一定造成 shape mismatch，但会造成 send/recv **次数**不匹配，这是最常见、也最难定位的分布式挂起原因之一。

## 9. Loss、梯度累积与样本计数

MCore schedule 的 `forward_step()` 在 pipeline last stage 执行 loss closure。对传统返回形式，loss 会除以 `num_microbatches`，使梯度规模不因 `M` 改变而线性放大；按 token 统计的返回形式还会结合 token 数处理。最终 `finalize_model_grads_func` 可接收本 step 的总 token 数，以完成 per-token loss 模式下的归一化。

因此扩展 calculator 时必须同时审计：

```text
M 的值
├─ forward/backward 重复次数
├─ loss 的 microbatch 归一化
├─ DDP no_sync 的退出时机
├─ optimizer scheduler 的样本 increment
├─ consumed_train_samples
└─ ramp 边界 checkpoint
```

不要通过在数据迭代器中悄悄少产一个 microbatch 来“修正” batch size；schedule、P2P 次数和 loss 缩放仍会按 `M` 执行。

## 10. 生命周期、恢复与重新配置

### 10.1 初始化与销毁

正常训练路径：

```text
initialize_megatron()
  └─ set_global_variables(args)
       └─ init_num_microbatches_calculator(
            rank,
            rampup_batch_size,
            global_batch_size,
            micro_batch_size,
            data_parallel_size,
            decrease_batch_size_if_needed)
```

`init_*()` 要求全局实例尚未初始化。getter 和 `update_*()` 不做“是否已初始化”的显式检查；过早调用通常表现为对 `None` 调用方法的 `AttributeError`。

`destroy_*()` 与 `unset_*()` 在 v0.10 中效果相同：都把 singleton 设为 `None`。它们不会销毁 process group、清空 CUDA 内存或重置训练参数。

### 10.2 `reconfigure_*()`

`reconfigure_num_microbatches_calculator()` 不修改原对象，而是构造新对象并替换全局引用。它既不要求旧对象存在，也不保留旧 ramp 状态；调用方若希望延续训练，必须用正确的配置重新构造后再以当前 `consumed_samples` 调用 `update_num_microbatches()`。

改变 `m`、`D` 或 ramp 规则会改变 `M`，还可能改变数据迭代、P2P 次数、optimizer scheduler 计数和 checkpoint 可复现性。运行中的分布式 job 不应只在部分 ranks 上 reconfigure。

## 11. 易错点与源码边界

### 11.1 所有 ranks 必须一致

calculator 没有 broadcast。`rank` 只决定是否打印日志。以下值在同一训练 job 的所有 global ranks 上必须一致：

```text
rampup_batch_size, global_batch_size, micro_batch_size,
data_parallel_size, decrease_batch_size_if_needed, consumed_samples
```

尤其不要把 global rank 数、DP group size 和 replica 内 device 数混为一谈。`D` 应来自 data-parallel world size。

### 11.2 Ramp 的两个零除条件

源码允许 `G_max == G₀` 和 `R == 0`，但随后会计算 `R / N` 或在 `update()` 中计算 `s / r`：

- `G_max == G₀` 时 `N == 0`，构造器直接除零；此场景应改用常量 calculator，即 `rampup_batch_size=None`。
- `G_max > G₀` 但 `R == 0` 时 `r == 0`，构造器末尾的 `update(0)` 再次除零；实际 ramp 配置应保证 `R > 0`。

这是 v0.10 的实现事实，不能仅依据 `R >= 0` 的 assertion 认为零值可用。

### 11.3 Ramp 向下取整可能得到 `M == 0`

常量 calculator 明确断言 `M >= 1`；ramp calculator 的 `update()` 末尾没有同样的 assertion。若某个 ramp 阶段 `G_current < m × D` 且允许向下取整，则 `G_run=0`、`M=0`。这会使 schedule 不执行 microbatch，并破坏训练循环假设。配置时必须保证：

```text
start_global_batch_size >= micro_batch_size × data_parallel_size
```

### 11.4 `consistency_check=False` 不是永久豁免

训练循环第一次关闭检查只是为了识别 ramp 边界并先保存 checkpoint，随即会再次以 `True` 更新。若未允许向下取整，最终每个 ramp level 都必须被 `m × D` 整除。不要依赖第一次调用跳过验证继续训练。

### 11.5 名义值与实际值不能混用

- schedule、optimizer scheduler、`consumed_train_samples` 使用 `G_run = M × m × D`；
- ramp 当前目标与 `skipped_train_samples` 使用 `G_current`；
- sample-based `train_iters` 的 ramp 预估使用名义 `G_current`。

开启 `decrease_batch_size_if_needed` 后，应在日志和停止条件中同时记录两者。

### 11.6 浮点 ramp 间隔

`rampup_samples_per_increment` 使用 `/`，结果是 Python float；`steps = int(consumed_samples / r)` 再截断。超大样本计数或不能整除的 `R/N` 可能在边界受浮点舍入影响。新增实现若改为纯整数边界算法，必须提供 checkpoint/resume 兼容策略，不能静默改变既有 ramp 边界。

### 11.7 Singleton 与测试污染

同一 Python 进程内连续运行多个测试或 converter 时，前一个 calculator 会残留。fixture 应在 setup/teardown 调用 `unset_*()` 或 `destroy_*()`；不要直接修改 `_GLOBAL_NUM_MICROBATCHES_CALCULATOR`。

### 11.8 直接调用 API 时校验并不完整

训练参数层通常会先保证 `global_batch_size`、`micro_batch_size` 和 `data_parallel_size` 合法，但 calculator 并未在所有分支重复这些检查。例如常量路径在算术前没有显式断言 `m > 0`、`D > 0`，ramp 的 `update()` 也不拒绝负的 `consumed_samples`。库级调用方若绕过标准参数解析，应先自行校验正数与单调累计样本契约。

另一个只影响阅读、不影响行为的细节是：`get_micro_batch_size()` 确实返回 `self.micro_batch_size`，但 v0.10 基类方法的 docstring 误写成 “Get current global batch size”。维护者应以字段和返回表达式为准。

### 11.9 Pipeline 的额外约束

较大的 `M` 通常减少 PP bubble，但增加未完成 backward 的 activation 数量和单 step 延迟。较小的 `M` 可能使 `M < P`，pipeline 无法进入充分稳定的 1F1B。交错模式还要求 `microbatch_group_size_per_vp_stage` 满足第 7.4 节约束。calculator 只保证 batch 算术，不验证 pipeline 利用率或显存是否合理。

## 12. 贡献与测试指南

### 12.1 修改原则

1. 保持核心不变量 `G_run == M × m × D`，并明确所有边界采用名义还是实际 batch size。
2. calculator 保持与 `torch.distributed` 解耦；需要跨 rank 一致性时，在初始化/训练编排层完成。
3. 不要在 calculator 中实现 forward/backward 排序。新的 pipeline 时序属于 `megatron/core/pipeline_parallel/schedules.py`。
4. 若新增可变 `micro_batch_size`，必须同时修改数据 shape、P2P tensor shape、activation buffer、loss 缩放和 checkpoint 状态；这不是只改一个 getter 的局部功能。
5. 保持 `legacy/` 与 MCore 主线隔离。即使同名函数存在，也不要复制 legacy schedule 的行为作为 v0.10 依据。
6. 变更 ramp 边界算法时，记录从旧 checkpoint 恢复是否会落到不同 `M`，并提供显式迁移方案。

### 12.2 最小测试矩阵

| 场景 | 断言重点 |
|---|---|
| 常量、可整除 | `G_current == G_run`，`M == G/(mD)` |
| 常量、不可整除、严格模式 | 构造失败 |
| 常量、不可整除、向下取整 | `G_run` 正确，差值可计入 skipped samples |
| 常量、`G < mD` | `M >= 1` assertion 生效 |
| Ramp 正常边界 | 覆盖 `s=0`、`r-1`、`r`、`R`、`R+1` |
| Ramp level 不可整除、严格模式 | `consistency_check=True` 时失败 |
| Ramp level 不可整除、向下取整 | `M` 与 `G_run` 一致且不为 0 |
| Ramp 参数非法 | 长度非 3、负值、`diff % ΔG != 0` |
| 已知零除边界 | `G_max==G₀`、`R==0` 被测试或在新校验中早期拒绝 |
| 生命周期 | 重复 `init_*()` 失败；destroy 后可重新初始化 |
| 恢复训练 | 同一 `consumed_samples` 在重启前后产生相同 `M` |
| 多 rank 集成 | 所有 ranks 的 `M` 一致，PP send/recv 次数对称 |
| PP schedule | `P=1`、非交错、交错；同时覆盖 `M<P` 与 `M>=P` |

纯 calculator 测试不需要初始化 CUDA 或 process group。只有验证训练循环、P2P 时序和 DDP 同步时才应启动分布式测试，从而让失败定位保持清晰。

### 12.3 调试清单

遇到 hang、样本数偏差或 ramp 不生效时，按顺序记录：

```text
global rank / DP rank / PP rank
G_max, G_current, G_run
m, D, M
consumed_train_samples, skipped_train_samples
rampup_batch_size 与当前 ramp level
P, V, microbatch_group_size_per_vp_stage
pipeline tensor shape 与 pipeline_dtype
```

若只有 PP hang，先比较所有 ranks 的 `M` 和 schedule 分支，再检查 shape；若 optimizer scheduler 漂移，比较其 `increment` 与 `G_run`；若恢复后 ramp 跳级，检查 checkpoint 中的 `consumed_train_samples` 是否在 calculator 更新前恢复。

## 13. 建议阅读顺序

1. 本文件第 1、3 节：先建立 `G_run = m × D × M` 与入口 API 的整体模型。
2. `num_microbatches_calculator.py::_build_num_microbatches_calculator()`：理解策略选择与三元组解析。
3. `ConstantNumMicroBatchesCalculator.__init__()`：掌握严格整除和向下取整的不变量。
4. `RampupBatchsizeNumMicroBatchesCalculator.__init__()` 与 `.update()`：逐行核对 ramp 边界和两个 batch-size 字段。
5. `training/global_vars.py::set_global_variables()`：确认初始化时机以及 `D` 的来源。
6. `training/training.py::train()`、`train_step()`、`update_train_iters()`：追踪更新、checkpoint、样本计数与 optimizer scheduler。
7. `core/pipeline_parallel/schedules.py::get_forward_backward_func()`：理解 `P/V` 如何选择 schedule。
8. `forward_backward_pipelining_without_interleaving()`：先读清 warmup → steady 1F1B → cooldown，再阅读交错实现。
9. `forward_backward_pipelining_with_interleaving()`：重点看 schedule table、virtual microbatch 与 group-size 约束。
10. `core/pipeline_parallel/p2p_communication.py::_communicate()`：最后核对 PP group、shape、dtype 和底层 P2P primitive。

阅读模型内部张量计算时，再转到 [Transformer Core](transformer_core.md)；阅读 GPT 顶层输入、loss 与输出装配时，转到 [GPT 语言模型](gpt_language_model.md)。这样可以避免把“样本拆分策略”“流水线时序”和“模型算子并行”混成同一个层次。
