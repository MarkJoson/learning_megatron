# 教程 5：Checkpoint 是一次关于“未来还能继续训练”的承诺

> 目标时间：8.5 小时。  
> 开发目标：从一次八卡故障出发，分清“文件写出来了”和“训练可继续”之间的距离；即使 topology
> 改变，也能恢复模型、optimizer、随机性和数据位置的全局语义。

## 0. 凌晨三点，作业停在第 17 步（30 分钟）

设想 TP=2、PP=2、DP=2 的作业在第 17 步掉了一台机器。你看见 checkpoint 目录已经存在，于是
换成 TP=1、PP=1、DP=8 重启。模型能够 load，但下一步 loss 与故障前对不上。问题可能不在参数：
学习率走到了哪一步、下一个样本是谁、dropout 的随机状态，都决定“第 18 步”是否还是同一步。

因此 checkpoint 不是一堆 tensor 文件，而是一项承诺：**在一个可能不同的进程布局里，未来的
训练行为仍能从同一个逻辑位置继续。** TP/PP/EP 后没有任何 rank 拥有全部参数；distributed
optimizer 后也没有 rank 拥有全部 optimizer state。我们必须描述本地碎片在全局 tensor 中的
位置，以及哪些 rank 只是同一内容的副本。

源码航标：`dist_checkpointing/mapping.py`、`serialization.py`、`strategies/torch.py`。阅读
`ShardedTensor.from_rank_offsets` 时先带着一个问题：两个 rank 各自持有形状相同的 tensor，
它们究竟是全局 tensor 的不同碎片，还是同一碎片的副本？sharding axis 与 replica axis 正是
这两种语义的区别。

## 1. 先用四个数字理解“全局 tensor”（60 分钟）

在 TP=2、PP=2、DP=2 上，每个 model-parallel rank 持有一个 1×1 tensor：

```python path=tutorials/labs/common/mcore_lab/checkpoint_lab.py step=sharded-model-state
model_local = torch.tensor([[10.0 * tp_rank + pp_rank]], device="cuda")
state = {
    "model": ShardedTensor.from_rank_offsets(
        "model.weight",
        model_local,
        (0, tp_rank, tp_size),
        (1, pp_rank, pp_size),
        replica_id=dp_rank,
    )
}
```

在看 load 结果前，先在纸上把四个局部值放回全局坐标。TP rank 控制第 0 轴，PP rank 控制第 1
轴，因此得到 `[[0, 1], [10, 11]]`；DP rank 不产生新位置，只提供副本。

现在故意把 `replica_id` 写成 global rank。每个文件仍可能成功落盘，局部 shape 也完全相同，
但 access-integrity 会发现同一全局位置没有被描述成正确副本。这个失败让“分片”和“复制”的
区别从术语变成可观察后果。

## 2. 参数恢复了，为什么第 18 步仍可能变掉（60 分钟）

optimizer moment 作为另一个 ShardedTensor；小型训练状态作为所有 rank 一致的 common state：

```python path=tutorials/labs/common/mcore_lab/checkpoint_lab.py step=complete-training-state
state["training_state"] = {
    "iteration": 17,
    "consumed_samples": 544,
    "scheduler": {"num_steps": 17},
    "rng_seed": 20260803,
}
```

先预测四种缺失各会造成什么：没有 optimizer moment，更新方向怎样变化；scheduler 回到 0，
学习率怎样变化；RNG 改变，dropout mask 是否相同；`consumed_samples` 丢失，下一个 batch 还是
原来的第 18 步吗？这些状态有些只是小字典，却比最大的权重 shard 更能决定续训语义。

随后在真实 GPT 上调用 `model.sharded_state_dict()`，列出 embedding、attention、MLP 的 key 与
分片轴。教学 tensor 帮我们手算坐标，真实模型则检验这套语言能否表达复杂参数。

## 3. 看见文件出现，为什么仍不能宣布保存完成（60 分钟）

```python path=tutorials/labs/common/mcore_lab/checkpoint_lab.py step=async-save
request = dist_checkpointing.save(
    state,
    str(checkpoint_dir),
    async_sharded_save=True,
)
if request is None:
    raise RuntimeError("selected checkpoint backend did not provide an async request")
queue = AsyncCallsQueue()
queue.schedule_async_request(request)
finalized = queue.maybe_finalize_async_calls(blocking=True)
assert finalized == [0]
```

异步保存允许训练在后台写盘时继续，但也制造了一个危险窗口：部分 shard 已经出现，另一些仍在
内存或写入途中。先画出 GPU→CPU staging、后台写入、全 rank finalize 三个时间点，并标出断电
发生在每个区间会留下什么。

因此 `latest-complete` 只能在 finalizer 成功后更新。单个 rank 看见文件，证明的只是“某次写入
开始了”，不是“所有 rank 对同一个逻辑 checkpoint 达成完成共识”。

## 4. 换一种 topology，谁负责把碎片重新拼起来（75 分钟）

销毁 MCore 子组，但保留 torch distributed world，然后用 TP=1、PP=1、DP=8 重建 group。
加载请求描述的是目标布局：

```python path=tutorials/labs/common/mcore_lab/checkpoint_lab.py step=cross-topology-load
request = {
    "model": ShardedTensor.from_rank_offsets(
        "model.weight", torch.empty((2, 2), device="cuda"), replica_id=rank
    ),
    "optimizer": ShardedTensor.from_rank_offsets(
        "optimizer.exp_avg", torch.empty((16,), device="cuda"), replica_id=rank
    ),
}
loaded = dist_checkpointing.load(request, str(checkpoint_dir))
```

保存侧描述“我拥有什么”，加载侧描述“我现在需要什么”。二者不必有相同局部 shape；
distributed checkpointing 通过全局 key、shape 与 offset 在中间完成重排。运行前先预测从
TP2/PP2 到 TP1/PP1 后，每个 DP replica 应看到多大 tensor。答案是完整的 2×2，而不是某个旧
rank 的 1×1 文件。

验收要求八个 DP replica 得到完全相同的全局 tensor。若某一 rank 值不同，先检查 replica 描述，
不要靠广播 rank 0 的结果掩盖 mapping 错误。再运行真实 GPT checkpoint 测试，确认 embedding、
attention 和 MLP key 也能重分片。

## 5. 用“下一步是否相同”定义恢复成功（60 分钟）

为真实训练器增加 `save → reload → next step` 对照：

- FP32 同 topology 的下一步 loss 绝对误差 ≤ `1e-6`。
- BF16 跨 topology 的下一步 loss 绝对误差 ≤ `1e-2`。
- optimizer step、scheduler step、RNG 与数据游标必须相同。

在运行前分别判断这些误差来自哪里。FP32 同 topology 应重现几乎完全相同的计算路径，所以要求
`1e-6`；BF16 跨 topology 改变了归约次序，容许 `1e-2` 数值差。容差不是随意放宽，而是对执行
路径变化的明确假设。

只比较“模型能 load”回答的是文件格式问题；比较下一步 loss、参数更新、scheduler、RNG 和
数据游标，才回答训练连续性问题。若模型逐元素相等而下一步不同，这个反例会帮助你定位被漏掉
的非参数状态。

## 6. 主动破坏一个 shard：目录存在不是完整性证明（60 分钟）

实验脚本复制刚写好的 checkpoint，仅在副本中删除最大 shard。所有 rank 对损坏副本执行严格
load，必须共同失败。Torch DCP 的 tensor shard 后缀是 `.distcp`；元数据文件不属于这个候选集。
此外 `CheckpointException` 继承自 `BaseException` 而非 `Exception`，必须显式捕获：

```python path=tutorials/labs/common/mcore_lab/checkpoint_lab.py step=corrupt-check
from torch.distributed.checkpoint.api import CheckpointException

try:
    load_full(corrupt_dir, model_global.shape, optimizer_global.shape)
except CheckpointException as error:
    corrupt_error = type(error).__name__
failed_as_expected = torch.tensor(int(corrupt_error is not None), device="cuda")
torch.distributed.all_reduce(failed_as_expected, op=torch.distributed.ReduceOp.MIN)
assert failed_as_expected.item() == 1
```

先猜测普通 `except Exception` 能否捕获损坏。Torch DCP 的 `CheckpointException` 继承自
`BaseException`，实际不会进入这个常见分支；这不是冷知识题，而是一次恢复程序可能为何让部分
rank 退出、部分 rank 仍卡在 collective 的解释。

实现 latest-complete 指针只在 finalize 成功后更新；损坏的新目录不能影响上一个完整 checkpoint。
运行目录只由 rank 0 创建并把结果广播给其余 rank；MCore save 所需的空 checkpoint 子目录也要在
进入 collective 前创建。否则多个 rank 竞争目录，或 rank 0 提前抛错而其余 rank 留在 collective，
都会表现为难以诊断的挂起。8-rank 教学运行固定 `TORCHINDUCTOR_COMPILE_THREADS=1`，避免每个 rank
再派生一组编译 worker 抢占主机内存。

## 7. 同一步重跑正常了，为什么作业仍选择退出（45 分钟）

注入一个只在 initial run 出现的 NaN。你可能预期第二次正常后训练直接继续；先保留这个预测。
状态机保存 RNG/自定义状态并原地重跑同一 iteration，第二次结果正常，因此把异常判为 transient。
但 transient 往往暗示硬件或运行环境不稳定，v0.10 的安全选择不是继续冒险，而是请求保存最后
已知良好 checkpoint，以受控退出码 `17` 结束，让作业编排器隔离或重启节点。

```python path=tutorials/labs/common/mcore_lab/rerun_lab.py step=rerun-validation
while machine.should_run_forward_backward(None):
    is_initial_bad_attempt = iteration == 1 and machine.state == RerunState.INITIAL_RUN
    result = torch.tensor(float("nan") if is_initial_bad_attempt else 1.0, device="cuda")
    machine.validate_result(
        result=result,
        rejection_func=lambda value: bool(torch.isnan(value)),
        message="tutorial transient NaN",
        fatal=False,
    )
```

实跑返回 `checkpoint=True, should_exit=True, exit_code=17`。这个结果与“重跑已经成功”的直觉
形成落差，也揭示恢复机制的目的不是最大化单个进程的存活时间，而是保护长期训练状态。API 在
v0.10 标为 experimental，因此教程记录版本约束，不把它包装成稳定公共接口。

## 8. 最终验收：把凌晨三点的决定提前写进系统（60 分钟）

```bash
./tutorials/labs/tutorial-05/solution/run.sh
```

实跑证据确认：真实 8-rank async save；TP2/PP2/DP2 → TP1/PP1/DP8；模型/optimizer/common state
完整；损坏分片严格失败；真实 GPT checkpoint 测试通过；transient NaN 产生恰好一次原地重跑，
随后返回 `checkpoint=True, should_exit=True, exit_code=17`。

最后不要抄一份命令清单，而是写一棵值班决策树：如何证明某目录已 finalize，manifest 与 shard
怎样共同验证，缺卡时怎样描述新 topology，哪一步 continuity check 能证伪错误恢复，以及出现
哪些不一致时必须回退到上一个完整点。若你能解释每个分支保护的训练语义，就能独立扩展真实
模型的保存状态，也能在事故中判断“能 load”是否真的等于“能继续”。
