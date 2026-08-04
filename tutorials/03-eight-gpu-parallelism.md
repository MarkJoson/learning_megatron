# 教程 3：八张 GPU 并不等于八倍速度——为模型选择并行方式

> 目标时间：11.25 小时。  
> 开发目标：业务 batch 和 loss 不变，把同一次计算分别按样本、hidden、层、序列和参数状态切开；
> 最终能根据内存瓶颈与通信代价选择 topology，而不是照抄一组启动参数。

## 0. 模型“放不下”时，究竟是什么放不下（45 分钟）

设想教程 2 的模型要扩大一千倍。你有八张 GPU，但“切成八份”仍不是一个完整方案：可以让每张卡
处理不同样本，也可以让它们共同计算一个矩阵、各自持有几层，或分别保留一段序列。这些做法
移动的对象不同，通信发生的位置也不同。

先诊断问题属于哪一种：参数放不下、activation 放不下，还是单卡已经放得下但吞吐不足？本教程
不会假装用一个微型模型复现真实大模型的绝对性能；它把同一 batch、初始化和 loss 保持不变，
让六种 topology 成为可比较的实验。每次运行前都要回答：**这一种并行到底切了什么？**

本教程在 `super` 的 8 张 RTX 4090 上执行。先画出这条约束：

```text
world_size = TP × PP × CP × DP
EP 在 DP 域内重排专家组；本教程 4 再启用。
```

运行 8-rank NCCL 预检：

```bash
./tutorials/environment/run_super.sh \
  torchrun --standalone --nproc-per-node=8 \
  tutorials/environment/preflight.py --stack train \
  --output tutorials/runs/preflight-super.json
```

源码航标：`parallel_state.py::RankGenerator` 和 `initialize_model_parallel`。在启动前，先为
TP=2、PP=2、CP=1 预测每个 rank 的 TP/PP/DP 坐标；程序输出不是要背下来的答案，而是检验你
是否理解了“同一个 rank 可以同时属于多个不同通信组”。

## 1. 把 topology 变成一张可推理的坐标图（60 分钟）

加入不可变配置与整除检查：

```python path=tutorials/labs/common/mcore_lab/runtime.py step=topology-contract
@dataclass(frozen=True)
class Topology:
    tensor: int = 1
    pipeline: int = 1
    context: int = 1
    expert: int = 1
    virtual_pipeline: int | None = None
    expert_tensor: int | None = None


model_parallel = topology.tensor * topology.pipeline * topology.context
if world_size % model_parallel != 0:
    raise ValueError(
        f"world_size={world_size} is not divisible by TP*PP*CP={model_parallel}"
    )
```

先不用运行就判断 TP=3、PP=2、CP=1 能否放入 world=8。乘积 6 不能整除 8，剩余 rank 无法形成
对称的数据并行副本。让它在创建 collective 前失败，你看到的就会是数学约束，而不是某几个
rank 永远等待的 NCCL 超时。

EP 没直接乘在上述公式中并不表示专家“不占 GPU”；它在数据并行域内重新组织 rank。先保留这个
看似反直觉的事实，第 4 课追踪 token 去向时会看到 EP 为什么与普通模型并行维度不同。

## 2. DP=8：先建立一组不切模型的对照（60 分钟）

运行固定两步、BF16、TE、MCore distributed optimizer 与 gradient overlap：

```bash
torchrun --standalone --nproc-per-node=8 -m mcore_lab.train \
  --data-prefix tutorials/data/wiki-zh-super/wikipedia_zh_text_document \
  --tokenizer tutorials/data/wiki-zh-super/mcore_zh.model \
  --steps 2 --micro-batch-size 1 --sequence-length 128 \
  --layers 4 --hidden-size 128 --attention-heads 4 \
  --bf16 --transformer-engine --distributed-optimizer --overlap-grad-reduce
```

在 DP 中，每张卡看到不同 microbatch，却持有完整模型。先预测一次 optimizer step 前必须交换
什么：参数无需每步重传，梯度需要聚合，distributed optimizer 的状态可以分片。源码航标是
`distributed/param_and_grad_buffer.py` 和 `optimizer/distrib_optimizer.py`；沿 buffer 验证这个
所有权判断。

这次运行的价值是数值基线，不是展示“八卡更快”。微型模型的通信占比被刻意放大，吞吐可能
令人失望；这不是实验失败，而是提醒我们并行有固定成本。记录首步 loss、显存和参数更新，之后
每种 topology 都必须保持同一训练语义。

## 3. TP=2：两张卡怎样共同完成一个 Linear（75 分钟）

DP 复制模型；TP 则让两张卡共同完成同一个 layer。开启 `--tp 2 --sequence-parallel` 前，拿一
个 `[sequence, batch, hidden]` 激活做预测：输入 token 是否已经一人一半？哪一个 linear 会切
输出列，哪一个会切输入行？

实际实现中输入 token 并不因 TP 自动切开，列/行并行 linear 切的是参数与 hidden 计算。
sequence parallel 进一步切 LayerNorm、dropout 等区域的 sequence 激活。两个名字都带
parallel，却作用在不同对象上；这正是只记命令行开关最容易混淆的地方。

给每个 rank 打印以下内容并核对：

```python path=tutorials/labs/common/mcore_lab/runtime.py step=rank-description
return {
    "rank": torch.distributed.get_rank(),
    "tp_rank": parallel_state.get_tensor_model_parallel_rank(),
    "tp_size": parallel_state.get_tensor_model_parallel_world_size(),
    "dp_rank": parallel_state.get_data_parallel_rank(with_context_parallel=False),
    "dp_size": parallel_state.get_data_parallel_world_size(with_context_parallel=False),
}
```

在 CodeGraph 追踪 `ColumnParallelLinear → copy_to_tensor_model_parallel_region` 与
`RowParallelLinear → reduce_from_tensor_model_parallel_region`。分别关闭 SP，比较显存峰值与首步
loss。若与 DP 完全逐 bit 相等反而不必期待：BF16 的归约顺序改变会带来舍入差；本实验容许绝对
差 `0.2`（约 3%），但仍要求参数发生非零更新。你要区分的是“数值路径改变”与“训练语义断裂”。

## 4. PP=2：一个 token 经过两台“接力站”（90 分钟）

PP 不等于“把一个完整模型复制到两个 rank”。想象一个 token 先经过 embedding 和前两层，激活
再被交给后两层；只有末 stage 能看到 labels 对应的 loss。于是首 stage 有 embedding，末 stage
有 output layer，中间通过 `set_input_tensor` 接收 activation。模型工厂必须在构造时知道自己
是不是边界：

```python path=tutorials/labs/common/mcore_lab/train.py step=pipeline-boundaries
chunk = GPTModel(
    config=config,
    transformer_layer_spec=layer_spec,
    vocab_size=vocab_size,
    max_sequence_length=args.sequence_length,
    pre_process=pre_process,
    post_process=post_process,
    position_embedding_type="rope",
)
chunk.model_type = ModelType.encoder_or_decoder
```

先画只有一个 microbatch 时两段流水线的时间线，你会看到一段计算时另一段等待。再把它拆成至少
两个 microbatch，预测 warmup、steady 1F1B、cooldown 如何出现。然后运行 TP=2/PP=2/DP=2。
源码航标：
`pipeline_parallel/schedules.py` 与 `pipeline_parallel/p2p_communication.py`。按时间画出 warmup、
steady 1F1B、cooldown，不要只画 rank 拓扑。

这里有一个很适合学习的意外：`schedules.forward_step` 会就地把反向传播用的标量 loss 除以
全局 microbatch 数。若日志只用 `loss.detach()`，它仍共享存储，于是 PP=2 的记录会错误减半、
VPP=4 会变成四分之一，虽然梯度本身正确。这个现象说明“训练对了”和“观测训练的仪表对了”是
两件事；`detach().clone()` 修复的是观测所有权，而不是数学公式。

## 5. Virtual PP=2：流水线气泡能否用交错来填（75 分钟）

交错流水线要求模型与 data iterator 都是列表。构造每个 chunk 前设置 virtual rank：

```python path=tutorials/labs/common/mcore_lab/train.py step=virtual-pipeline-chunks
chunks = []
for virtual_rank in range(args.virtual_pp):
    parallel_state.set_virtual_pipeline_model_parallel_rank(virtual_rank)
    chunks.append(
        build_chunk(
            parallel_state.is_pipeline_first_stage(),
            parallel_state.is_pipeline_last_stage(),
            disable_bucketing=virtual_rank > 0,
        )
    )
```

为什么让一个物理 rank 持有两个不连续 chunk 可能减少等待？先在上一节时间线上把长 stage 切成
两个短段，尝试用另一个 microbatch 填入空白，再看交错 schedule 的实际次序。用总计 4 层、
PP=2、VPP=2、4 个 microbatch，逐 rank 打印层号。

这个微型模型未必更快：chunk 切得更细也增加调度与通信。若实测没有加速，不要否定 VPP；应当
说明气泡节省是否小于新增开销，以及真实模型的 layer 计算时间如何改变这个平衡。

## 6. CP=2：为什么不能把 causal sequence 从中间劈开（75 分钟）

先比较 causal attention 的第 1 个和最后 1 个 query：后者能看见更多 key，因此若简单把序列前后
各切一半，后半段 rank 的工作更重。MCore 让每个 CP rank 取一头一尾，以近似平衡可见上下文：

```python path=tutorials/labs/common/mcore_lab/train.py step=context-parallel-slice
indices = torch.tensor(
    [cp_rank, 2 * cp_size - cp_rank - 1], device=value.device, dtype=torch.long
)
selected = reshaped.index_select(sequence_dim, indices)
```

tokens/labels/positions/loss mask 在维 1 切，attention mask 在 query 维 2 切。运行 TP=2、CP=2、
DP=2；序列长度必须被 `2*CP` 整除。源码航标是 TE attention 的 CP 通信与
`parallel_state.get_context_parallel_group`。

长度还必须能被 `2*CP` 切分。预测长度 130、CP=2 会留下多少 token，再让程序在进入 collective
前报错。这个失败把“为什么不能切”留在本地形状语义中，而不是让它变成远端通信挂起。

## 7. FSDP2 与 MCore DDP：参数在什么时候属于这张卡（60 分钟）

使用 `TorchFullyShardedDataParallel` 运行 DP=8，并与 MCore DDP+distributed optimizer 对比：

- MCore DDP 保留参数副本、分片 optimizer state，并管理显式 param/grad buffer。
- FSDP2 对被包装子模块 just-in-time all-gather 参数。

比较时不要只问“哪个更省显存”，先问参数何时完整存在。MCore DDP 保留本地参数副本，并通过
distributed optimizer 分片状态；FSDP2 在子模块即将计算时 all-gather 参数，之后重新分片。
这种生命周期差异会决定 optimizer、TE 和 checkpoint 的兼容方式。

阅读 `distributed/torch_fully_sharded_data_parallel.py` 中的 `DeviceMesh`、子模块包装列表和
自定义 parameter 属性保存/恢复。v0.10 的 FSDP2 路径要求 untie input/output embeddings，
也不能与 pipeline/expert parallel 或 MCore distributed optimizer 组合；solution 因此在
`GPTModel` 构造时设置 `share_embeddings_and_output_weights=False`。FSDP2 把参数替换成
DTensor；TE FusedAdam/Megatron mixed-precision optimizer 会创建 dense state 或回拷 dense
main params，因此该分支使用 DTensor-aware 的 `torch.optim.AdamW(foreach=False)`，其他拓扑
仍使用 Megatron optimizer。检查两种所有权模型都产生非零参数更新。

## 8. 用实验矩阵回答“省下的内存去了哪里”（75 分钟）

重计算以更多算力换 activation 内存，通信重叠试图把等待藏在计算之后。运行前分别写下方向性
预测：显存应增还是减，吞吐一定会提升吗？然后对 DP 基线开启 full/uniform recompute，再关闭，
并对 distributed optimizer 开关 overlap grad reduce。每个实验写入独立 JSON，使不符合预期的
结果仍然可调查，而不是被最后一次运行覆盖。

统一矩阵已编码在：

```bash
./tutorials/labs/tutorial-03/solution/run.sh
```

`verify_topologies.py` 的核心数值断言：

```python path=tutorials/labs/common/mcore_lab/verify_topologies.py step=topology-equivalence
reference = reports["dp8_distopt"]["metrics"]["initial_loss_median"]
differences = {
    name: abs(report["metrics"]["initial_loss_median"] - reference)
    for name, report in reports.items()
}
failures = {name: value for name, value in differences.items() if value > args.atol}
```

## 9. 最终验收：从瓶颈反推出 topology（60 分钟）

现有 evidence 包含六份真实 8-rank 记录：DP8+distopt、TP2+SP、TP2/PP2、VPP2、TP2/CP2、
FSDP8。它们都至少完成一次 optimizer step，world size 为 8，首步 loss 与基线绝对差不超过
`0.2`。这组事实让我们能把讨论建立在同一训练语义上。

六份记录证明这些路径在同一八卡世界里都完成了真实 optimizer step；它们不是一张“推荐配置
表”。最后给自己三个事故：模型参数单卡放不下、长上下文 activation 爆显存、模型很小但样本
吞吐不足。为每个事故选择并行维度，并说出被切的对象、必须新增的通信和你准备观测的指标。

若你还能解释某项实测为何没有更快，而不是只说“环境波动”，就已经从命令使用者变成了 topology
设计者。教程 4 会加入专家并行；届时 token 会被动态送往不同参数，这会再次改变“谁拥有计算”
的答案。
