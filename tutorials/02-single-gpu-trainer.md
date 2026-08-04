# 教程 2：谁真正控制了一次训练——从 PyTorch 循环到 MCore schedule

> 目标时间：9 小时。  
> 开发目标：不调用 `megatron.training.pretrain`，用一个可过拟合的 MiniGPT 追查 forward、
> backward、梯度同步和参数更新分别由谁负责，最终能安全替换模型或 loss。

## 0. 从一段看似熟悉的训练循环开始怀疑（30 分钟）

你大概写过这样的循环：`data → model → loss.backward → optimizer.step`。现在产品要求模型
跨两段流水线运行。`loss` 只在最后一张卡上出现，第一张卡上的参数又该由谁反向？如果仍在业务
代码里调用 `loss.backward()`，这个循环甚至不知道另一段模型存在。

MCore 没有推翻那四步，而是重新分配了责任：业务代码说明怎样取 batch、怎样算 loss；schedule
决定 microbatch 怎样穿过模型和何时 backward；DDP 与 optimizer 决定梯度和状态的所有权。
本教程先在一张卡上把这些边界看清，因为单卡能排除通信噪声，却仍走与多卡相同的协议。

先写下你的初始判断：`forward_step`、schedule、optimizer 三者中，谁应该调用 backward？谁知道
一个 global batch 有几个 microbatch？完成第 5 节后回来修正答案。

以下预检只确认“实验桌”成立；即使一个 rank 也由 `torchrun` 建立分布式世界，教程 3 才能只
改变 topology 而不重写 loss 的业务含义。

```bash
./tutorials/environment/run_local.sh \
  torchrun --standalone --nproc-per-node=1 tutorials/environment/preflight.py --stack train
```

## 1. 为什么一张 GPU 也需要一个分布式世界（60 分钟）

源码航标是 `megatron/core/parallel_state.py::initialize_model_parallel`。Torch 创建 NCCL 世界，
MCore 再在其中创建 TP/PP/CP/EP/DP 子组。实现：

```python path=tutorials/labs/common/mcore_lab/runtime.py step=distributed-lifecycle
def initialize(topology: Topology, seed: int = 1234) -> torch.device:
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is required; tutorial GPU paths never fall back to CPU")
    if "RANK" not in os.environ:
        raise RuntimeError("launch with torchrun, even for one GPU")
    local_rank = int(os.environ["LOCAL_RANK"])
    torch.cuda.set_device(local_rank)
    torch.distributed.init_process_group("nccl", timeout=timedelta(minutes=10))
    parallel_state.initialize_model_parallel(
        tensor_model_parallel_size=topology.tensor,
        pipeline_model_parallel_size=topology.pipeline,
        virtual_pipeline_model_parallel_size=topology.virtual_pipeline,
        context_parallel_size=topology.context,
        expert_model_parallel_size=topology.expert,
    )
    torch.manual_seed(seed)
    model_parallel_cuda_manual_seed(seed)
    return torch.device("cuda", local_rank)
```

单卡时所有 group 的 size 都是 1，看起来像一场多余的仪式。但模型代码询问的是“我是不是
pipeline 首段”“我的 tensor-parallel rank 是多少”，而不是“机器有几张卡”。让答案来自
process group，业务代码才不需要随着机器规模改变。

写一个 `describe()` 打印 global、TP、PP、CP、DP、EP 的 rank 和 world size。先预测直接用
`python` 启动时最早缺失的是什么，再做故障实验。程序拒绝运行并要求 `torchrun`，说明我们把
错误挡在组通信发生之前；这比单卡侥幸成功、多卡才挂起更容易解释。

## 2. 配置不是参数清单，而是一组可证明的结构约束（75 分钟）

先在 CodeGraph 查询 `GPTModel` 和 `get_gpt_layer_local_spec`，确认打开的是
`megatron/core/models/gpt`，不是 `megatron/legacy/model`。

加入模型工厂：

```python path=tutorials/labs/common/mcore_lab/train.py step=build-gpt
config = TransformerConfig(
    num_layers=2,
    hidden_size=128,
    num_attention_heads=4,
    ffn_hidden_size=512,
    use_cpu_initialization=False,
    params_dtype=torch.float32,
    pipeline_dtype=torch.float32,
    tensor_model_parallel_size=1,
    pipeline_model_parallel_size=1,
    context_parallel_size=1,
)
config.finalize_model_grads_func = finalize_model_grads
model = GPTModel(
    config=config,
    transformer_layer_spec=get_gpt_layer_local_spec(),
    vocab_size=tokenizer.vocab_size,
    max_sequence_length=128,
    position_embedding_type="rope",
    rotary_percent=1.0,
).cuda()
```

在实例化前先算一遍：hidden size 128、4 个 attention head 时，每个 head 是多少维？再把 hidden
size 临时改成 130。`TransformerConfig.__post_init__` 的报错不是“配置格式不对”，而是在告诉
你 QKV 无法把 hidden 维均匀解释为 4 个 head。以后面对 TP 整除错误时，你要找的也是这种结构
含义，而不是一个能让程序启动的数字。

展开 `ModuleSpec`，记录 attention、MLP、norm 最终解析成哪个类。这样第 4 课替换 layer 时，
你知道自己换的是构造配方中的哪一个角色，而不是在一棵陌生 module tree 中试错。

## 3. 把固定 batch 当作训练循环的显微镜（60 分钟）

若 loss 不下降，可能是优化器有问题，也可能只是每一步样本不同。为了把这两种解释分开，先
固定一个 batch。它不会告诉我们模型能否泛化，却会放大训练循环中最基本的因果关系：对同一组
token 反复更新，loss 应当显著下降。

每行从教程 1 的
IndexedDataset 读取，不足 `sequence_length + 1` 就循环填充，然后错一位构造输入与标签：

```python path=tutorials/labs/common/mcore_lab/train.py step=fixed-batch
matrix = torch.from_numpy(np.stack(token_rows))
tokens = matrix[:, :-1].contiguous()
labels = matrix[:, 1:].contiguous()
position_ids = torch.arange(sequence_length).unsqueeze(0).expand_as(tokens)
attention_mask = torch.triu(
    torch.ones((1, 1, sequence_length, sequence_length), dtype=torch.bool), diagonal=1
)
loss_mask = torch.ones_like(tokens, dtype=torch.float32)
```

在打印 8×8 mask 前，先在纸上画出第 3 个 token 应能看见哪些位置。这里 `True` 表示被 mask，
不是可见；这个约定与日常语言直觉相反。如果把它反转，第一步 loss 仍可能有限，因为张量形状
完全合法。真正的判断不是“程序跑了”，而是信息是否只从过去流向未来。

## 4. `forward_step` 为什么返回一个尚未执行的 loss 函数（60 分钟）

阅读 `pipeline_parallel/schedules.py::forward_step` 的 docstring。用户函数必须返回
`(output_tensor, loss_func)`，schedule 才能同时服务无流水线与流水线模式。

```python path=tutorials/labs/common/mcore_lab/train.py step=forward-step
def forward_step(data_iterator, model):
    batch = next(data_iterator)
    device = torch.cuda.current_device()
    tokens = batch["tokens"].to(device)
    labels = batch["labels"].to(device)
    position_ids = batch["position_ids"].to(device)
    attention_mask = batch["attention_mask"].to(device)
    loss_mask = batch["loss_mask"].to(device)
    output = model(tokens, position_ids, attention_mask, labels=labels)

    def loss_func(output_tensor):
        loss = torch.sum(output_tensor.float().view(-1) * loss_mask.view(-1)) / loss_mask.sum()
        return loss, {"lm loss": loss.detach()}

    return output, loss_func
```

这个返回值初看很绕：为什么不直接返回标量 loss？因为无流水线时输出就在本 rank，流水线时
只有最后 stage 能把输出解释成 loss。把计算 loss 的 closure 交给 schedule，业务语义可以延迟
到正确的 stage 执行。

先预测带 `labels` 和不带 `labels` 时 GPT 的最后一维分别是什么，再在 debugger 中观察。前者是
逐 token loss，后者才是 vocabulary logits。如果猜错，不要只记住形状；回到
`GPTModel.forward` 看 labels 在哪里改变了输出含义。

## 5. 找到 backward 的真正所有者（60 分钟）

```python path=tutorials/labs/common/mcore_lab/train.py step=schedule-call
schedule = get_forward_backward_func()
reduced = schedule(
    forward_step_func=forward_step,
    data_iterator=iterator,
    model=model,
    num_microbatches=1,
    seq_length=128,
    micro_batch_size=4,
    decoder_seq_length=128,
    forward_only=False,
)
```

单卡会选择 `forward_backward_no_pipelining`。在运行前给下面五个动作排序：
`set_input_tensor`、`forward_step`、`loss_func`、`backward`、`finalize_model_grads_func`。然后沿
schedule 对照实际顺序。

现在可以回答开头的问题：schedule 知道 microbatch 和 pipeline stage，所以它拥有 backward；
用户函数只拥有 batch 与 loss 的定义。若在 `forward_step` 中再调一次 `backward()`，不是“更加
保险”，而是破坏了协议。把这次重复调用保留为短暂故障实验，比较梯度范数；异常结果正好说明
责任边界为何存在。

## 6. 一张卡上的 DDP buffer 在为谁准备（60 分钟）

用 MCore DDP 包裹模型。即使 DP size=1，它仍会建立连续 param/grad buffer，这正是教程 3
分布式 optimizer 的基础。

```python path=tutorials/labs/common/mcore_lab/train.py step=ddp-optimizer
ddp_config = DistributedDataParallelConfig(
    grad_reduce_in_fp32=True,
    overlap_grad_reduce=False,
    use_distributed_optimizer=False,
)
model = DistributedDataParallel(config, ddp_config, model)

optimizer_config = OptimizerConfig(
    optimizer="adam",
    lr=3e-3,
    min_lr=3e-4,
    weight_decay=0.01,
    clip_grad=1.0,
)
optimizer = get_megatron_optimizer(optimizer_config, [model])
```

即使 DP size=1，DDP 仍把参数和梯度整理进连续 buffer。这不会立即带来性能收益，却建立了教程
3 所需的所有权模型：梯度在哪里累积、何时可以同步、optimizer 看到什么。

再创建 `OptimizerParamScheduler`，设置短 warmup 和 cosine decay。`optimizer.step()` 返回
`update_successful/grad_norm/zero_count`。先思考一个容易被日志隐藏的情况：如果发生 overflow
而参数没有更新，loss 曲线是否仍可能看起来连续？因此本实验把 skipped step 当作需要解释的
事件，而不是默默写入下一行指标。

## 7. 让 loss 下降成为对机制的解释，而不是庆祝数字（75 分钟）

```bash
./tutorials/environment/run_local.sh \
  ./tutorials/labs/tutorial-02/solution/run.sh
```

训练循环的核心顺序应为：

```python path=tutorials/labs/common/mcore_lab/train.py step=train-loop
for step in range(args.steps):
    optimizer.zero_grad()
    for model_chunk in model_chunks:
        model_chunk.zero_grad_buffer()
    reduced = schedule(...)
    update_successful, grad_norm, _ = optimizer.step()
    if not update_successful:
        raise RuntimeError(f"optimizer skipped step {step}")
    scheduler.step(1)
```

运行前写下三项预测：loss 应朝哪个方向变化、梯度范数可能怎样变化、把学习率放大 100 倍最先
破坏哪个量。再观察：

- 首十步与末十步 loss 中位数。
- global grad norm 是否始终有限。
- tokens/s 与显存峰值。
- 把学习率改成 `3e-1` 后断言在哪一步捕获非有限值。

实际 200 步中，loss 从 7.6694 降到 0.149756，末首比约 0.0195，远低于 0.70 阈值。这个结果
支持“forward、backward 和 optimizer update 已经连通”，却完全不支持“模型学会了中文”。固定
batch 正因为太容易被记住，才适合做机制实验；把它当训练质量报告，会得出相反的误解。

若你的曲线不降，按因果链排查：先看参数是否真的变化，再看梯度是否非零，再看 schedule 是否
执行 backward，最后才调整学习率。不要先把阈值改宽；预测与观察的落差正是这节最有价值的
部分。

## 8. 最终验收：你能安全换掉哪一部分（60 分钟）

检查 `tutorials/runs/tutorial-02/run-manifest.json`，它记录固定 commit、命令、loss 比值、吞吐和
GPU 信息。这些是可复算的事实；真正的最终验收是你能否预言一次修改会落在哪个责任边界。

完成三个小改造，每次先写预期再看结果：

1. 把 `num_microbatches` 改成 2，并把 iterator 改为两个 microbatch；解释 loss 的缩放位置。
2. 使用 BF16 运行 20 步，比较参数 dtype、gradient reduction dtype 和 loss dtype。
3. 不看教程，按调用顺序指出 Transformer layer、schedule、DDP buffer、optimizer 的源码文件。

最后尝试口头回答：换成分类 loss 应改哪里？把一个 global batch 分成两个 microbatch，loss
缩放由谁知道？换到 PP=2 后为什么 `forward_step` 不需要新增通信代码？若能从责任边界推出答案，
你已经获得独立修改训练器的能力。教程 3 将故意保持 batch 和 loss 不变，只移动 tensor、层、
序列与 optimizer state 的所有权。
