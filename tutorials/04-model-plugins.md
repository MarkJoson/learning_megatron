# 教程 4：不复制整座 Transformer，怎样让模型长出新结构

> 目标时间：11.75 小时。  
> 开发目标：从一个可观察的自定义 layer 出发，理解 ModuleSpec 如何承载结构变化；再以 MoE、
> Mamba、视觉与检索模型为实验，学会修改模型而不切断并行、checkpoint 和加速能力。

## 0. 一个 adapter 为什么不值得复制整份 Transformer（30 分钟）

产品只要求“每隔两层插入一个 adapter”。复制整个 Transformer layer 看起来最快，但从那一刻
起，你就拥有了一份私有分叉：上游修复 attention、增加 TP 属性或改变 checkpoint key 时，你的
副本不会自动继承。小需求制造了长期维护问题。

我们要研究的是另一种边界：保留 layer 的运行协议，只替换构造配方中的一个角色。MCore 把这份
配方叫 `ModuleSpec`，实例化后仍是普通 PyTorch module。教程不会先讲完所有 spec 类型；我们先
插入一个能留下痕迹的 layer，证明自定义代码确实位于 forward 路径，再逐步走向更大的结构变化。

源码航标：`transformer/spec_utils.py`、`transformer/transformer_layer.py`、
`models/gpt/gpt_layer_specs.py`。先在 CodeGraph 展开 local spec 与 TE spec 的 module/submodules。

## 1. 先给模型装一个“示踪剂”（75 分钟）

仅用 `isinstance` 看到自定义类并不能证明运行经过了它。我们给 layer 加一个非持久计数器，像在
数据流中放入示踪剂：forward 每经过一次就留下痕迹，但不污染 checkpoint。

```python path=tutorials/labs/common/mcore_lab/model_lab.py step=instrumented-layer
class InstrumentedTransformerLayer(TransformerLayer):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.register_buffer(
            "tutorial_forward_calls", torch.zeros((), dtype=torch.int64), persistent=False
        )

    def forward(self, *args, **kwargs):
        self.tutorial_forward_calls.add_(1)
        return super().forward(*args, **kwargs)
```

只替换顶层 module，复用 local spec 的 params/submodules：

```python path=tutorials/labs/common/mcore_lab/model_lab.py step=custom-module-spec
def instrumented_local_spec() -> ModuleSpec:
    base = get_gpt_layer_local_spec()
    return ModuleSpec(
        module=InstrumentedTransformerLayer,
        params=base.params,
        submodules=base.submodules,
    )
```

```bash
torchrun --standalone --nproc-per-node=1 -m mcore_lab.model_lab plugin
```

运行前预测两层模型中每个计数器的值，并问自己：若梯度为零，计数为 1 又证明了什么？实测要求
每层恰好调用一次、loss 有限且存在非零梯度。三项合起来才说明自定义 layer 不仅被构造，而且
参与了可学习的计算。之后的 MoE 与 Mamba 实验会沿用同一种证据思路。

## 2. 当实验要变成上游贡献时（60 分钟）

```bash
WORKTREE="$(./tutorials/scripts/new_worktree.sh)"
echo "${WORKTREE}"
```

在该 worktree 为自定义层添加一个上游风格单元测试，运行对应 pytest；然后查看 diff，练习写
commit message。完成后：

```bash
./tutorials/scripts/remove_worktree.sh "${WORKTREE}"
git -C Megatron-LM status --short
```

这里练习的不是 Git 命令，而是把“本地现象”转成“仓库能长期维护的行为”：测试应说明为什么
计数器不进入 state dict、什么输入能穿过 layer、失败时读者能看到什么。最后固定 checkout 应
保持无修改，让后续实验仍然对应同一个 v0.10 参照系。

## 3. 沿 residual stream 观察一层发生了什么（90 分钟）

一个 token 进入 layer 后，为何 attention 和 MLP 都没有直接替换 residual stream？先画出你以为
的路径，再逐项跟踪 `TransformerLayer.forward`：input norm → self attention → bias/dropout/add → pre-MLP
norm → MLP → residual。对 local 和 TE spec 打印实际类名，确认同一抽象如何落到不同 kernel。

运行 packed sequence 和 MLA 的真实测试：

```bash
pytest -q \
  Megatron-LM/tests/unit_tests/transformer/test_attention_packed_seq.py \
  Megatron-LM/tests/unit_tests/transformer/test_multi_latent_attention.py
```

packed sequence 把多个不同长度样本挤进连续 token，却必须用 `cu_seqlens` 恢复边界。先预测
末端不等于 token 总数时某个 token 会被误认为属于谁，再制造错误。你会看到：省掉 padding
计算的代价，是边界元数据从“优化提示”变成了语义的一部分。

## 4. 当模型结构相同，计算表示却改变了（90 分钟）

Ada GPU 必须走真实 FP8。配置与 spec 同时声明 recipe：

```python path=tutorials/labs/common/mcore_lab/model_lab.py step=fp8-spec
config = TransformerConfig(
    num_layers=2,
    hidden_size=128,
    num_attention_heads=4,
    ffn_hidden_size=512,
    params_dtype=torch.bfloat16,
    pipeline_dtype=torch.bfloat16,
    bf16=True,
    fp8="hybrid",
)
spec = get_gpt_layer_with_transformer_engine_spec(fp8="hybrid")
```

```bash
torchrun --standalone --nproc-per-node=1 -m mcore_lab.model_lab fp8 \
  --evidence tutorials/runs/tutorial-04/fp8.json
```

运行前不要预设 FP8 一定更快。这个模型很小，量化 bookkeeping 和 kernel 启动可能盖过收益。
我们先验证语义链：实际使用 TE module、recipe 确为 hybrid、forward/backward 成功且梯度非零；
再比较 BF16/FP8 的显存与耗时。若速度不符预期，先解释 shape 与固定开销，而不是把“用了 FP8”
直接等同于“获得加速”。

对 bias-activation fusion、masked softmax fusion、fused layer norm 各关闭一次；先判断它们
是否改变模型数学，还是只改变执行路径，再记录实际选择的
kernel。再用固定 shape 捕获 CUDA Graph，第二次 replay 与 eager logits 使用 `1e-4` 容差。
训练镜像中的 TE 1.8 `make_graphed_callables` 还没有 MCore v0.10 传入的 `sample_kwargs` 参数；
教程兼容层把 tensor kwargs 展平为真实的 positional capture 输入，并在 runner 外恢复调用约定，
不是用 eager forward 冒充 graph。验收还要求 `cuda_graph_runners == 2`，证明两个 microbatch
shape 都生成了实际 runner。

## 5. MoE：让容量增长，却不让每个 token 付出全部计算（120 分钟）

普通 Transformer 的每个 token 都经过同一个 FFN。扩大 FFN 能增加容量，却也让每个 token 的
计算一起增长。MoE 想解决的正是这个矛盾：准备许多不同的 FFN，但让每个 token 只使用少数
几个。这样参数容量可以大幅增加，单 token 计算不必同比增长。

选择由 Router 完成。先暂时忘掉 all-to-all，只追踪一个 token：Router 为 8 个专家产生分数，
`topk=2` 后留下两个专家选择，dispatcher 再把 token 送到对应 expert。于是对包含 128 个有效
token 的 microbatch，我们预期看到 `128 × 2 = 256` 次路由分配。先把 256 写在实验记录里；
它不是验收脚本泄露的答案，而是由我们的模型推出来的可证伪预测。

现在给教程 3 的训练器加入具体配置：

```python path=tutorials/labs/common/mcore_lab/train.py step=moe-config
config = TransformerConfig(
    ...,
    num_moe_experts=8,
    moe_router_topk=2,
    expert_model_parallel_size=4,
    expert_tensor_parallel_size=2,
    moe_grouped_gemm=True,
    add_bias_linear=False,
    moe_token_dispatcher_type="alltoall",
    moe_aux_loss_coeff=1e-2,
)
```

在 `super` 运行 EP=4、ETP=2：

```bash
./tutorials/labs/tutorial-04/solution/run_super.sh
```

为什么是 EP=4、ETP=2？EP 把不同专家放到不同 rank，ETP 再让多个 rank 共同计算一个专家；这与
教程 3 静态切层不同，token 的目的地由输入动态决定。v0.10 的 grouped-GEMM experts 不支持 linear bias，因此命令显式传入
`--disable-bias-linear`；若删掉它，应在 `experts.py` 的约束检查处失败。

源码航标依次是 `transformer/moe/router.py`、`token_dispatcher.py`、`experts.py`、
`moe_layer.py`。沿这四站追踪同一个 token，不要一开始钻进所有通信细节。实跑观察到 256 次
分配，与预测一致，并有 2,097,148 个非零 expert 梯度元素；这说明 token 不仅被计数，还真正
通过专家参与了 backward。

如果你的总数不是 256，先别把它归为程序错误。容量限制可能丢弃超额 token，padding 可能使
“输入位置”和“有效 token”不是同一个口径，shared expert 也不属于 top-k 路由计数。依次查看
有效 mask、每专家 capacity、drop/pad 统计和 dispatcher 前后的 shape。预测与观察之间的差距，
正好把 Router、dispatcher 与 Expert 的职责分开。

最后执行 dense-to-MoE upcycling 测试。先预测：一个 dense MLP 变成多个 expert 时，哪些权重
可以复制，Router 的选择参数又从何而来？再从 state dict 观察哪些权重复制、哪些重新初始化。
shared expert 与 routed expert 分别跑一次，不允许只构造对象。上游 upcycling 用例配置 EP=2，因此 solution
通过 `torchrun --nproc-per-node=2 -m pytest` 启动，不能直接调用缺少分布式环境的 `pytest`。

## 6. Mamba/SSM：长序列一定要支付二次 attention 代价吗（75 分钟）

attention 让任意两个位置直接交互，但其计算随序列长度呈二次增长。Mamba/SSM 提出另一种序列
核心；真正的工程问题是：换掉 attention 后，训练框架、并行接口和梯度路径还能否复用？我们
构建 3 层 hybrid Mamba：一层 Mamba、一层 attention、一层 MLP，让差异和共性同时可见。

```python path=tutorials/labs/common/mcore_lab/model_lab.py step=mamba-model
model = MambaModel(
    config,
    mamba_stack_spec,
    vocab_size=512,
    max_sequence_length=16,
    hybrid_attention_ratio=0.3,
    hybrid_mlp_ratio=0.3,
).cuda()
```

先预测三层的实际类型顺序，再让模型输出 layer type 列表并完成 backward。只 import
`causal_conv1d` 与 `mamba_ssm` 不能证明 kernel 可用；固定镜像中的
Mamba 2.0.3 需在构建时把已被 Triton 3 移除的 `tl.math.log1p` 改写为等价的
`tl.log(1 + tl.exp(...))`；否则 import 成功仍会在第一个真实 kernel compile 时失败。教程验收因此
同时要求 26 个有梯度 tensor、非零梯度元素统计和真实 backward。
实跑中 26 个 tensor 获得梯度，共 1,858,787 个非零梯度元素。把 sequence length 翻倍，再比较
attention 与 Mamba 的耗时变化；若小 shape 结果嘈杂，保留它并解释 kernel 固定开销。我们只用
它观察复杂度趋势，不从微型实验外推大模型的绝对性能。

## 7. 同一套 Core 怎样服务不同输入世界（90 分钟）

先用 `model_lab bert/t5` 对真实小模型做 forward/backward，再运行：

```bash
pytest -q \
  Megatron-LM/tests/unit_tests/models/test_clip_vit_model.py \
  Megatron-LM/tests/unit_tests/dist_checkpointing/models/test_retro_model.py
```

LLaVA 的 token-parallel 用例有固定 8-rank topology，必须在 `super` 精确运行
`TestLLaVAModelTokenParallel::test_process_embedding_token_parallel` 和
`test_llava_model_parallelism`；本机测试集合使用 `-m 'not internal'`，避免把依赖 CI 内部 fixture
的测试误报成仓库功能失败。

不要把这节理解成模型名称巡礼。对每个模型写一张输入契约卡：token IDs、image tensor、encoder hidden state、retrieved neighbor
分别从哪里进入。比较 GPT 的 decoder-only、BERT encoder-only、T5 encoder-decoder、LLaVA
vision-language projector 与 RETRO cross-attention。

在运行前为每个模型指出“新增的信息从哪里并入 residual stream”。实测至少让一个 tensor 通过
模型、产生有限输出并反向到参数；若只 import 成功，你仍不知道输入契约是否真的接通。

## 8. 最终验收：从需求反推出最小结构改动（75 分钟）

本机 `solution/run_local.sh` 与 `super` 上的 `solution/run_super.sh` 已经留下以下实跑事实：

- 自定义 ModuleSpec layer 的调用和梯度断言通过。
- FP8 是真实 TE hybrid recipe，无静默 BF16 回退。
- packed sequence、MLA、fusion/CUDA Graph/recompute 路径均有实测。
- MoE 的 router/dispatcher/grouped GEMM/EP/ETP/upcycling 通过。
- Mamba、BERT、T5、Vision/LLaVA、RETRO 均完成真实计算。

这些运行记录证明各种路径真实计算过，却不自动证明你会设计新插件。回到开头的需求：每隔两层
插入 gated adapter。先沿 residual stream 选插入位置，再指出新增类、state-dict key、TP 属性、
checkpoint 兼容策略和单元测试。最后解释为什么没有修改 attention、schedule 和数据层。

若你能让旧 checkpoint 在 adapter 缺失时给出明确初始化策略，让 TP 下的参数属性正确传播，并
用示踪与梯度共同证明路径接通，你就掌握了独立扩展 MCore 的方法，而不是只会运行现成模型族。
