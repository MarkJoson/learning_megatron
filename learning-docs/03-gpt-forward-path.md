# 03｜沿 GPT 前向路径跟踪张量

## 主路径

MCore 的入口是
[`GPTModel`](../Megatron-LM/megatron/core/models/gpt/gpt_model.py)（类约 21 行，`forward` 约
187 行）。逻辑路径是：

```text
input_ids / position_ids
  → embedding（首个 PP stage）
  → rotary position information
  → decoder: TransformerBlock
      → N × TransformerLayer
          → LayerNorm → SelfAttention → BDA
          → LayerNorm → MLP/MoE → BDA
  → output projection（最后 PP stage）
  → vocab-parallel cross entropy（有 labels 时）
```

PP 中间 stage 不拥有完整的首尾逻辑。`pre_process` 控制是否从 token 做 embedding，
`post_process` 控制是否做输出层与 loss。中间 stage 通过 `set_input_tensor` 接收上一 stage 的
激活。因此“同一个 GPTModel 类”在不同 rank 上会构造不同的有效边界。

## 关键张量形状

Transformer 内部主约定是 `[s, b, h]`：sequence、micro-batch、hidden。词表输入通常是
`[b, s]`。TP 后要额外标注某一维是否分片：

- embedding/hidden states：开启 sequence parallel 时，sequence 维可能在 TP ranks 间分片。
- Q：逻辑形状可看作 `[s, b, heads, head_dim]`，每个 TP rank 只持有部分 heads。
- K/V：GQA 下 query groups 少于 attention heads；每 rank 数量由 `num_query_groups / TP` 决定。
- MLP 中间激活：第一线性层按输出维切分，第二线性层按输入维切分。
- logits：`parallel_output=True` 时词表维在 TP ranks 间分片。

在 [`Attention.__init__`](../Megatron-LM/megatron/core/transformer/attention.py) 约 70 行，可以直接
看到 `num_attention_heads_per_partition` 和 `num_query_groups_per_partition` 对 TP world size 的
整除。它是把“配置几何”连接到“本 rank 张量形状”的好锚点。

## 单层内部

[`TransformerLayer.forward`](../Megatron-LM/megatron/core/transformer/transformer_layer.py) 约 254 行
按 residual 主线执行 attention 与 MLP。BDA 表示 Bias + Dropout + Add；将 bias 留给融合函数，
可以减少访存和 kernel launch。残差连接要求输出最终回到 `[s,b,h]`。

[`SelfAttention`](../Megatron-LM/megatron/core/transformer/attention.py) 约 473 行负责生成 QKV，基类
`Attention` 负责 core attention、输出投影、重计算和推理 KV cache 的公共逻辑。
[`MLP`](../Megatron-LM/megatron/core/transformer/mlp.py) 约 30 行负责两次张量并行线性变换与激活。

## 动态分派断点

静态 trace 从 `GPTModel.forward` 到 `TransformerLayer.forward`、以及从
`TransformerLayer.forward` 到 `MLP.forward` 都会在模块字段调用处断开。正确的人工桥接是：

```text
GPTModel.forward → self.decoder(...)
  self.decoder 在 GPTModel.__init__ 中由 transformer_layer_spec 构造
  → TransformerBlock.forward → layer(...)
  layer 来自 TransformerBlock._build_layers
  → TransformerLayer.forward → self.mlp(...)
  self.mlp 来自 TransformerLayerSubmodules.mlp
```

## 易错点

- 把 `[s,b,h]` 和外部常见的 `[b,s,h]` 混用。
- 忘记 `parallel_output` 决定 logits 是否 gather。
- 只看类名，不回溯 spec，因而误判实际后端。
- 把训练 activation checkpoint 与推理 KV cache 当成同一种缓存。
- 认为所有 PP rank 都会计算 loss；实际只在最后 stage 收口。

## 自测

给定 `hidden_size=4096`、`num_attention_heads=32`、`num_query_groups=8`、`TP=4`，写出每个
TP rank 的 attention heads、query groups 和 head dim。然后说明为何这些值必须整除。
