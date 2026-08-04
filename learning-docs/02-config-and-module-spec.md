# 02｜配置与 ModuleSpec：模型是怎样被组装出来的

## 两类配置不要混淆

`TransformerConfig` 描述数值和策略，例如 hidden size、layer 数、attention heads、TP/PP、
重计算、精度与融合选项。`ModuleSpec` 描述“这个位置实际实例化哪一种模块，以及它的子模块
是什么”。前者回答“多大、怎么运行”，后者回答“用谁实现”。

因此看到 `self.self_attention(...)` 时，只读 `TransformerLayer` 还不能知道最终进入 PyTorch
实现还是 Transformer Engine 实现；必须回溯创建它的 spec。

## 组装层次

```text
GPTModel
└── embedding（仅 pre_process stage）
└── TransformerBlock / decoder
    ├── TransformerLayer 1
    │   ├── input_layernorm
    │   ├── self_attention
    │   ├── self_attn_bda
    │   ├── pre_mlp_layernorm
    │   ├── mlp / MoE
    │   └── mlp_bda
    └── ...
└── output_layer + loss（仅 post_process stage）
```

`TransformerLayerSubmodules` 在
[`transformer_layer.py`](../Megatron-LM/megatron/core/transformer/transformer_layer.py) 约 20 行定义
这些插槽；`TransformerLayer.__init__` 通过 `build_module` 实例化。`TransformerBlockSubmodules`
与 `_get_block_submodules` 在
[`transformer_block.py`](../Megatron-LM/megatron/core/transformer/transformer_block.py) 约 115/134 行
把单层 spec 扩展成本 PP rank 上需要构造的多层列表。

## 为什么需要 spec

- 在相同模型结构下切换本地实现和 Transformer Engine。
- 对 Attention、MLP、LayerNorm、Bias-Dropout-Add 分别替换实现。
- 让 GPT、T5、MoE 或外部模型共享 block 框架。
- 让 checkpoint 的逻辑键名与具体实现之间保持可映射。

代价是静态调用图会在字段调用处断开：`self.decoder(...)`、`self.mlp(...)` 是运行时绑定的
模块。CodeGraph 对 `GPTModel.forward → TransformerLayer.forward` 未给出直接静态路径，正是
这个动态分派边界。阅读时采用“字段名 → 构造处 `build_module` → spec 提供者 → 实际类”的路线。

## 阅读一份配置的检查表

1. 基本几何：`num_layers`、`hidden_size`、`num_attention_heads`、`ffn_hidden_size`。
2. 并行几何：TP、PP、CP、EP 大小，以及 VPP 层分块。
3. Attention 变体：GQA 的 `num_query_groups`、RoPE、mask 类型。
4. 精度与内核：bf16/fp16/fp8、TE、本地融合实现。
5. 内存策略：activation recompute、sequence parallel、CPU offload。
6. MoE：expert 数、top-k、capacity/load balancing 相关选项。

配置校验通常靠 `TransformerConfig.__post_init__` 提前拒绝不整除或不兼容组合。看到断言时先
把它翻译成几何约束，而不是急着删除断言。

## 自测

1. `TransformerLayer` 中 `self.mlp` 的类为什么不能只由该文件确定？
2. 若要将 self-attention 换成实验实现，最小侵入点为何是 spec，而不是复制整个 GPTModel？
3. 为什么 PP rank 上 `layer_number` 需要全局 offset？它会影响哪些与层号相关的状态？
