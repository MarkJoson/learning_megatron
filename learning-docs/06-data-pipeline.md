# 06｜从文档 token 到 GPT microbatch

## 数据层的分层

```text
二进制 token 文件 + 索引
  → IndexedDataset（按 document 取 token）
  → GPTDataset（sample/shuffle/document indices）
  → BlendedMegatronDataset（可选，多数据源混合）
  → DataLoader / data iterator
  → pipeline forward_step_func
```

[`GPTDataset`](../Megatron-LM/megatron/core/datasets/gpt_dataset.py) 约 65 行是主入口，
`__getitem__` 约 160 行返回训练所需字段。底层
[`IndexedDataset`](../Megatron-LM/megatron/core/datasets/indexed_dataset.py) 负责高效读取已有 token，
并不在训练时做昂贵的原始文本 tokenization。

## 为什么需要三种索引

- **document index**：一个 epoch 中按什么顺序访问文档。
- **sample index**：固定长度样本在文档流中的起止位置；一个样本可能跨文档。
- **shuffle index**：训练呈现样本的顺序。

将这些索引预构建并缓存，可以把大规模语料的切片规则从每次 `__getitem__` 中移走，也保证不同
rank 按确定规则得到一致的数据划分语义。

## GPT 样本的移位

语言模型通常读取 `sequence_length + 1` 个 token：

```text
原始:  t0  t1  t2  ...  tS
input: t0  t1  t2  ...  t(S-1)
label: t1  t2  t3  ...  tS
```

loss mask 决定哪些位置进入目标函数；attention mask 决定 token 可见性；position ids 决定位置
编码输入。EOD 边界附近是否重置 position/attention 或屏蔽 loss 由数据配置控制，不能只从模型
forward 猜测。

## DP 与随机性

DP ranks 读取不同样本，但模型并行 ranks 通常需要对同一 microbatch 保持一致的输入语义。
数据采样器、随机种子和 consumed samples 共同决定断点恢复后的数据位置。排查“恢复训练后 loss
轨迹跳变”时，应同时检查模型/优化器状态与数据迭代状态。

## 易错点

- 把 document、sample、token 三个计数单位混用。
- 忘记样本需要多取一个 token 才能构造 next-token labels。
- 在所有 PP stages 都读取完整 batch，造成无谓开销或输入不一致。
- 修改 sequence length 后继续复用不兼容的缓存索引。
- 只同步 PyTorch RNG，却忽略数据 sampler 的 seed/consumed samples。

## 阅读顺序

1. `GPTDatasetConfig.__post_init__`：配置约束。
2. `GPTDataset.__getitem__`：最终 batch 字段。
3. sample/document/shuffle index 构造函数：样本边界。
4. `BlendedMegatronDatasetBuilder`：train/valid/test 与多数据源构造。
5. `IndexedDataset.get/read`：底层 I/O，最后再读。

## 自测

1. sequence length 为 2048 时，一个无额外处理的 GPT sample 最少要读取多少 token？
2. sample 跨越两个 document 时，EOD reset 配置会影响哪些输出字段？
3. 为什么 checkpoint 恢复的可复现性不仅是 RNG state 问题？
