# 教程 1：追踪一条中文维基文本，直到它成为训练样本

> 目标时间：7.25 小时。环境镜像首次下载/编译不计时；数据下载计时。  
> 最终产物：版本可追溯的中文语料、8K tokenizer、MCore `.bin/.idx`、真实 GPTDataset batch。更重要的
> 产物是一种排查能力：面对异常 loss，你能从 batch 一直追问到原始文章，而不是先怀疑模型。

## 0. 从一次“模型没有改，loss 却变了”的事故开始（30 分钟）

设想你昨天和同事都从同一个 commit 启动训练，也都写了 `seed=1234`。你的首步 loss 是 8.9，
同事却是 9.3。你们反复检查模型参数，最后发现一台机器下载了更新后的语料，另一台 tokenizer
把 `<mask>` 当成了未知词。随机种子没有撒谎；它只是从未承诺固定这些东西。

这就是第一课不先写模型的理由。我们要调查的问题不是“怎样把文本转成 `.bin/.idx`”，而是：
**一个训练样本究竟凭什么可以被复现和解释？** 接下来的每个文件都是这个问题的一部分证据。
我们会选中一篇真实文章，跟着它经历规范化、分词、磁盘索引和样本切片，直到它成为
`tokens/labels/loss_mask`。走完以后，你应当能回答三个没有捷径的问题：这个 token 来自哪篇
文章，哪个版本的 tokenizer 产生了它，以及为什么它在这个位置参与 loss。

先确认实验环境能承载这条调查链：

```bash
./tutorials/environment/run_local.sh \
  python tutorials/environment/preflight.py --stack train
```

这条命令不是教程的第一个“任务”，而是排除一个无趣的解释：如果 CUDA、SentencePiece 或
FAISS 根本不可用，后面的异常就没有分析价值。只想理解代码时可用 8 篇内置 fixture；本教程
给出的观察数字来自固定 revision 的真实中文维基数据。

## 1. 先想象样本，再去源码中寻找它（45 分钟）

先选一篇短文章，写下你认为训练器最终至少需要保存的三类信息。正文 token 显然要保存；但若
只有一条连续的整数流，系统怎样知道文章在哪里结束？若从中间截出 128 个 token，标签又从哪里
来？先保留这两个疑问，不急着看答案。

源码航标从 `megatron/core/datasets/indexed_dataset.py::IndexedDatasetBuilder` 开始，再跟到
`gpt_dataset.py::GPTDataset.__getitem__` 和
`blended_megatron_dataset_builder.py::BlendedMegatronDatasetBuilder.build`。

此时再看三个角色会更容易理解：

1. `megatron/core/datasets/indexed_dataset.py`：磁盘上的 `.idx` 保存长度、偏移和文档边界，
   `.bin` 保存连续 token。
2. `megatron/core/datasets/gpt_dataset.py`：把文档映射为固定长度的 tokens、labels、mask 和
   position IDs。
3. `megatron/core/datasets/blended_megatron_dataset_builder.py`：决定哪些 rank 构建并共享索引。

不要把它们记成三个文件名。把下面的数据流当作一个待证猜想：左边保存“内容身份”，中间保存
“可随机访问的 token”，右边制造“这一步训练所需的视图”。在 CodeGraph 中展开
`IndexedDatasetBuilder` 后，找出每次形态变化发生的位置：

```text
Hugging Face row -> normalized JSONL -> SentencePiece IDs
                   -> IndexedDatasetBuilder -> .bin + .idx
                   -> GPTDataset -> tokens/labels/loss_mask/position_ids/attention_mask
```

现在可以回答第一个疑问了：`document_indices` 是累积的序列边界，因此长度应为文档数加一；
它不是原始 Wikipedia ID。内容身份会留在 manifest，计算布局会进入 `.idx`。刻意分开两者，
让我们既能改变磁盘布局，又不丢失文章来源。

## 2. 为什么“同一个 seed”仍可能得到不同语料（75 分钟）

先做一个预测：如果上游 Wikipedia 明天增加了一篇文章，而我们仍用同一个随机种子抽取 4096
篇，结果会不会改变？答案取决于抽样发生在什么集合、按什么顺序进行。仅固定 seed 并没有固定
候选集合，也没有固定数据版本。

因此本实验固定四件彼此不同的东西：数据集、配置、revision 和选择规则。

```python
DATASET_ID = "wikimedia/wikipedia"
DATASET_CONFIG = "20231101.zh"
DATASET_REVISION = "b04c8d1ceb2f5cd4588862100d08de323dccfbaa"
SELECTION_SEED = 20260803
```

在工作副本的 `mcore_lab/data.py` 中加入规范化和稳定排序。下面是本步骤的完整逻辑：

```python path=tutorials/labs/common/mcore_lab/data.py step=normalize-and-select
def normalize_text(text: str) -> str:
    lines = (" ".join(line.split()) for line in unicodedata.normalize("NFKC", text).splitlines())
    return "\n".join(line for line in lines if line).strip()


def stable_score(document_id: str) -> str:
    return hashlib.sha256(f"{SELECTION_SEED}:{document_id}".encode()).hexdigest()


def split_for_id(document_id: str) -> str:
    bucket = int(hashlib.sha256(document_id.encode()).hexdigest()[:8], 16) % 100
    return "train" if bucket < 90 else "validation" if bucket < 95 else "test"
```

这里的 `stable_score` 不是为了“更随机”，而是让文章的选择只依赖稳定 ID。不要调用没有
revision 的 `load_dataset`。先稳定读取 8192 篇符合长度限制的文章，再按
`stable_score` 取 4096 篇；manifest 为每篇保存 `id/url/split/text_sha256`。这样即使后续
代码把 JSONL 重新排序，也能检测内容是否改变。

```bash
./tutorials/environment/run_local.sh python -m mcore_lab.data \
  --data-dir tutorials/data/wiki-zh sample --max-docs 4096 --scan-docs 8192

python - <<'PY'
import json
from pathlib import Path
m = json.loads(Path("tutorials/data/wiki-zh/manifest.json").read_text())
print(m["dataset"], m["config"], m["revision"], len(m["documents"]))
print({row["split"] for row in m["documents"]})
PY
```

实跑得到 4096 篇文章，后续共编码出 14,412,326 个 token。不要只是核对这个数字；任选一个
manifest 条目，重新计算 `text_sha256`，再修改一处空白并重算。你会看到“人眼看来还是同一篇
文章”和“训练输入逐字节相同”是两种不同的承诺。manifest 里的许可字段与 URL 则回答另一个
问题：为什么一份可训练的纯文本还不是一个可交付的数据产品？

## 3. Tokenizer 不是预处理工具，而是模型输入契约（60 分钟）

一句中文进入模型后不会再保留“字”或“词”的边界，只剩整数。先写下你认为下面这句话会被切成
多少段：`张量并行不是数据并行`。答案不重要；重要的是等会儿比较实际切分时，你会注意到词表
学到了什么，而不是只看到一串 ID。

向 `train_tokenizer` 加入以下完整训练参数：

```python path=tutorials/labs/common/mcore_lab/data.py step=train-tokenizer
spm.SentencePieceTrainer.train(
    input=str(data_dir / "tokenizer-corpus.txt"),
    model_prefix=str(data_dir / "mcore_zh"),
    vocab_size=8000,
    model_type="bpe",
    character_coverage=0.9995,
    shuffle_input_sentence=False,
    input_sentence_size=0,
    pad_id=0,
    bos_id=1,
    eos_id=2,
    unk_id=3,
    user_defined_symbols=["<mask>"],
    hard_vocab_limit=False,
)
```

然后实现 `SentencePieceMegatronTokenizer`。这里最值得理解的并非 adapter 写法，而是特殊词元
的含义必须跨越数据和模型两个世界：`pad` 不应制造 loss，`eod` 标记文档边界，`mask` 必须真的
有词表项。本项目令 `eod == eos`，这是显式设计选择，不是可以散落在代码里的魔法数字。

```bash
./tutorials/environment/run_local.sh python -m mcore_lab.data \
  --data-dir tutorials/data/wiki-zh train-tokenizer --vocab-size 8000
```

现在编码刚才那句话，比较预测的段数、实际 piece 和解码结果。再编码 `<mask>`：如果它变成
`<unk>`，训练仍可能运行，但掩码任务的语义已经丢了。这类“输出形状正确、含义错误”的问题，
正是 tokenizer 必须被当作契约的原因。

## 4. 一条整数流如何重新拥有“文章边界”（75 分钟）

`.bin` 可以想成一本把所有文章页码撕掉后连在一起的书，`.idx` 则负责恢复目录。每篇文章作为
一个 document、一个 sequence，并在末尾追加 EOD：

```python path=tutorials/labs/common/mcore_lab/data.py step=build-index
def build_index(data_dir: Path) -> Path:
    tokenizer = SentencePieceMegatronTokenizer(data_dir / "mcore_zh.model")
    prefix = data_dir / "wikipedia_zh_text_document"
    builder = IndexedDatasetBuilder(get_bin_path(str(prefix)), dtype=np.int32)
    for row in iter_jsonl(data_dir / "wikipedia-zh.jsonl"):
        ids = tokenizer.tokenize(row["title"] + "\n" + row["text"]).tolist()
        ids.append(tokenizer.eod)
        builder.add_document(torch.tensor(ids, dtype=torch.int64), [len(ids)])
    builder.finalize(get_idx_path(str(prefix)))
    return prefix
```

```bash
./tutorials/environment/run_local.sh python -m mcore_lab.data \
  --data-dir tutorials/data/wiki-zh build-index
```

在运行故障实验前，先画出 3 篇文章时预期的 `document_indices`。如果忘记 `add_document` 而只
调用 `add_item`，但从不 `end_document`，token 仍会出现在 `.bin`；丢失的是“哪些 sequence
属于同一文档”。reader 的断言不是繁琐限制，而是在阻止一份不可解释的数据悄悄进入训练。

## 5. 为什么 129 个 token 只能产生 128 个训练位置（60 分钟）

语言模型在位置 *i* 看见 token *i*，预测 token *i+1*。因此在看实现前先预测：长度为 128 的
`tokens` 和 `labels`，底层至少要取多少个 token？答案是 129。这个简单的错一位关系，是许多
“loss 正常下降但训练目标错误”事故的源头。

先执行严格往返：JSONL 第一篇重新 tokenize 后必须与 `IndexedDataset[0]` 逐 token 相等；
文档边界必须为 `[0, 1, ..., 4096]`。

再创建真实配置：

```python path=tutorials/labs/common/mcore_lab/data.py step=gpt-dataset-config
config = GPTDatasetConfig(
    random_seed=SELECTION_SEED,
    sequence_length=128,
    blend=([str(prefix)], None),
    split="90,5,5",
    path_to_cache=str(data_dir / "gpt-cache"),
    tokenizer=tokenizer,
    reset_position_ids=False,
    reset_attention_mask=False,
    eod_mask_loss=False,
    create_attention_mask=True,
)
train, validation, test = BlendedMegatronDatasetBuilder(
    GPTDataset, [32, 4, 4], lambda: True, config
).build()
```

执行：

```bash
./tutorials/environment/run_local.sh python -m mcore_lab.data \
  --data-dir tutorials/data/wiki-zh verify \
  --evidence tutorials/runs/tutorial-01/run-manifest.json
./tutorials/environment/run_local.sh python -m mcore_lab.data \
  --data-dir tutorials/data/wiki-zh verify-gpt --sequence-length 128
```

打开一个 sample，不要先读断言。自己找到 `tokens` 与 `labels` 第一个不符合错一位关系的位置；
若没有，再检查 causal mask 中 `True` 的方向和 EOD 对应的 `loss_mask`。本配置
`eod_mask_loss=False`，所以 EOD 参与 loss——这不是普遍真理，而是当前实验的选择。

若实际样本跨越了两篇文章，不要把它当作索引损坏。`GPTDataset` 可以把多个文档拼成定长序列；
真正需要追问的是 EOD 是否仍在、position ID 是否重置，以及这些行为是否与配置一致。此时再跑
`verify` 与 `verify-gpt`，断言就成为对你推理的检验，而不是替你思考的答案。

## 6. 当“一个样本”不再只来自一篇纯文本（45 分钟）

- 复制索引为第二个前缀，用权重 `[0.7, 0.3]` 构建 blended dataset，统计前 1000 个样本来源。
- 用 `IndexedDatasetBuilder(multimodal=True)` 分别写入 mode 0/1，观察 `.sequence_modes`。
- 阅读 `datasets/retro`，用 32 个短 chunk 建一个 FAISS 邻居 fixture，确认查询不会返回自身。

在动手前分别预测：0.7 权重是否意味着前 10 个样本必有 7 个来自第一个语料？mode 应附着于
document 还是 sequence？最近邻检索为什么必须排除查询 chunk 自身？实际结果会迫使你区分
长期比例与短窗口波动、内容与模态元数据、相似度最高与训练上有用。

这三项使用小 fixture，不需要下载图片或完整 RETRO 语料，但调用真实 MCore builder 和真实
FAISS 索引；教程 4 会把这些输入契约接到模型上。这里的目标不是一次掌握三个领域，而是看见
同一数据抽象如何继续容纳更复杂的样本。

## 7. 最终验收：你现在能从 batch 走回原文吗（45 分钟）

当你已经能预言每个中间产物的作用后，用完整脚本复现实验：

```bash
./tutorials/labs/tutorial-01/solution/run.sh full
```

脚本会确认以下事实，它们是实验的可复现底座：

- manifest 固定 4096 篇且所有内容 SHA256 可复算。
- tokenizer 特殊词元契约明确，中文编码/解码通过。
- `.bin/.idx` 文档数、token 数和首文档逐 token 往返一致。
- GPTDataset 的 tokens、labels、mask 和 position IDs 断言通过。
- `tutorials/runs/tutorial-01/run-manifest.json` 记录源码提交、命令、耗时和产物 hash。

但脚本通过还不是本课的终点。任选一个 batch 中的 EOD，沿 sample index、`.idx`、manifest
一直找到相邻的原始文章；然后假设首步 loss 突然变化，列出你会按什么顺序排除 revision、文本
hash、tokenizer hash、文档边界和 sample cache。若你能在不重跑训练的情况下提出可证伪的
判断，就已经不只是“会制作数据”，而是能独立修改清洗、切分或 tokenizer，并知道怎样证明
修改没有悄悄改变别的语义。
