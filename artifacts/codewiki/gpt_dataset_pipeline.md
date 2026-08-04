# GPT 数据集流水线（Megatron Core v0.10）

`gpt_dataset_pipeline` 把预处理后的变长 token 序列转换为 GPT 预训练可直接消费的定长、自回归样本。它负责 train/valid/test 切分、多数据源混合、跨文档拼接、可复现随机顺序、label/mask/position id 构造，以及这些派生索引的磁盘缓存；它不负责原始文本预处理、batch sampler、host-to-device copy，也不执行模型的 TP/PP/DP 通信。

本文以源码标签 **`core_v0.10.0`** 为基线，只讨论 `megatron/core/datasets` 主线中的以下文件：

- `megatron_tokenizer.py`
- `utils.py`
- `megatron_dataset.py`
- `blended_megatron_dataset_config.py`
- `blended_dataset.py`
- `blended_megatron_dataset_builder.py`
- `gpt_dataset.py`

底层 `.bin/.idx` 格式与 reader/builder 已在 [IndexedDataset 存储层](indexed_dataset_storage.md) 中说明，本文只解释它们如何进入 GPT 样本构造。本文不采用 `megatron/legacy/` 下的 dataset、model 或训练路径。

## 1. 设计动机

### 1.1 为什么需要三层数据集

GPT 训练面对的是三个不同粒度的问题：

1. **低层存储**要高效定位一段已分词的变长 token；
2. **中层采样**要把若干文档首尾相接，切成固定长度 `S` 的自回归样本；
3. **顶层混合**要按权重把多个语料源交织成一个逻辑数据集。

把三者塞进同一个 `Dataset` 会让存储格式、epoch 语义、混合权重和模型输入相互耦合。MCore 因此采用：

```text
IndexedDataset  ->  GPTDataset  ->  BlendedDataset
低层变长序列        中层定长样本      顶层多源选择
```

`BlendedMegatronDatasetBuilder` 负责按配置装配这三层。常见的“单 prefix、无显式权重”路径会省略没有必要的 `BlendedDataset`；共享分布下若单 prefix 仍显式给出权重，v0.10 会继续走顶层混合路径。

### 1.2 为什么预先构建三类 GPT 索引

如果每次 `__getitem__` 都临时遍历文档、累计长度并随机选样本，Python 热路径会很慢，而且各 DataLoader worker/rank 很难保证完全一致的顺序。`GPTDataset` 把随机性和边界计算前移到构造阶段：

- `document_index` 决定多个 epoch 中的文档排列；
- `sample_index` 把每个样本表示成 token 流上的起止坐标；
- `shuffle_index` 决定对外暴露的样本顺序。

运行时一次查询只需做数组索引和一到数次 `IndexedDataset.get()`。索引由 C++ helper 批量构建并可 mmap 复用，Python 只负责调度和样本封装。

### 1.3 为什么配置、随机顺序和缓存身份必须绑定

同一个语料前缀在不同 `sequence_length`、split、seed 或 tokenizer 下代表不同数据集。`MegatronDataset` 把关键字段序列化为 `unique_description`，再计算 MD5 作为缓存文件名前缀。MD5 在这里是**缓存键**，不是安全哈希；其目标是让所有 rank 对“这组派生索引是否可复用”得到同一个答案。

这也形成一个重要维护约束：任何会改变索引内容的新配置字段，都必须进入缓存身份。否则新配置会静默加载旧索引。第 10 节给出 v0.10 的具体边界和修订建议。

### 1.4 模块边界

本模块负责：

- 解析 `train/valid/test` 比例和 blend 描述；
- 构造或加载 `IndexedDataset`；
- 为每个 split 建立 `GPTDataset`，必要时再建立 `BlendedDataset`；
- 生成单样本 `tokens`、`labels`、`attention_mask`、`loss_mask`、`position_ids`；
- 在分布式启动期间用 global rank 0 优先填充缓存。

本模块不负责：

- 把原始文本调用 `MegatronTokenizer.tokenize()` 后写成 `.bin/.idx`；
- DataLoader sampler 如何按 DP rank 分片；
- batch 的 H2D copy 或在 TP/PP ranks 间广播；
- PP activation/gradient P2P、TP collective、DP 梯度同步；
- optimizer step、microbatch 数量和 pipeline 1F1B 调度。

后四项分别属于模型/训练运行时。并行拓扑见 [并行运行时配置](parallel_runtime_configuration.md)，一个 optimizer step 的 microbatch 数量和流水线阶段见 [Microbatch 数量调度](microbatch_scheduling.md)。

## 2. 系统位置、依赖与总体架构

```mermaid
flowchart TB
    Raw["原始文本"]
    TokImpl["MegatronTokenizer 实现<br/>离线 tokenize"]
    IDBuilder["IndexedDatasetBuilder"]
    Storage["prefix.bin + prefix.idx"]

    Config["GPTDatasetConfig<br/>split / blend / S / seed"]
    Builder["BlendedMegatronDatasetBuilder"]
    Low["IndexedDataset<br/>低层变长 token 序列"]
    Mid["GPTDataset<br/>document/sample/shuffle index"]
    Top["BlendedDataset<br/>dataset/sample mapping"]
    Loader["DataLoader + sampler<br/>模块外"]
    Batch["microbatch<br/>[B, S]"]
    GPT["GPTModel / pipeline schedule"]

    Helpers["C++ helpers<br/>build_sample_idx<br/>build_blending_indices"]
    Cache["NumPy index cache<br/>.npy + description"]
    PS["parallel_state<br/>is_built_on_rank 策略来源"]
    World["torch.distributed 默认进程组<br/>barrier"]

    Raw --> TokImpl --> IDBuilder --> Storage
    Storage --> Low
    Config --> Builder
    PS -.-> Builder
    Builder --> Low --> Mid
    Builder --> Top
    Mid --> Top
    Mid <--> Cache
    Top <--> Cache
    Helpers --> Mid
    Helpers --> Top
    Builder <--> World
    Top --> Loader
    Mid --> Loader
    Loader --> Batch --> GPT
```

### 2.1 直接依赖

| 依赖 | 在本模块中的用途 | 进一步阅读 |
|---|---|---|
| `IndexedDataset` | 提供 `sequence_lengths` 和 `get(idx, offset, length)`；本地可选 mmap，S3 可流式读取 | [IndexedDataset 存储层](indexed_dataset_storage.md) |
| `torch.utils.data.Dataset` | 统一 `__len__` / `__getitem__`，供 DataLoader 消费 | PyTorch 接口，不由 MCore 扩展通信语义 |
| NumPy | 派生索引、mmap cache、确定性 RNG、split 数组 | 本文第 6、10 节 |
| `datasets.helpers` | C++ 构建 sample/blend index，避免 Python 长循环 | 本文第 6.3、7.1 节 |
| `torch.distributed` | global rank 0 优先构建缓存；默认进程组 barrier | 本文第 9 节 |
| `parallel_state` | 只读取 virtual PP rank 做构造期约束；实际构建 rank 由 callback 注入 | [并行运行时配置](parallel_runtime_configuration.md) |

`GPTDataset` 生成的数据最终喂给 [GPT 语言模型](gpt_language_model.md)。模型如何做 tensor parallel、pipeline P2P 和 loss 计算不在本文复制；数据模块只保证输入字段和形状契约。

## 3. 文件、入口符号、关键调用与阅读顺序

下表同时给出每个当前模块文件的入口、调用关系和最容易误解的点。表中的顺序也是建议的第一次源码阅读顺序。

| 顺序 | 文件 | 入口符号 | 关键调用关系 | 首要易错点 |
|---:|---|---|---|---|
| 1 | `datasets/utils.py` | `Split`、`normalize()`、`get_blend_from_list()` | CLI 风格列表 → blend tuple；split 枚举供 config/builder 定位 | 三个 split 的列表必须严格按 `train=0, valid=1, test=2`；解析采用启发式 |
| 2 | `datasets/megatron_tokenizer.py` | `MegatronTokenizer` | tokenizer 子类 → `unique_identifiers` → dataset cache key | `GPTDataset` 不在线 tokenize，只读取 `eod`/`pad`；子类必须把身份参数传给 `super()` |
| 3 | `datasets/blended_megatron_dataset_config.py` | `BlendedMegatronDatasetConfig`、`parse_and_normalize_split()`、`convert_split_vector_to_split_matrix()` | 配置 `__post_init__()` → mode 校验 → `split_matrix` | `blend`、`blend_per_split`、mock 三种模式互斥；全零 split 没有友好错误 |
| 4 | `datasets/megatron_dataset.py` | `MegatronDataset` | 子类构造 → 关键配置 JSON → MD5 cache key | 新增影响索引的配置字段时必须扩展 `_key_config_attributes()` |
| 5 | `datasets/gpt_dataset.py` | `GPTDatasetConfig`、`GPTDataset`、`MockGPTDataset` | builder → low-level dataset → GPT 三索引 → `__getitem__()` | `sample_index` 坐标不是原始 document id；mask 中 `True` 表示禁止 attention |
| 6 | `datasets/blended_dataset.py` | `BlendedDataset` | top-level index → 选择 mid-level dataset → 转发 `__getitem__()` | `weights` 类型必须完全一致；最多 32766 个数据源；返回值额外含 `dataset_id` |
| 7 | `datasets/blended_megatron_dataset_builder.py` | `BlendedMegatronDatasetBuilder` | `build()` → split/多源决策 → rank 0/cache/barrier → mid/top-level dataset | `build()` 必须由所有 distributed ranks 对称调用，callback 不能破坏 barrier 对称性 |

推荐先建立下面两条主调用链，再进入各辅助函数：

```text
构造链：
BlendedMegatronDatasetBuilder.build
  -> _build_blended_dataset_splits
  -> _build_megatron_datasets_parallel
  -> _build_megatron_dataset_splits
  -> GPTDataset.build_low_level_dataset
  -> build_generic_dataset(GPTDataset, ...)
  -> GPTDataset.__init__
  -> _build_document_sample_shuffle_indices
  -> [可选] build_generic_dataset(BlendedDataset, ...)

读取链：
BlendedDataset.__getitem__
  -> dataset_index[idx], dataset_sample_index[idx]
  -> GPTDataset.__getitem__
  -> _query_document_sample_shuffle_indices
  -> IndexedDataset.get
  -> _get_ltor_masks_and_position_ids
```

## 4. 基础契约与配置模型

### 4.1 `MegatronTokenizer`：身份和特殊 token 的契约

`MegatronTokenizer` 是抽象接口，要求子类提供：

- `tokenize(text)`；
- `vocab`、`inv_vocab`、`vocab_size`；
- GPT 至少需要 `eod`，`pad` 可选；
- `detokenize()`、`offsets()` 及其他特殊 token 属性是可选能力，基类默认抛 `NotImplementedError`。

构造器把类名、所有 `tokenizer_paths` 和所有 keyword options 写入有序的 `unique_identifiers`。这个对象会嵌入 `MegatronDataset.unique_description`，因此 tokenizer 身份参与缓存键。

需要特别区分两条路径：

```mermaid
flowchart LR
    Raw["原始文本"] --> T["tokenizer.tokenize()"] --> Build["离线 IndexedDatasetBuilder"]
    Build --> Files[".bin/.idx"]
    Files --> GPTD["GPTDataset"]
    T -.->|"只提供 eod/pad 和缓存身份"| GPTD
```

`GPTDataset.__getitem__()` **不会**调用 `tokenize()`。训练期输入已经是 token id；tokenizer 对象只提供特殊 token 语义和唯一描述。若 tokenizer 子类还有会改变 token id 的隐式状态，却没有作为 path/keyword option 传入 `MegatronTokenizer.__init__()`，不同 tokenizer 可能错误复用同一份 dataset cache。

### 4.2 `Split` 与 blend 列表解析

`Split` 的数值是稳定的数组位置约定：

| 枚举 | value | 所有三元素列表中的位置 |
|---|---:|---:|
| `Split.train` | 0 | `sizes[0]`、`split_matrix[0]`、`blend_per_split[0]` |
| `Split.valid` | 1 | `sizes[1]`、`split_matrix[1]`、`blend_per_split[1]` |
| `Split.test` | 2 | `sizes[2]`、`split_matrix[2]`、`blend_per_split[2]` |

`get_blend_from_list()` 接受两种扁平形式：

```text
[prefix_a, prefix_b]
[30, prefix_a, 70, prefix_b]
```

偶数长度输入会先尝试把第 0、2、4... 项解析成 float；如果全部成功，就得到显式权重。混合“可解析/不可解析”结果存在顺序相关的 v0.10 边界：第一次失败之后若再出现可解析项会触发断言；若可解析项都位于第一次失败之前，则实现会退化为把整个列表当作无权重 prefixes。它是面向参数列表的便利解析器，不是严格 schema validator；调用方不应依赖这种混合输入行为。

### 4.3 split 从比例到低层索引区间

`parse_and_normalize_split("99,1,0")` 先取出十进制片段，补足三个元素，再除以总和：

```text
[99, 1, 0] -> [0.99, 0.01, 0.0]
```

`convert_split_vector_to_split_matrix()` 将累计比例变为不重叠的半开区间：

```text
[0.99, 0.01, 0.0] -> [(0.00, 0.99), (0.99, 1.00), None]
```

builder 对低层元素数 `N` 使用：

```text
beg_i = round(split_matrix[i].start * N)
end_i = round(split_matrix[i].end   * N)
indices_i = arange(beg_i, end_i, dtype=int32)
```

因此 split 在任何 shuffle 之前完成，三个区间不会共享低层 sequence id。随后 `document_index` 只在各自 split 内打乱。对 GPT 而言，`N = IndexedDataset.sequence_lengths.shape[0]`；这里按**低层 sequence** 切分，不读取 `.idx` 的逻辑文档边界。

可选的第二个 split vector 会取同名 split 区间的交集，用于约束已由另一比例预处理的数据。无交集时该 split 为 `None`。

### 4.4 `BlendedMegatronDatasetConfig`

关键字段分成四组：

| 类别 | 字段 | 作用 |
|---|---|---|
| 可复现性/shape | `random_seed`、`sequence_length` | 控制 document/shuffle index 和单样本长度 `S` |
| 数据来源 | `blend`、`blend_per_split`、`split`、`split_matrix` | 选择共享分布、分 split 分布或 mock 模式 |
| 构建/存储 | `num_dataset_builder_threads`、`path_to_cache`、`mmap_bin_files` | 控制并行构建、派生索引位置和本地 `.bin` 读取后端 |
| 语义 | `tokenizer`、`renormalize_blend_weights`、`mock` | 特殊 token、过采样修正、合成数据 |

三种配置模式：

```mermaid
flowchart TD
    Start["BlendedMegatronDatasetConfig.__post_init__"] --> BPS{"blend_per_split 中有非 None?"}
    BPS -->|"是"| Per["要求 blend=None 且 split=None<br/>长度必须为 3"]
    BPS -->|"否"| Blend{"blend is not None?"}
    Blend -->|"是"| Shared["要求 split 非 None<br/>由同一分布切 train/valid/test"]
    Blend -->|"否"| Mock["mock=True<br/>强制 split='1,1,1'"]
    Shared --> Matrix["parse/normalize -> split_matrix"]
    Mock --> Matrix
    Per --> Done["每个 split 自带独立前缀分布"]
    Matrix --> Done
```

- `blend=(prefixes, weights_or_none)`：多个 split 来自同一批前缀，先按 `split_matrix` 切每个前缀；
- `blend_per_split=[train_blend, valid_blend, test_blend]`：每个 split 独立使用完整范围 `(0,1)`，其中某项可为 `None`；
- 两种 blend 都未提供：自动构造 `MockGPTDataset`，并把 split 设为平均三份。

### 4.5 `GPTDatasetConfig`

`GPTDatasetConfig` 在通用配置上增加自回归语义：

| 字段 | 默认值/要求 | 影响 |
|---|---|---|
| `reset_position_ids` | 必须显式给出 bool | 每个 EOD 后 position id 是否从 0 重启 |
| `reset_attention_mask` | 必须显式给出 bool | EOD 后 token 是否禁止看见前一文档 |
| `eod_mask_loss` | 必须显式给出 bool | EOD 位置是否不计 loss |
| `create_attention_mask` | `True` | 是否在 dataset 侧创建 `[1,S,S]` causal mask |
| `drop_last_partial_validation_sequence` | `True` | validation 最后不足 `S` 的序列是否丢弃 |
| `add_extra_token_to_sequence` | `True` | 是否读取 `S+1` 个 token，通过 shift 同时得到长度 `S` 的 input/label |
| `s3_cache_path` | `None` | S3 `.idx` 本地缓存路径 |

`__post_init__()` 先执行通用 blend/split 校验，再要求 tokenizer 非空，并要求前三个布尔项不是 `None`。显式传值是为了避免改变旧训练的 EOD 语义。

## 5. 抽象中层数据集与缓存身份

### 5.1 `MegatronDataset`

`MegatronDataset` 同时继承 `ABC` 和 `torch.utils.data.Dataset`。具体中层数据集必须实现：

```text
numel_low_level_dataset(low_level_dataset)
build_low_level_dataset(dataset_path, config)
__len__()
__getitem__(idx)
```

构造器保存 low-level dataset、来源路径、当前 split 暴露的低层 indices、目标样本数和 config，并建立：

```text
unique_identifiers
  class
  dataset_path
  num_samples
  index_split
  random_seed
  sequence_length
  split
  split_matrix
  tokenizer

unique_description = JSON(unique_identifiers)
unique_description_hash = md5(unique_description)
```

`built_anew_on_cache_miss` 初始为 `False`，具体数据集在重建派生索引时改为 `True`；builder 用它决定是否执行较昂贵的 blend 越界验证。

### 5.2 GPT 对抽象接口的实现

`GPTDataset.numel_low_level_dataset()` 返回 `sequence_lengths.shape[0]`。`build_low_level_dataset()` 对本地前缀构造普通 `IndexedDataset`；对 S3 前缀传入 `S3Config(path_to_idx_cache=s3_cache_path)`。`.bin/.idx` 的文件布局、S3 Range read 和 `mmap_bin_files` 限制见 [IndexedDataset 存储层](indexed_dataset_storage.md)。

这里有一个容易混淆的命名：源码文档常把低层 sequence 称为 document，但 GPT 主线实际只看 `sequence_lengths` 和 sequence id，不使用 `IndexedDataset.document_indices` 重建逻辑文档。预处理阶段通常让每个低层 sequence 对应一篇 tokenized 文档，调用方应维持这个约定。

## 6. Builder：从配置到三个 split

### 6.1 公共入口

```python
BlendedMegatronDatasetBuilder(
    cls=GPTDataset,
    sizes=[num_train_samples, num_valid_samples, num_test_samples],
    is_built_on_rank=is_dataset_rank,
    config=config,
).build()
```

返回值固定为 `[train_dataset, valid_dataset, test_dataset]`，每项可能是：

- `None`：对应 split 不存在，或当前 rank 不构建 dataset；
- 一个 `GPTDataset`：该 split 命中了单来源快捷路径，不需要顶层混合；
- 一个 `BlendedDataset`：该 split 有多个来源。

虽然部分类型标注写作 `List[int]`，实现和 docstring 允许某个 size 为 `None`。约束是：`size is None` 时对应 blend 不能给显式比例权重，因为无法把比例换算成有限样本数。

### 6.2 构建决策

```mermaid
flowchart TD
    Build["build()"] --> Mode{"config.mock?"}
    Mode -->|"是"| Mock["每个非空 split 构造 MockGPTDataset"]
    Mode -->|"否"| Scope{"blend 还是 blend_per_split?"}
    Scope --> Shared["共享前缀分布 + split_matrix"]
    Scope --> Per["每个 split 独立分布 + (0,1)"]
    Shared --> Count{"满足单来源快捷条件?"}
    Per --> Count
    Count -->|"是"| MidOnly["直接构造 GPTDataset"]
    Count -->|"否"| Sizes["计算每个 prefix、每个 split 的目标 size"]
    Sizes --> Parallel["线程并行构造 mid-level datasets"]
    Parallel --> Top["构造 BlendedDataset"]
    Mock --> Verify["返回三个位置"]
    MidOnly --> Verify
    Top --> Verify["必要时验证 blend 没有越界过采样"]
```

共享 `blend` 的快捷条件是“一个 prefix 且 weights 为 `None`”；`blend_per_split` 的单 prefix 分支则不论是否给权重都直接构造中层 dataset。因而共享分布中写成 `blend=([prefix], [1.0])` 会构造一个只有单成员的 `BlendedDataset` 并产生 warning，这与 `blend=([prefix], None)` 不等价。

当给出归一化权重 `w_d` 和目标 split size `T_i` 时，中层目标数为：

```text
size[d][i] = ceil(T_i * w_d * 1.005)
```

额外 `0.5%` 是防止取整和 blend 调度造成样本不足的 margin。顶层长度取各中层目标数之和，因此可能略大于用户给的 `T_i`。若 `renormalize_blend_weights=True`，顶层实际权重改为：

```text
w'_d = size[d][i] / sum_d(size[d][i])
```

如果没有显式权重，则先各构建一个不过采样的中层数据集，再用各自 `len(dataset)` 作为权重；给定目标 size 时，顶层长度上限是所有中层长度之和。

### 6.3 `_build_megatron_dataset_splits()`

对一个 prefix，调用顺序是：

1. `cls.build_low_level_dataset()` 打开低层数据；
2. `cls.numel_low_level_dataset()` 得到 `N`；
3. 由 `split_matrix` 生成三个互不重叠的 `numpy.int32` index 数组；
4. 对每个非空 split 调用 `build_generic_dataset(cls, ...)`；
5. 对 `GPTDataset` 而言，构造器接着生成/加载三类 GPT 索引。

多个 prefix 由 `_build_megatron_datasets_parallel()` 通过 `ThreadPoolExecutor` 构造。线程数来自 `num_dataset_builder_threads`；distributed global rank 0 在配置大于 1 时最多按可见 GPU 数做有限放大，避免 cache miss 时过度压垮共享存储。

### 6.4 `build_generic_dataset()` 的分布式模板

`build_generic_dataset()` 统一所有中层和顶层对象的 rank 0 优先逻辑：

```text
global rank 0 且 is_built_on_rank() -> 构造/写缓存
可选 default-group barrier
其他满足 is_built_on_rank() 的 rank -> 构造，通常命中缓存
不满足 callback 的 rank -> 返回 None
```

它只捕获构造时的 `OSError`，并把常见的 cache 目录不可写问题转换为更明确的异常。其他错误保留原始语义。

## 7. `GPTDataset` 的索引构造

设：

- `S = config.sequence_length`；
- `X = int(config.add_extra_token_to_sequence)`，取 `0` 或 `1`；
- `D = len(indices)`，当前 split 的低层序列数；
- `E = num_epochs`；
- `N = sample_index.shape[0] - 1`，最终样本数。

### 7.1 三类索引的形状和语义

| 索引 | shape | dtype | 每个元素的含义 |
|---|---|---|---|
| `document_index` | `[E * D]` | `numpy.int32` | 值是实际低层 sequence id；位置表示多 epoch token 流中的第几个文档 |
| `sample_index` | `[N + 1, 2]` | `int32` 或 `int64` | 一行是 `[document_index 中的位置, 该文档内 token offset]`；相邻两行界定一个样本 |
| `shuffle_index` | `[N]` | `uint32`，超大数据时 `int64` | 对 `[0,N)` 的置换；可能把最后一个 partial epoch 保持为独立 shuffle 区间 |

`sample_index` 的第一列不是低层 sequence id。真正读取前还要做：

```text
low_level_id = document_index[sample_index[k, 0]]
```

### 7.2 epoch 数量

单个 epoch 的 token 数为：

```text
tokens_per_epoch = sum(IndexedDataset.sequence_lengths[indices])
```

若 `num_samples is None`，只构造一个 epoch。否则需要满足：

```text
E * tokens_per_epoch >= num_samples * S + X
```

实现从 `E=1` 递增，直到 token 数足够。`document_index` 随后包含 `E` 份 split indices，并由 `numpy.random.RandomState(random_seed)` 打乱。

### 7.3 最终 epoch 隔离

当 `E > 1` 时，代码计算最后一个 epoch 实际需要贡献多少样本。如果该数量小于单 epoch 完整样本数的 `80%`，则：

- 前 `E-1` 个 epoch 的 documents 一起 shuffle；
- 最后一个 epoch 单独 shuffle，再拼到末尾；
- `shuffle_index` 也把前段和最后 epoch 对应的尾段分开 shuffle。

这样不把一个使用率很低的末 epoch 混进前面完整 epoch 的全局随机范围，有利于保持既有样本顺序的稳定性。

### 7.4 sample index 构造

`helpers.build_sample_idx()` 根据 `sequence_lengths`、`document_index`、`S`、`E`、每 epoch token 数和 `X` 在 C++ 中计算边界。它按最大 document 位置/sequence length 选择 `int32` 或 `int64` 实现。

validation 可由 `drop_last_partial_validation_sequence=False` 保留最后一个不足长样本；train/test 始终丢弃最后 partial sequence。被保留的不足长 validation 样本会在查询时 padding 到 `S+X`。

```mermaid
flowchart LR
    SplitIds["split indices<br/>[D]"] --> Doc["重复 E 次并 shuffle<br/>document_index [E*D]"]
    Lengths["sequence_lengths"] --> Sample
    Doc --> Sample["C++ build_sample_idx<br/>sample_index [N+1,2]"]
    Sample --> Shuffle["build_shuffle_index<br/>shuffle_index [N]"]
    Shuffle --> Cache["保存/加载 .npy mmap"]
```

## 8. 单样本查询、数据流与张量契约

### 8.1 从顶层 idx 到低层 token

若存在 `BlendedDataset`，顶层先用两个一维数组做二级寻址：

```text
dataset_id        = dataset_index[top_idx]
dataset_sample_id = dataset_sample_index[top_idx]
sample            = datasets[dataset_id][dataset_sample_id]
```

返回字典会额外增加 `dataset_id`。`dataset_index` 使用 `int16`，因此构造器限制数据源数小于 `32767`；`dataset_sample_index` 使用 `int64`。

`GPTDataset` 的查询过程如下：

```mermaid
sequenceDiagram
    participant C as DataLoader / caller
    participant B as BlendedDataset
    participant G as GPTDataset
    participant I as IndexedDataset
    participant M as mask builder

    C->>B: __getitem__(top_idx)
    B->>B: dataset_index + dataset_sample_index
    B->>G: __getitem__(sample_id)
    G->>G: sample_id = shuffle_index[sample_id]
    G->>G: 读取 sample_index[k] 与 [k+1]
    loop 样本覆盖的每个低层 sequence
        G->>I: get(document_index[pos], offset, length)
        I-->>G: 1-D NumPy token 片段
    end
    G->>G: concatenate；必要时 pad 到 S+X
    G->>G: 构造 tokens / labels
    G->>M: causal/EOD mask + position ids
    M-->>G: attention_mask, loss_mask, position_ids
    G-->>B: sample dict
    B-->>C: dataset_id + sample dict
```

样本可落在一个低层 sequence 内，也可跨多个 sequence。多文档路径读取首文档尾部、所有中间文档和末文档前缀，再按顺序 concatenate；不会在文档间自动插入 token，EOD 必须已经由预处理数据包含。

### 8.2 input/label shift

默认 `add_extra_token_to_sequence=True`：

```text
text   = [t0, t1, ..., tS]       shape [S+1]
tokens = [t0, t1, ..., t(S-1)]   shape [S]
labels = [t1, t2, ..., tS]       shape [S]
```

关闭该选项时只读取 `S` 个 token：

```text
tokens = text                    shape [S]
labels = roll(text, -1)          shape [S]
labels[-1] = pad_token_id
```

最后一个 label 随后被 loss mask 屏蔽。默认多读一个 token 可以避免每个样本永久浪费最后一个 loss 位置。

### 8.3 单样本与 batch shape

`GPTDataset.__getitem__()` 返回 CPU tensor。设 DataLoader 的局部 microbatch size 为 `B`：

| 字段 | 单样本 shape | 默认 collate 后 shape | dtype | 语义 |
|---|---|---|---|---|
| `tokens` | `[S]` | `[B,S]` | `torch.int64` | 模型输入 token id |
| `labels` | `[S]` | `[B,S]` | `torch.int64` | 下一 token target |
| `attention_mask` | `[1,S,S]` | `[B,1,S,S]` | `torch.bool` | `True` 表示该 attention 位置被禁止；`create_attention_mask=False` 时字段不存在 |
| `loss_mask` | `[S]` | `[B,S]` | `torch.float32` | 1 参与 loss，0 忽略 |
| `position_ids` | `[S]` | `[B,S]` | `torch.int64` | 每个 token 的位置编号 |
| `dataset_id` | NumPy scalar | `[B]` 或 collate 对应形式 | 通常 `int16` 来源 | 仅 `BlendedDataset` 添加，用于追踪语料源 |

这里的 `B` 是单个数据消费 rank 的 microbatch 维。DP replica 数不会出现在 tensor shape 中；TP/PP/CP ranks 协作处理该 microbatch，具体输入广播/切分由训练消费层负责。

### 8.4 causal mask、EOD 和 position id

初始 attention 允许矩阵是下三角 `[S,S]`，再增加 batch-head 维得到 `[1,S,S]`。函数最终执行 `< 0.5` 转为 bool，因此：

```text
False = 允许 attention
True  = mask / 禁止 attention
```

若 `reset_attention_mask=True`，对每个 EOD 位置 `i`，设置：

```text
attention_mask[0, i+1:, :i+1] = True
```

EOD 后的新文档不能看到前一文档。若 `reset_position_ids=True`，EOD 后一个 token 的位置重新从 0 开始。若 `eod_mask_loss=True`，输入 token 等于 EOD 的位置在 `loss_mask` 中置 0。

只有三个选项都为 `False` 时，mask/position ids 被认为与样本内容无关，可以在 `GPTDataset` 实例内缓存第一次结果。`create_attention_mask=False` 可避免 dataset 侧 `O(S^2)` 分配，适合由 attention kernel 自行生成 causal mask 的路径。

### 8.5 padding 与 `idx=None`

不足 `S+X` 的样本用 tokenizer 的 `pad` 补齐；如果 tokenizer 不实现 `pad`，使用内部值 `-1`。返回前：

1. `labels == pad` 的位置令 `loss_mask=0`；
2. `tokens` 和 `labels` 中的 pad id 都改成 `0`，确保 embedding lookup 不会访问负数；
3. 因此消费者不能通过返回的 token 值恢复原始 padding，只能依靠 `loss_mask`。

`idx=None` 是 batch padding 样本：代码借用第 0 个样本的 tokens/shape，但把整个 `loss_mask` 置零。它允许调用方补齐各 rank 的 batch/step 数而不改变 loss，同时仍执行 shape 对称的 forward。

## 9. 进程组、通信原语与流水线时序

### 9.1 数据集构建阶段

本模块唯一直接使用的 distributed 通信原语是：

```python
torch.distributed.barrier()
```

没有传 `group`，因此使用 PyTorch **默认进程组**，也就是 global world group。`torch.distributed.get_rank()` 同样读取 global rank。没有 dataset 专用 group，也没有在这里调用 TP/DP/PP group collective。

```mermaid
sequenceDiagram
    participant R0 as global rank 0
    participant W as default world group
    participant RN as 其他 ranks
    participant FS as 共享 cache / 文件系统

    Note over R0,RN: 所有 ranks 调用相同的 builder.build()
    R0->>R0: is_built_on_rank()
    R0->>FS: 构造 GPT/Blend indices 并保存
    R0->>W: barrier()
    RN->>W: barrier()
    W-->>R0: 全员到达后继续
    W-->>RN: 全员到达后继续
    RN->>RN: is_built_on_rank()
    alt 当前 rank 需要 dataset
        RN->>FS: mmap/load 已存在 cache
    else 当前 rank 不需要 dataset
        RN-->>RN: 返回 None
    end
```

多 prefix 的 `_build_megatron_datasets_parallel()` 采用同一时序：先只让 global rank 0 使用线程池构建，world barrier 后再让其他 ranks 使用线程池加载。线程并行是进程内 CPU/I/O 并行，不是进程组通信。

`get_virtual_pipeline_model_parallel_rank()` 只用于构造器断言：当 global rank 0 且 virtual PP rank 为 `0` 或 `None` 时，`is_built_on_rank()` 必须返回 `True`，否则没有首个写 cache 的 rank。实际哪些 ranks 持有 dataset 完全由注入 callback 决定。

### 9.2 通信边界总表

| 阶段 | 进程组 | 原语 | 本模块是否执行 |
|---|---|---|---|
| cache miss 首次构建 | 默认 world group | `barrier()` | **是** |
| 多 prefix 并行 | 无进程组 | `ThreadPoolExecutor` | **是** |
| sample/blend index 计算 | 无进程组 | 本地 C++ helper | **是** |
| DataLoader worker 取样 | 无 MCore process group | CPU 进程/线程与文件 I/O | 模块提供 `Dataset`，worker 管理由调用方执行 |
| 同一 DP replica 内输入分发 | 通常由训练层选择的 TP/PP 相关 group | broadcast/scatter 等，依训练入口而定 | **否** |
| PP stage 之间 | pipeline group | activation/gradient `send`/`recv` 或 batched P2P | **否** |
| TP 层 | tensor-parallel group | all-reduce、all-gather、reduce-scatter | **否** |
| DP 梯度同步 | data-parallel group | all-reduce 或 reduce-scatter | **否** |

进程组的组成与 rank 查询见 [并行运行时配置](parallel_runtime_configuration.md)，不要为了“让数据同步”在 `GPTDataset.__getitem__()` 中添加 collective；DataLoader workers 和训练 ranks 的调用次数通常不对称，热路径 collective 很容易死锁。

### 9.3 训练期 microbatch 与 PP 相对时序

数据集不感知 1F1B，也不持有 pipeline clock。它只提供按需取样接口。设每个 optimizer step 有 `M` 个 microbatch、局部 microbatch size 为 `B`：

```mermaid
sequenceDiagram
    participant DL as DataLoader
    participant First as PP first stage
    participant Mid as PP middle stages
    participant Last as PP last stage
    participant DDP as DP/optimizer

    loop k = 0 .. M-1，可由 prefetch 提前
        DL->>DL: 取 B 个 sample 并 collate 为 [B,S]
    end
    Note over First,Last: pipeline warmup
    DL->>First: tokens / position / mask
    First->>Mid: activation P2P（模块外）
    Mid->>Last: activation P2P（模块外）
    Last->>Last: labels + loss_mask 计算 loss
    Note over First,Last: steady 1F1B 后进入 cooldown
    Last->>Mid: activation gradient P2P（模块外）
    Mid->>First: activation gradient P2P（模块外）
    First->>DDP: 累积完成
    Last->>DDP: 累积完成
    DDP->>DDP: 梯度同步并执行一次 optimizer step
```

消费层可以只在需要输入/label 的 stage 构建或保留相应字段，也可以先在少数 ranks 读取再广播；这是 `is_built_on_rank` 的策略空间，不是 dataset 的固定行为。`M` 与 global batch 的关系、warmup/steady/cooldown 细节见 [Microbatch 数量调度](microbatch_scheduling.md)。

## 10. 缓存布局、命中规则与失效

### 10.1 GPT 中层缓存

真实 `GPTDataset` 在 `config.path_to_cache is None` 时默认使用：

```text
<dataset.path_prefix>/cache/GPTDataset_indices/
```

mock 数据不自动选默认 cache。文件名前缀为：

```text
<unique_description_hash>-GPTDataset-<split>
```

包含四个文件：

| 文件 | 内容 |
|---|---|
| `description.txt` | JSON 唯一描述，便于人工诊断 |
| `document_index.npy` | 多 epoch 文档排列 |
| `sample_index.npy` | 样本边界坐标 |
| `shuffle_index.npy` | 对外样本顺序 |

命中时三个数组以 `numpy.load(..., mmap_mode='r')` 只读映射。cache hit 只检查四个文件都存在，不重新比较 description 内容，也不校验 `.npy` 完整性。

### 10.2 顶层 blend 缓存

`BlendedDataset` 只在显式 `config.path_to_cache` 下缓存：

```text
<blend_hash>-BlendedDataset-<split>-description.txt
<blend_hash>-BlendedDataset-<split>-dataset_index.npy
<blend_hash>-BlendedDataset-<split>-dataset_sample_index.npy
```

blend hash 包含所有中层 dataset identity、split、归一化后 weights、size 和 `renormalize_blend_weights`。命中后两个索引同样以只读 mmap 加载。

### 10.3 缓存身份的 v0.10 边界

基类缓存键覆盖 `random_seed`、`sequence_length`、split、tokenizer、来源路径和 `num_samples`，但**不包含源 `.bin/.idx` 的内容哈希、mtime 或大小**。在同一路径原地替换数据后，必须手动删除派生 cache。

更重要的是，v0.10 的 `GPTDataset` 没有扩展 `_key_config_attributes()`，因此以下 GPT 专用字段不进入中层 cache hash：

- `add_extra_token_to_sequence`；
- `drop_last_partial_validation_sequence`；
- `reset_position_ids`、`reset_attention_mask`、`eod_mask_loss`；
- `create_attention_mask`。

其中 `add_extra_token_to_sequence` 和 validation partial-sequence 选项会直接改变 `sample_index`。在同一 `path_to_cache` 下切换这些选项可能错误加载旧索引。维护 v0.10 分支时，安全做法是更换/清空 cache；若修改实现，应让所有影响持久化索引的字段进入 `_key_config_attributes()`，并考虑加入显式 cache schema version。

### 10.4 并发和故障语义

- `GPTDataset._build_document_sample_shuffle_indices()` 自身只限制“cache miss 时由 rank 0 写”，真正保证其他 rank 等待的是外层 builder barrier；不要在所有 ranks 上绕过 builder 直接并发构造同一个 cache。
- `.npy` 和 description 直接写最终路径，没有临时文件 + atomic rename；进程失败可能留下部分文件。
- 下一次启动只要所有文件名都存在就认为 hit，损坏文件会在 load 时暴露。
- `numpy.load(..., allow_pickle=True)` 虽然当前数组都是纯数值，也意味着不应信任来源不明的 cache 文件。
- `BlendedDataset` 在设置 `path_to_cache`、cache miss 且 PyTorch distributed 未初始化时仍直接查询 `torch.distributed.get_rank()`；v0.10 中应通过 distributed builder 使用，或在单进程工具中避免该组合/先修复守卫。

## 11. Mock 数据路径

当 `blend` 和有效的 `blend_per_split` 都未提供时，通用 config 自动设置 `mock=True` 和 `split="1,1,1"`。builder 随后使用 `MockGPTDataset`：

- `MockGPTLowLevelDataset.size = 100000`；
- 每个低层 sequence 长度由固定 seed `0` 生成，范围 `[1,4096)`；
- token 内容为 `1,2,...,length-1,eod`；
- config 的 `random_seed` 仍控制中层 document/shuffle index；
- `MockGPTDataset` 复用真实 `GPTDataset` 的 sample/mask/label 逻辑。

这条路径适合验证 shape、pipeline、吞吐和训练基础设施，不代表真实 tokenizer 词频分布。token id 最大可接近 4095；若测试模型的实际 vocabulary 小于这个范围，embedding lookup 可能越界。

## 12. 最小使用示例

下面示例使用单个真实数据前缀，因此三个 split 直接返回 `GPTDataset`，不额外包一层 `BlendedDataset`：

```python
from megatron.core.datasets.blended_megatron_dataset_builder import (
    BlendedMegatronDatasetBuilder,
)
from megatron.core.datasets.gpt_dataset import GPTDataset, GPTDatasetConfig

config = GPTDatasetConfig(
    random_seed=1234,
    sequence_length=2048,
    blend=(["/data/my_corpus"], None),
    split="949,50,1",
    tokenizer=tokenizer,
    reset_position_ids=False,
    reset_attention_mask=False,
    eod_mask_loss=False,
    create_attention_mask=True,
    path_to_cache="/data/cache/mcore_gpt",
)

# 最简单但会让所有 rank 都持有 dataset。生产训练通常注入
# parallel_state-aware 策略，只在负责输入/label 的 ranks 返回 True。
is_built_on_rank = lambda: True

train_ds, valid_ds, test_ds = BlendedMegatronDatasetBuilder(
    GPTDataset,
    sizes=[10_000_000, 50_000, 50_000],
    is_built_on_rank=is_built_on_rank,
    config=config,
).build()
```

使用前必须已有 `/data/my_corpus.bin` 和 `/data/my_corpus.idx`。如何构建和校验这对文件见 [IndexedDataset 存储层](indexed_dataset_storage.md)。所有 distributed ranks 都要调用 `.build()`；只有 callback 的返回值可以决定当前 rank 是否得到 dataset。

## 13. 易错点与排障

### 13.1 配置和 split

- `blend` 与 `blend_per_split` 不能同时设置；`blend_per_split` 模式也不能设置 `split`。
- `blend_per_split=[None,None,None]` 被视为“没有有效 blend”，会进入 mock 模式。
- `normalize()` 不检查总和是否为零；`split="0,0,0"` 会产生 NaN，而不是清晰的早期错误。
- split regex 只提取数字和点；负号、科学计数法等不会按普通 float 字符串完整保留。只使用简单非负十进制比例。
- 很小的数据集经 `round()` 后可能得到存在但长度为 0 的 split。若该 split 又请求正样本数，`_get_num_epochs()` 在 `tokens_per_epoch=0` 下无法推进；调用方应在构建前拒绝空 split + 正 size。

### 13.2 blend

- `BlendedDataset` 要求所有中层 dataset 的**具体类型完全相同**、`index_split` 相同；不是宽松的 `isinstance` 兼容。
- 所有 weights 必须大于 0，并且 Python 类型完全一致，不能混用 `1` 与 `1.0`。
- `size=None` 表示 exhaustive blend；此时 float weight 必须都是整数值，本质上作为每个数据集的抽取计数。
- 显式权重下，builder 的 0.5% margin 会让返回的 top-level 长度略大于请求 size；训练 sampler/停止条件不要假定二者严格相等。
- 共享分布中的单 prefix 若仍给显式权重，会绕过单源快捷路径并产生不必要的 `BlendedDataset`；单源应优先把 weights 设为 `None`。
- 如果报 `blend oversamples`，先检查 cache 是否由旧配置生成，再考虑开启 `renormalize_blend_weights`。

### 13.3 token、mask 和 padding

- `attention_mask=True` 表示**禁止**，与“1 表示可见”的某些 kernel 约定相反。
- 关闭 `create_attention_mask` 后字典中没有该 key，而不是返回 `None`；consumer 必须处理两种 schema。
- EOD 必须已经存在于 `.bin`；跨文档拼接不会自动插入。
- pad token 在返回的 `tokens/labels` 中被替换为 0，只能通过 `loss_mask` 识别无效 label。
- mask 缓存开启时，`cached_loss_mask` 会被后续 padding 逻辑原地修改。若允许不同样本在不同位置 padding，先访问的 partial sample 可能把这些位置永久置零并影响后续样本。v0.10 最稳妥的做法是丢弃 partial train/validation 样本，或修复为在修改前 clone `loss_mask`。
- `create_attention_mask=True` 的单样本内存/计算是 `O(S^2)`；不需要 dataset mask 的 fused/causal kernel 路径应关闭它。

### 13.4 distributed 和 cache

- `build()` 是 collective-style 控制流：即使某 rank 的 callback 返回 `False`，它仍需到达对应 barrier。只在部分 ranks 调用 builder 会死锁。
- callback 在 global rank 0、virtual PP rank 0/None 时必须为 `True`；否则构造器直接断言。
- 不要把 `torch.distributed` collective 放入 `__getitem__()`；不同 DataLoader worker/rank 的调用顺序不对称。
- `path_to_cache` 必须对写 rank 可写、对读 ranks 可见。节点本地且彼此不共享的路径会让 rank 0 的 barrier 不能保证其他节点命中。
- 修改源数据、`add_extra_token_to_sequence` 或 validation partial 策略后要失效旧 cache。

### 13.5 性能

- 本地训练优先 `mmap_bin_files=True`；其他读取后端的所有权和 I/O 行为见 [IndexedDataset 存储层](indexed_dataset_storage.md)。
- `num_dataset_builder_threads` 只加速多个 prefix 的构造，不会并行一个 prefix 内的 C++ sample-index 计算。
- cache hit 的 `.npy` 是只读 mmap；不要尝试就地 shuffle 或修补。
- 当 `document_index` 对 `sequence_lengths` 的访问密度很高时，代码会先复制整个 lengths mmap，再进入持有 GIL 的 C++ helper，以顺序预读换取更好的并行构建性能。这是有意的时间/内存权衡。

## 14. 贡献与扩展指南

### 14.1 新增 `MegatronDataset` 子类

至少完成以下工作：

1. 定义 low-level “元素数”的语义，实现 `numel_low_level_dataset()`；
2. 实现 `build_low_level_dataset()`，不要把 I/O 细节塞进 builder；
3. 保证 `__len__()` 和 `__getitem__()` 对 DataLoader 稳定；
4. 扩展 `_key_config_attributes()`，覆盖所有会改变持久化索引的字段；
5. 对 cache miss/hit 产生完全相同的样本顺序；
6. 明确 `idx=None` 是否支持 batch padding；
7. 为 train/valid/test 空 split、单 epoch、多 epoch、partial final epoch 写测试。

### 14.2 修改 GPT index 或配置

- 修改 `document_index`、`sample_index` 或 `shuffle_index` 语义时，增加 cache schema/version，不能只改代码后沿用旧文件名。
- 维持 C++ helper 的 dtype 契约：`document_index` 和 `sequence_lengths` 当前要求 `int32`，`sample_index` 根据范围选择 `int32/int64`。
- 任何随机行为都从 `config.random_seed` 派生，不要使用进程全局 NumPy RNG；否则 worker/rank 数会改变顺序。
- 写 cache 时优先采用临时文件、flush/fsync 和 atomic rename；至少让不完整构建不能被误判为 hit。
- 对 `tokens/labels/loss_mask` 的原地操作要审计共享 storage 和实例级缓存，必要时 `clone()`。

### 14.3 修改 distributed 构建

- 在所有 ranks 上保持相同数量、相同顺序的默认组 barrier；异常路径也要考虑其他 ranks 是否仍在等待。
- `is_built_on_rank` 是策略注入点，不要在通用 builder 中硬编码 TP/PP 拓扑。
- 若将 barrier 缩小到子组，必须先证明每个 cache 的唯一 writer 和所有 readers 都属于该组，并更新 global rank 0 假设。
- 多线程构建中不要从 worker thread 发起不对称 distributed collective。

### 14.4 建议测试矩阵

| 维度 | 至少覆盖 |
|---|---|
| 数据来源 | 单 prefix、多 prefix 显式权重、多 prefix 推断权重、per-split blend、mock |
| cache | 无 cache、miss→write、hit→mmap、损坏/缺文件、配置失效 |
| 样本 | 单文档、跨文档、EOD reset、`S+1` shift、partial validation、`idx=None` |
| shape | 单样本与 `[B,S]` collate，mask 开/关，长 sequence |
| distributed | rank 0 writer、非 writer reader、callback False、共享/非共享 cache 路径 |
| 可复现性 | 相同 seed/cache miss-hit 一致；不同 seed 顺序改变但 split 不泄漏 |

测试和评审时始终限定 `megatron/core/datasets`；不要用 `legacy` 实现来证明 MCore v0.10 行为。

## 15. 建议的端到端阅读路径

1. 先读 [IndexedDataset 存储层](indexed_dataset_storage.md) 的 `IndexedDataset.get()`，理解低层 sequence 和 offset。
2. 阅读 `Split` 与 `BlendedMegatronDatasetConfig.__post_init__()`，确定三种配置模式。
3. 阅读 `MegatronDataset.__init__()`，理解 cache identity 和扩展责任。
4. 阅读 `GPTDataset._build_document_sample_shuffle_indices()`，把三类索引的 shape 画出来。
5. 紧接着读 `_query_document_sample_shuffle_indices()` 和 `__getitem__()`，跟踪一次跨文档样本。
6. 阅读 `_get_ltor_masks_and_position_ids()`，特别注意 bool mask 极性和 EOD reset。
7. 阅读 `BlendedDataset._build_indices()`，理解 top-level 二级寻址。
8. 最后阅读 `BlendedMegatronDatasetBuilder.build()`、`_build_blended_dataset_splits()` 和 `build_generic_dataset()`，把配置分支与 world-group barrier 合起来。
9. 离开数据模块后，再看 [Microbatch 数量调度](microbatch_scheduling.md) 和 [并行运行时配置](parallel_runtime_configuration.md)，理解 `[B,S]` 如何进入 PP/TP/DP 执行；模型内部消费见 [GPT 语言模型](gpt_language_model.md)。
