# IndexedDataset 存储层（Megatron Core v0.10）

`indexed_dataset_storage` 是 Megatron Core（MCore）数据管线的低层、只读随机访问存储协议。它把预处理后的 token 或其他数值序列连续写入无头部的 `.bin` 文件，再用配套 `.idx` 文件保存数据类型、序列长度、字节偏移、文档边界以及可选的模态编号。训练时，上层数据集无需解析原始文本，只需把“第几个低层序列、从哪个 token 开始、读取多长”转换为一次本地内存映射、文件读取或 S3 Range GET。

本文以源码标签 **`core_v0.10.0`** 为基线，只讨论 `megatron/core/datasets/indexed_dataset.py` 及其直接 MCore 调用关系；不采用 `megatron/legacy/` 下的数据集实现。GPT 的样本索引、混合权重、mask 和 label 构造见 [GPT 数据集流水线](gpt_dataset_pipeline.md)，本文不重复这些中层语义。

## 1. 设计动机

### 1.1 为什么拆成 `.bin` 与 `.idx`

大规模语料的原始文档长度不等。如果把每个样本单独序列化，训练时会产生大量小文件、重复格式头和 Python 反序列化开销；如果先 padding 成定长矩阵，又会浪费磁盘并把训练期的 sequence length 固化。MCore 采用两个配对文件：

- `.bin` 只保存紧密相连的数值元素，适合顺序写入、内存映射和范围读取；
- `.idx` 保存较小且定长的导航数组，初始化时整体 mmap，随后可在 O(1) 时间找到任意序列；
- 文档边界与物理序列分开表示，因此一个逻辑文档可以含多个低层序列；
- 读取后仍是变长一维 NumPy 数组，上层 `GPTDataset` 可以按自己的 `sequence_length` 跨低层序列拼接样本。

这种设计把昂贵的文本解析和分词移到离线阶段，把在线热路径缩减为“查指针 + 读连续字节”。代价是 `.idx` 与 `.bin` 必须作为不可分割的一对维护，而且格式自身只做有限校验。

### 1.2 为什么把读取后端隐藏在 `_BinReader` 后面

索引只描述 `dtype`、`count` 和字节 `offset`，并不关心字节来自哪里。`_BinReader.read()` 用这一最小接口统一三种后端：

| 后端 | 数据位置 | 读取原语 | 返回数组所有权 | 适用场景 |
|---|---|---|---|---|
| `_MMapBinReader` | 本地 `.bin` | `numpy.memmap` + `numpy.frombuffer` | 通常是 mmap 上的零拷贝只读 view | 本地训练默认路径，随机访问频繁 |
| `_FileBinReader` | 本地 `.bin` | 每次 `open`、`seek`、`readinto` | 新分配、可写的 NumPy 数组 | 不希望长期 mmap，或文件系统对 mmap 不友好 |
| `_S3BinReader` | S3 object | `GetObject(Range=...)` | 当前缓存 `bytes` 上的只读 NumPy view | 数据不落完整本地盘，允许按块流式读取 |

所有后端都以**字节偏移**寻址。改变 `.bin` 元素类型而不重建 `.idx` 会使每个后续指针失效。

### 1.3 模块边界

本模块负责持久化格式、低层随机读取和离线构建，不负责：

- tokenizer、train/validation/test 切分、blend 或 sample/shuffle index；
- padding、label、attention mask、position id 或 batch collate；
- host-to-device copy、TP 输入广播、PP activation P2P、DP 梯度 collective；
- checkpoint 保存与恢复；`.bin/.idx` 是训练输入，不属于模型状态。

这些边界很重要：`IndexedDataset` 是 CPU/I/O 数据结构，不是并行运行时组件。

## 2. 系统位置与依赖架构

```mermaid
flowchart TB
    Raw["原始文本 / 多模态记录"]
    Tok["MegatronTokenizer / 预处理器"]
    Builder["IndexedDatasetBuilder"]
    Bin["prefix.bin<br/>连续数值元素"]
    Idx["prefix.idx<br/>导航元数据"]
    Dataset["IndexedDataset"]
    IndexReader["_IndexReader<br/>始终 mmap 本地 idx"]
    BinReader["_BinReader"]
    MMap["_MMapBinReader"]
    File["_FileBinReader"]
    S3["_S3BinReader"]
    GPT["GPTDataset<br/>sample/shuffle index + 样本拼接"]
    Blend["BlendedDataset / DataLoader"]
    Model["GPTModel / Transformer"]

    Raw --> Tok --> Builder
    Builder --> Bin
    Builder --> Idx
    Idx --> IndexReader --> Dataset
    Bin --> MMap
    Bin --> File
    MMap --> BinReader
    File --> BinReader
    S3 --> BinReader
    BinReader --> Dataset
    Dataset --> GPT --> Blend --> Model
```

直接代码依赖保持很窄：

- `torch.utils.data.Dataset` 提供 DataLoader 兼容接口；
- NumPy 提供文件映射、buffer view、定长元数据数组和序列切分；
- `utils_s3` 提供 `S3Config`、路径解析、对象存在性检查与 `.idx` 下载；
- `log_single_rank` 仅抑制重复日志，不进行数据同步。

上层通过 `GPTDataset.build_low_level_dataset()` 构造 `IndexedDataset`，再由 `_query_document_sample_shuffle_indices()` 调用 `get()` 读取一个或多个片段。数据集构建、缓存和混合细节见 [GPT 数据集流水线](gpt_dataset_pipeline.md)。

## 3. 入口符号、组件关系与建议阅读顺序

唯一实现文件为 `megatron/core/datasets/indexed_dataset.py`。

| 层次 | 入口符号 | 主要职责 | 关键调用关系 |
|---|---|---|---|
| 格式类型 | `DType` | `.idx` 中一字节 dtype code 与 NumPy dtype 互转；计算 item size | writer/reader/backend → `DType.size()` |
| 索引写入 | `_IndexWriter` | 写 header、计数和四组元数据数组 | `IndexedDatasetBuilder.finalize()` → `_IndexWriter.write()` |
| 索引读取 | `_IndexReader` | 校验 header/version，mmap `.idx`，建立 NumPy views | `IndexedDataset.initialize()` → `_IndexReader()` |
| 后端接口 | `_BinReader` | 定义 `read(dtype, count, offset)` | `IndexedDataset.__getitem__()` / `get()` → `read()` |
| 本地后端 | `_MMapBinReader`、`_FileBinReader` | 零拷贝映射或显式文件读取 | `initialize()` 按 `mmap` 选择 |
| 对象存储后端 | `_S3BinReader` | 单窗口、按块对齐的 S3 Range cache | `initialize()` 按 `s3_config` 选择 |
| 在线公共入口 | `IndexedDataset` | 公开长度、整序列/切片/片段读取、元数据属性和存在性检查 | `GPTDataset.build_low_level_dataset()` → `IndexedDataset()` |
| 离线公共入口 | `IndexedDatasetBuilder` | 顺序追加数据、记录内存中元数据、合并数据集并最终写索引 | 预处理器 / merge tool → builder → `finalize()` |
| 路径辅助 | `get_idx_path()`、`get_bin_path()` | 为 prefix 追加 `.idx` / `.bin` | builder、dataset、S3 工具共同使用 |

```mermaid
classDiagram
    class _BinReader {
        <<abstract>>
        read(dtype, count, offset)
    }
    class _MMapBinReader
    class _FileBinReader
    class _S3BinReader
    class _IndexReader {
        dtype
        sequence_lengths
        sequence_pointers
        document_indices
        sequence_modes
    }
    class IndexedDataset {
        index
        bin_reader
        initialize()
        __getitem__()
        get()
    }
    class IndexedDatasetBuilder {
        add_item()
        add_document()
        end_document()
        add_index()
        finalize()
    }
    class _IndexWriter {
        write()
    }

    _BinReader <|-- _MMapBinReader
    _BinReader <|-- _FileBinReader
    _BinReader <|-- _S3BinReader
    IndexedDataset *-- _IndexReader
    IndexedDataset *-- _BinReader
    IndexedDatasetBuilder --> _IndexWriter
```

建议按以下顺序阅读源码：

1. 先读 `DType`、`_IndexWriter.write()` 和 `_sequence_pointers()`，建立磁盘格式与“元素数/字节数”的区别。
2. 再读 `_IndexReader.__init__()`，对照每个 `offset` 理解零拷贝元数据 view。
3. 阅读 `_BinReader` 的三个实现，比较数组所有权、文件句柄和 S3 cache 行为。
4. 阅读 `IndexedDataset.initialize()`、`__getitem__()` 与 `get()`，理解后端选择和在线热路径。
5. 最后读 `IndexedDatasetBuilder`，重点检查文档 sentinel、`lengths` 和 `.bin` 实际元素数的不变量。
6. 进入 [GPT 数据集流水线](gpt_dataset_pipeline.md)，从 `GPTDataset.build_low_level_dataset()` 继续跟到 `_query_document_sample_shuffle_indices()`。

## 4. 二进制格式

### 4.1 统一符号

| 符号 | 含义 |
|---|---|
| `N` | 低层序列总数，即 `sequence_count` |
| `M` | `document_indices` 中边界项数量，即文件字段 `document_count` |
| `D` | 逻辑文档数；正常 sentinel 编码下 `D = M - 1` |
| `L_i` | 第 `i` 个序列的元素数，不是字节数 |
| `b` | `.bin` 元素 dtype 的 `itemsize` |
| `P_i` | 第 `i` 个序列在 `.bin` 中的起始字节偏移 |
| `Q_j` | 第 `j` 个文档边界对应的序列索引 |

核心公式：

```text
P_0 = 0
P_i = b × sum(L_k for k in [0, i))
expected_bin_nbytes = b × sum(L_i for i in [0, N))

Q_0 = 0
Q_M-1 = N
document j contains sequence ids [Q_j, Q_j+1)
```

### 4.2 `.bin` 布局

`.bin` 没有 magic、版本、shape 或文档边界。builder 将每次输入转换成指定 dtype 的 C-order NumPy 数组，并把原始 bytes 顺序追加：

```text
| sequence 0: L0 elements | sequence 1: L1 elements | ... | sequence N-1 |
^ byte 0                   ^ P1                           ^ P(N-1)
```

即使传给 builder 的 tensor 是多维的，格式也只记录 `np_array.size`，读取结果仍是一维 `[L_i]`。任何高维 shape 必须由上层另行约定。

### 4.3 `.idx` 布局

固定头占 34 字节，之后所有数组紧密排列：

```mermaid
flowchart LR
    H["0..8<br/>magic: MMIDIDX + 2×NUL<br/>9 bytes"]
    V["9..16<br/>version = 1<br/>uint64 little-endian"]
    T["17<br/>dtype code<br/>uint8"]
    N["18..25<br/>sequence_count N<br/>uint64 little-endian"]
    M["26..33<br/>boundary_count M<br/>uint64 little-endian"]
    L["34..<br/>sequence_lengths<br/>int32 × N"]
    P["随后<br/>sequence_pointers<br/>int64 × N"]
    Q["随后<br/>document_indices<br/>int64 × M"]
    Mode["可选末尾<br/>sequence_modes<br/>int8 × N"]

    H --> V --> T --> N --> M --> L --> P --> Q --> Mode
```

文件大小应为：

```text
non-multimodal: 34 + 4N + 8N + 8M = 34 + 12N + 8M bytes
multimodal:     34 + 13N + 8M bytes
```

`dtype code` 描述的是 `.bin` 元素类型；`.idx` 的四组元数据各自使用固定 dtype。代码中的 `document_count` 实际保存**边界项数 `M`**，因此日志中的逻辑文档数是 `M - 1`。

固定标量使用显式 little-endian `struct` 格式；批量 NumPy 数组使用本机 NumPy byte order 写入和读取。MCore 的常见部署是 little-endian，同格式跨不同 endian 主机并没有完整可移植性保证。

### 4.4 `DType` code

| code | NumPy dtype | bytes/element | 常见用途 |
|---:|---|---:|---|
| 1 | `numpy.uint8` | 1 | 小基数离散值 |
| 2 | `numpy.int8` | 1 | 有符号小值 |
| 3 | `numpy.int16` | 2 | 较小整数 token/id |
| 4 | `numpy.int32` | 4 | builder 默认 token dtype |
| 5 | `numpy.int64` | 8 | 大整数 |
| 6 | `numpy.float64` | 8 | 数值序列 |
| 7 | `numpy.float32` | 4 | 数值序列 |
| 8 | `numpy.uint16` | 2 | 小于 65500 的词表/基数 |

`DType.optimal_dtype(cardinality)` 在 `cardinality < 65500` 时返回 `uint16`，否则返回 `int32`；builder **不会自动调用它**。调用方必须在构建前选定 dtype，后续 `add_index()` 也要求完全相同。

`multimodal` 同样没有写入 header。读取方必须用与写入时一致的布尔值解释文件尾部是否存在 `sequence_modes`。

## 5. 离线写入与合并流程

### 5.1 builder 状态机

```mermaid
stateDiagram-v2
    [*] --> OpenBin: IndexedDatasetBuilder(bin_path, dtype, multimodal)
    OpenBin --> OpenBin: add_item / add_document / add_index
    OpenBin --> OpenBin: end_document
    OpenBin --> BinClosed: finalize(idx_path) closes .bin
    BinClosed --> IndexWriting: _IndexWriter enters
    IndexWriting --> Finalized: write header and metadata, close .idx
    Finalized --> [*]
```

builder 在 `.bin` 打开期间只把数据 bytes 写入文件；`sequence_lengths`、`document_indices` 和可选 `sequence_modes` 一直保存在 Python list 中。`finalize()` 先关闭 `.bin`，再根据全部 `sequence_lengths` 计算 pointers 并写 `.idx`。

这不是事务式提交：进程在两个步骤之间失败时可能留下完整 `.bin` 和缺失/不完整 `.idx`。消费者应把 `IndexedDataset.exists(prefix)` 只当作“两文件都存在”的快速检查，而不是内容完整性证明。

### 5.2 两种追加 API

`add_item(tensor, mode=0)`：

- 写入一个 tensor 的所有元素并追加一个 `sequence_lengths` 项；
- 不自动结束逻辑文档；完成一篇文档后必须调用 `end_document()`；
- `tensor.numpy()` 要求 tensor 可转换为 CPU NumPy 数组，实践中应传 CPU、detached tensor。

`add_document(tensor, lengths, modes=None)`：

- 一次写入整篇文档的扁平数据；
- `lengths = [L_a, L_b, ...]` 把它划成多个低层序列，并自动追加文档终止 sentinel；
- 调用方必须保证 `sum(lengths) == tensor.numel()`；实现不主动验证；
- multimodal 时还应保证 `len(modes) == len(lengths)`。

v0.10 的实现中，multimodal `add_document(..., modes=None)` 走到 `[0] * lengths`，其中 `lengths` 是 list，会触发 `TypeError`。使用该路径时应显式传入与序列数等长的 `modes`；修复时应改为 `[0] * len(lengths)` 并增加回归测试。

### 5.3 合并现有数据集

`add_index(path_prefix)` 执行两部分工作：

1. 读取源 `.idx`，断言源 dtype 与目标 dtype 相同，把源 lengths 追加到目标，并按当前 `sequence_lengths` 数量平移源文档边界；
2. 用 `shutil.copyfileobj()` 把源 `.bin` 原样顺序复制到目标 `.bin`。

它不会逐元素解码，因此合并成本主要是顺序 I/O。multimodal 标志不在格式头中，目标 builder 与所有源文件必须使用同一种解释；否则可能丢弃 mode，或尝试从不存在的文件尾读取 mode。

### 5.4 写入前必须成立的不变量

```text
len(sequence_lengths) == N
document_indices[0] == 0
document_indices[-1] == N
document_indices 单调不减
sum(sequence_lengths) × itemsize == 实际 .bin 字节数

if multimodal:
    len(sequence_modes) == N
```

`end_document()` 可以连续调用并产生空文档边界；这在格式上是单调的，但上层是否接受空文档要单独验证。若使用 `add_item()` 后忘记最后一次 `end_document()`，reader 的 `sequence_count == document_indices[-1]` 断言会失败。

## 6. 初始化、后端选择与资源生命周期

### 6.1 后端选择矩阵

| `path_prefix` | `mmap` | `s3_config` | `.idx` | `.bin` reader | 结果 |
|---|---:|---:|---|---|---|
| 本地 | `True` | `None` | 本地 mmap | `_MMapBinReader` | 默认、零拷贝 |
| 本地 | `False` | `None` | 本地 mmap | `_FileBinReader` | 每次读取重新打开文件 |
| S3 | `False` | 有 | 先下载到本地 cache，再 mmap | `_S3BinReader` | 合法的流式路径 |
| 任意 | `True` | 有 | — | — | 断言失败；S3 禁止 mmap `.bin` |

注意：`mmap=False` 只改变 `.bin` 后端，`_IndexReader` 仍会 mmap 本地 `.idx`。S3 模式也会先把较小的 `.idx` 下载到 `s3_config.path_to_idx_cache`。

### 6.2 S3 单窗口 cache

设 `C = bin_chunk_nbytes`，一次请求范围为 `[offset, offset + size)`：

```text
size        = count × itemsize
bytes_start = floor(offset / C) × C
bytes_end   = max(bytes_start + C, offset + size)
HTTP Range  = bytes_start .. bytes_end - 1   # S3 末端是 inclusive
```

若现有 cache 已完整覆盖请求范围，reader 直接切片；否则丢弃旧窗口并下载一个新窗口。它是每个 `_S3BinReader` 实例一块 cache，不是跨 worker/rank 的共享 LRU。相同 basename 的不同 S3 prefix 若共用同一 `path_to_idx_cache`，会映射到相同本地 `.idx` 文件名，部署时应隔离 cache 目录或保证 basename 唯一。

S3 支持是可选依赖；只有使用 S3 路径时才需要 `boto3`。`IndexedDataset.exists()` 对 S3 分别检查 `.idx` 和 `.bin` object。

### 6.3 pickle 与 DataLoader worker

`__getstate__()` 只序列化 `(path_prefix, multimodal, mmap, s3_config)`，不序列化 mmap、memoryview、文件对象或 S3 client。spawn 型 worker unpickle 时，`__setstate__()` 调用 `initialize()`，为该进程重新创建 reader 和索引映射。

这使对象可用于 PyTorch DataLoader 多进程，但仍需注意：

- 每个进程拥有独立 Python 对象、S3 client 和 S3 cache；不会自动共享下载块；
- `__setstate__()` 不会再次下载 S3 `.idx`，worker 必须能访问父进程已准备好的 `path_to_idx_cache`；
- `_FileBinReader` 每次调用都新开文件，没有跨线程共享 seek cursor；
- mmap 返回的 NumPy view 依赖 reader 生命周期；不要在 dataset 已销毁后长期保留该 view；
- `__del__()` 负责关闭映射/client，但析构时机由 Python 生命周期决定，不能替代构建端显式 `finalize()`。

## 7. 在线读取 API、形状与数据所有权

### 7.1 单序列 `dataset[idx]`

对于整数 `i`：

```text
(P_i, L_i, mode_i) = index[i]
sequence = bin_reader.read(dtype, count=L_i, offset=P_i)

non-multimodal return: ndarray shape [L_i], dtype = index.dtype
multimodal return:     (ndarray [L_i], numpy.int8 scalar mode_i)
```

`_IndexReader.__getitem__()` 使用 `lru_cache(maxsize=8)` 缓存最近的 pointer/length/mode 三元组。它只缓存几个标量，不缓存 token 数据。

### 7.2 连续 slice `dataset[start:stop]`

只允许 `step == 1`。实现用一次大范围读取覆盖所有目标序列，再按累计长度 `numpy.split()`：

```text
total_count = sum(L_i for i in [start, stop))
read offset = P_start
one flat read [total_count]
split at cumulative lengths

non-multimodal return: list[ndarray [L_start], ..., ndarray [L_stop-1]]
multimodal return:     (list[ndarray], ndarray[int8] shape [stop-start])
```

虽然类型注解写得较宽，实际 `numpy.split()` 返回 Python list。非连续 slice 会抛 `ValueError`。空 slice 的边界行为并不健壮：`start == len(dataset)` 会索引不存在的 `sequence_pointers[start]`，其他空 slice 也可能返回一个空数组而不是空 list；调用方应避免依赖空 slice。

### 7.3 片段 `get(idx, offset=0, length=None)`

`get()` 用于上层拼接定长训练样本：

```text
base pointer = P_i + offset × itemsize
count        = length if supplied else L_i - offset
return shape = [count]
```

实现不校验 `offset >= 0`、`length >= 0` 或 `offset + length <= L_i`。错误参数可能读到前一/后一序列甚至越过文件；上层必须先做边界计算。

### 7.4 元数据属性

| 属性/API | 形状与 dtype | 说明 |
|---|---|---|
| `len(dataset)` | Python `int = N` | 低层序列数，不是逻辑文档数 |
| `sequence_lengths` | `[N]`, `numpy.int32` | `.idx` mmap view |
| `document_indices` | `[M]`, `numpy.int64` | sentinel 边界；逻辑文档数通常为 `M-1` |
| `sequence_modes` | `[N]`, `numpy.int8` 或 `None` | 仅 `multimodal=True` 时解析 |
| `get_document_indices()` | 同上 | 待废弃别名 |
| `set_document_indices(array)` | — | 只替换进程内 reader 属性，不回写 `.idx`；待废弃 |

不同后端的返回数组可写性不同。调用方若要原地修改 token，应显式 `.copy()`；`torch.from_numpy()` 遇到只读 NumPy view 也不应通过 tensor 原地写回底层数据。

## 8. 到 `GPTDataset` 的数据流

```mermaid
sequenceDiagram
    participant B as BlendedMegatronDatasetBuilder
    participant G as GPTDataset
    participant I as IndexedDataset
    participant X as _IndexReader
    participant R as _BinReader
    participant T as torch/DataLoader

    B->>G: build_low_level_dataset(path, config)
    G->>I: IndexedDataset(path, multimodal=False, mmap=...)
    I->>X: mmap and parse local .idx
    I->>R: choose mmap, file, or S3 backend
    B->>G: construct document/sample/shuffle indices
    T->>G: __getitem__(sample_id)
    G->>G: shuffle index -> sample start/end
    loop one or more low-level sequences
        G->>I: get(sequence_id, offset, length)
        I->>X: pointer and length lookup
        I->>R: read(dtype, count, byte offset)
        R-->>I: NumPy 1-D view/array
        I-->>G: token fragment [K]
    end
    G->>G: concatenate, torch.from_numpy(...).long()
    G-->>T: tokens/labels/masks/position_ids
```

典型 GPT 配置中，low-level `get()` 返回变长 token fragment `[K]`。`GPTDataset` 根据 `document_index`、`sample_index`、`shuffle_index` 选择并拼接片段，形成约 `sequence_length + 1` 个 token 的文本窗口；随后构造长度为 `sequence_length` 的 `tokens` 与 `labels`。mask/position id 的具体形状和缓存策略属于 [GPT 数据集流水线](gpt_dataset_pipeline.md)。

`GPTDataset.build_low_level_dataset()` 对 GPT 固定传 `multimodal=False`。多模态 `sequence_modes` 需要其他中层消费者显式解释，不能期待 GPT 路径自动传播 mode。

## 9. 进程组、通信原语与流水线时序

### 9.1 本模块没有分布式 collective

`indexed_dataset.py` 不创建、查询或持有 TP/PP/DP/CP/EP process group，也不调用 `torch.distributed`。其通信/I/O 原语只有：

| 范围 | 原语 | 是否 rank collective |
|---|---|---|
| 本地索引 | `numpy.memmap` / page fault | 否 |
| 本地数据 | mmap view 或 POSIX `open/seek/readinto` | 否 |
| S3 数据 | HTTP `GetObject` Range | 否；每个进程独立请求 |
| 单 rank 日志 | `log_single_rank` | 否；只控制日志输出 |

因此，某个 rank I/O 变慢不会在本模块内触发 barrier，但可能让该 rank 晚到上层 TP/PP/DP 通信点，从而把 I/O 抖动表现为其他 rank 的通信等待。

### 9.2 与数据并行和模型并行的边界

- **DP**：不同 data-parallel replica 通常读取不同样本；采样器和训练循环负责划分，`IndexedDataset` 不认识 DP rank。梯度 all-reduce/reduce-scatter 发生在反向阶段，详见 [分布式数据并行](distributed_data_parallel.md)。
- **TP**：同一 TP replica 的 ranks 必须消费一致 token。由上层 batch 获取/广播逻辑保证；本模块不调用 broadcast。TP collective 见 [张量并行原语](tensor_parallel_primitives.md)。
- **PP**：数据读取在 CPU 侧产生模型输入；PP schedule 随后在相邻 stage 间 send/recv activation 与 gradient。本模块不参与这些 P2P，也不随 activation 传送 Python dataset 对象。
- **CP/EP**：它们在模型执行期重新分布 activation/token，与磁盘中的一维低层序列布局无关。

进程组的构造和 rank 坐标见 [并行运行时配置](parallel_runtime_configuration.md)。

### 9.3 一个 optimizer step 中的典型时序

```mermaid
flowchart LR
    Prefetch["DataLoader workers<br/>查 idx + 读 bin/S3"]
    CPU["CPU 组样本/组 batch<br/>[micro_batch, sequence]"]
    H2D["host-to-device<br/>及可选 TP 输入同步"]
    FWD["本 microbatch forward"]
    PP1["PP activation P2P"]
    BWD["本 microbatch backward"]
    PP2["PP gradient P2P"]
    DP["末个 microbatch 后<br/>DP gradient collective"]
    OPT["optimizer step"]

    Prefetch --> CPU --> H2D --> FWD --> PP1 --> BWD --> PP2 --> DP --> OPT
    Prefetch -.->|可与前一 microbatch 计算重叠| FWD
```

设每个 optimizer step 有 `U` 个 microbatch。DataLoader 可预取后续样本，但 `IndexedDataset` 本身没有 CUDA stream 或异步 I/O 调度器；是否实现 I/O/计算重叠由 DataLoader worker 数、prefetch 设置和训练循环决定。`U` 的计算与 PP warmup/steady/flush 规则见 [Microbatch 数量调度](microbatch_scheduling.md)。

在 PP 1F1B 中，存储层没有自己的 warmup/steady/cooldown 状态：它只在 data iterator 被请求时返回下一个 CPU 样本。不要把 S3 chunk 大小、DataLoader prefetch 深度与 pipeline microbatch group size 混为同一参数。

## 10. 关键调用链

### 10.1 离线构建

```text
预处理器
  └─ IndexedDatasetBuilder(bin_path, dtype, multimodal)
       ├─ add_item(tensor) ... end_document()
       ├─ add_document(tensor, lengths, modes)
       └─ finalize(idx_path)
            ├─ close(.bin)
            └─ _IndexWriter.write()
                 ├─ DType.code_from_dtype()
                 ├─ _sequence_pointers()
                 └─ write fixed metadata arrays
```

### 10.2 本地在线读取

```text
GPTDataset.build_low_level_dataset()
  └─ IndexedDataset(path_prefix, mmap=True)
       └─ initialize()
            ├─ _MMapBinReader(prefix.bin)
            └─ _IndexReader(prefix.idx, multimodal=False)

GPTDataset._query_document_sample_shuffle_indices()
  └─ IndexedDataset.get(sequence_id, offset, length)
       ├─ _IndexReader.__getitem__()
       └─ _MMapBinReader.read()
            └─ numpy.frombuffer(...)
```

### 10.3 S3 在线读取

```text
GPTDataset.build_low_level_dataset()
  └─ IndexedDataset(s3_prefix, mmap=False, s3_config)
       ├─ maybe_download_file(prefix.idx, local_cache_idx)
       └─ initialize()
            ├─ _S3BinReader(prefix.bin, bin_chunk_nbytes)
            └─ _IndexReader(local_cache_idx, multimodal=False)

get(...)
  └─ _S3BinReader.read()
       ├─ cache hit -> bytes slice
       └─ cache miss -> aligned GetObject Range -> bytes slice
```

## 11. 易错点与故障定位

| 现象 | 常见原因 | 检查/修复建议 |
|---|---|---|
| `bad header` / `bad version` | `.idx` 不是本格式、写入中断或版本不兼容 | 检查 magic/version，重新从源数据构建；不要跳过断言 |
| 初始化末尾断言失败 | 最后文档 sentinel 不是 `N`；常见于漏调 `end_document()` | 检查 `document_indices[-1] == len(sequence_lengths)` |
| token 值从某处开始错位 | `lengths` 总和与实际写入元素数不一致，或 dtype 不匹配 | 对照 `.bin` 字节数公式；重建 `.idx/.bin` 对 |
| mmap 路径报只读/原地写警告 | 返回值是底层只读 view | 修改前 `.copy()`；不要原地写 mmap/S3 数组 |
| S3 初始化断言 | 同时设置了 `mmap=True` 和 `s3_config` | S3 必须显式 `mmap=False` |
| S3 频繁 Range GET | 访问模式随机且 `bin_chunk_nbytes` 太小，单窗口命中率低 | 依据相邻样本局部性调 chunk；监控放大读取与内存 |
| S3 读到错误 index | 不同 prefix 同 basename，共用了 cache 目录 | 为数据集分配独立 cache 子目录或唯一 basename |
| multimodal 尾部解析失败 | reader 的 `multimodal` 与 writer 不一致 | 把该标志作为数据集 manifest 的外部必填元数据 |
| multimodal `add_document` 报 list 乘法错误 | v0.10 `modes=None` 实现缺陷 | 显式传 `modes`；修复为 `[0] * len(lengths)` |
| `get()` 返回邻接序列内容 | offset/length 越界但实现未校验 | 在调用方断言 `0 <= offset <= L_i` 且 `offset+length <= L_i` |
| 多 worker 内存/网络高于预期 | 每个 worker 独立 mmap 对象/S3 client/cache | 调整 worker 数和 chunk；区分虚拟映射、RSS 与 page cache |
| 修改 `document_indices` 后重启丢失 | `set_document_indices()` 只改内存且待废弃 | 不用它做持久修改；通过 builder 重写 `.idx` |

还应留意以下实现约束：

- `.idx` 没有 checksum，`exists()` 也不验证大小或内容；生产制品最好另带 manifest/checksum。
- magic/version/dtype 之后没有 feature flags；新增字段不能只在文件尾“默默追加”并期待旧 reader 正确解释。
- `DType.code_from_dtype()` 只接受 enum 中列出的 NumPy scalar type；传 `numpy.dtype(...)` 对象或未支持 dtype 不符合接口契约。
- 浮点 dtype 虽被格式允许，但 GPT token id 通常应使用整数类型。
- 负整数 index 沿用 NumPy 的负索引语义；是否允许应由上层 API 明确，而不是偶然依赖。

## 12. 贡献指南

### 12.1 修改格式时

1. 把 `.bin/.idx` 对视为公开持久化协议；修改字段顺序、dtype、pointer 单位或 mode 编码都属于兼容性变更。
2. 若旧 reader 不能无歧义读取新文件，应提升 version，并同时提供明确的旧版本拒绝信息或迁移工具。
3. 保持 pointer 为**字节偏移**、length 为**元素数**的命名和测试；这是最容易混淆的边界。
4. 新增元数据时必须定义 shape、dtype、endianness、是否可选，以及旧文件缺失时的行为。
5. 考虑用临时文件 + 原子 rename 提交两个制品；当前 `finalize()` 并非原子操作。

### 12.2 修改 reader 时

- 三个 backend 必须对同一 `(dtype, count, offset)` 返回逐元素相同的一维数组。
- 明确返回数组是否 owning、是否 writable；避免上层在 mmap、file、S3 间出现不同的原地修改语义。
- 保持 pickle state 只含可序列化配置，新增 client、锁、mmap 或线程池时不要直接进入 state。
- S3 Range 的末端是 inclusive，而 Python slice 的末端是 exclusive；测试必须覆盖跨 chunk 和大于单 chunk 的一次请求。
- 不要在本模块引入 rank collective。若需要跨 rank 协调 cache，应放在数据构建/训练编排层，并设计所有 rank 对称时序。

### 12.3 建议测试矩阵

| 维度 | 最少覆盖 |
|---|---|
| dtype | enum 中每个 dtype round-trip；`optimal_dtype` 阈值 65499/65500 |
| 数据规模 | 空/单序列、多序列、多文档、空文档、变长序列 |
| API | 整数与负索引、连续 slice、非连续 slice、`get()` 全量/片段/越界 |
| backend | mmap 与 file 逐元素一致；mock S3 cache hit/miss/跨块/大请求 |
| multimodal | mode round-trip、显式 modes、标志不一致的失败路径 |
| 合并 | 多个 index 拼接后的 pointer、文档 sentinel、mode 与 dtype |
| 进程 | pickle round-trip、spawn DataLoader 多 worker、资源释放 |
| 损坏输入 | 错 magic/version/dtype code、截断 `.idx`、截断 `.bin` |
| 兼容性 | 已发布 v0.10 fixture 可被新 reader 读取，新 writer 的版本行为明确 |

测试断言不应只比较 `dataset[i]`；还应直接验证 `sequence_lengths`、`sequence_pointers`、`document_indices`、`.bin` 文件大小以及 `.idx` 文件大小公式。

## 13. 快速审查清单

构建数据集前：

- dtype 能覆盖 tokenizer vocabulary / 数值范围；
- 所有 tensor 在 CPU 且可安全转换为 NumPy；
- 每个 `add_document` 满足 `sum(lengths) == tensor.numel()`；
- multimodal 显式提供正确数量的 modes；
- 每条 `add_item` 文档链最终调用 `end_document()`。

上线读取前：

- `.idx` 与 `.bin` 来自同一次构建并通过 checksum/大小校验；
- `multimodal` 与制品约定一致；
- 本地选择合适的 mmap 策略，S3 强制 `mmap=False`；
- S3 cache 路径无 basename 冲突，chunk 大小与访问局部性匹配；
- 上层不越界调用 `get()`，也不原地修改只读 view；
- 每个 DP/TP/PP rank 的数据消费与同步由训练编排层正确保证。

掌握本模块的关键，是始终区分三组概念：**元素数与字节偏移、低层序列与逻辑文档、独立 I/O 与分布式通信**。沿这三条边界阅读，绝大多数格式错位、并行等待和数据损坏问题都能快速定位。
