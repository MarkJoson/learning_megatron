# 模块依赖关系

```mermaid
graph TD
  datasets[datasets] --> root[root]
  dist_checkpointing[dist_checkpointing] --> root[root]
  distributed[distributed] --> models[models]
  distributed[distributed] --> root[root]
  distributed[distributed] --> transformer[transformer]
  optimizer[optimizer] --> dist_checkpointing[dist_checkpointing]
  optimizer[optimizer] --> distributed[distributed]
  optimizer[optimizer] --> root[root]
  optimizer[optimizer] --> tensor_parallel[tensor_parallel]
  optimizer[optimizer] --> transformer[transformer]
  tensor_parallel[tensor_parallel] --> dist_checkpointing[dist_checkpointing]
  tensor_parallel[tensor_parallel] --> root[root]
  tensor_parallel[tensor_parallel] --> transformer[transformer]
  transformer[transformer] --> root[root]
```

## PageRank 识别的核心文件

1. `dist_checkpointing/dict_utils.py`
2. `utils.py`
3. `dist_checkpointing/mapping.py`
4. `dist_checkpointing/core.py`
5. `tensor_parallel/utils.py`
6. `datasets/retro/index/indexes/faiss_base.py`
7. `datasets/retro/query/utils.py`
8. `datasets/retro/db/dataset.py`
9. `transformer/transformer_config.py`
10. `datasets/retro/index/utils.py`

## 可能的入口文件

- `datasets/retro/config/config.py`
- `datasets/retro/index/index.py`
- `datasets/retro/__init__.py`
- `datasets/retro/config/__init__.py`
- `datasets/retro/db/__init__.py`
- `datasets/retro/db/build.py`
- `datasets/retro/db/utils.py`
- `datasets/retro/index/__init__.py`
- `datasets/retro/index/indexes/__init__.py`
- `datasets/retro/index/indexes/faiss_par_add.py`

## 循环依赖

下列文件组存在相互导入。阅读其中任意一个文件时都需要同时理解组内其他文件；如果要降低耦合，可优先检查这些环。

- `dist_checkpointing/strategies/base.py`、`dist_checkpointing/strategies/tensorstore.py`、`dist_checkpointing/strategies/torch.py`、`dist_checkpointing/strategies/zarr.py`
- `datasets/retro/index/build.py`、`datasets/retro/index/validate.py`
- `dist_checkpointing/__init__.py`、`dist_checkpointing/serialization.py`

## 静态分析中的孤立文件

下列文件没有被 RepoWiki 的导入图连接。它们可能是文档、构建入口、独立脚本，或通过静态分析无法识别的动态路径；不能仅据此判断为死代码。

- `QuickStart.md`
- `README.md`
- `README_STRAGGLER.md`
- `__init__.py`
- `datasets/Makefile`
- `datasets/bert_dataset.py`
- `datasets/blended_dataset.py`
- `datasets/blended_megatron_dataset_builder.py`
- `datasets/blended_megatron_dataset_config.py`
- `datasets/gpt_dataset.py`
- `datasets/helpers.cpp`
- `datasets/helpers.py`
- `datasets/indexed_dataset.py`
- `datasets/masked_dataset.py`
- `datasets/megatron_dataset.py`
