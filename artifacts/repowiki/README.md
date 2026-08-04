# RepoWiki 产物

RepoWiki 0.2.0 已安装并配置为：简体中文、DeepSeek、`megatron/core` 源码范围。
脚本会自动读取工作区根目录的 `.env`，也接受已导出的环境变量。

工作区根目录的 `.env` 已被 `.gitignore` 排除。也可以直接通过环境变量生成：

```bash
DEEPSEEK_API_KEY=... ./tooling/generate_repowiki.sh
```

脚本会分别写入：

- `markdown/`：Markdown Wiki
- `html/`：静态 HTML Wiki
- `focused/`：为避免大模块 JSON 截断而单独生成的 `datasets`、`models`、`transformer` Wiki

RepoWiki 0.2.0 的语言缓存问题已由 `tooling/repowiki-language-cache.patch` 修复。聚焦版
`datasets/retro` 仍可能只生成标题；RETRO 是独立检索增强扩展，不属于本学习路线的 GPT/MCore
主线，数据主模块位于 `focused/datasets/markdown/modules/root.md`。

未设置 `DEEPSEEK_API_KEY` 时脚本以状态码 2 安全退出，不会把错误响应当作学习文档。
