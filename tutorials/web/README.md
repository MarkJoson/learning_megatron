# 教程网页构建

网页内容始终来自 `tutorials/01-*.md` 至 `tutorials/06-*.md`，生成产物位于
`artifacts/tutorials-web/`。网页不依赖 CDN 或在线服务。

```bash
python tutorials/web/build.py
python -m http.server 8000 -d artifacts/tutorials-web
```

随后访问 `http://127.0.0.1:8000/`。如果当前 Python 环境没有构建依赖：

```bash
python -m pip install -r tutorials/web/requirements.txt
```

阅读进度与主题选择保存在浏览器的 `localStorage` 中，不会上传任何数据。
