# AI 药物发现读书笔记

围绕 Noah Flynn 的 *Build AI Drug Discovery Pipelines*（Manning，MEAP V12）整理的 17 篇中文笔记，涵盖配体筛选、性质预测、分子生成、蛋白质结构建模和临床案例。各篇附阅读自测，第 17 篇收录术语释义与习题讲解。[原书](https://www.manning.com/books/build-ai-drug-discovery-pipelines) · [作者配套代码和数据](https://github.com/nrflynn2/ml-drug-discovery)

## 阅读

- [分章目录](读书笔记/README.md)
- [Markdown 合订本](读书笔记/AI药物发现端到端管线_完整技术笔记合订本.md) · [PDF](读书笔记/AI药物发现端到端管线_完整技术笔记合订本.pdf) · [EPUB](读书笔记/AI药物发现端到端管线_完整技术笔记合订本.epub)
- [原书章节对照](读书笔记/索引/原书目录对照.csv) · [术语索引](读书笔记/索引/术语逐条对照.csv) · [习题索引](读书笔记/索引/习题逐题对照.csv) · [自测索引](读书笔记/索引/知识点自测对照.csv)

## 素材来源

`读书笔记/images/book_pdf/` 中的插图取自 Manning 原书。`读书笔记/images/repo_figures/` 中的图来自作者配套仓库。当前仓库未附原书插图的公开再分发授权，PDF 和 EPUB 也嵌有这些插图。笔记正文的开放许可待作者选定。随书代码和 Notebook 采用作者声明的 Apache License 2.0。[原书出版信息](https://www.manning.com/books/build-ai-drug-discovery-pipelines) · [配套仓库许可说明](https://github.com/nrflynn2/ml-drug-discovery#readme) · [第三方许可文件](第三方许可/)

## 重新生成合订本

编辑分章后，在仓库根目录运行以下命令可更新 Markdown 合订本。只需 Python 标准库。

```sh
python scripts/compile_full_book.py
```

PDF 和 EPUB 排版使用 Node.js 22 或更高版本、Python 3.11 或更高版本，以及 Chromium。在项目的 Python 虚拟环境中运行以下命令。若 Chromium 可执行文件的名称不是 `chromium`，可用环境变量 `CHROME_BIN` 指向它的路径。

```sh
npm install --prefix scripts
python -m pip install PyMuPDF lxml Pillow
python scripts/optimize_export_images.py
node scripts/build_pdf_and_epub.js parts
python scripts/finalize_and_verify_exports.py
```
