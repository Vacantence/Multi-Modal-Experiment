# 本地 AI 文献与图像管理助手

用中文提问，在英文论文中定位相关页码与段落。为新论文指定候选主题，或批量整理已有 PDF。输入一句场景描述，还可以在本地图库中查找相似照片。六个功能都从 `main.py` 调用，使用预训练模型在本地推理。

[查看四页 PDF 演示报告](docs/experiment2-report.pdf)　[运行记录（相对路径）](docs/demo/run.txt)　[归档文件清单](docs/demo/folders.txt)　[实验说明和参考数据](Experiment2.md)

## 实验结果

本次演示复用 50 篇论文的索引，新增 128 张 COCO128 图片的索引，两步均无失败。单篇分类将 Mask R-CNN 移入 CV 目录，随后批量归档处理了全部 50 篇论文，包含这篇单篇示例。

### 论文检索

查询“Transformer 如何使用自注意力机制？”时，首条结果指向 *Attention Is All You Need* 第 2 页，其余两条分别指向 ViT 第 2 页和 DETR 第 3 页。下图保留了结果页中第一条记录的路径、分数与正文片段。

![中文问题检索到 Attention Is All You Need 第 2 页，余弦相似度 0.6723](docs/demo/paper.png)

<details>
<summary>查看只返回文件路径的检索结果</summary>

查询“机器人视觉语言动作模型”时，使用 `--files-only` 获取五条路径。前四条依次为 RT-2、π₀、OpenVLA 和 Qwen-VLA。

![只列出匹配论文的路径](docs/demo/paths.png)

</details>

### 论文分类

| 主题目录 | Generative | Multimodal | CV | NLP | RL | EmbodiedAI |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 文件数 | 12 | 10 | 8 | 8 | 7 | 5 |

![批量归档后的 CV 目录，含 Mask R-CNN 等 8 篇论文](docs/demo/folders.png)

**归档数量和分类质量要分开看。** 程序完成了 50 篇论文的归档，但 VAE 和 GAN 都进入了 RL 目录。处理个人资料时建议先预览分类结果。即使某篇论文归错目录，全文检索仍可在已索引的论文中找到它。

### 以文搜图

中文查询“街道上的汽车”返回的首图以街钟为主体，汽车在画面左下角。第 4 张更直接地呈现了车辆与道路。

![街道上的汽车，按余弦相似度排序的六张图片](docs/demo/cars.png)

<details>
<summary>查看英文查询 a person riding a bicycle 的前六张结果</summary>

![英文搜图结果，第一张是骑摩托车的人](docs/demo/bicycle.png)

首图中的人骑着摩托车，第 3 张出现了自行车却没有骑行者。检索有时只匹配描述中的部分信息。两次查询内容不同，不能用于比较两种语言的检索能力。

</details>

以上截图和图像拼图来自本次服务器运行。下载仓库后可直接用浏览器打开 `docs/demo/index.html`，无需安装依赖。请保留同一目录下的两张结果图。

## 快速运行

以下命令在仓库根目录的 Bash 终端执行。建议使用 Python 3.11。首次运行需要访问 arXiv、GitHub 和 Hugging Face 以下载测试数据和模型。模型推理无需付费 API。

### 已有实验环境

如果已有包含 PyTorch 2.6.0 和 torchvision 0.21.0 的 `multimodal` 环境，可直接启动演示。

```bash
conda activate multimodal
bash run_server.sh
```

### 从空环境开始

以下安装示例适用于 Linux x86_64 和兼容 CUDA 12.4 的 NVIDIA 驱动。其他硬件请先安装与硬件匹配的 PyTorch 2.6.0 和 torchvision 0.21.0。

```bash
conda create -n multimodal python=3.11 -y
conda activate multimodal
mkdir -p "$HOME/tmp"
export TMPDIR="$HOME/tmp"
python -m pip install torch==2.6.0 torchvision==0.21.0 --index-url https://download.pytorch.org/whl/cu124
bash run_server.sh
```

`run_server.sh` 依次执行依赖安装、参考数据下载和演示。`setup.sh` 默认使用清华 PyPI 镜像，可用 `export EX2_PYPI=https://pypi.org/simple` 切换到官方源。模型默认从 Hugging Face 下载。如果使用自选模型镜像，在启动前设置 `HF_ENDPOINT`。

**运行后查看** `outputs/index.html`。程序还会生成 `Experiment2_Results.zip`，下载后解压即可离线浏览。日志与原始命令行输出可能包含个人路径，不宜直接公开。

<details>
<summary>分步安装、下载和演示</summary>

```bash
bash setup.sh
python download.py --only papers
python download.py --only images
bash demo.sh
```

下载器从 `Experiment2.md` 读取 50 个 arXiv 链接及 COCO128 地址。论文下载到 `data/papers/`，图片解压到 `data/coco128/images/train2017/`。演示脚本先将论文复制到 `data/library/`，再整理副本。请将该目录留给演示数据，避免混入个人文件。

</details>

## 六个命令行接口

### 1. 建立两类索引

```bash
python main.py index_papers data/library
python main.py index_images data/coco128/images/train2017
```

命令递归读取指定目录，可替换为个人资料目录。程序通过路径、文件大小和修改时间判断是否复用向量。外部修改或移动文件后应重新索引，检索会跳过已不存在或发生变化的文件。再次导入其他目录会追加到现有库。

### 2. 单篇分类与批量整理

下面的命令从演示库中选取一篇 PDF，先预览单篇分类，再预览整库整理。`--topics` 支持中英文逗号分隔的自定义主题。

```bash
topics='CV,NLP,Multimodal,Generative,RL,EmbodiedAI'
paper=$(find data/library -type f -iname '*.pdf' -print -quit)
python main.py add_paper "$paper" --topics "$topics" --output-dir data/library --dry-run
python main.py organize_papers data/library --topics "$topics" --dry-run
```

**去掉 `--dry-run` 会实际移动文件并更新索引。** 确认预览结果后，可使用下面的命令执行归档。

```bash
python main.py add_paper "$paper" --topics "$topics" --output-dir data/library
python main.py organize_papers data/library --topics "$topics"
```

单篇默认在文件所在目录创建主题子目录，批量默认在输入目录下创建。`--output-dir` 可另选根目录。目标与源文件须在同一个支持硬链接的文件系统内。遇到同名文件，程序追加序号避免覆盖。

### 3. 语义搜文与自然语言搜图

```bash
python main.py search_paper "Transformer 如何使用自注意力机制？" --top-k 3 --show-snippets
python main.py search_paper "机器人视觉语言动作模型" --top-k 5 --files-only
python main.py search_image "街道上的汽车" --top-k 6 --save outputs/cars.png
python main.py search_image "a person riding a bicycle" --top-k 6 --save outputs/bicycle.png
```

| 参数 | 用途 |
| --- | --- |
| `--top-k` | 控制返回数量，默认 5，至少为 1。 |
| `--files-only` | 两种搜索均可用，只向标准输出写入匹配路径。 |
| `--show-snippets` | 论文搜索显示最佳匹配片段的开头，最多 400 个字符。 |
| `--save` | 搜图时保存带排名和余弦相似度的拼图。 |

`--files-only` 与 `--show-snippets` 或 `--save` 互斥。使用 `python main.py --help` 查看全部命令，子命令也支持 `--help`。

## 实现与技术选型

| 模块 | 实现 |
| --- | --- |
| PDF 解析 | PyMuPDF 按页提取文本，异常时尝试 pypdf。重叠分块保留物理页码，从第 1 页开始计数。 |
| 文献检索 | [BGE-M3](https://huggingface.co/BAAI/bge-m3) 编码文献片段和查询。每篇只保留得分最高的片段，再按文献分数排序。 |
| 文献分类 | 对标题、摘要或开头正文编码，与候选主题描述计算余弦相似度。六个示例主题有扩展描述，其他主题使用输入名称。 |
| 图文匹配 | [CLIP ViT-B/32](https://huggingface.co/openai/clip-vit-base-patch32) 编码图像和纯 ASCII 查询。含中文等非 ASCII 字符的查询使用[多语言 CLIP 文本编码器](https://huggingface.co/sentence-transformers/clip-ViT-B-32-multilingual-v1)。 |
| 存储与检索 | SQLite 持久化文件、页码、片段与向量。NumPy 对归一化向量做点积，分库检索论文和图片。 |
| 可视化 | Matplotlib 输出排名拼图，`export_demo.py` 生成可在浏览器打开的实验结果页。 |

源代码入口为 [main.py](main.py)，[library.py](library.py) 管理索引和文件，[encoders.py](encoders.py) 负责模型加载，[download.py](download.py) 负责测试数据下载。依赖清单见 [requirements.txt](requirements.txt)。

## 常见问题

- **有部分论文未下载成功**　检查 `outputs/download.log`，联网后重新执行 `python download.py` 和 `bash demo.sh`。已完成的下载可复用。
- **模型下载超时**　确认模型站可访问。若演示已经创建 `data/library/`，使用 `bash retry_papers.sh` 备份日志、检查缓存、重试增量索引并继续演示。全部模型缓存齐全后可使用 `HF_HUB_OFFLINE=1 bash demo.sh` 离线重跑。
- **没有可提取的文本**　请检查 PDF 是否加密。扫描件需要先做 OCR。
- **切换设备或数据集**　默认优先使用 CUDA，可用 `export EX2_DEVICE=cpu` 切换。默认索引为 `database/index.sqlite3`，更换模型或隔离实验时先用 `export EX2_DB="$PWD/database/another.sqlite3"` 选择新库，再重新导入。

