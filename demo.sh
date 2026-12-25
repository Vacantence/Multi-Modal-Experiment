#!/usr/bin/env bash
# 对下载数据的独立副本执行六个功能。重复执行时复用已建索引。
set -euo pipefail
cd "$(dirname "$0")"
export TMPDIR="$HOME/tmp" PYTHONUNBUFFERED=1
mkdir -p "$TMPDIR" outputs data/library
exec > >(tee outputs/demo.log) 2>&1

python - <<'PY'
from pathlib import Path
import shutil
src = Path("data/papers")
dest = Path("data/library")
present = {file.name for file in dest.rglob("*.pdf")}
for paper in sorted(src.glob("*.pdf")):
    if paper.name not in present:
        tmp = dest / (paper.name + ".part")
        shutil.copy2(paper, tmp)
        tmp.replace(dest / paper.name)
if not any(dest.rglob("*.pdf")):
    raise SystemExit("缺少论文，请先运行 python download.py")
PY

topics='CV,NLP,Multimodal,Generative,RL,EmbodiedAI'
echo '1. 导入论文库'
python main.py index_papers data/library
echo '2. 导入图像库'
python main.py index_images data/coco128/images/train2017
echo '3. 单篇论文分类'
paper=$(find data/library -maxdepth 1 -type f -name '*.pdf' -print -quit)
if [[ -n "$paper" ]]; then
    python main.py add_paper "$paper" --topics "$topics"
else
    echo '已完成单篇归档，跳过重复移动。'
fi
echo '4. 批量归档'
python main.py organize_papers data/library --topics "$topics" | tee outputs/classification.txt
find data/library -type f -name '*.pdf' | sort > outputs/folders.txt
echo '5. 论文检索'
python main.py search_paper "Transformer 如何使用自注意力机制？" --top-k 3 --show-snippets | tee outputs/papers.txt
python main.py search_paper "机器人视觉语言动作模型" --files-only | tee outputs/paper_paths.txt
echo '6. 以文搜图'
python main.py search_image "街道上的汽车" --top-k 6 --save outputs/cars.png | tee outputs/images.txt
python main.py search_image "a person riding a bicycle" --top-k 6 --save outputs/bicycle.png
echo '演示结束，结果保存在 outputs 目录。'
python export_demo.py
