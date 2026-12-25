#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
# /tmp is on a nearly full root partition on the target server.
export TMPDIR="$HOME/tmp"
mkdir -p "$TMPDIR" outputs
python - <<'PY'
import sys, torch
print("Python", sys.version.split()[0], "PyTorch", torch.__version__)
if sys.version_info < (3,10):
    raise SystemExit("请使用 Python 3.10 或以上版本，建议激活 multimodal 环境。")
if not torch.__version__.startswith("2.6.0"):
    raise SystemExit("请先激活实验一的 multimodal 环境，避免替换当前 PyTorch。")
print("设备", torch.cuda.get_device_name(0) if torch.cuda.is_available() else "CPU")
PY
python -m pip install --timeout 300 --retries 5 -r requirements.txt \
  -i "${EX2_PYPI:-https://pypi.tuna.tsinghua.edu.cn/simple}"
python -c 'import torch, torchvision, pymupdf, sentence_transformers, transformers, sqlite3; print("依赖加载成功")'
