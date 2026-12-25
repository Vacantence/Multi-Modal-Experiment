#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
export TMPDIR="$HOME/tmp" HF_HUB_DOWNLOAD_TIMEOUT=180 HF_HUB_ETAG_TIMEOUT=30
mkdir -p "$TMPDIR" outputs
bash setup.sh
partial=0
python -u download.py 2>&1 | tee outputs/download.log || partial=$?
if (( partial == 2 )); then
    echo "部分论文下载失败，先用已有论文演示。缺失链接见 outputs/download.log。"
elif (( partial != 0 )); then
    exit "$partial"
fi
bash demo.sh
if (( partial == 2 )); then
    echo "提醒：论文库尚未补全，可重新运行 bash run_server.sh 补下载。"
fi
