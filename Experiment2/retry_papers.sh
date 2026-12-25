#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
export TMPDIR="$HOME/tmp" PYTHONUNBUFFERED=1
mkdir -p "$TMPDIR" outputs
tag=$(date +%Y%m%d-%H%M%S)
if [[ -f outputs/demo.log ]]; then
    cp -p outputs/demo.log "outputs/demo-before-retry-$tag.log"
    echo "原日志已备份。此前跳过的前 5 项如下"
    grep -a '跳过 ' outputs/demo.log | head -5 || true
fi
export HF_HUB_DOWNLOAD_TIMEOUT=180 HF_HUB_ETAG_TIMEOUT=30
log="outputs/index-retry-$tag.log"
echo "增量索引日志 $log"
if HF_HUB_OFFLINE=1 python -c 'import encoders as e; e.text_model(e.PAPER_MODEL)' 2>&1 | tee "$log"; then
    echo "已确认 BGE-M3 可以离线加载。"
    export HF_HUB_OFFLINE=1
else
    echo "离线加载未成功，使用当前 HF_ENDPOINT 在线补齐模型。"
    unset HF_HUB_OFFLINE
fi
if ! python main.py index_papers data/library 2>&1 | tee -a "$log"; then
    echo "还有未解决的错误，请查看 $log。" >&2
    exit 1
fi
unset HF_HUB_OFFLINE
echo "论文索引完成，继续执行演示。"
bash demo.sh
