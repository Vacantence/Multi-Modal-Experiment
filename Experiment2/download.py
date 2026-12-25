"""从实验说明读取测试数据链接。下载到 data，已完成的文件可复用。"""
import argparse
import os
import re
import shutil
import sys
import time
from pathlib import Path
from zipfile import ZipFile
from io import BytesIO

import pymupdf
import requests
from PIL import Image

ROOT = Path(__file__).resolve().parent
DATA = ROOT / "data"
SPEC = (ROOT / "Experiment2.md").read_text(encoding="utf-8")
PAPERS = re.findall(r"^\| (.*?) \| \[PDF\]\((https://arxiv.org/pdf/[0-9.]+)\)", SPEC, re.M)
COCO = re.search(r"\[coco128.zip\]\((https://github.com/[^)]+)\)", SPEC).group(1)
last_request = 0.0


def check_pdf(path):
    with pymupdf.open(path, filetype="pdf") as doc:
        if not doc.is_pdf or not doc.page_count or doc.needs_pass:
            raise ValueError("无效或加密的 PDF")


def check_zip(path):
    with ZipFile(path) as archive:
        names = [n for n in archive.namelist()
                 if re.fullmatch(r"coco128/images/train2017/\d+\.jpg", n)]
        if len(set(names)) != 128:
            raise ValueError("未找到 128 张 COCO128 图片")
        for name in names:
            with Image.open(BytesIO(archive.read(name))) as image:
                image.verify()
        return names


def fetch(url, path, validate):
    global last_request
    if path.is_file():
        validate(path)
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    partial = path.with_suffix(path.suffix + ".part")
    for attempt in range(3):
        time.sleep(max(0, 3.1 - (time.monotonic() - last_request)))
        last_request = time.monotonic()
        try:
            with requests.get(url, stream=True, timeout=(15, 90)) as response:
                response.raise_for_status()
                with partial.open("wb") as out:
                    for block in response.iter_content(256 * 1024):
                        out.write(block)
            validate(partial)
            os.replace(partial, path)
            return
        except Exception as exc:
            partial.unlink(missing_ok=True)
            status = getattr(getattr(exc, "response", None), "status_code", None)
            if attempt == 2 or status in (400, 401, 403, 404):
                raise
            time.sleep(10 * (attempt + 1) if status == 429 else 3)


def images():
    archive = DATA / "coco128.zip"
    fetch(COCO, archive, check_zip)
    names = check_zip(archive)
    with ZipFile(archive) as z:
        for name in names:
            out = DATA / name
            out.parent.mkdir(parents=True, exist_ok=True)
            if out.is_file():
                with Image.open(out) as image:
                    image.verify()
                continue
            tmp = out.with_suffix(".jpg.part")
            with z.open(name) as src, tmp.open("wb") as dst:
                shutil.copyfileobj(src, dst)
            tmp.replace(out)
    print("COCO128 已就绪，共 128 张图片。")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--only", choices=["papers", "images", "all"], default="all")
    args = parser.parse_args()
    errors = []
    if args.only != "papers":
        try:
            images()
        except Exception as exc:
            errors.append(f"{COCO}  {exc}")
            print(errors[-1], file=sys.stderr)
    if args.only != "images":
        if len(set(url for _, url in PAPERS)) != 50:
            raise ValueError("实验说明缺少论文链接")
        count = 0
        for i, (title, url) in enumerate(PAPERS, 1):
            identifier = url.rsplit("/", 1)[-1]
            stem = re.sub(r'[^\w. -]', '', title)[:85].strip()
            path = DATA / "papers" / f"{identifier} {stem}.pdf"
            try:
                fetch(url, path, check_pdf)
                count += 1
                print(f"[{i}/50] {path.name}", flush=True)
            except Exception as exc:
                errors.append(f"{url}  {exc}")
                print(errors[-1], file=sys.stderr)
        print(f"论文已就绪 {count}/50")
    if errors:
        print("以下项目下载失败，可修复网络后重跑，已完成的文件将跳过。", file=sys.stderr)
        print(*errors, sep="\n", file=sys.stderr)
        if args.only == "all" and count and all("arxiv.org/" in item for item in errors):
            return 2  # 图像齐全且部分论文可用
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
