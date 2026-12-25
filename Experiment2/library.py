"""文献和图像的内容解析、增量索引、搜索及归档。"""
import os
import re
import sqlite3
import sys
from pathlib import Path

import numpy as np
from PIL import Image, ImageOps

import encoders

ROOT = Path(__file__).resolve().parent
SUFFIXES = {"papers": {".pdf"}, "images": {".jpg", ".jpeg", ".png", ".webp", ".bmp"}}
TOPICS = {
    "cv": "Computer vision, image recognition, object detection, image segmentation and visual backbones.",
    "nlp": "Natural language processing, large language models, text understanding, retrieval and question answering.",
    "multimodal": "Multimodal learning, vision-language alignment, image captioning, vision-language models and visual question answering.",
    "generative": "Generative modeling, variational autoencoders, GANs, diffusion, flow matching, image and video synthesis.",
    "rl": "Reinforcement learning, agent policy optimization, rewards, actor-critic algorithms and learning to play games.",
    "embodiedai": "Embodied intelligence, robot manipulation and control, vision-language-action models, world models and action planning.",
}


def files(root, kind):
    if not root.is_dir():
        raise NotADirectoryError(root)
    paths = sorted(p for p in root.rglob("*") if p.is_file() and not p.is_symlink()
                   and p.suffix.lower() in SUFFIXES[kind])
    if not paths:
        raise ValueError(f"{root} 中未找到可用文件")
    return paths


def connect():
    path = Path(os.getenv("EX2_DB", ROOT / "database" / "index.sqlite3")).expanduser()
    path.parent.mkdir(parents=True, exist_ok=True)
    db = sqlite3.connect(path, timeout=30)
    db.execute("PRAGMA foreign_keys=ON")
    db.executescript("""
        CREATE TABLE IF NOT EXISTS files (
            id INTEGER PRIMARY KEY, path TEXT NOT NULL UNIQUE,
            kind TEXT NOT NULL, stamp TEXT NOT NULL, title TEXT NOT NULL
        );
        CREATE TABLE IF NOT EXISTS chunks (
            file_id INTEGER REFERENCES files(id) ON DELETE CASCADE,
            page INTEGER, content TEXT, vector BLOB NOT NULL
        );
        CREATE INDEX IF NOT EXISTS by_file ON chunks(file_id);
    """)
    return db


def stamp(path):
    stat = path.stat()
    return f"{stat.st_size}:{stat.st_mtime_ns}"


def cached(db, path):
    row = db.execute("SELECT stamp FROM files WHERE path=?", (str(path),)).fetchone()
    return row is not None and row[0] == stamp(path)


def save(db, kind, path, title, chunks, vectors, version):
    if stamp(path) != version:
        raise RuntimeError(f"建立索引时文件发生变化，请重试 {path}")
    if len(chunks) != len(vectors) or not np.isfinite(vectors).all():
        raise ValueError("特征向量数量或数值异常")
    with db:
        db.execute("DELETE FROM files WHERE path=?", (str(path),))
        key = db.execute("INSERT INTO files(path,kind,stamp,title) VALUES(?,?,?,?)",
                         (str(path), kind, version, title)).lastrowid
        db.executemany("INSERT INTO chunks VALUES(?,?,?,?)", (
            (key, page, text, np.asarray(vec, dtype="<f4").tobytes())
            for (page, text), vec in zip(chunks, vectors)
        ))


def _clean_pdf_text(value):
    # 个别 PDF 字体映射或元数据会产出孤立代理字符，分词器和 SQLite 要求有效 UTF-8。
    value = re.sub(r"[\ud800-\udfff\x00]", " ", value or "")
    return " ".join(value.split())


def _read_mupdf(path, first_pages):
    import pymupdf
    # 只提取文本，不需要将嵌入的 ICC 颜色配置用于渲染。
    if hasattr(pymupdf.TOOLS, "set_icc"):
        pymupdf.TOOLS.set_icc(False)
    with pymupdf.open(path) as pdf:
        if pdf.needs_pass:
            raise PermissionError("PDF 需要密码")
        title = _clean_pdf_text((pdf.metadata or {}).get("title"))[:200]
        pages = []
        end = min(len(pdf), first_pages or len(pdf))
        for i in range(end):
            page = pdf[i]
            try:
                raw = page.get_text("text", sort=True)
            except (ValueError, RuntimeError, ArithmeticError, IndexError) as exc:
                print(f"{path.name} 第 {i+1} 页按原顺序提取：{exc}", file=sys.stderr)
                raw = page.get_text("text", sort=False)
            text = _clean_pdf_text(raw)
            if text:
                pages.append((i + 1, text))
    if not pages:
        raise ValueError("没有可提取文字")
    return title, pages


def pdf_text(path, first_pages=None):
    try:
        return _read_mupdf(path, first_pages)
    except PermissionError:
        raise
    except Exception as primary:
        # 保留原页码，避免仅跳过损坏的页面却将论文记为完整索引。
        try:
            from pypdf import PdfReader
            with path.open("rb") as stream:
                reader = PdfReader(stream, strict=False)
                pages = []
                for i in range(min(len(reader.pages), first_pages or len(reader.pages))):
                    text = _clean_pdf_text(reader.pages[i].extract_text())
                    if text:
                        pages.append((i + 1, text))
                if not pages:
                    raise ValueError("无可提取文字，请检查是否需要 OCR")
        except Exception as fallback:
            raise ValueError(f"PyMuPDF: {primary!r}，pypdf: {fallback!r}") from fallback
        print(f"{path.name} 已改用 pypdf，原因为 {primary!r}", file=sys.stderr)
        return "", pages


def split_pages(pages):
    # 保留物理页码。中文和英文采用不同字符窗口，避免过长英文论文撑满显存。
    for page, text in pages:
        width = 380 if len(re.findall(r"[\u4e00-\u9fff]", text)) > len(text) // 5 else 1100
        for start in range(0, len(text), int(width * 0.84)):
            yield page, text[start:start + width]
            if start + width >= len(text):
                break


def index_pdf(db, path):
    stage = "PDF 解析"
    try:
        version = stamp(path)
        title, pages = pdf_text(path)
        chunks = list(split_pages(pages))
        stage = "文本编码"
        vectors = encoders.embed([text for _, text in chunks])
        stage = "索引写入"
        save(db, "papers", path, title or path.stem, chunks, vectors, version)
    except (ValueError, OSError, RuntimeError, sqlite3.Error) as exc:
        raise ValueError(f"[{stage}] {type(exc).__name__}: {exc}") from exc


def index(db, root, kind):
    paths = files(root, kind)
    changed = [p for p in paths if not cached(db, p)]
    errors = 0
    if kind == "papers":
        if changed:
            # 模型加载是所有论文的共同前提，下载失败时直接停止，不按坏 PDF 计数。
            print(f"准备文本模型 {encoders.PAPER_MODEL}，待索引 {len(changed)} 篇", flush=True)
            try:
                encoders.text_model(encoders.PAPER_MODEL)
            except (OSError, ValueError, RuntimeError) as exc:
                raise RuntimeError(f"文本模型加载失败，已有索引不受影响。{exc}") from exc
        for i, path in enumerate(changed, 1):
            print(f"[{i}/{len(changed)}] {path.name}", flush=True)
            try:
                index_pdf(db, path)
            except (ValueError, OSError) as exc:
                print(f"跳过 {path}: {exc}", file=sys.stderr)
                errors += 1
    else:
        for start in range(0, len(changed), 32):
            batch, inputs = [], []
            for path in changed[start:start + 32]:
                try:
                    version = stamp(path)
                    with Image.open(path) as im:
                        im.thumbnail((768, 768))
                        inputs.append(ImageOps.exif_transpose(im).convert("RGB"))
                    batch.append((path, version))
                except (OSError, ValueError) as exc:
                    print(f"跳过 {path}: {exc}", file=sys.stderr)
                    errors += 1
            if inputs:
                vectors = encoders.image_vectors(inputs)
                for (path, version), vec in zip(batch, vectors):
                    save(db, kind, path, path.name, [(0, "")], vec[None, :], version)
    print(f"{kind} 共 {len(paths)} 个文件，更新 {len(changed)-errors}，"
          f"复用 {len(paths)-len(changed)}，失败 {errors}")
    return errors


def search(db, kind, query, k):
    docs = {}
    for key, filename, title, saved in db.execute(
            "SELECT id,path,title,stamp FROM files WHERE kind=?", (kind,)):
        path = Path(filename)
        if path.is_file() and stamp(path) == saved:
            docs[key] = (path, title)
    if not docs:
        raise ValueError(f"没有有效索引，请先执行 index_{kind} 或重新索引已修改的文件")
    vector = encoders.embed([query])[0] if kind == "papers" else encoders.image_query(query)
    # 每篇论文只返回匹配最好的片段，避免同一文件占满 Top-K。
    results = []
    for key, (path, title) in docs.items():
        rows = db.execute("SELECT page,content,vector FROM chunks WHERE file_id=?", (key,)).fetchall()
        matrix = np.stack([np.frombuffer(row[2], dtype="<f4") for row in rows])
        scores = matrix @ vector
        i = int(scores.argmax())
        results.append((float(scores[i]), path, title, rows[i][0], rows[i][1]))
    return sorted(results, key=lambda row: (-row[0], str(row[1])))[:k]


def topics_from(value):
    topics = list(dict.fromkeys(t.strip() for t in re.split("[,，]", value) if t.strip()))
    if not topics or any(t in (".", "..") or "/" in t or chr(92) in t
                         or not t.isprintable() for t in topics):
        raise ValueError("请传入逗号分隔的合法主题名，主题不能是路径")
    return topics


def target_for(path, root, topic):
    folder = root / topic
    if folder.is_symlink():
        raise ValueError(f"分类目录不能为符号链接 {folder}")
    if path.parent == folder:
        return path
    target = folder / path.name
    n = 1
    while target.exists() or target.is_symlink():
        target = folder / f"{path.stem} ({n}){path.suffix}"
        n += 1
    return target


def relocate(db, path, target):
    if not cached(db, path):
        index_pdf(db, path)
    if path == target:
        return
    target.parent.mkdir(parents=True, exist_ok=True)
    # 同盘创建硬链接，目标存在时拒绝覆盖。数据库更新失败时保留原件。
    try:
        os.link(path, target)
    except OSError as exc:
        raise OSError(f"请使用支持硬链接的同一文件系统，未移动原件。{exc}") from exc
    try:
        with db:
            db.execute("DELETE FROM files WHERE path=?", (str(target),))
            db.execute("UPDATE files SET path=? WHERE path=?", (str(target), str(path)))
    except Exception:
        target.unlink()
        raise
    path.unlink()


def organize(db, paths, root, topic_names, dry_run):
    descriptions = [TOPICS.get(t.casefold(), f"Research topic: {t}") for t in topic_names]
    topic_vectors = encoders.embed(descriptions)
    errors = 0
    for path in paths:
        try:
            title, pages = pdf_text(path, first_pages=4)
            intro = " ".join(t for _, t in pages)
            abstract = re.search(r"(?:\babstract\b|摘要)\s*[:.：—-]?\s*(.{80,1500}?)"
                                 r"(?=\bintroduction\b|引言|$)", intro[:2200], flags=re.I)
            summary = abstract.group(1) if abstract else intro[:1450]
            vector = encoders.embed([title + " " + summary])[0]
            scores = topic_vectors @ vector
            best = int(scores.argmax())
            target = target_for(path, root, topic_names[best])
            if not dry_run:
                relocate(db, path, target)
            print(f"{'预览' if dry_run else '归档'}  {scores[best]:.4f}  {path.name} -> {target}",
                  flush=True)
        except (OSError, ValueError, sqlite3.Error) as exc:
            print(f"处理失败 {path}: {exc}", file=sys.stderr)
            errors += 1
    print(f"共 {len(paths)} 篇，成功 {len(paths)-errors}，失败 {errors}")
    return errors
