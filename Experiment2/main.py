"""实验二统一命令行入口。"""
import argparse
import sqlite3
import sys
from contextlib import closing
from pathlib import Path


def parser():
    root = argparse.ArgumentParser(description="文献与图像管理助手")
    sub = root.add_subparsers(dest="command", required=True)
    for name, label in (("index_papers", "导入 PDF 目录"), ("index_images", "导入图像目录")):
        cmd = sub.add_parser(name, help=label)
        cmd.add_argument("directory", type=Path)
    for name, label in (("add_paper", "分类并移动一篇 PDF"), ("organize_papers", "递归分类并移动 PDF")):
        cmd = sub.add_parser(name, help=label)
        cmd.add_argument("path", type=Path)
        cmd.add_argument("--topics", required=True, help="逗号分隔的主题列表")
        cmd.add_argument("--output-dir", type=Path, help="默认在输入目录下建立主题子目录")
        cmd.add_argument("--dry-run", action="store_true", help="预览，不移动文件，不改索引")
    for name, label in (("search_paper", "语义检索论文"), ("search_image", "以文搜图")):
        cmd = sub.add_parser(name, help=label)
        cmd.add_argument("query")
        cmd.add_argument("--top-k", type=int, default=5)
        fmt = cmd.add_mutually_exclusive_group()
        fmt.add_argument("--files-only", action="store_true", help="只打印文件路径")
        if name == "search_paper":
            fmt.add_argument("--show-snippets", action="store_true", help="显示命中页的片段")
        else:
            fmt.add_argument("--save", type=Path, help="将检索结果图保存为 PNG")
    return root


def gallery(results, dest):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from PIL import Image, ImageOps

    dest.parent.mkdir(parents=True, exist_ok=True)
    cols = min(3, len(results))
    fig, axes = plt.subplots((len(results) + cols - 1) // cols, cols, squeeze=False,
                             figsize=(cols * 4, 3.4 * ((len(results)+cols-1)//cols)),
                             layout="constrained")
    for ax in axes.flat:
        ax.axis("off")
    for rank, (ax, (score, path, _, _, _)) in enumerate(zip(axes.flat, results), 1):
        with Image.open(path) as image:
            ax.imshow(ImageOps.exif_transpose(image).convert("RGB"))
        ax.set_title(f"#{rank}   {path.name[:30]}\ncosine = {score:.4f}", fontsize=10)
    fig.savefig(dest, dpi=150)
    plt.close(fig)


def run(args):
    import library as lib
    command = args.command
    if command in ("add_paper", "organize_papers"):
        src = args.path.expanduser()
        if src.is_symlink():
            raise ValueError("请直接指定原文件或原目录")
        src = src.resolve(strict=True)
        if command == "add_paper":
            if not src.is_file() or src.suffix.lower() != ".pdf":
                raise ValueError("add_paper 需要一个 PDF 文件")
            paths, root = [src], src.parent
        else:
            paths, root = lib.files(src, "papers"), src
        if args.output_dir:
            root = args.output_dir.expanduser().resolve()
        topics = lib.topics_from(args.topics)
        if args.dry_run:
            return lib.organize(None, paths, root, topics, True)
        with closing(lib.connect()) as db:
            return lib.organize(db, paths, root, topics, False)

    with closing(lib.connect()) as db:
        if command.startswith("index_"):
            return lib.index(db, args.directory.expanduser().resolve(), command[6:])
        if args.top_k < 1 or not args.query.strip():
            raise ValueError("搜索词不能为空，--top-k 至少为 1")
        kind = "papers" if command == "search_paper" else "images"
        results = lib.search(db, kind, args.query.strip(), args.top_k)
        for rank, (score, path, title, page, content) in enumerate(results, 1):
            if args.files_only:
                print(path)
                continue
            print(f"{rank}. {title}  相似度 {score:.4f}" + (f"  第 {page} 页" if page else ""))
            print(f"   {path}")
            if getattr(args, "show_snippets", False):
                print("   " + content[:400] + ("…" if len(content) > 400 else ""))
        if getattr(args, "save", None):
            gallery(results, args.save)
            print(f"结果图已保存到 {args.save}")
    return 0


if __name__ == "__main__":
    args = parser().parse_args()
    try:
        sys.exit(1 if run(args) else 0)
    except (OSError, ValueError, RuntimeError, sqlite3.Error) as exc:
        sys.exit(f"执行失败：{exc}")
