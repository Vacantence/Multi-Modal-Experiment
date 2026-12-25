"""根据服务器的实际运行记录生成可在本地打开的演示页。"""
from html import escape
from pathlib import Path
from zipfile import ZipFile, ZIP_DEFLATED

ROOT = Path(__file__).resolve().parent
OUT = ROOT / "outputs"


def read(name):
    return escape((OUT / name).read_text(encoding="utf-8").replace(str(ROOT) + "/", ""))


def main():
    count = len((OUT / "folders.txt").read_text(encoding="utf-8").splitlines())
    images = len(list((ROOT / "data/coco128/images/train2017").glob("*.jpg")))
    html = f"""<!doctype html><html lang="zh-CN"><meta charset="utf-8">
<title>实验二　文献与图像管理助手</title>
<style>
body{{max-width:1000px;margin:40px auto;padding:0 24px;font:16px/1.6 system-ui;color:#153147}}
h2{{margin-top:36px;border-bottom:1px solid #ccd9df;padding-bottom:7px}}
pre{{white-space:pre-wrap;overflow-wrap:anywhere;background:#f2f6f7;padding:18px;font:14px/1.65 monospace}}
img{{display:block;width:100%}} h2,h3{{break-after:avoid}} img{{break-inside:avoid}}
</style>
<h1>实验二　文献与图像管理助手</h1>
<p>本次演示库包含 {count} 篇论文和 {images} 张图片。相似度为余弦相似度。</p>
<h2>论文语义检索</h2><h3>Transformer 如何使用自注意力机制？</h3>
<pre>{read("papers.txt")}</pre>
<h3>机器人视觉语言动作模型（只列出文件路径）</h3><pre>{read("paper_paths.txt")}</pre>
<h2>以文搜图</h2>
<h3>街道上的汽车</h3><img src="cars.png" alt="中文查询的前六张图片">
<h3>a person riding a bicycle</h3><img src="bicycle.png" alt="英文查询的前六张图片">
<h2>论文自动归档</h2><pre>{read("folders.txt")}</pre>
<h2>分类详情</h2><pre>{read("classification.txt")}</pre></html>"""
    (OUT / "index.html").write_text(html, encoding="utf-8")
    with ZipFile(ROOT / "Experiment2_Results.zip", "w", compression=ZIP_DEFLATED) as archive:
        for name in ["index.html", "cars.png", "bicycle.png", "folders.txt", "classification.txt",
                     "papers.txt", "paper_paths.txt", "images.txt", "download.log", "demo.log"]:
            if (OUT / name).is_file():
                archive.write(OUT / name, "outputs/" + name)
    print("演示文件已打包为 Experiment2_Results.zip，解压后打开 outputs/index.html。")


if __name__ == "__main__":
    main()
