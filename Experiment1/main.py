"""实验一：用 CLIP 和图像近邻检测并纠正噪声标签。"""

import argparse
import csv
import json
import textwrap
from pathlib import Path

import matplotlib

matplotlib.use("Agg")  # 服务器无需图形界面
import matplotlib.pyplot as plt
import torch
import torch.nn.functional as F
from PIL import Image
from tqdm import tqdm
from transformers import CLIPModel, CLIPProcessor


ROOT = Path(__file__).resolve().parent
TEMPLATES = (
    "a photo of {name}.",
    "a close-up photo of {name}.",
    "a cropped photo of {name}.",
    "a clear photo of {name}.",
    "a photo of the {name}.",
    "a picture of {name}.",
)


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=ROOT)
    parser.add_argument("--output-dir", type=Path, default=ROOT / "outputs")
    parser.add_argument("--model", default="openai/clip-vit-base-patch32")
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--local-files-only", action="store_true", help="只读取本地模型缓存")
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--top-n", type=int, default=50, help="题目给定的噪声图片数量")
    parser.add_argument("--k", type=int, default=5, help="近邻数，设为 0 时仅使用 CLIP")
    parser.add_argument("--knn-weight", type=float, default=0.04, help="近邻投票的最大加分")
    args = parser.parse_args()
    if args.batch_size < 1 or args.top_n < 1 or args.k < 0 or args.knn_weight < 0:
        parser.error("batch-size 和 top-n 必须为正数，k 和 knn-weight 不能为负数")
    return args


def load_data(data_dir):
    with (data_dir / "experiment_1_infos.json").open(encoding="utf-8") as f:
        records = json.load(f)
    names = [r["filename"] for r in records]
    labels = [r["annotation_cls"].strip() for r in records]
    classes = sorted(set(labels))
    if len(names) != len(set(names)) or "" in classes or len(classes) < 2:
        raise ValueError("请检查重复文件名、空标签或类别不足的问题")
    paths = [data_dir / "Experiment1_Image" / name for name in names]
    missing = [p for p in paths if not p.is_file()]
    if missing:
        raise FileNotFoundError(f"缺少 {len(missing)} 张图片，首个缺失路径为 {missing[0]}")
    class_ids = {label: i for i, label in enumerate(classes)}
    original = torch.tensor([class_ids[label] for label in labels])
    return paths, classes, original


def read_image(path):
    with Image.open(path) as image:
        return image.convert("RGB")


def encode_text(model, processor, classes, batch_size, device):
    # 每个同义词使用相同数量的模板，最后聚合为每个类别一个单位向量。
    prompts, owners = [], []
    for class_id, label in enumerate(classes):
        for alias in label.split(","):
            for template in TEMPLATES:
                prompts.append(template.format(name=alias.strip()))
                owners.append(class_id)

    chunks = []
    for start in tqdm(range(0, len(prompts), batch_size), desc="文本编码"):
        inputs = processor(
            text=prompts[start:start + batch_size], padding=True,
            truncation=True, return_tensors="pt",
        ).to(device)
        features = model.get_text_features(**inputs)
        chunks.append(F.normalize(features.float(), dim=1).cpu())
    features = torch.cat(chunks)
    pooled = features.new_zeros((len(classes), features.shape[1]))
    pooled.index_add_(0, torch.tensor(owners), features)
    return F.normalize(pooled, dim=1)


def encode_images(model, processor, paths, batch_size, device):
    chunks = []
    for start in tqdm(range(0, len(paths), batch_size), desc="图像编码"):
        images = [read_image(p) for p in paths[start:start + batch_size]]
        inputs = processor(images=images, return_tensors="pt").to(device)
        features = model.get_image_features(**inputs)
        chunks.append(F.normalize(features.float(), dim=1).cpu())
    return torch.cat(chunks)


def detect(images, texts, original, k, knn_weight):
    # 两组特征已归一化，点积即余弦相似度。文件名仅用于读图和导出。
    clip = images @ texts.T
    rows = torch.arange(len(images))
    fused = clip.clone()
    if k and knn_weight:
        similarity = images @ images.T
        similarity.fill_diagonal_(-torch.inf)  # 禁止图片给自己投票
        values, neighbors = similarity.topk(k, dim=1)
        weights = F.softmax(values / 0.04, dim=1)

        # 原标注与 CLIP 最佳类别的差距越大，该邻居的投票可信度越低。
        gap = clip.amax(dim=1) - clip[rows, original]
        reliability = torch.exp(-gap / 0.025)
        votes = torch.zeros_like(clip)
        votes.scatter_add_(1, original[neighbors], weights * reliability[neighbors])
        fused += knn_weight * votes

    # 比较最佳替代类别与原标签。负分表示模型仍更支持原标签。
    alternative = fused.clone()
    alternative[rows, original] = -torch.inf
    best_score, correction = alternative.max(dim=1)
    noise = best_score - fused[rows, original]
    if not torch.isfinite(noise).all():
        raise ValueError("检测到无效分数，请检查特征和参数")
    order = torch.argsort(noise, descending=True, stable=True)
    return clip, fused, correction, noise, order


def save_results(output_dir, paths, classes, original, clip, fused, correction, noise, order, n):
    output_dir.mkdir(parents=True, exist_ok=True)
    results, details = [], []
    for rank, i in enumerate(order.tolist(), start=1):
        old, new = original[i].item(), correction[i].item()
        selected = rank <= n
        if selected:
            results.append({"filename": paths[i].name, "true_label": classes[new]})
        details.append({
            "rank": rank,
            "filename": paths[i].name,
            "annotation_cls": classes[old],
            "clip_prediction": classes[clip[i].argmax().item()],
            "fused_prediction": classes[fused[i].argmax().item()],
            "best_alternative": classes[new],
            "clip_original_similarity": round(clip[i, old].item(), 6),
            "clip_alternative_similarity": round(clip[i, new].item(), 6),
            "noise_score": round(noise[i].item(), 6),
            "selected": selected,
        })
    with (output_dir / "noisy_labels.json").open("w", encoding="utf-8") as f:
        json.dump(results, f, ensure_ascii=False, indent=2)
    with (output_dir / "all_predictions.csv").open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=details[0].keys())
        writer.writeheader()
        writer.writerows(details)


def plot_results(output_dir, paths, classes, original, correction, noise, order, n):
    cutoff = noise[order[n - 1]].item()
    fig, ax = plt.subplots(figsize=(9, 4.5), layout="constrained")
    ax.hist(noise.numpy(), bins=35, color="#447c9d", edgecolor="white")
    ax.axvline(cutoff, color="#c34e32", linestyle="--", label=f"Rank {n}: {cutoff:.4f}")
    ax.set(title="Noise score distribution", xlabel="Best alternative minus original score",
           ylabel="Number of images")
    ax.legend()
    fig.savefig(output_dir / "noise_distribution.png", dpi=160)
    plt.close(fig)

    # 每页展示 10 个候选，标题显示首个同义词，JSON 和 CSV 保留完整名称。
    for start in range(0, n, 10):
        fig, axes = plt.subplots(2, 5, figsize=(16, 8), layout="constrained")
        for ax in axes.flat:
            ax.axis("off")
        for rank, i in enumerate(order[start:min(start + 10, n)].tolist(), start=start + 1):
            ax = axes.flat[rank - start - 1]
            ax.imshow(read_image(paths[i]))
            old = classes[original[i].item()].split(",")[0]
            new = classes[correction[i].item()].split(",")[0]
            ax.set_title(
                f"#{rank}   {paths[i].name}\n"
                + textwrap.fill(f"Given: {old}", 30) + "\n"
                + textwrap.fill(f"Suggested: {new}", 30)
                + f"\nScore: {noise[i].item():.4f}", fontsize=10,
            )
        fig.savefig(output_dir / f"corrections_{start // 10 + 1:02d}.png", dpi=130)
        plt.close(fig)


@torch.inference_mode()
def main():
    args = parse_args()
    paths, classes, original = load_data(args.data_dir)
    if args.top_n > len(paths) or args.k >= len(paths):
        raise ValueError("top-n 不能大于图片数，k 必须小于图片数")
    print(f"图片 {len(paths)} 张，候选类别 {len(classes)} 个，设备 {args.device}")
    model = CLIPModel.from_pretrained(args.model, local_files_only=args.local_files_only)
    model = model.to(args.device).eval()
    processor = CLIPProcessor.from_pretrained(args.model, local_files_only=args.local_files_only)
    texts = encode_text(model, processor, classes, args.batch_size, args.device)
    images = encode_images(model, processor, paths, args.batch_size, args.device)
    clip, fused, correction, noise, order = detect(
        images, texts, original, args.k, args.knn_weight
    )
    n = args.top_n
    print(f"图文相似度矩阵 {tuple(clip.shape)}，第 {n} 名分数 {noise[order[n-1]]:.5f}")
    positive = (noise > 0).sum().item()
    if positive < n:
        print(f"注意：仅 {positive} 张图片的替代类别得分更高，请重点复核其余 {n-positive} 张。")
    save_results(args.output_dir, paths, classes, original, clip, fused, correction, noise, order, n)
    print(f"已导出 {n} 条候选纠正结果至 {args.output_dir / 'noisy_labels.json'}")
    plot_results(args.output_dir, paths, classes, original, correction, noise, order, n)
    print(f"全部预测及可视化已保存至 {args.output_dir}")


if __name__ == "__main__":
    main()
