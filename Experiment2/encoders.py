"""模型只在实际调用对应功能时加载。"""
import os
from functools import lru_cache

import numpy as np

PAPER_MODEL = "BAAI/bge-m3"
IMAGE_MODEL = "openai/clip-vit-base-patch32"
QUERY_MODEL = "sentence-transformers/clip-ViT-B-32-multilingual-v1"


def device():
    import torch
    return os.getenv("EX2_DEVICE") or ("cuda" if torch.cuda.is_available() else "cpu")


@lru_cache(maxsize=2)
def text_model(name):
    from sentence_transformers import SentenceTransformer
    model = SentenceTransformer(name, device=device(), trust_remote_code=False)
    # 论文按页分块，限制每批显存用量。多语言 CLIP 使用原有长度上限。
    if name == PAPER_MODEL:
        model.max_seq_length = 512
    return model


def embed(texts, name=PAPER_MODEL):
    vectors = text_model(name).encode(
        texts, batch_size=16, normalize_embeddings=True,
        convert_to_numpy=True, show_progress_bar=False,
    )
    return np.asarray(vectors, dtype=np.float32)


@lru_cache(maxsize=1)
def clip():
    from transformers import CLIPModel, CLIPProcessor
    processor = CLIPProcessor.from_pretrained(IMAGE_MODEL)
    model = CLIPModel.from_pretrained(IMAGE_MODEL).eval().to(device())
    return processor, model


def image_vectors(images):
    import torch
    processor, model = clip()
    with torch.inference_mode():
        pixels = processor(images=images, return_tensors="pt").pixel_values.to(device())
        vectors = model.get_image_features(pixel_values=pixels)
        return torch.nn.functional.normalize(vectors.float(), dim=-1).cpu().numpy()


def image_query(query):
    # 两种查询都投影到同一 CLIP ViT-B/32 图像空间。
    if not query.isascii():
        return embed([query], QUERY_MODEL)[0]
    import torch
    processor, model = clip()
    with torch.inference_mode():
        inputs = processor(text=[query], return_tensors="pt", truncation=True).to(device())
        vectors = model.get_text_features(**inputs)
        return torch.nn.functional.normalize(vectors.float(), dim=-1)[0].cpu().numpy()
