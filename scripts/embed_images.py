"""Эмбеддинги изображений товаров через CLIP — один раз, с кэшем на диск.

Зачем CLIP, а не Qwen3-VL-Embedding-2B из списка организаторов: 2B-модель на
MPS считала бы 49 456 картинок часами, а transformers 4.45 её архитектуру не
поддерживает. CLIP ViT-B/32 (150M) укладывается в десятки минут и позволяет
проверить саму гипотезу «картинки дают сигнал» дёшево. Если гипотеза
подтвердится, в контейнере на H100 можно будет заменить на модель из списка.

Правила это допускают: до 4B, открытая лицензия, модель можно положить в архив
решения (лимит 5 ГБ, CLIP ViT-B/32 весит ~600 МБ).

  python scripts/embed_images.py --limit 500     # быстрая проверка
  python scripts/embed_images.py                 # все товары
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import numpy as np
import torch
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.data import load_train  # noqa: E402

IMAGES = Path("data/raw/images")
OUT = Path("data/processed/img_emb_clip.npy")
MODEL = "openai/clip-vit-base-patch32"
VALID = {".jpg", ".jpeg", ".png"}


def pick_device() -> str:
    if torch.cuda.is_available():
        return "cuda"
    if torch.backends.mps.is_available():
        return "mps"
    return "cpu"


def product_images(pid: int, max_images: int) -> list[Path]:
    d = IMAGES / str(pid)
    if not d.is_dir():
        return []
    return sorted(f for f in d.iterdir() if f.suffix.lower() in VALID)[:max_images]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--limit", type=int, default=None, help="сколько товаров обработать")
    ap.add_argument("--batch", type=int, default=64)
    ap.add_argument("--max-images", type=int, default=5)
    ap.add_argument("--out", default=str(OUT))
    args = ap.parse_args()

    from transformers import CLIPModel, CLIPProcessor

    device = pick_device()
    print(f"устройство: {device}, модель: {MODEL}", flush=True)
    proc = CLIPProcessor.from_pretrained(MODEL)
    model = CLIPModel.from_pretrained(MODEL).to(device).eval()

    df = load_train()
    if args.limit:
        df = df.head(args.limit)
    ids = df["id"].tolist()

    # Разворачиваем в плоский список картинок, чтобы батчи были полными
    flat: list[tuple[int, Path]] = []
    for i, pid in enumerate(ids):
        for p in product_images(pid, args.max_images):
            flat.append((i, p))
    print(f"товаров {len(ids)}, картинок {len(flat)}", flush=True)

    dim = model.config.projection_dim
    sums = np.zeros((len(ids), dim), dtype=np.float32)
    counts = np.zeros(len(ids), dtype=np.int32)

    t0 = time.time()
    for start in range(0, len(flat), args.batch):
        chunk = flat[start:start + args.batch]
        images, rows = [], []
        for row, path in chunk:
            try:
                images.append(Image.open(path).convert("RGB"))
                rows.append(row)
            except Exception as e:  # битый файл не должен ронять весь прогон
                print(f"  пропуск {path}: {type(e).__name__}", flush=True)

        if not images:
            continue
        inputs = proc(images=images, return_tensors="pt").to(device)
        with torch.no_grad():
            emb = model.get_image_features(**inputs)
        emb = torch.nn.functional.normalize(emb, dim=-1).float().cpu().numpy()
        for r, e in zip(rows, emb):
            sums[r] += e
            counts[r] += 1
        for im in images:
            im.close()

        if start % (args.batch * 40) == 0:
            done = start + len(chunk)
            speed = done / max(time.time() - t0, 1e-9)
            eta = (len(flat) - done) / max(speed, 1e-9) / 60
            print(f"  {done}/{len(flat)} картинок, {speed:.0f} шт/с, осталось ~{eta:.0f} мин", flush=True)

    # Усреднение по картинкам товара + повторная нормировка
    counts_safe = np.maximum(counts, 1)[:, None]
    emb = sums / counts_safe
    norms = np.linalg.norm(emb, axis=1, keepdims=True)
    emb = emb / np.maximum(norms, 1e-9)

    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    np.save(args.out, emb)
    print(f"\nготово за {(time.time() - t0) / 60:.1f} мин, товаров без картинок: {(counts == 0).sum()}")
    print(f"сохранено: {args.out}, форма {emb.shape}")


if __name__ == "__main__":
    main()
