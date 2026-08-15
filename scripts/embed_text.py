"""Эмбеддинги текста карточки энкодером — forward-only, без дообучения.

Почему так, а не fine-tuning: дообучение 278M-модели с AdamW требует ~5 ГБ под
параметры, градиенты и моменты, и на 16 ГБ Mac уходит в своп (проверено —
9.3 ГБ свопа, 46% CPU в системе, скорость падает на порядок). Прямой проход
модели стоит 1.1 ГБ и считается за минуты, а логрег поверх эмбеддингов обучается
за секунды и позволяет честно померить, есть ли в семантике сигнал сверх TF-IDF.

Если сигнал есть — тогда уже имеет смысл вкладываться в дообучение (на Colab).

  python scripts/embed_text.py --model models/multilingual-e5-base
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.data import build_text, load_train  # noqa: E402


def pick_device() -> str:
    if torch.cuda.is_available():
        return "cuda"
    if torch.backends.mps.is_available():
        return "mps"
    return "cpu"


def mean_pool(hidden: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    m = mask.unsqueeze(-1).expand(hidden.size()).float()
    return (hidden * m).sum(1) / m.sum(1).clamp(min=1e-9)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="models/multilingual-e5-base")
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--max-len", type=int, default=256)
    ap.add_argument("--out", default="data/processed/txt_emb_e5.npy")
    args = ap.parse_args()

    from transformers import AutoModel, AutoTokenizer

    device = pick_device()
    tok = AutoTokenizer.from_pretrained(args.model)
    model = AutoModel.from_pretrained(args.model).to(device).eval()
    print(f"устройство: {device}, модель: {args.model}", flush=True)

    df = load_train()
    # e5 ожидает префикс "passage: " для индексируемых текстов
    texts = ("passage: " + build_text(df)).tolist()

    out = []
    t0 = time.time()
    with torch.no_grad():
        for i in range(0, len(texts), args.batch):
            enc = tok(texts[i:i + args.batch], truncation=True, max_length=args.max_len,
                      padding=True, return_tensors="pt").to(device)
            hidden = model(**enc).last_hidden_state
            emb = torch.nn.functional.normalize(mean_pool(hidden, enc["attention_mask"]), dim=-1)
            out.append(emb.float().cpu().numpy())
            if i % (args.batch * 50) == 0:
                done = i + args.batch
                speed = done / max(time.time() - t0, 1e-9)
                print(f"  {done}/{len(texts)}, {speed:.0f} шт/с, "
                      f"осталось ~{(len(texts) - done) / max(speed, 1e-9) / 60:.1f} мин", flush=True)

    emb = np.concatenate(out).astype(np.float32)
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    np.save(args.out, emb)
    print(f"\nготово за {(time.time() - t0) / 60:.1f} мин, форма {emb.shape}")
    print(f"сохранено: {args.out}")


if __name__ == "__main__":
    main()
