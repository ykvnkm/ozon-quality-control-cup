"""Дообучение русского энкодера на тексте карточки, GroupKFold, MPS/CPU/CUDA.

Мотив: TF-IDF не различает композицию и отрицание, а правила для
легковоспламеняющихся держатся именно на них — «горелка с баллоном» против
«горелки без баллона», «в комплекте спички» против «спичечница без спичек».
Мешок н-грамм такое видеть не может в принципе.

  python scripts/train_encoder.py --model cointegrated/rubert-tiny2 --epochs 3
  python scripts/train_encoder.py --model ai-forever/ruBert-base --epochs 2 --batch 16

Сохраняет OOF-вероятности в data/processed/oof_<тег>.npy, чтобы потом
ансамблировать с TF-IDF без повторного обучения.
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader, Dataset

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.data import add_folds, build_text, load_train  # noqa: E402
from src.metric import format_score, score  # noqa: E402


def pick_device() -> str:
    if torch.cuda.is_available():
        return "cuda"
    if torch.backends.mps.is_available():
        return "mps"
    return "cpu"


class Cards(Dataset):
    def __init__(self, texts, labels, tok, max_len):
        self.texts, self.labels, self.tok, self.max_len = texts, labels, tok, max_len

    def __len__(self):
        return len(self.texts)

    def __getitem__(self, i):
        enc = self.tok(self.texts[i], truncation=True, max_length=self.max_len,
                       padding="max_length", return_tensors="pt")
        item = {k: v.squeeze(0) for k, v in enc.items()}
        item["labels"] = torch.tensor(int(self.labels[i]))
        return item


def run_fold(model_name, tr, va, device, epochs, batch, lr, max_len) -> np.ndarray:
    from transformers import AutoModelForSequenceClassification, AutoTokenizer

    tok = AutoTokenizer.from_pretrained(model_name)
    model = AutoModelForSequenceClassification.from_pretrained(model_name, num_labels=2).to(device)

    # Веса классов считаются по тем данным, на которых учится эта модель.
    # При совместном обучении на обеих категориях это бесполезно: глобально классы
    # почти сбалансированы, и позитивы легковоспламеняющихся (3.6% внутри своей
    # категории) не получают перевеса — модель их игнорирует. Отсюда --per-category.
    counts = np.bincount(tr["label"].values, minlength=2)
    weight = torch.tensor((counts.sum() / (2 * np.maximum(counts, 1))), dtype=torch.float32, device=device)
    loss_fn = torch.nn.CrossEntropyLoss(weight=weight)

    dl_tr = DataLoader(Cards(tr["text"].tolist(), tr["label"].values, tok, max_len),
                       batch_size=batch, shuffle=True)
    dl_va = DataLoader(Cards(va["text"].tolist(), va["label"].values, tok, max_len),
                       batch_size=batch * 2)

    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.01)
    total = epochs * len(dl_tr)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=lr, total_steps=total, pct_start=0.1)

    model.train()
    for ep in range(epochs):
        for step, b in enumerate(dl_tr):
            labels = b.pop("labels").to(device)
            b = {k: v.to(device) for k, v in b.items()}
            logits = model(**b).logits
            loss = loss_fn(logits, labels)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            sched.step()
            opt.zero_grad()
            if step % 100 == 0:
                print(f"      эпоха {ep + 1}/{epochs} шаг {step}/{len(dl_tr)} loss={loss.item():.4f}", flush=True)

    model.eval()
    probs = []
    with torch.no_grad():
        for b in dl_va:
            b.pop("labels")
            b = {k: v.to(device) for k, v in b.items()}
            probs.append(torch.softmax(model(**b).logits, dim=-1)[:, 1].float().cpu().numpy())
    del model
    if device == "mps":
        torch.mps.empty_cache()
    return np.concatenate(probs)


def tune_score(df, probs):
    from sklearn.metrics import f1_score

    grid = np.linspace(0.02, 0.98, 97)
    thr, preds = {}, np.zeros(len(df), dtype=int)
    for cat, cat_df in df.groupby("category"):
        p, y = probs[cat_df.index], cat_df.label.values
        f = [f1_score(y, (p >= t).astype(int), zero_division=0) for t in grid]
        thr[cat] = float(grid[int(np.argmax(f))])
        preds[cat_df.index] = (p >= thr[cat]).astype(int)
    return thr, score(df.label, preds, df.category)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="cointegrated/rubert-tiny2")
    ap.add_argument("--epochs", type=int, default=3)
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--lr", type=float, default=3e-5)
    ap.add_argument("--max-len", type=int, default=256)
    ap.add_argument("--folds", type=int, default=5, help="сколько фолдов реально обучать")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--per-category", action="store_true",
                    help="отдельная модель на категорию (обязательно для редкого класса)")
    ap.add_argument("--only", default=None, help="обучать только эту категорию")
    args = ap.parse_args()

    device = pick_device()
    tag = args.model.split("/")[-1]
    print(f"=== {args.model} | устройство {device} | {args.epochs} эпох, batch {args.batch}, "
          f"max_len {args.max_len} ===", flush=True)

    base = load_train()
    base["text"] = build_text(base)
    df = add_folds(base, grouped=True, seed=args.seed).reset_index(drop=True)

    cats = [args.only] if args.only else (
        sorted(df.category.unique()) if args.per_category else [None]
    )

    oof = np.full(len(df), np.nan)
    for cat in cats:
        pool = df if cat is None else df[df.category == cat]
        if cat is not None:
            pos = pool.label.mean()
            print(f"\n--- категория {cat}: {len(pool)} строк, позитивов {pos:.1%} ---", flush=True)
        for fold in range(args.folds):
            t0 = time.time()
            tr = pool[pool.fold != fold]
            va = pool[pool.fold == fold]
            print(f"  фолд {fold}: train {len(tr)}, val {len(va)}", flush=True)
            oof[va.index] = run_fold(args.model, tr, va, device, args.epochs,
                                     args.batch, args.lr, args.max_len)
            print(f"  фолд {fold} готов за {(time.time() - t0) / 60:.1f} мин", flush=True)

    done = ~np.isnan(oof)
    sub = df[done].reset_index(drop=True)
    probs = oof[done]
    thr, s = tune_score(sub, probs)
    print(f"\n=== {tag}: OOF по {done.sum()} строкам ({args.folds} фолдов) ===")
    print("  пороги: " + ", ".join(f"{c}={t:.2f}" for c, t in thr.items()))
    print(format_score(s))

    suffix = "_percat" if args.per_category or args.only else ""
    out = Path("data/processed") / f"oof_{tag}{suffix}_seed{args.seed}.npy"
    np.save(out, oof)
    print(f"\nOOF сохранён: {out}")


if __name__ == "__main__":
    main()
