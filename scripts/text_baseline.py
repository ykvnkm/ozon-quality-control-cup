"""Текстовый бейзлайн на CPU: TF-IDF (слова + символьные н-граммы) -> LogReg, по категории.

Нужен как быстрый локальный ориентир: сколько даёт один текст, без VLM.
Заодно печатает тривиальные бейзлайны (константы) — они показывают, сколько
"стоит" каждая категория в каждом варианте метрики.

Запуск:  python scripts/text_baseline.py
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.sparse import hstack
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.data import add_folds, build_text, load_train  # noqa: E402
from src.metric import format_score, score  # noqa: E402


def oof_probs(df: pd.DataFrame) -> np.ndarray:
    """OOF-вероятности класса 1, модель обучается отдельно внутри каждой категории."""
    oof = np.zeros(len(df))
    for cat, cat_df in df.groupby("category"):
        for fold in sorted(df["fold"].unique()):
            tr = cat_df[cat_df.fold != fold]
            va = cat_df[cat_df.fold == fold]

            word = TfidfVectorizer(ngram_range=(1, 2), min_df=3, max_features=200_000, sublinear_tf=True)
            char = TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5), min_df=3,
                                   max_features=300_000, sublinear_tf=True)
            Xtr = hstack([word.fit_transform(tr.text), char.fit_transform(tr.text)]).tocsr()
            Xva = hstack([word.transform(va.text), char.transform(va.text)]).tocsr()

            clf = LogisticRegression(max_iter=2000, C=4.0, class_weight="balanced")
            clf.fit(Xtr, tr.label)
            oof[va.index] = clf.predict_proba(Xva)[:, 1]
        print(f"  [{cat}] OOF готов", flush=True)
    return oof


def tune_thresholds(df: pd.DataFrame, probs: np.ndarray, key: str) -> dict[str, float]:
    """Порог на категорию, максимизирующий вклад этой категории в выбранный вариант метрики."""
    from sklearn.metrics import f1_score

    thr = {}
    grid = np.linspace(0.02, 0.98, 193)
    for cat, cat_df in df.groupby("category"):
        p = probs[cat_df.index]
        y = cat_df.label.values
        if key == "binary_by_cat":
            f = [f1_score(y, (p >= t).astype(int), zero_division=0) for t in grid]
        else:
            f = [f1_score(y, (p >= t).astype(int), average="macro", zero_division=0) for t in grid]
        thr[cat] = float(grid[int(np.argmax(f))])
    return thr


def apply_thresholds(df: pd.DataFrame, probs: np.ndarray, thr: dict[str, float]) -> np.ndarray:
    return np.array([int(p >= thr[c]) for p, c in zip(probs, df.category)])


def main() -> None:
    base = load_train()
    base["text"] = build_text(base)

    for grouped in (False, True):
        tag = "GroupKFold (без утечки дублей)" if grouped else "обычный KFold (дубли текут)"
        print(f"\n{'=' * 70}\n=== TF-IDF + LogReg, {tag} ===", flush=True)
        df = add_folds(base, grouped=grouped).reset_index(drop=True)
        probs = oof_probs(df)
        np.save(f"data/processed/oof_tfidf_{'grouped' if grouped else 'random'}.npy", probs)

        for key in ("binary_by_cat", "macro_by_cat"):
            thr = tune_thresholds(df, probs, key)
            pred = apply_thresholds(df, probs, thr)
            print(f"\n-- пороги под {key}: " +
                  ", ".join(f"{c}={t:.2f}" for c, t in thr.items()))
            print(format_score(score(df.label, pred, df.category)))


if __name__ == "__main__":
    main()
