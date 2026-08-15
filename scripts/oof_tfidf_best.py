"""OOF-вероятности текущей лучшей TF-IDF конфигурации — для ансамбля с энкодером.

Конфигурация берётся из data/processed/tune_v2.csv (лучшая строка на категорию).
Фолды те же, что у энкодера: GroupKFold, seed 42 — иначе ансамблировать нельзя.

  python scripts/oof_tfidf_best.py
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.data import add_folds, build_text, load_train  # noqa: E402
from src.metric import format_score, score  # noqa: E402
from src.model_v2 import QualityModelV2  # noqa: E402

SEED = 42


def main() -> None:
    tune = pd.read_csv("data/processed/tune_v2.csv")
    best = tune.loc[tune.groupby("category").f1_mean.idxmax()]
    use_rules = {r.category: bool(r.variant == "с правилами") for r in best.itertuples()}
    C = {r.category: float(r.C) for r in best.itertuples()}
    print("конфигурация:", {c: (use_rules[c], C[c]) for c in use_rules})

    base = load_train()
    base["text"] = build_text(base)
    df = add_folds(base, grouped=True, seed=SEED).reset_index(drop=True)

    oof = np.zeros(len(df))
    for fold in sorted(df.fold.unique()):
        tr, va = df[df.fold != fold], df[df.fold == fold]
        model = QualityModelV2(use_rules=use_rules, C=C).fit(tr, use_dups=False)
        oof[va.index] = model.predict_proba(va)
        print(f"  фолд {fold} готов", flush=True)

    out = Path("data/processed/oof_tfidf_best_seed42.npy")
    np.save(out, oof)

    from sklearn.metrics import f1_score
    grid = np.linspace(0.02, 0.98, 97)
    preds = np.zeros(len(df), dtype=int)
    for cat, cat_df in df.groupby("category"):
        p, y = oof[cat_df.index], cat_df.label.values
        f = [f1_score(y, (p >= t).astype(int), zero_division=0) for t in grid]
        preds[cat_df.index] = (p >= grid[int(np.argmax(f))]).astype(int)
    print(format_score(score(df.label, preds, df.category)))
    print(f"\nСохранено: {out}")


if __name__ == "__main__":
    main()
