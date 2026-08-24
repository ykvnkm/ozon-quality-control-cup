"""OOF-вероятности лучшей конфигурации v2 — база для сравнения и подмешивания.

Конфигурация зафиксирована по итогам E5 (docs/EXPERIMENTS.md): БАД — с
признаками по правилам и C=8, легковоспламеняющиеся — без них и C=64.
Считаем на тех же трёх сидах GroupKFold, что и в подборе, чтобы любые
последующие сравнения шли на идентичных фолдах.

  python scripts/oof_v2.py
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.sparse import csr_matrix, hstack
from sklearn.linear_model import LogisticRegression

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.data import add_folds, build_text, load_train  # noqa: E402
from src.featurizer import TfidfFeaturizer  # noqa: E402
from src.rules import rule_matrix  # noqa: E402

SEEDS = [42, 7, 2026]
BEST = {
    "БАД": {"use_rules": True, "C": 8.0},
    "Легковоспламеняющиеся": {"use_rules": False, "C": 64.0},
}
OUT = Path("data/processed/oof_v2.npz")


def design(tr: pd.DataFrame, va: pd.DataFrame, use_rules: bool):
    fz_w = TfidfFeaturizer(analyzer="word").fit(tr["text"].tolist())
    fz_c = TfidfFeaturizer(analyzer="char").fit(tr["name"].tolist())

    def blocks(d):
        b = [fz_w.transform(d["text"].tolist()), fz_c.transform(d["name"].tolist())]
        if use_rules:
            b.append(csr_matrix(rule_matrix(d["text"].tolist())))
        return hstack(b).tocsr()

    return blocks(tr), blocks(va)


def main() -> None:
    base = load_train()
    base["text"] = build_text(base)
    base = base.sort_values("id").reset_index(drop=True)

    out = {"id": base["id"].values, "label": base["label"].values,
           "category": base["category"].values.astype(str)}

    for seed in SEEDS:
        df = add_folds(base, grouped=True, seed=seed)
        oof = np.zeros(len(df))
        folds = np.full(len(df), -1)
        for cat, cat_df in df.groupby("category"):
            cfg = BEST[cat]
            for fold in sorted(df["fold"].unique()):
                tr = cat_df[cat_df.fold != fold]
                va = cat_df[cat_df.fold == fold]
                Xtr, Xva = design(tr, va, cfg["use_rules"])
                clf = LogisticRegression(max_iter=3000, C=cfg["C"], class_weight="balanced")
                clf.fit(Xtr, tr["label"].values)
                oof[va.index] = clf.predict_proba(Xva)[:, 1]
            print(f"  seed={seed} [{cat}] готово", flush=True)
        folds = df["fold"].values
        out[f"oof_{seed}"] = oof
        out[f"fold_{seed}"] = folds

    OUT.parent.mkdir(parents=True, exist_ok=True)
    np.savez(OUT, **out)
    print(f"Сохранено: {OUT}")


if __name__ == "__main__":
    main()
