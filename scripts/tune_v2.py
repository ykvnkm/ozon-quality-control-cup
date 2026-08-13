"""Подбор конфигурации по GroupKFold — единственному ориентиру, подтверждённому лидербордом.

Метрика соревнования усредняет F1 по двум категориям, поэтому категории
оптимизируются независимо: для каждой свой набор признаков, своя регуляризация
и свой порог.

Матрицы признаков считаются один раз на фолд и переиспользуются для всех C —
иначе перебор упирается в токенизацию, а не в обучение.

  python scripts/tune_v2.py
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.sparse import csr_matrix, hstack
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.data import add_folds, build_text, load_train  # noqa: E402
from src.featurizer import TfidfFeaturizer  # noqa: E402
from src.rules import rule_matrix  # noqa: E402

C_GRID = [0.5, 1.0, 2.0, 4.0, 8.0]
SEEDS = [42, 7, 2026]
THR_GRID = np.linspace(0.02, 0.98, 97)


def design(tr: pd.DataFrame, va: pd.DataFrame):
    """(X_train, X_val) в двух вариантах: без правил и с правилами."""
    fz_w = TfidfFeaturizer(analyzer="word").fit(tr["text"].tolist())
    fz_c = TfidfFeaturizer(analyzer="char").fit(tr["name"].tolist())

    def blocks(d):
        return [fz_w.transform(d["text"].tolist()), fz_c.transform(d["name"].tolist())]

    tr_b, va_b = blocks(tr), blocks(va)
    plain = (hstack(tr_b).tocsr(), hstack(va_b).tocsr())
    with_rules = (
        hstack(tr_b + [csr_matrix(rule_matrix(tr["text"].tolist()))]).tocsr(),
        hstack(va_b + [csr_matrix(rule_matrix(va["text"].tolist()))]).tocsr(),
    )
    return {"без правил": plain, "с правилами": with_rules}


def best_threshold(y, p):
    f = [f1_score(y, (p >= t).astype(int), zero_division=0) for t in THR_GRID]
    i = int(np.argmax(f))
    return float(THR_GRID[i]), float(f[i])


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--c-grid", type=float, nargs="+", default=C_GRID)
    ap.add_argument("--variants", nargs="+", default=["без правил", "с правилами"])
    ap.add_argument("--out", default="data/processed/tune_v2.csv")
    args = ap.parse_args()
    c_grid, variants = args.c_grid, args.variants

    base = load_train()
    base["text"] = build_text(base)

    # oof[(cat, seed, variant, C)] -> массив вероятностей по всей категории
    oof: dict[tuple, np.ndarray] = {}

    for seed in SEEDS:
        df = add_folds(base, grouped=True, seed=seed).reset_index(drop=True)
        for cat, cat_df in df.groupby("category"):
            for variant in variants:
                for C in c_grid:
                    oof.setdefault((cat, seed, variant, C), np.zeros(len(cat_df)))

            pos = {idx: i for i, idx in enumerate(cat_df.index)}
            for fold in sorted(df["fold"].unique()):
                tr = cat_df[cat_df.fold != fold]
                va = cat_df[cat_df.fold == fold]
                mats = design(tr, va)
                rows = [pos[i] for i in va.index]
                for variant in variants:
                    Xtr, Xva = mats[variant]
                    for C in c_grid:
                        clf = LogisticRegression(max_iter=3000, C=C, class_weight="balanced")
                        clf.fit(Xtr, tr["label"].values)
                        oof[(cat, seed, variant, C)][rows] = clf.predict_proba(Xva)[:, 1]
            print(f"  seed={seed} [{cat}] готово", flush=True)

    # --- сводка: для каждой категории усредняем F1 по сидам ---
    rows = []
    df0 = add_folds(base, grouped=True, seed=SEEDS[0]).reset_index(drop=True)
    for cat, cat_df in df0.groupby("category"):
        y = cat_df["label"].values
        for variant in variants:
            for C in c_grid:
                f1s, thrs = [], []
                for seed in SEEDS:
                    # порядок строк внутри категории одинаков: groupby сохраняет исходный порядок
                    t, f = best_threshold(y, oof[(cat, seed, variant, C)])
                    thrs.append(t)
                    f1s.append(f)
                rows.append({"category": cat, "variant": variant, "C": C,
                             "f1_mean": np.mean(f1s), "f1_std": np.std(f1s),
                             "thr_mean": np.mean(thrs), "thr_std": np.std(thrs)})

    res = pd.DataFrame(rows)
    pd.set_option("display.width", 200)
    for cat in res.category.unique():
        sub = res[res.category == cat].sort_values("f1_mean", ascending=False)
        print(f"\n=== {cat} (binary F1, GroupKFold, среднее по {len(SEEDS)} сидам) ===")
        print(sub.to_string(index=False, float_format=lambda v: f"{v:.4f}"))

    best = res.loc[res.groupby("category").f1_mean.idxmax()]
    print("\n=== Лучшее на категорию ===")
    print(best.to_string(index=False, float_format=lambda v: f"{v:.4f}"))
    print(f"\nbinary_by_cat = {best.f1_mean.mean():.4f}")

    Path("data/processed").mkdir(parents=True, exist_ok=True)
    res.to_csv(args.out, index=False)
    print(f"Сводка: {args.out}")


if __name__ == "__main__":
    main()
