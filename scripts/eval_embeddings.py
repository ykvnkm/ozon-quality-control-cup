"""Оценка эмбеддингов поверх TF-IDF: отдельно, в ансамбле и как доп. признаки.

Отвечает на один вопрос: есть ли в семантических эмбеддингах сигнал, которого
нет в мешке н-грамм. Если нет — вкладываться в дообучение энкодера смысла нет.

  python scripts/eval_embeddings.py --emb data/processed/txt_emb_e5.npy
  python scripts/eval_embeddings.py --emb data/processed/img_emb_clip.npy --tag картинки
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
from scipy.sparse import csr_matrix, hstack
from scipy.stats import rankdata, spearmanr
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.data import add_folds, build_text, load_train  # noqa: E402
from src.featurizer import TfidfFeaturizer  # noqa: E402
from src.rules import rule_matrix  # noqa: E402

SEED = 42
THR = np.linspace(0.02, 0.98, 97)


def best_f1(y, p) -> float:
    return max(f1_score(y, (p >= t).astype(int), zero_division=0) for t in THR)


def oof_for(cat_df, build, C):
    """OOF для произвольного построителя матрицы признаков."""
    oof = np.zeros(len(cat_df))
    pos = {idx: i for i, idx in enumerate(cat_df.index)}
    for fold in sorted(cat_df.fold.unique()):
        tr, va = cat_df[cat_df.fold != fold], cat_df[cat_df.fold == fold]
        Xtr, Xva = build(tr, va)
        clf = LogisticRegression(max_iter=3000, C=C, class_weight="balanced")
        clf.fit(Xtr, tr.label.values)
        oof[[pos[i] for i in va.index]] = clf.predict_proba(Xva)[:, 1]
    return oof


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--emb", required=True)
    ap.add_argument("--tag", default="эмбеддинги")
    args = ap.parse_args()

    base = load_train()
    base["text"] = build_text(base)
    df = add_folds(base, grouped=True, seed=SEED).reset_index(drop=True)
    E = np.load(args.emb)
    print(f"{args.tag}: форма {E.shape}\n")

    # Конфигурация TF-IDF — та же, что в v2
    cfg = {"БАД": (True, 8.0), "Легковоспламеняющиеся": (False, 64.0)}

    for cat, cat_df in df.groupby("category"):
        use_rules, C = cfg[cat]
        y = cat_df.label.values
        idx = cat_df.index.to_numpy()

        def build_tfidf(tr, va, use_rules=use_rules):
            fw, fc = TfidfFeaturizer(analyzer="word"), TfidfFeaturizer(analyzer="char")
            btr = [fw.fit_transform(tr.text.tolist()), fc.fit_transform(tr.name.tolist())]
            bva = [fw.transform(va.text.tolist()), fc.transform(va.name.tolist())]
            if use_rules:
                btr.append(csr_matrix(rule_matrix(tr.text.tolist())))
                bva.append(csr_matrix(rule_matrix(va.text.tolist())))
            return hstack(btr).tocsr(), hstack(bva).tocsr()

        def build_emb(tr, va):
            return E[tr.index.to_numpy()], E[va.index.to_numpy()]

        def build_both(tr, va, use_rules=use_rules):
            Xtr, Xva = build_tfidf(tr, va, use_rules)
            return (hstack([Xtr, csr_matrix(E[tr.index.to_numpy()])]).tocsr(),
                    hstack([Xva, csr_matrix(E[va.index.to_numpy()])]).tocsr())

        p_tfidf = oof_for(cat_df, build_tfidf, C)
        p_emb = oof_for(cat_df, build_emb, 4.0)
        p_both = oof_for(cat_df, build_both, C)

        print(f"=== {cat} ===")
        print(f"  TF-IDF                        {best_f1(y, p_tfidf):.4f}")
        print(f"  только {args.tag:<22s} {best_f1(y, p_emb):.4f}")
        print(f"  склейка признаков             {best_f1(y, p_both):.4f}")

        rt, re = rankdata(p_tfidf) / len(y), rankdata(p_emb) / len(y)
        blends = {w: best_f1(y, w * rt + (1 - w) * re) for w in (0.3, 0.5, 0.7)}
        print("  ансамбль по рангам: " + ", ".join(f"w={w}: {v:.4f}" for w, v in blends.items()))
        print(f"  корреляция Спирмена: {spearmanr(p_tfidf, p_emb).statistic:.3f}\n")


if __name__ == "__main__":
    main()
