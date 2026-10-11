"""Абляция признаков легковоспламеняющихся под строгой группировкой.

Главный вопрос. По E15 базовый TF-IDF под строгой группировкой теряет 0.226 —
почти весь его вклад был запоминанием брендов и товарных семейств. На закрытом
тесте семейства незнакомые, значит там он работает ещё хуже, а вес в модели
подобран так, будто работает. Вариант «без TF-IDF вообще» ни разу не проверялся.

Если связка «скор LLM + сжатый вектор» под строгой валидацией сопоставима с
полной, то на лидерборде она должна быть заметно лучше: у неё нет компонента,
который переносится хуже всего.

Протокол ровно как в scripts/train_v4.py: кластеры по названию (порог 0.7),
StratifiedGroupKFold на 5 фолдов, 5 сидов, порог по квантилям верхнего хвоста.
PCA обучается только на train-фолде.

  python scripts/ablate_flam.py
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
from scipy.sparse import csr_matrix, hstack
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, f1_score, roc_auc_score
from sklearn.model_selection import StratifiedGroupKFold

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.data import build_text, load_train  # noqa: E402
from src.featurizer import TfidfFeaturizer  # noqa: E402
from src.rules import rule_matrix  # noqa: E402

FLAM = "Легковоспламеняющиеся"
SEEDS = [42, 7, 2026, 11, 777]
Q = np.concatenate([np.linspace(0.80, 0.985, 300), np.linspace(0.9851, 0.9995, 200)])


def strict_groups(names, thr=0.7):
    """Тот же кластеринг, что в train_v4.py — иначе цифры несравнимы."""
    from scipy.sparse.csgraph import connected_components
    from sklearn.feature_extraction.text import TfidfVectorizer
    v = TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5), min_df=2, sublinear_tf=True)
    X = v.fit_transform([str(n).lower() for n in names])
    S = (X @ X.T).tocsr()
    S.data = (S.data >= thr).astype(np.int8)
    S.eliminate_zeros()
    return connected_components(S, directed=False)[1]


def best_thr(y, s):
    cands = np.unique(np.quantile(s, Q))
    f = [f1_score(y, (s >= t).astype(int), zero_division=0) for t in cands]
    i = int(np.argmax(f))
    return float(cands[i]), float(f[i])


def pca_block(E_tr, E_va, dim, scale):
    """Стандартизация + PCA, обученные строго на train-фолде."""
    from sklearn.decomposition import PCA
    mean, std = E_tr.mean(0), E_tr.std(0)
    std[std < 1e-8] = 1.0
    p = PCA(n_components=dim, random_state=0).fit((E_tr - mean) / std)
    tr = p.transform((E_tr - mean) / std) * scale
    va = p.transform((E_va - mean) / std) * scale
    return tr, va


def design(spec, tr_df, va_df, llm_tr, llm_va, E_tr, E_va):
    """Собрать (X_train, X_val) по описанию варианта."""
    blocks_tr, blocks_va = [], []

    if spec["tfidf"]:
        fw, fc = TfidfFeaturizer(analyzer="word"), TfidfFeaturizer(analyzer="char")
        blocks_tr += [fw.fit_transform(tr_df.text.tolist()), fc.fit_transform(tr_df.name.tolist())]
        blocks_va += [fw.transform(va_df.text.tolist()), fc.transform(va_df.name.tolist())]

    if spec["rules"]:
        blocks_tr.append(csr_matrix(rule_matrix(tr_df.text.tolist())))
        blocks_va.append(csr_matrix(rule_matrix(va_df.text.tolist())))

    dense_tr, dense_va = [], []
    if spec["llm"]:
        for v, out in ((llm_tr, dense_tr), (llm_va, dense_va)):
            c = np.asarray(v, dtype=np.float64).reshape(-1, 1)
            out.append(np.hstack([c, (c > 0.5).astype(np.float64)]))
    if spec["emb"]:
        a, b = pca_block(E_tr, E_va, spec["emb"], spec["emb_scale"])
        dense_tr.append(a)
        dense_va.append(b)
    if dense_tr:
        blocks_tr.append(csr_matrix(np.hstack(dense_tr)))
        blocks_va.append(csr_matrix(np.hstack(dense_va)))

    return hstack(blocks_tr).tocsr(), hstack(blocks_va).tocsr()


def run(spec, flam, groups, E, C):
    f1s, aucs, aps, thrs = [], [], [], []
    y = flam.label.values
    for seed in SEEDS:
        sk = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=seed)
        folds = np.full(len(flam), -1)
        for i, (_, va) in enumerate(sk.split(flam, y, groups=groups)):
            folds[va] = i
        oof = np.zeros(len(flam))
        for fold in range(5):
            tr, va = folds != fold, folds == fold
            Xtr, Xva = design(spec, flam[tr], flam[va],
                              flam.llm.values[tr], flam.llm.values[va], E[tr], E[va])
            m = LogisticRegression(max_iter=4000, C=C, class_weight="balanced")
            m.fit(Xtr, y[tr])
            oof[va] = m.predict_proba(Xva)[:, 1]
        t, f = best_thr(y, oof)
        f1s.append(f); thrs.append(t)
        aucs.append(roc_auc_score(y, oof)); aps.append(average_precision_score(y, oof))
    return (np.mean(f1s), np.std(f1s), np.mean(aucs), np.mean(aps), np.mean(thrs))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--C", type=float, default=4.0)
    args = ap.parse_args()

    E = np.load("data/processed/emb_flam.npy")
    d = np.load("data/processed/llm_flam_few_all_5502.npz", allow_pickle=True)
    llm_by_id = dict(zip(d["id"].tolist(), d["score"].tolist()))

    df = load_train()
    df["text"] = build_text(df)
    df = df.sort_values("id").reset_index(drop=True)
    df["llm"] = df["id"].map(llm_by_id)
    flam = df[df.category == FLAM].reset_index(drop=True)
    if len(flam) != len(E):
        raise SystemExit(f"векторов {len(E)}, товаров {len(flam)}")

    groups = strict_groups(flam["name"].values)
    print(f"строгих групп: {len(set(groups))}, позитивов {flam.label.sum()}\n")

    variants = {
        "v4: TF-IDF + LLM + вектор16":  dict(tfidf=True,  rules=False, llm=True,  emb=16, emb_scale=0.1),
        "без вектора (v3)":              dict(tfidf=True,  rules=False, llm=True,  emb=0,  emb_scale=0.1),
        "без TF-IDF: LLM + вектор16":    dict(tfidf=False, rules=False, llm=True,  emb=16, emb_scale=1.0),
        "без TF-IDF: + правила":         dict(tfidf=False, rules=True,  llm=True,  emb=16, emb_scale=1.0),
        "без TF-IDF: вектор64":          dict(tfidf=False, rules=True,  llm=True,  emb=64, emb_scale=1.0),
        "только LLM + правила":          dict(tfidf=False, rules=True,  llm=True,  emb=0,  emb_scale=1.0),
        "только TF-IDF":                 dict(tfidf=True,  rules=False, llm=False, emb=0,  emb_scale=0.1),
    }

    print(f"{'вариант':<32s} {'F1':>16s} {'AUC':>7s} {'PR-AUC':>7s}")
    for name, spec in variants.items():
        f1, sd, auc, apr, thr = run(spec, flam, groups, E, args.C)
        print(f"{name:<32s} {f1:.4f} ± {sd:.4f}  {auc:.4f}  {apr:.4f}", flush=True)


if __name__ == "__main__":
    main()
