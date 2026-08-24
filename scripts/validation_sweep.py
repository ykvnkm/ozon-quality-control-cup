"""Подбор схемы валидации по трём известным точкам лидерборда.

Проблема (E8): CV↔LB расходится и разрыв растёт (−0.032 → −0.068 → −0.095).
Значит группировка фолдов слишком мягкая. Но «сделать строже» — не ответ:
строгость надо выбрать так, чтобы CV воспроизводил уже наблюдённые LB.

Считаем F1 по легковоспламеняющимся при разной силе склейки товарных семейств
(связные компоненты по сходству названий) и сравниваем с оценкой из LB:
    F1(легковоспл.) ≈ 2 × LB − F1(БАД),  БАД переносится с σ=0.007.

  python scripts/validation_sweep.py
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
from scipy.sparse import csr_matrix, hstack
from scipy.sparse.csgraph import connected_components
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score
from sklearn.model_selection import StratifiedGroupKFold

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.data import add_dup_groups, build_text, load_train  # noqa: E402
from src.featurizer import TfidfFeaturizer  # noqa: E402

SEEDS = [42, 7, 2026]
THRESHOLDS = [0.4, 0.5, 0.6, 0.7, 0.8]
Q = np.concatenate([np.linspace(0.80, 0.985, 300), np.linspace(0.9851, 0.9995, 200)])
LLM_NPZ = "data/processed/llm_flam_few_all_5502.npz"
BAD_F1 = 0.9288          # переносится почти без потерь, см. §9 FINDINGS.md
LB = {"v1": 0.7245, "v2": 0.7233, "v3": 0.7392}


def thr_best(y, s):
    c = np.unique(np.quantile(s, Q))
    v = [f1_score(y, (s >= t).astype(int), zero_division=0) for t in c]
    return float(c[int(np.argmax(v))])


def cv_f1(f, y, groups, use_llm, C=4.0):
    f1s = []
    for seed in SEEDS:
        sk = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=seed)
        folds = np.full(len(f), -1)
        for i, (_, va) in enumerate(sk.split(f, y, groups=groups)):
            folds[va] = i
        oof = np.zeros(len(f))
        for fold in range(5):
            tr, va = folds != fold, folds == fold
            fw = TfidfFeaturizer(analyzer="word").fit(f.text[tr].tolist())
            fc = TfidfFeaturizer(analyzer="char").fit(f.name[tr].tolist())

            def blk(m):
                b = [fw.transform(f.text[m].tolist()), fc.transform(f.name[m].tolist())]
                if use_llm:
                    v = f.llm.values[m].reshape(-1, 1)
                    b.append(csr_matrix(np.hstack([v, (v > 0.5).astype(float)])))
                return hstack(b).tocsr()

            m = LogisticRegression(max_iter=3000, C=C, class_weight="balanced")
            m.fit(blk(tr), y[tr])
            oof[va] = m.predict_proba(blk(va))[:, 1]
        pred = np.zeros(len(f), dtype=int)
        for fold in range(5):
            va = folds == fold
            pred[va] = (oof[va] >= thr_best(y[~va], oof[~va])).astype(int)
        f1s.append(f1_score(y, pred, zero_division=0))
    return float(np.mean(f1s)), float(np.std(f1s))


def main() -> None:
    d = np.load(LLM_NPZ, allow_pickle=True)
    llm_by_id = dict(zip(d["id"].tolist(), d["score"].tolist()))

    df = add_dup_groups(load_train())
    df["text"] = build_text(df)
    f = df[df.category == "Легковоспламеняющиеся"].sort_values("id").reset_index(drop=True)
    f["llm"] = f["id"].map(llm_by_id)
    y = f.label.values

    print("Оценка F1 по легковоспламеняющимся из лидерборда "
          f"(= 2×LB − {BAD_F1:.3f}):")
    for k, v in LB.items():
        print(f"  {k}: LB {v:.4f} -> {2 * v - BAD_F1:.3f}")

    v = TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5), min_df=2, sublinear_tf=True)
    X = v.fit_transform(f.name.str.lower())
    S = (X @ X.T).tocsr()

    schemes = [("dup_group (текущая)", f.dup_group.values)]
    for thr in THRESHOLDS:
        M = S.copy()
        M.data = (M.data >= thr).astype(np.int8)
        M.eliminate_zeros()
        _, lab = connected_components(M, directed=False)
        schemes.append((f"кластеры, порог {thr}", lab))

    print(f"\n{'схема':<24s} {'групп':>6s}   {'без LLM':>16s}   {'с LLM':>16s}")
    for name, groups in schemes:
        a, sa = cv_f1(f, y, groups, use_llm=False)
        b, sb = cv_f1(f, y, groups, use_llm=True)
        print(f"{name:<24s} {len(set(groups)):>6d}   {a:.4f} ± {sa:.4f}   {b:.4f} ± {sb:.4f}",
              flush=True)


if __name__ == "__main__":
    main()
