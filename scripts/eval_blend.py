"""Итоговая оценка «TF-IDF + LLM» на легковоспламеняющихся.

Вес смеси и порог — тоже подбираемые параметры, поэтому подбираются **вложенно**:
на остальных фолдах, применяются к отложенному. Скор LLM от фолдов не зависит
(модель ничего не обучает), поэтому утечки через него нет.

Важно про сетку порогов: позитивов 3.6%, поэтому равномерная сетка бесполезна —
шаг в 1/200 по рангу это ~28 товаров, крупнее всего интересного диапазона.
Пороги берём как квантили верхнего хвоста.

  python scripts/eval_blend.py data/processed/llm_flam_few_all_5502.npz
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
from scipy.stats import rankdata
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, f1_score, roc_auc_score

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

SEEDS = [42, 7, 2026]
WEIGHTS = np.round(np.arange(0.0, 1.001, 0.05), 2)
QUANTILES = np.concatenate([np.linspace(0.80, 0.985, 300), np.linspace(0.9851, 0.9995, 200)])
CAT = "Легковоспламеняющиеся"


def ranks(x):
    return rankdata(x) / len(x)


def best_threshold(y, s):
    """Порог по квантилям верхнего хвоста — там, где живут 3.6% позитивов."""
    cands = np.unique(np.quantile(s, QUANTILES))
    f = [f1_score(y, (s >= t).astype(int), zero_division=0) for t in cands]
    i = int(np.argmax(f))
    return float(cands[i]), float(f[i])


def nested(y, folds, score_of_w, weights):
    """Предсказания, где (вес, порог) выбраны вне отложенного фолда."""
    pred = np.zeros(len(y), dtype=int)
    picks = []
    for fold in sorted(set(folds)):
        va = folds == fold
        tr = ~va
        best = (-1.0, 0.0, 0.5)
        for w in weights:
            s = score_of_w(w)
            thr, f = best_threshold(y[tr], s[tr])
            if f > best[0]:
                best = (f, w, thr)
        _, w, thr = best
        pred[va] = (score_of_w(w)[va] >= thr).astype(int)
        picks.append((w, thr))
    return f1_score(y, pred, zero_division=0), picks


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("llm_npz")
    ap.add_argument("--oof", default="data/processed/oof_v2.npz")
    args = ap.parse_args()

    d = np.load(args.llm_npz, allow_pickle=True)
    o = np.load(args.oof, allow_pickle=True)
    pos = {int(i): k for k, i in enumerate(o["id"])}
    rows = np.array([pos[int(i)] for i in d["id"]])
    y = d["label"].astype(int)
    llm = d["score"]
    assert (o["label"][rows] == y).all(), "метки не совпали при сопоставлении id"

    print(f"Товаров {len(y)}, позитивов {int(y.sum())} ({y.mean():.1%})\n")
    print("=== Ранжирование (от порога не зависит) ===")
    tfidf_avg = np.mean([o[f"oof_{s}"][rows] for s in SEEDS], axis=0)
    for name, p in [("TF-IDF v2", tfidf_avg), ("LLM few-shot", llm)]:
        print(f"  {name:<16s} AUC={roc_auc_score(y, p):.4f}  "
              f"PR-AUC={average_precision_score(y, p):.4f}")

    print("\n=== binary F1 (вес и порог подобраны вне отложенного фолда) ===")
    res: dict[str, list] = {}
    for s in SEEDS:
        folds = o[f"fold_{s}"][rows]
        tf_r, lm_r = ranks(o[f"oof_{s}"][rows]), ranks(llm)

        res.setdefault("TF-IDF v2", []).append(
            nested(y, folds, lambda w: o[f"oof_{s}"][rows], [0.0]))
        res.setdefault("LLM", []).append(
            nested(y, folds, lambda w: llm, [0.0]))
        res.setdefault("смесь рангов", []).append(
            nested(y, folds, lambda w: (1 - w) * tf_r + w * lm_r, WEIGHTS))

        # стекинг: логрег на двух признаках, обучается внутри фолда
        stack = np.zeros(len(y))
        X = np.column_stack([o[f"oof_{s}"][rows], llm])
        for fold in sorted(set(folds)):
            va = folds == fold
            m = LogisticRegression(max_iter=1000, class_weight="balanced")
            m.fit(X[~va], y[~va])
            stack[va] = m.predict_proba(X[va])[:, 1]
        res.setdefault("стекинг", []).append(nested(y, folds, lambda w: stack, [0.0]))

    for name, vals in res.items():
        f1s = [v[0] for v in vals]
        line = f"  {name:<14s} F1 = {np.mean(f1s):.4f} ± {np.std(f1s):.4f}"
        if name == "смесь рангов":
            ws = [w for v in vals for w, _ in v[1]]
            line += f"   вес LLM {np.mean(ws):.2f} ± {np.std(ws):.2f}"
        print(line)

    base = np.mean([v[0] for v in res["TF-IDF v2"]])
    print()
    for name in ("смесь рангов", "стекинг", "LLM"):
        v = np.mean([x[0] for x in res[name]])
        print(f"  {name:<14s} к TF-IDF: {v - base:+.4f}   "
              f"binary_by_cat = {(0.9287 + v) / 2:.4f}")
    print(f"  {'TF-IDF v2':<14s} база:     {base:.4f}   "
          f"binary_by_cat = {(0.9287 + base) / 2:.4f}")


if __name__ == "__main__":
    main()
