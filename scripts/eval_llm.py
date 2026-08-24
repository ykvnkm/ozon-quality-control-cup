"""Сравнение LLM-скора с TF-IDF v2 и их смеси на одних и тех же товарах.

Порог подбирается по тем же данным, на которых меряется F1, — значит цифра
оптимистична и годится только для сравнения вариантов между собой, не как
прогноз лидерборда. AUC от порога не зависит, поэтому решение о том, есть ли
в LLM сигнал сверх TF-IDF, принимаем по нему.

  python scripts/eval_llm.py data/processed/llm_flam_1000.npz
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
from scipy.stats import rankdata
from sklearn.metrics import average_precision_score, f1_score, roc_auc_score

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

THR = np.linspace(0.01, 0.99, 197)
SEEDS = [42, 7, 2026]


def best_f1(y, p):
    f = [f1_score(y, (p >= t).astype(int), zero_division=0) for t in THR]
    i = int(np.argmax(f))
    return float(f[i]), float(THR[i])


def report(name, y, p):
    f1, thr = best_f1(y, p)
    print(f"  {name:<28s} AUC={roc_auc_score(y, p):.4f}  PR-AUC={average_precision_score(y, p):.4f}"
          f"  F1*={f1:.4f} (порог {thr:.2f})")
    return f1


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("llm_npz")
    ap.add_argument("--oof", default="data/processed/oof_v2.npz")
    args = ap.parse_args()

    d = np.load(args.llm_npz, allow_pickle=True)
    ids, y, s, mass = d["id"], d["label"], d["score"], d["mass"]

    o = np.load(args.oof, allow_pickle=True)
    pos = {int(i): k for k, i in enumerate(o["id"])}
    rows = np.array([pos[int(i)] for i in ids])
    tfidf = np.mean([o[f"oof_{sd}"][rows] for sd in SEEDS], axis=0)

    print(f"Товаров {len(ids)}, позитивов {int(y.sum())} ({y.mean():.1%})")
    print(f"Масса да/нет: медиана {np.median(mass):.3f}, минимум {mass.min():.3f}")
    print(f"Скор LLM: медиана {np.median(s):.3f}, доля >0.5 = {(s > 0.5).mean():.1%}\n")

    print("=== По отдельности ===")
    report("TF-IDF v2 (OOF)", y, tfidf)
    report("LLM с правилами", y, s)

    print("\n=== Смесь ===")
    rt, rl = rankdata(tfidf) / len(tfidf), rankdata(s) / len(s)
    for w in (0.2, 0.3, 0.4, 0.5, 0.6, 0.7):
        report(f"ранги, вес LLM {w:.1f}", y, (1 - w) * rt + w * rl)

    print("\n=== Где LLM расходится с разметкой ===")
    thr_l = best_f1(y, s)[1]
    pred = (s >= thr_l).astype(int)
    print(f"  порог {thr_l:.2f}: FP {int(((pred == 1) & (y == 0)).sum())}, "
          f"FN {int(((pred == 0) & (y == 1)).sum())}")

    from src.data import load_train
    names = load_train().set_index("id")["name"].to_dict()

    def show(title, mask, order):
        idx = np.where(mask)[0]
        if not len(idx):
            return
        idx = idx[np.argsort(order[idx])][:12]
        print(f"\n  {title}:")
        for k in idx:
            print(f"    {s[k]:.2f} | {str(names.get(int(ids[k]), ''))[:88]}")

    # Сортируем по уверенности: интереснее всего то, в чём модель уверена и ошибается.
    show("уверенно «да», в разметке 0", (pred == 1) & (y == 0), -s)
    show("уверенно «нет», в разметке 1", (pred == 0) & (y == 1), s)


if __name__ == "__main__":
    main()
