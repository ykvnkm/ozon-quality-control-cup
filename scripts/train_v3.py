"""Сборка артефакта v3: TF-IDF + скор LLM как признак у легковоспламеняющихся.

Пороги берём из OOF по GroupKFold, усреднённые по сидам — по одному прогону их
подбирать нельзя, оптимум гуляет (см. §9 FINDINGS.md).

  python scripts/llm_score.py --split all --fewshot     # ~3 ч, один раз
  python scripts/train_v3.py
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.data import add_folds, build_text, load_train  # noqa: E402
from src.model_v3 import FLAM, QualityModelV3  # noqa: E402

SEEDS = [42, 7, 2026, 11, 777]
LLM_NPZ = Path("data/processed/llm_flam_few_all_5502.npz")
OUT = Path("submissions/v3_llm/model_v3.joblib")
# БАД — ровно как в v2; легковоспл. — C=4, пик по перебору с признаком LLM
CFG = {"БАД": {"use_rules": True, "C": 8.0}, FLAM: {"use_rules": False, "C": 4.0}}
Q = np.concatenate([np.linspace(0.80, 0.985, 300), np.linspace(0.9851, 0.9995, 200)])


def best_threshold(y, s):
    cands = np.unique(np.quantile(s, Q)) if y.mean() < 0.2 else np.linspace(0.02, 0.98, 97)
    f = [f1_score(y, (s >= t).astype(int), zero_division=0) for t in cands]
    i = int(np.argmax(f))
    return float(cands[i]), float(f[i])


def main() -> None:
    if not LLM_NPZ.exists():
        raise SystemExit(f"Нет {LLM_NPZ} — сначала scripts/llm_score.py --split all --fewshot")
    d = np.load(LLM_NPZ, allow_pickle=True)
    llm_by_id = dict(zip(d["id"].tolist(), d["score"].tolist()))

    df = load_train()
    df["text"] = build_text(df)
    df = df.sort_values("id").reset_index(drop=True)
    df["llm"] = df["id"].map(llm_by_id)
    n_llm = int(df["llm"].notna().sum())
    print(f"Скор LLM есть у {n_llm} товаров "
          f"(в категории {FLAM} их {(df.category == FLAM).sum()})")
    if n_llm != int((df.category == FLAM).sum()):
        raise SystemExit("Скор LLM покрывает не всю категорию")

    # --- пороги и оценка по OOF ---
    stats = {}
    for cat in sorted(df.category.unique()):
        variants = ["с LLM", "без LLM"] if cat == FLAM else ["без LLM"]
        for variant in variants:
            f1s, thrs = [], []
            for seed in SEEDS:
                fold_df = add_folds(df, grouped=True, seed=seed)
                sub = fold_df[fold_df.category == cat]
                oof = np.zeros(len(sub))
                pos = {i: k for k, i in enumerate(sub.index)}
                for fold in sorted(fold_df.fold.unique()):
                    tr, va = sub[sub.fold != fold], sub[sub.fold == fold]
                    m = QualityModelV3(use_rules={cat: CFG[cat]["use_rules"]},
                                       C={cat: CFG[cat]["C"]})
                    tr_in = tr if variant == "с LLM" else tr.drop(columns=["llm"])
                    m.fit(tr_in, use_dups=False)
                    va_llm = va["llm"].values if variant == "с LLM" else None
                    oof[[pos[i] for i in va.index]] = m.predict_proba(va, llm=va_llm)
                t, f = best_threshold(sub.label.values, oof)
                thrs.append(t); f1s.append(f)
            stats[(cat, variant)] = (np.mean(f1s), np.std(f1s), np.mean(thrs), np.std(thrs))
            print(f"  {cat:<22s} {variant:<8s} F1 = {np.mean(f1s):.4f} ± {np.std(f1s):.4f}"
                  f"   порог {np.mean(thrs):.3f} ± {np.std(thrs):.3f}", flush=True)

    # --- финальная модель на всех данных ---
    model = QualityModelV3(
        use_rules={c: CFG[c]["use_rules"] for c in CFG},
        C={c: CFG[c]["C"] for c in CFG},
    ).fit(df, use_dups=True)
    model.thresholds = {c: stats[(c, "с LLM" if (c, "с LLM") in stats else "без LLM")][2]
                        for c in model.categories}
    model.thresholds_plain = {FLAM: stats[(FLAM, "без LLM")][2]}

    OUT.parent.mkdir(parents=True, exist_ok=True)
    model.save(str(OUT))
    print(f"\nСохранено: {OUT} ({OUT.stat().st_size / 1e6:.1f} МБ)")

    bad = stats[("БАД", "без LLM")][0]
    flam = stats[(FLAM, "с LLM")][0]
    flam0 = stats[(FLAM, "без LLM")][0]
    print(f"  binary_by_cat: было {(bad + flam0) / 2:.4f} -> стало {(bad + flam) / 2:.4f}")
    Path("data/processed/v3_meta.json").write_text(json.dumps(
        {f"{k[0]}|{k[1]}": {"f1": v[0], "f1_std": v[1], "thr": v[2], "thr_std": v[3]}
         for k, v in stats.items()}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
