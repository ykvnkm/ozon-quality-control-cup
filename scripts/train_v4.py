"""Сборка артефакта v4 + пороги для всех трёх запасных вариантов.

Пороги считаются по OOF на СТРОГОЙ группировке (кластеры по названию, порог 0.7)
— именно она воспроизводит лидерборд, см. E8. Пять сидов: на меньшем числе
оптимум гуляет и цифра завышается (E10).

  python scripts/train_v4.py
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
from scipy.sparse.csgraph import connected_components
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import f1_score
from sklearn.model_selection import StratifiedGroupKFold

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.data import build_text, load_train  # noqa: E402
from src.model_v4 import FLAM, QualityModelV4  # noqa: E402

SEEDS = [42, 7, 2026, 11, 777]
Q = np.concatenate([np.linspace(0.80, 0.985, 300), np.linspace(0.9851, 0.9995, 200)])
CFG = {"БАД": {"use_rules": True, "C": 8.0}, FLAM: {"use_rules": False, "C": 4.0}}
OUT = Path("submissions/v4_emb/model_v4.joblib")


def strict_groups(names, thr=0.7):
    v = TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5), min_df=2, sublinear_tf=True)
    X = v.fit_transform([str(n).lower() for n in names])
    S = (X @ X.T).tocsr()
    S.data = (S.data >= thr).astype(np.int8)
    S.eliminate_zeros()
    return connected_components(S, directed=False)[1]


def best_thr(y, s):
    cands = np.unique(np.quantile(s, Q)) if y.mean() < 0.2 else np.linspace(0.02, 0.98, 97)
    f = [f1_score(y, (s >= t).astype(int), zero_division=0) for t in cands]
    i = int(np.argmax(f))
    return float(cands[i]), float(f[i])


def main() -> None:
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
    print(f"строгих групп: {len(set(groups))}")

    stats = {}
    for variant in ("полный", "без вектора", "без LLM"):
        f1s, thrs = [], []
        for seed in SEEDS:
            sk = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=seed)
            y = flam.label.values
            folds = np.full(len(flam), -1)
            for i, (_, va) in enumerate(sk.split(flam, y, groups=groups)):
                folds[va] = i
            oof = np.zeros(len(flam))
            for fold in range(5):
                tr, va = folds != fold, folds == fold
                m = QualityModelV4(use_rules={FLAM: False}, C={FLAM: 4.0})
                m.fit(flam[tr].reset_index(drop=True),
                      E=E[tr] if variant == "полный" else None, use_dups=False)
                l = flam.llm.values[va] if variant != "без LLM" else None
                e = E[va] if variant == "полный" else None
                oof[va] = m.predict(flam[va], llm=l, emb=e)[0]
            t, f = best_thr(y, oof)
            thrs.append(t); f1s.append(f)
        stats[variant] = (np.mean(f1s), np.std(f1s), np.mean(thrs))
        print(f"  {variant:<14s} F1 = {np.mean(f1s):.4f} ± {np.std(f1s):.4f}"
              f"   порог {np.mean(thrs):.3f}", flush=True)

    # БАД — как в v3
    bad = df[df.category == "БАД"].reset_index(drop=True)
    bg = strict_groups(bad["name"].values)
    f1s, thrs = [], []
    for seed in SEEDS[:3]:
        sk = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=seed)
        y = bad.label.values
        folds = np.full(len(bad), -1)
        for i, (_, va) in enumerate(sk.split(bad, y, groups=bg)):
            folds[va] = i
        oof = np.zeros(len(bad))
        for fold in range(5):
            tr, va = folds != fold, folds == fold
            m = QualityModelV4(use_rules={"БАД": True}, C={"БАД": 8.0})
            m.fit(bad[tr].reset_index(drop=True), use_dups=False)
            oof[va] = m.predict(bad[va])[0]
        t, f = best_thr(y, oof)
        thrs.append(t); f1s.append(f)
    bad_f1, bad_thr = float(np.mean(f1s)), float(np.mean(thrs))
    print(f"  {'БАД':<14s} F1 = {bad_f1:.4f}   порог {bad_thr:.3f}")

    model = QualityModelV4(use_rules={c: CFG[c]["use_rules"] for c in CFG},
                           C={c: CFG[c]["C"] for c in CFG}).fit(df, E=E, use_dups=True)
    model.thresholds = {"БАД": bad_thr, FLAM: stats["полный"][2]}
    model.thresholds_noemb = {FLAM: stats["без вектора"][2]}
    model.thresholds_plain = {FLAM: stats["без LLM"][2]}
    OUT.parent.mkdir(parents=True, exist_ok=True)
    model.save(str(OUT))
    print(f"\nСохранено: {OUT} ({OUT.stat().st_size/1e6:.1f} МБ)")
    print(f"  binary_by_cat = {(bad_f1 + stats['полный'][0]) / 2:.4f} "
          f"(без вектора было {(bad_f1 + stats['без вектора'][0]) / 2:.4f})")
    Path("data/processed/v4_meta.json").write_text(json.dumps(
        {k: {"f1": v[0], "std": v[1], "thr": v[2]} for k, v in stats.items()}
        | {"БАД": {"f1": bad_f1, "thr": bad_thr}}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
