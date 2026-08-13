"""Обучение и валидация решения v1 (текст, CPU) + сборка артефакта.

  python scripts/train_v1.py            # CV с абляциями + финальный артефакт
  python scripts/train_v1.py --fast     # без абляций, только итоговая конфигурация
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.data import add_folds, build_text, load_train  # noqa: E402
from src.metric import format_score, score  # noqa: E402
from src.model_v1 import QualityModelV1  # noqa: E402

ART = Path("data/processed")
OUT_ARTIFACT = Path("submissions/v1_text/model_v1.joblib")


def cross_validate(df: pd.DataFrame, use_rules: bool, use_dups: bool) -> tuple[np.ndarray, np.ndarray]:
    """OOF-вероятности и OOF-предсказания (с учётом override по дублям)."""
    probs = np.zeros(len(df))
    dup_pred = np.full(len(df), -1)

    for fold in sorted(df["fold"].unique()):
        tr = df[df.fold != fold]
        va = df[df.fold == fold]
        model = QualityModelV1(use_rules=use_rules).fit(tr, use_dups=use_dups)
        p, _, _ = model.predict(va)  # пороги ещё не подобраны, берём только вероятности
        probs[va.index] = p

        if use_dups:
            from src.model_v1 import lookup_dup
            for i, (name, desc) in zip(va.index, zip(va["name"], va["description"])):
                hit = lookup_dup(model.dup_index, name, desc)
                if hit is not None:
                    dup_pred[i] = hit
    return probs, dup_pred


def tune_and_score(df, probs, dup_pred, key="binary_by_cat"):
    from sklearn.metrics import f1_score

    grid = np.linspace(0.02, 0.98, 193)
    thr: dict[str, float] = {}
    for cat, cat_df in df.groupby("category"):
        p, y = probs[cat_df.index], cat_df.label.values
        d = dup_pred[cat_df.index]

        def preds_at(t):
            pr = (p >= t).astype(int)
            return np.where(d >= 0, d, pr)

        avg = "binary" if key == "binary_by_cat" else "macro"
        f = [f1_score(y, preds_at(t), average=avg, zero_division=0) for t in grid]
        thr[cat] = float(grid[int(np.argmax(f))])

    preds = np.array([
        int(p >= thr[c]) for p, c in zip(probs, df.category)
    ])
    preds = np.where(dup_pred >= 0, dup_pred, preds)
    return thr, preds, score(df.label, preds, df.category)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--fast", action="store_true", help="без абляций")
    args = ap.parse_args()

    ART.mkdir(parents=True, exist_ok=True)
    base = load_train()
    base["text"] = build_text(base)

    configs = [("tfidf+rules+dups", True, True)]
    if not args.fast:
        configs = [("tfidf", False, False), ("tfidf+rules", True, False), ("tfidf+rules+dups", True, True)]

    results = []
    for grouped in (True, False):
        tag = "GroupKFold" if grouped else "RandomKFold"
        df = add_folds(base, grouped=grouped).reset_index(drop=True)
        for name, use_rules, use_dups in configs:
            t0 = time.time()
            probs, dup_pred = cross_validate(df, use_rules, use_dups)
            thr, preds, s = tune_and_score(df, probs, dup_pred)
            dt = time.time() - t0
            n_dup = int((dup_pred >= 0).sum())
            print(f"\n=== {tag} | {name} | {dt:.0f} c | override по дублям: {n_dup} строк ===")
            print("  пороги: " + ", ".join(f"{c}={t:.2f}" for c, t in thr.items()))
            print(format_score(s))
            results.append({"folds": tag, "config": name, "seconds": round(dt),
                            "dup_overrides": n_dup, "thresholds": thr, **s})
            np.save(ART / f"oof_v1_{tag}_{name}.npy", probs)

    pd.DataFrame(results).to_csv(ART / "cv_results_v1.csv", index=False)
    print(f"\nСводка сохранена в {ART / 'cv_results_v1.csv'}")

    # --- финальный артефакт на всех данных ---
    # Пороги берём из RandomKFold: организаторы, судя по всему, били общий пул
    # товаров случайно, значит в тесте дубли обучающих карточек присутствуют.
    ref = [r for r in results if r["folds"] == "RandomKFold" and r["config"] == "tfidf+rules+dups"][0]
    print("\n=== Финальная модель на всех данных ===")
    model = QualityModelV1(use_rules=True).fit(base, use_dups=True)
    model.thresholds = {c: float(t) for c, t in ref["thresholds"].items()}
    OUT_ARTIFACT.parent.mkdir(parents=True, exist_ok=True)
    model.save(str(OUT_ARTIFACT))
    size_mb = OUT_ARTIFACT.stat().st_size / 1e6
    print(f"  пороги: {model.thresholds}")
    print(f"  сохранено: {OUT_ARTIFACT} ({size_mb:.1f} МБ)")

    (ART / "v1_meta.json").write_text(json.dumps(
        {"thresholds": model.thresholds, "cv": results}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
