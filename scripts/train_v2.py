"""Сборка артефакта v2 по результатам подбора из scripts/tune_v2.py.

Конфигурация не задаётся руками: берётся лучшая строка на категорию из
`data/processed/tune_v2.csv` (GroupKFold, среднее по трём сидам).

  python scripts/tune_v2.py && python scripts/train_v2.py
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.data import build_text, load_train  # noqa: E402
from src.model_v2 import QualityModelV2  # noqa: E402

TUNE_CSV = Path("data/processed/tune_v2.csv")
OUT = Path("submissions/v2_text/model_v2.joblib")


def main() -> None:
    if not TUNE_CSV.exists():
        raise SystemExit(f"Нет {TUNE_CSV} — сначала запусти scripts/tune_v2.py")

    res = pd.read_csv(TUNE_CSV)
    best = res.loc[res.groupby("category").f1_mean.idxmax()]

    use_rules = {r.category: bool(r.variant == "с правилами") for r in best.itertuples()}
    C = {r.category: float(r.C) for r in best.itertuples()}
    thresholds = {r.category: float(r.thr_mean) for r in best.itertuples()}

    print("=== Выбранная конфигурация (GroupKFold, среднее по сидам) ===")
    for r in best.itertuples():
        print(f"  {r.category:<24s} {r.variant:<12s} C={r.C:<5g} "
              f"порог={r.thr_mean:.3f}±{r.thr_std:.3f}  F1={r.f1_mean:.4f}±{r.f1_std:.4f}")
    print(f"  ожидаемый binary_by_cat = {best.f1_mean.mean():.4f}")
    print(f"  ожидание на LB (−0.03)  ≈ {best.f1_mean.mean() - 0.03:.4f}")

    df = load_train()
    df["text"] = build_text(df)

    model = QualityModelV2(use_rules=use_rules, C=C).fit(df, use_dups=True)
    model.thresholds = thresholds
    OUT.parent.mkdir(parents=True, exist_ok=True)
    model.save(str(OUT))
    print(f"\nСохранено: {OUT} ({OUT.stat().st_size / 1e6:.1f} МБ)")

    Path("data/processed/v2_meta.json").write_text(json.dumps({
        "use_rules": use_rules, "C": C, "thresholds": thresholds,
        "cv_binary_by_cat": float(best.f1_mean.mean()),
        "per_category": best.to_dict(orient="records"),
    }, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
