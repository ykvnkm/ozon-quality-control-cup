"""Решение v2: то же, что v1, но каждая категория настраивается независимо.

Метрика усредняет binary F1 по двум категориям, а категории ведут себя
по-разному: у БАД 74.5% позитивов и почти детерминированная маркировка,
у легковоспламеняющихся 3.6% позитивов и правила, которые лексикой не ловятся.
Поэтому набор признаков, сила регуляризации и порог подбираются на категорию
отдельно (`scripts/tune_v2.py`).

v1 оставлен нетронутым: по нему есть цифра на лидерборде, и он должен
воспроизводиться как есть.
"""

from __future__ import annotations

from typing import Sequence

import joblib
import numpy as np
import pandas as pd
from scipy.sparse import csr_matrix, hstack

from src.featurizer import TfidfFeaturizer
from src.model_v1 import build_dup_index, lookup_dup  # noqa: F401  (переиспользуем)
from src.rules import RULE_NAMES, rule_matrix

FORMAT = "quality_v2"


class QualityModelV2:
    """Параметры задаются словарями category -> значение."""

    def __init__(
        self,
        use_rules: dict[str, bool] | None = None,
        C: dict[str, float] | None = None,
        min_df: int = 3,
        max_features: int = 300_000,
        default_use_rules: bool = False,
        default_C: float = 4.0,
    ):
        self.use_rules = use_rules or {}
        self.C = C or {}
        self.min_df = min_df
        self.max_features = max_features
        self.default_use_rules = default_use_rules
        self.default_C = default_C

        self.categories: list[str] = []
        self.featurizers: dict[str, tuple[TfidfFeaturizer, TfidfFeaturizer]] = {}
        self.coef: dict[str, np.ndarray] = {}
        self.intercept: dict[str, float] = {}
        self.thresholds: dict[str, float] = {}
        self.dup_index: dict[str, int] = {}

    def _rules_for(self, cat: str) -> bool:
        return self.use_rules.get(cat, self.default_use_rules)

    def _C_for(self, cat: str) -> float:
        return self.C.get(cat, self.default_C)

    def _design(self, cat: str, texts: Sequence[str], names: Sequence[str], fit: bool) -> csr_matrix:
        fz_word, fz_char = self.featurizers[cat]
        if fit:
            blocks = [fz_word.fit_transform(texts), fz_char.fit_transform(names)]
        else:
            blocks = [fz_word.transform(texts), fz_char.transform(names)]
        if self._rules_for(cat):
            blocks.append(csr_matrix(rule_matrix(texts)))
        return hstack(blocks).tocsr()

    def fit(self, df: pd.DataFrame, use_dups: bool = True) -> "QualityModelV2":
        from sklearn.linear_model import LogisticRegression

        self.categories = sorted(df["category"].unique())
        self.dup_index = build_dup_index(df) if use_dups else {}

        for cat in self.categories:
            sub = df[df["category"] == cat]
            self.featurizers[cat] = (
                TfidfFeaturizer(self.min_df, self.max_features, analyzer="word"),
                TfidfFeaturizer(self.min_df, self.max_features, analyzer="char"),
            )
            X = self._design(cat, sub["text"].tolist(), sub["name"].tolist(), fit=True)
            clf = LogisticRegression(max_iter=3000, C=self._C_for(cat), class_weight="balanced")
            clf.fit(X, sub["label"].values)
            self.coef[cat] = clf.coef_[0].astype(np.float32)
            self.intercept[cat] = float(clf.intercept_[0])
            self.thresholds.setdefault(cat, 0.5)
        return self

    def predict_proba(self, df: pd.DataFrame) -> np.ndarray:
        probs = np.zeros(len(df), dtype=np.float64)
        pos = {row_id: i for i, row_id in enumerate(df.index)}
        for cat in self.categories:
            sub = df[df["category"] == cat]
            if sub.empty:
                continue
            X = self._design(cat, sub["text"].tolist(), sub["name"].tolist(), fit=False)
            z = X @ self.coef[cat] + self.intercept[cat]
            p = 1.0 / (1.0 + np.exp(-z))
            for row_id, val in zip(sub.index, p):
                probs[pos[row_id]] = val
        probs[~df["category"].isin(self.categories).values] = 0.0
        return probs

    def predict(self, df: pd.DataFrame) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        probs = self.predict_proba(df)
        preds = np.array([
            int(p >= self.thresholds.get(c, 0.5)) for p, c in zip(probs, df["category"])
        ])
        dup_hit = np.zeros(len(df), dtype=bool)
        if self.dup_index:
            for i, (name, desc) in enumerate(zip(df["name"], df["description"])):
                hit = lookup_dup(self.dup_index, name, desc)
                if hit is not None:
                    preds[i] = hit
                    dup_hit[i] = True
        return probs, preds, dup_hit

    def save(self, path: str) -> None:
        joblib.dump({
            "format": FORMAT,
            "categories": self.categories,
            "rule_names": RULE_NAMES,
            "thresholds": self.thresholds,
            "intercept": self.intercept,
            "coef": {c: self.coef[c] for c in self.categories},
            "featurizers": {c: [f.to_dict() for f in self.featurizers[c]] for c in self.categories},
            "dup_index": self.dup_index,
            "params": {
                "use_rules": self.use_rules, "C": self.C,
                "min_df": self.min_df, "max_features": self.max_features,
                "default_use_rules": self.default_use_rules, "default_C": self.default_C,
            },
        }, path, compress=3)

    @classmethod
    def load(cls, path: str) -> "QualityModelV2":
        p = joblib.load(path)
        if p.get("format") != FORMAT:
            raise ValueError(f"Ожидался формат {FORMAT}, в файле {p.get('format')!r}")
        if list(p["rule_names"]) != RULE_NAMES:
            raise ValueError("Набор правил в артефакте не совпадает с src/rules.py")

        obj = cls(**p["params"])
        obj.categories = list(p["categories"])
        obj.thresholds = dict(p["thresholds"])
        obj.intercept = dict(p["intercept"])
        obj.coef = {c: np.asarray(v, dtype=np.float32) for c, v in p["coef"].items()}
        obj.featurizers = {
            c: (TfidfFeaturizer.from_dict(d[0]), TfidfFeaturizer.from_dict(d[1]))
            for c, d in p["featurizers"].items()
        }
        obj.dup_index = dict(p["dup_index"])
        return obj
