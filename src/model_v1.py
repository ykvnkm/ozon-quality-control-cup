"""Решение v1: только текст, только CPU.

Три компонента:
  1. поиск точных дублей карточки в обучающих данных (45% строк делят название);
  2. TF-IDF (свой, см. `featurizer.py`) + логрег, отдельная модель на категорию;
  3. бинарные признаки по правилам организаторов (`rules.py`), приклеенные к TF-IDF.

Артефакт сохраняется как обычный dict из numpy-массивов и списков — без
sklearn-объектов внутри, чтобы не зависеть от версии sklearn в Docker-образе.
"""

from __future__ import annotations

import re
from collections import Counter, defaultdict
from typing import Sequence

import joblib
import numpy as np
import pandas as pd
from scipy.sparse import csr_matrix, hstack

from src.featurizer import TfidfFeaturizer
from src.rules import RULE_NAMES, rule_matrix

_NORM_RE = re.compile(r"[^а-яёa-z0-9]+")
MIN_KEY_LEN = 12  # короткие названия слишком часто совпадают случайно


def norm_key(s: str) -> str:
    return _NORM_RE.sub(" ", str(s).lower()).strip()


def build_dup_index(df: pd.DataFrame, min_purity: float = 0.8) -> dict[str, int]:
    """Индекс «нормализованный текст -> метка» по названиям и описаниям.

    Берём только группы, где метка почти единогласна: разметка местами
    противоречива на почти одинаковых товарах (см. docs/FINDINGS.md).
    """
    buckets: dict[str, list[int]] = defaultdict(list)
    for name, desc, label in zip(df["name"], df["description"], df["label"]):
        for prefix, raw in (("n|", name), ("d|", desc)):
            key = norm_key(raw)
            if len(key) >= MIN_KEY_LEN:
                buckets[prefix + key].append(int(label))

    index: dict[str, int] = {}
    for key, labels in buckets.items():
        top, cnt = Counter(labels).most_common(1)[0]
        if cnt / len(labels) >= min_purity:
            index[key] = top
    return index


def lookup_dup(index: dict[str, int], name: str, desc: str) -> int | None:
    for prefix, raw in (("n|", name), ("d|", desc)):
        key = norm_key(raw)
        if len(key) >= MIN_KEY_LEN:
            hit = index.get(prefix + key)
            if hit is not None:
                return hit
    return None


class QualityModelV1:
    def __init__(self, min_df: int = 3, max_features: int = 300_000, C: float = 4.0,
                 use_rules: bool = True):
        self.min_df = min_df
        self.max_features = max_features
        self.C = C
        self.use_rules = use_rules
        self.categories: list[str] = []
        self.featurizers: dict[str, tuple[TfidfFeaturizer, TfidfFeaturizer]] = {}
        self.coef: dict[str, np.ndarray] = {}
        self.intercept: dict[str, float] = {}
        self.thresholds: dict[str, float] = {}
        self.dup_index: dict[str, int] = {}

    # --- обучение ---

    def _design(self, cat: str, texts: Sequence[str], names: Sequence[str], fit: bool) -> csr_matrix:
        fz_word, fz_char = self.featurizers[cat]
        if fit:
            X_word = fz_word.fit_transform(texts)
            X_char = fz_char.fit_transform(names)
        else:
            X_word = fz_word.transform(texts)
            X_char = fz_char.transform(names)
        blocks = [X_word, X_char]
        if self.use_rules:
            blocks.append(csr_matrix(rule_matrix(texts)))
        return hstack(blocks).tocsr()

    def fit(self, df: pd.DataFrame, use_dups: bool = True) -> "QualityModelV1":
        # sklearn нужен только на обучении — сабмит не должен от него зависеть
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
            clf = LogisticRegression(max_iter=3000, C=self.C, class_weight="balanced")
            clf.fit(X, sub["label"].values)
            self.coef[cat] = clf.coef_[0].astype(np.float32)
            self.intercept[cat] = float(clf.intercept_[0])
            self.thresholds.setdefault(cat, 0.5)
        return self

    # --- предсказание ---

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
        # Категория вне обучающей выборки — считаем товар не относящимся к ней
        unknown = ~df["category"].isin(self.categories).values
        probs[unknown] = 0.0
        return probs

    def predict(self, df: pd.DataFrame) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Возвращает (probs, preds, dup_hit). Точный дубль перекрывает модель."""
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

    # --- сериализация ---

    def save(self, path: str) -> None:
        payload = {
            "format": "quality_v1",
            "categories": self.categories,
            "rule_names": RULE_NAMES,
            "thresholds": self.thresholds,
            "intercept": self.intercept,
            "coef": {c: self.coef[c] for c in self.categories},
            "featurizers": {
                c: [self.featurizers[c][0].to_dict(), self.featurizers[c][1].to_dict()]
                for c in self.categories
            },
            "dup_index": self.dup_index,
            "params": {"min_df": self.min_df, "max_features": self.max_features,
                       "C": self.C, "use_rules": self.use_rules},
        }
        joblib.dump(payload, path, compress=3)

    @classmethod
    def load(cls, path: str) -> "QualityModelV1":
        p = joblib.load(path)
        if p.get("format") != "quality_v1":
            raise ValueError(f"Неизвестный формат артефакта: {p.get('format')!r}")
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
