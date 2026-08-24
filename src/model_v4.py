"""Решение v4: к v3 добавлен сжатый вектор скрытого состояния модели.

Что нового относительно v3 — один блок признаков: представление последнего
токена промпта, сжатое PCA до 16 измерений и умноженное на 0.1.

Почему именно так, а не вектор целиком: в полной размерности (2560) он не просто
бесполезен, а вреден — 198 позитивов не выдерживают такого числа плотных
признаков, и связка падает с 0.744 до 0.595. Со сжатием до 16 даёт +0.030.
Подробности — E10 в docs/EXPERIMENTS.md.

Артефакт хранит ТРИ набора коэффициентов для легковоспламеняющихся:
  * полный        — TF-IDF + скор LLM + вектор;
  * без вектора   — если в контейнере не удалось посчитать представление;
  * без LLM       — если не удалось вообще ничего от модели.
Падение на любом из трёх тестовых наборов обнуляет проверку, поэтому решение
всегда доигрывает тем, что доступно.
"""

from __future__ import annotations

from typing import Sequence

import joblib
import numpy as np
import pandas as pd
from scipy.sparse import csr_matrix, hstack

from src.featurizer import TfidfFeaturizer
from src.model_v1 import build_dup_index, lookup_dup
from src.rules import RULE_NAMES, rule_matrix

FORMAT = "quality_v4"
FLAM = "Легковоспламеняющиеся"
EMB_DIM = 16
EMB_SCALE = 0.1


class EmbCompressor:
    """Стандартизация + PCA, обученные на трейне и сохранённые в артефакт."""

    def __init__(self, mean=None, std=None, comps=None, pca_mean=None):
        self.mean, self.std, self.comps, self.pca_mean = mean, std, comps, pca_mean

    @classmethod
    def fit(cls, E: np.ndarray, dim: int = EMB_DIM) -> "EmbCompressor":
        from sklearn.decomposition import PCA
        mean = E.mean(0)
        std = E.std(0)
        std[std < 1e-8] = 1.0
        Z = (E - mean) / std
        p = PCA(n_components=dim, random_state=0).fit(Z)
        return cls(mean.astype(np.float32), std.astype(np.float32),
                   p.components_.astype(np.float32), p.mean_.astype(np.float32))

    def transform(self, E: np.ndarray) -> np.ndarray:
        Z = (np.asarray(E, dtype=np.float64) - self.mean) / self.std
        return ((Z - self.pca_mean) @ self.comps.T) * EMB_SCALE

    def to_dict(self):
        return {"mean": self.mean, "std": self.std,
                "comps": self.comps, "pca_mean": self.pca_mean}


def llm_block(scores: np.ndarray) -> np.ndarray:
    v = np.asarray(scores, dtype=np.float64).reshape(-1, 1)
    return np.hstack([v, (v > 0.5).astype(np.float64)])


class QualityModelV4:
    def __init__(self, use_rules=None, C=None, min_df=3, max_features=300_000,
                 default_use_rules=False, default_C=4.0):
        self.use_rules = use_rules or {}
        self.C = C or {}
        self.min_df, self.max_features = min_df, max_features
        self.default_use_rules, self.default_C = default_use_rules, default_C
        self.categories: list[str] = []
        self.featurizers: dict = {}
        self.coef: dict[str, np.ndarray] = {}          # полный вариант
        self.intercept: dict[str, float] = {}
        self.coef_noemb: dict[str, np.ndarray] = {}    # без вектора
        self.intercept_noemb: dict[str, float] = {}
        self.coef_plain: dict[str, np.ndarray] = {}    # без LLM вообще
        self.intercept_plain: dict[str, float] = {}
        self.thresholds: dict[str, float] = {}
        self.thresholds_noemb: dict[str, float] = {}
        self.thresholds_plain: dict[str, float] = {}
        self.emb = EmbCompressor()
        self.dup_index: dict[str, int] = {}

    def _rules_for(self, c): return self.use_rules.get(c, self.default_use_rules)
    def _C_for(self, c): return self.C.get(c, self.default_C)

    def _design(self, cat, texts, names, llm, emb, fit):
        fw, fc = self.featurizers[cat]
        blocks = ([fw.fit_transform(texts), fc.fit_transform(names)] if fit
                  else [fw.transform(texts), fc.transform(names)])
        if self._rules_for(cat):
            blocks.append(csr_matrix(rule_matrix(texts)))
        dense = []
        if llm is not None:
            dense.append(llm_block(llm))
        if emb is not None:
            dense.append(self.emb.transform(emb))
        if dense:
            blocks.append(csr_matrix(np.hstack(dense)))
        return hstack(blocks).tocsr()

    def fit(self, df: pd.DataFrame, E: np.ndarray | None = None, use_dups=True):
        from sklearn.linear_model import LogisticRegression
        self.categories = sorted(df["category"].unique())
        self.dup_index = build_dup_index(df) if use_dups else {}
        if E is not None:
            self.emb = EmbCompressor.fit(E)

        for cat in self.categories:
            sub = df[df["category"] == cat]
            self.featurizers[cat] = (
                TfidfFeaturizer(self.min_df, self.max_features, analyzer="word"),
                TfidfFeaturizer(self.min_df, self.max_features, analyzer="char"))
            is_flam = cat == FLAM
            llm = sub["llm"].values if (is_flam and "llm" in sub.columns) else None
            emb = E if (is_flam and E is not None) else None

            def train(l, e, fit_first=False):
                X = self._design(cat, sub["text"].tolist(), sub["name"].tolist(),
                                 l, e, fit=fit_first)
                m = LogisticRegression(max_iter=4000, C=self._C_for(cat),
                                       class_weight="balanced").fit(X, sub["label"].values)
                return m.coef_[0].astype(np.float32), float(m.intercept_[0])

            self.coef[cat], self.intercept[cat] = train(llm, emb, fit_first=True)
            if is_flam and llm is not None:
                self.coef_noemb[cat], self.intercept_noemb[cat] = train(llm, None)
                self.coef_plain[cat], self.intercept_plain[cat] = train(None, None)
        return self

    def _pick(self, cat, has_llm, has_emb):
        if cat != FLAM or (has_llm and has_emb) or cat not in self.coef_noemb:
            return self.coef[cat], self.intercept[cat], self.thresholds.get(cat, 0.5)
        if has_llm:
            return (self.coef_noemb[cat], self.intercept_noemb[cat],
                    self.thresholds_noemb.get(cat, 0.5))
        return (self.coef_plain[cat], self.intercept_plain[cat],
                self.thresholds_plain.get(cat, 0.5))

    def predict(self, df, llm=None, emb=None):
        probs = np.zeros(len(df))
        thr = np.full(len(df), 0.5)
        pos = {r: i for i, r in enumerate(df.index)}
        for cat in self.categories:
            sub = df[df["category"] == cat]
            if sub.empty:
                continue
            rows = [pos[i] for i in sub.index]
            l = e = None
            if cat == FLAM:
                if llm is not None:
                    cand = np.asarray(llm)[rows]
                    l = cand if np.isfinite(cand).all() else None
                if emb is not None:
                    cand = np.asarray(emb)[rows]
                    e = cand if np.isfinite(cand).all() else None
                if l is None:
                    e = None          # вектор без скора не обучался
            coef, b, t = self._pick(cat, l is not None, e is not None)
            X = self._design(cat, sub["text"].tolist(), sub["name"].tolist(), l, e, fit=False)
            if X.shape[1] != coef.shape[0]:
                raise ValueError(f"[{cat}] признаков {X.shape[1]}, весов {coef.shape[0]}")
            p = 1.0 / (1.0 + np.exp(-(X @ coef + b)))
            for k, r in enumerate(rows):
                probs[r] = p[k]
                thr[r] = t
        preds = (probs >= thr).astype(int)
        dup_hit = np.zeros(len(df), dtype=bool)
        if self.dup_index:
            for i, (n, d) in enumerate(zip(df["name"], df["description"])):
                hit = lookup_dup(self.dup_index, n, d)
                if hit is not None:
                    preds[i], dup_hit[i] = hit, True
        return probs, preds, dup_hit

    def save(self, path):
        joblib.dump({"format": FORMAT, "categories": self.categories,
                     "rule_names": RULE_NAMES, "emb": self.emb.to_dict(),
                     "thresholds": self.thresholds, "thresholds_noemb": self.thresholds_noemb,
                     "thresholds_plain": self.thresholds_plain,
                     "coef": self.coef, "intercept": self.intercept,
                     "coef_noemb": self.coef_noemb, "intercept_noemb": self.intercept_noemb,
                     "coef_plain": self.coef_plain, "intercept_plain": self.intercept_plain,
                     "featurizers": {c: [f.to_dict() for f in self.featurizers[c]]
                                     for c in self.categories},
                     "dup_index": self.dup_index,
                     "params": {"use_rules": self.use_rules, "C": self.C,
                                "min_df": self.min_df, "max_features": self.max_features,
                                "default_use_rules": self.default_use_rules,
                                "default_C": self.default_C}}, path, compress=3)

    @classmethod
    def load(cls, path):
        p = joblib.load(path)
        if p.get("format") != FORMAT:
            raise ValueError(f"Ожидался формат {FORMAT}, в файле {p.get('format')!r}")
        if list(p["rule_names"]) != RULE_NAMES:
            raise ValueError("Набор правил в артефакте не совпадает с src/rules.py")
        o = cls(**p["params"])
        o.categories = list(p["categories"])
        o.emb = EmbCompressor(**p["emb"])
        for k in ("thresholds", "thresholds_noemb", "thresholds_plain",
                  "intercept", "intercept_noemb", "intercept_plain"):
            setattr(o, k, dict(p[k]))
        for k in ("coef", "coef_noemb", "coef_plain"):
            setattr(o, k, {c: np.asarray(v, dtype=np.float32) for c, v in p[k].items()})
        o.featurizers = {c: (TfidfFeaturizer.from_dict(d[0]), TfidfFeaturizer.from_dict(d[1]))
                         for c, d in p["featurizers"].items()}
        o.dup_index = dict(p["dup_index"])
        return o
