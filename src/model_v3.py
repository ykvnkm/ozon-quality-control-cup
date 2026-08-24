"""Решение v3: к v2 добавлен скор LLM как признак внутри модели.

Почему именно признаком, а не смесью поверх. Смесь рангов и стекинг на двух
входах проверены и оба **хуже** чистого TF-IDF (0.607 и 0.577 против 0.619):
они заставляют доверять скору LLM одинаково везде. Признак внутри линейной
модели позволяет использовать его условно — высокий скор LLM в сочетании с
определённой лексикой по-прежнему даёт ноль. Итог: 0.727 против 0.619, см. E7.

БАД не трогаем: там LLM не считалась, конфигурация ровно как в v2.

Артефакт хранит для легковоспламеняющихся **две** модели: с признаком LLM и
без него. Если в контейнере скоринг LLM почему-то не отработает, решение
переключается на запасную и всё равно отдаёт валидный файл — падение на любом
из трёх тестовых наборов обнуляет всю проверку.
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

FORMAT = "quality_v3"
FLAM = "Легковоспламеняющиеся"


def llm_block(scores: np.ndarray) -> csr_matrix:
    """Два столбца: сам скор и его бинаризация.

    Бинарный столбец добавлен намеренно: он переживает смену точности вычислений
    (локально 8 бит через mlx, в контейнере bf16 через torch), тогда как само
    значение скора может немного поехать.
    """
    v = np.asarray(scores, dtype=np.float64).reshape(-1, 1)
    return csr_matrix(np.hstack([v, (v > 0.5).astype(np.float64)]))


class QualityModelV3:
    def __init__(self, use_rules: dict[str, bool] | None = None,
                 C: dict[str, float] | None = None,
                 min_df: int = 3, max_features: int = 300_000,
                 default_use_rules: bool = False, default_C: float = 4.0):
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
        self.coef_plain: dict[str, np.ndarray] = {}      # запасной вариант без LLM
        self.intercept_plain: dict[str, float] = {}
        self.thresholds: dict[str, float] = {}
        self.thresholds_plain: dict[str, float] = {}
        self.dup_index: dict[str, int] = {}

    def _rules_for(self, cat): return self.use_rules.get(cat, self.default_use_rules)
    def _C_for(self, cat): return self.C.get(cat, self.default_C)

    def _design(self, cat: str, texts: Sequence[str], names: Sequence[str],
                llm: np.ndarray | None, fit: bool) -> csr_matrix:
        fz_word, fz_char = self.featurizers[cat]
        if fit:
            blocks = [fz_word.fit_transform(texts), fz_char.fit_transform(names)]
        else:
            blocks = [fz_word.transform(texts), fz_char.transform(names)]
        if self._rules_for(cat):
            blocks.append(csr_matrix(rule_matrix(texts)))
        if llm is not None:
            blocks.append(llm_block(llm))
        return hstack(blocks).tocsr()

    def fit(self, df: pd.DataFrame, use_dups: bool = True) -> "QualityModelV3":
        """df должен содержать колонку `llm` для легковоспламеняющихся."""
        from sklearn.linear_model import LogisticRegression

        self.categories = sorted(df["category"].unique())
        self.dup_index = build_dup_index(df) if use_dups else {}

        for cat in self.categories:
            sub = df[df["category"] == cat]
            self.featurizers[cat] = (
                TfidfFeaturizer(self.min_df, self.max_features, analyzer="word"),
                TfidfFeaturizer(self.min_df, self.max_features, analyzer="char"),
            )
            has_llm = cat == FLAM and "llm" in sub.columns and sub["llm"].notna().all()
            llm = sub["llm"].values if has_llm else None

            X = self._design(cat, sub["text"].tolist(), sub["name"].tolist(), llm, fit=True)
            clf = LogisticRegression(max_iter=3000, C=self._C_for(cat), class_weight="balanced")
            clf.fit(X, sub["label"].values)
            self.coef[cat] = clf.coef_[0].astype(np.float32)
            self.intercept[cat] = float(clf.intercept_[0])

            if has_llm:
                # запасная модель на тех же признаках, но без двух столбцов LLM
                Xp = self._design(cat, sub["text"].tolist(), sub["name"].tolist(), None, fit=False)
                clf_p = LogisticRegression(max_iter=3000, C=self._C_for(cat),
                                           class_weight="balanced")
                clf_p.fit(Xp, sub["label"].values)
                self.coef_plain[cat] = clf_p.coef_[0].astype(np.float32)
                self.intercept_plain[cat] = float(clf_p.intercept_[0])
        return self

    def predict_proba(self, df: pd.DataFrame, llm: np.ndarray | None = None) -> np.ndarray:
        probs = np.zeros(len(df), dtype=np.float64)
        used_llm = np.zeros(len(df), dtype=bool)
        pos = {row_id: i for i, row_id in enumerate(df.index)}
        for cat in self.categories:
            sub = df[df["category"] == cat]
            if sub.empty:
                continue
            sub_llm = None
            if cat == FLAM and llm is not None:
                sub_llm = np.asarray(llm)[[pos[i] for i in sub.index]]
                if not np.isfinite(sub_llm).all():
                    sub_llm = None
            use_main = sub_llm is not None or cat not in self.coef_plain
            X = self._design(cat, sub["text"].tolist(), sub["name"].tolist(), sub_llm, fit=False)
            coef = self.coef[cat] if use_main else self.coef_plain[cat]
            b = self.intercept[cat] if use_main else self.intercept_plain[cat]
            if X.shape[1] != coef.shape[0]:
                raise ValueError(
                    f"[{cat}] признаков {X.shape[1]}, коэффициентов {coef.shape[0]}")
            p = 1.0 / (1.0 + np.exp(-(X @ coef + b)))
            for row_id, val in zip(sub.index, p):
                probs[pos[row_id]] = val
                used_llm[pos[row_id]] = use_main and cat == FLAM
        self._last_used_llm = used_llm
        return probs

    def predict(self, df: pd.DataFrame, llm: np.ndarray | None = None):
        probs = self.predict_proba(df, llm=llm)
        used = getattr(self, "_last_used_llm", np.zeros(len(df), dtype=bool))
        thr = []
        for c, u in zip(df["category"], used):
            if c == FLAM and not u and c in self.thresholds_plain:
                thr.append(self.thresholds_plain[c])
            else:
                thr.append(self.thresholds.get(c, 0.5))
        preds = (probs >= np.array(thr)).astype(int)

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
            "format": FORMAT, "categories": self.categories, "rule_names": RULE_NAMES,
            "thresholds": self.thresholds, "thresholds_plain": self.thresholds_plain,
            "intercept": self.intercept, "intercept_plain": self.intercept_plain,
            "coef": self.coef, "coef_plain": self.coef_plain,
            "featurizers": {c: [f.to_dict() for f in self.featurizers[c]] for c in self.categories},
            "dup_index": self.dup_index,
            "params": {"use_rules": self.use_rules, "C": self.C, "min_df": self.min_df,
                       "max_features": self.max_features,
                       "default_use_rules": self.default_use_rules, "default_C": self.default_C},
        }, path, compress=3)

    @classmethod
    def load(cls, path: str) -> "QualityModelV3":
        p = joblib.load(path)
        if p.get("format") != FORMAT:
            raise ValueError(f"Ожидался формат {FORMAT}, в файле {p.get('format')!r}")
        if list(p["rule_names"]) != RULE_NAMES:
            raise ValueError("Набор правил в артефакте не совпадает с src/rules.py")
        obj = cls(**p["params"])
        obj.categories = list(p["categories"])
        obj.thresholds = dict(p["thresholds"])
        obj.thresholds_plain = dict(p["thresholds_plain"])
        obj.intercept = dict(p["intercept"])
        obj.intercept_plain = dict(p["intercept_plain"])
        obj.coef = {c: np.asarray(v, dtype=np.float32) for c, v in p["coef"].items()}
        obj.coef_plain = {c: np.asarray(v, dtype=np.float32) for c, v in p["coef_plain"].items()}
        obj.featurizers = {c: (TfidfFeaturizer.from_dict(d[0]), TfidfFeaturizer.from_dict(d[1]))
                           for c, d in p["featurizers"].items()}
        obj.dup_index = dict(p["dup_index"])
        return obj
