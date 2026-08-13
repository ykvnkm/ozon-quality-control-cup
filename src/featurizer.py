"""Собственный TF-IDF: слова 1-2 + символьные 3-5 н-граммы.

Зачем не sklearn: артефакт решения должен переживать любую версию sklearn в
Docker-образе организаторов. Здесь словарь и idf сохраняются как обычные массивы
и dict, а на инференсе нужны только numpy и scipy.sparse — никакого pickle
sklearn-объектов, которые ломаются при смене версии.

Реализация детерминированная и одинаковая на train и на inference, поэтому
воспроизводить поведение sklearn один-в-один не требуется.
"""

from __future__ import annotations

import re
from collections import Counter
from typing import Iterable, Sequence

import numpy as np
from scipy.sparse import csr_matrix

_WORD_RE = re.compile(r"[а-яёa-z0-9]+")


def _tokens(text: str) -> list[str]:
    return _WORD_RE.findall(text.lower())


def word_ngrams(text: str, nmax: int = 2) -> list[str]:
    toks = _tokens(text)
    out = list(toks)
    for n in range(2, nmax + 1):
        out.extend(" ".join(toks[i:i + n]) for i in range(len(toks) - n + 1))
    return out


def char_ngrams(text: str, nmin: int = 3, nmax: int = 5) -> list[str]:
    """Аналог char_wb: н-граммы внутри слова, слово дополнено пробелами по краям."""
    out: list[str] = []
    for tok in _tokens(text):
        padded = f" {tok} "
        L = len(padded)
        for n in range(nmin, nmax + 1):
            if L < n:
                break
            out.extend(padded[i:i + n] for i in range(L - n + 1))
    return out


_ANALYZERS = {"word": word_ngrams, "char": char_ngrams}


class TfidfFeaturizer:
    """Sublinear tf-idf с l2-нормировкой. Словарь ограничен по min_df и max_features.

    `analyzer='word'` применяем к полному тексту, `analyzer='char'` — только к
    названию: символьные н-граммы по описанию на 1600 символов дают ~5000 термов
    на документ и делают CV неприемлемо медленным при почти нулевом выигрыше.
    """

    def __init__(self, min_df: int = 3, max_features: int = 400_000, analyzer: str = "word"):
        if analyzer not in _ANALYZERS:
            raise ValueError(f"analyzer должен быть 'word' или 'char', получено {analyzer!r}")
        self.min_df = min_df
        self.max_features = max_features
        self.analyzer = analyzer
        self.vocab: dict[str, int] = {}
        self.idf: np.ndarray = np.zeros(0, dtype=np.float32)

    def _analyze(self, text: str) -> list[str]:
        return _ANALYZERS[self.analyzer](text)

    def fit(self, texts: Sequence[str]) -> "TfidfFeaturizer":
        doc_freq: Counter[str] = Counter()
        for text in texts:
            doc_freq.update(set(self._analyze(text)))

        kept = [(term, df) for term, df in doc_freq.items() if df >= self.min_df]
        # Сортировка по df, затем по term — чтобы отбор не зависел от порядка обхода dict
        kept.sort(key=lambda kv: (-kv[1], kv[0]))
        kept = kept[: self.max_features]

        n_docs = len(texts)
        self.vocab = {term: i for i, (term, _) in enumerate(kept)}
        # Сглаженный idf, как в sklearn: log((1+n)/(1+df)) + 1
        self.idf = np.array(
            [np.log((1.0 + n_docs) / (1.0 + df)) + 1.0 for _, df in kept], dtype=np.float32
        )
        return self

    def transform(self, texts: Iterable[str]) -> csr_matrix:
        indptr = [0]
        indices: list[int] = []
        data: list[float] = []

        for text in texts:
            counts: Counter[int] = Counter()
            for term in self._analyze(text):
                idx = self.vocab.get(term)
                if idx is not None:
                    counts[idx] += 1

            if counts:
                idx_arr = np.fromiter(counts.keys(), dtype=np.int32, count=len(counts))
                cnt_arr = np.fromiter(counts.values(), dtype=np.float32, count=len(counts))
                vals = (1.0 + np.log(cnt_arr)) * self.idf[idx_arr]  # sublinear tf
                norm = np.sqrt((vals ** 2).sum())
                if norm > 0:
                    vals /= norm
                indices.extend(idx_arr.tolist())
                data.extend(vals.tolist())
            indptr.append(len(indices))

        return csr_matrix(
            (np.array(data, dtype=np.float32), np.array(indices, dtype=np.int32), np.array(indptr)),
            shape=(len(indptr) - 1, len(self.vocab)),
        )

    def fit_transform(self, texts: Sequence[str]) -> csr_matrix:
        return self.fit(texts).transform(texts)

    # --- сериализация без pickle sklearn-объектов ---

    def to_dict(self) -> dict:
        terms = sorted(self.vocab, key=self.vocab.get)  # type: ignore[arg-type]
        return {"terms": terms, "idf": self.idf, "min_df": self.min_df,
                "max_features": self.max_features, "analyzer": self.analyzer}

    @classmethod
    def from_dict(cls, d: dict) -> "TfidfFeaturizer":
        obj = cls(min_df=int(d["min_df"]), max_features=int(d["max_features"]),
                  analyzer=str(d.get("analyzer", "word")))
        terms = list(d["terms"])
        obj.vocab = {t: i for i, t in enumerate(terms)}
        obj.idf = np.asarray(d["idf"], dtype=np.float32)
        return obj
