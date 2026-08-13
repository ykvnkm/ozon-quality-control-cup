"""Загрузка данных и фиксированные фолды."""

from __future__ import annotations

from pathlib import Path

import re

import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedGroupKFold, StratifiedKFold

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw"
PROCESSED = ROOT / "data" / "processed"

N_FOLDS = 5
SEED = 42


def load_train(path: Path | str | None = None) -> pd.DataFrame:
    df = pd.read_csv(path or RAW / "data.csv")
    df = df.drop(columns=[c for c in df.columns if c.startswith("Unnamed")])
    df["name"] = df["name"].fillna("")
    df["description"] = df["description"].fillna("")
    return df


def build_text(df: pd.DataFrame) -> pd.Series:
    """Тот же формат текста, что в бейзлайне организаторов."""
    return (
        "Название: " + df["name"].astype(str) + "\n"
        "Категория: " + df["category"].astype(str) + "\n"
        "Описание: " + df["description"].astype(str)
    )


_NORM_RE = re.compile(r"[^а-яёa-z0-9]+")


def _norm(s: pd.Series) -> pd.Series:
    return s.astype(str).str.lower().str.replace(_NORM_RE, " ", regex=True).str.strip()


def add_dup_groups(df: pd.DataFrame) -> pd.DataFrame:
    """Группы near-дублей: объединяем товары с одинаковым названием ИЛИ описанием.

    В данных 45% строк делят название с кем-то ещё и 57% — описание. Без такой
    группировки случайный KFold переносит почти идентичные карточки из train
    в val и завышает CV.
    """
    df = df.copy()
    name_key = _norm(df["name"])
    desc_key = _norm(df["description"])

    parent: dict[str, str] = {}

    def find(x: str) -> str:
        parent.setdefault(x, x)
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    def union(a: str, b: str) -> None:
        ra, rb = find(a), find(b)
        if ra != rb:
            parent[ra] = rb

    for n, d in zip(name_key, desc_key):
        union("n|" + n, "d|" + d)

    df["dup_group"] = [find("n|" + n) for n in name_key]
    df["dup_group"] = pd.factorize(df["dup_group"])[0]
    return df


def add_folds(
    df: pd.DataFrame,
    n_folds: int = N_FOLDS,
    seed: int = SEED,
    grouped: bool = True,
) -> pd.DataFrame:
    """Стратификация по паре (категория, метка); при grouped=True near-дубли не разъезжаются.

    Оба режима полезны: grouped=False ближе к тому, как организаторы, судя по
    всему, били данные (случайно по товарам, т.е. дубли текут и в тест),
    grouped=True даёт честную оценку обобщения на новые товары.
    """
    df = df.copy()
    strata = df["category"].astype(str) + "|" + df["label"].astype(str)
    df["fold"] = -1

    if grouped:
        if "dup_group" not in df.columns:
            df = add_dup_groups(df)
        splitter = StratifiedGroupKFold(n_splits=n_folds, shuffle=True, random_state=seed)
        splits = splitter.split(df, strata, groups=df["dup_group"])
    else:
        splitter = StratifiedKFold(n_splits=n_folds, shuffle=True, random_state=seed)
        splits = splitter.split(df, strata)

    for i, (_, val_idx) in enumerate(splits):
        df.loc[df.index[val_idx], "fold"] = i
    return df


def images_dir(data_path: Path | str) -> Path:
    """Путь к картинкам выводится из пути к csv — как в run.py организаторов."""
    return Path(data_path).parent / "images"
