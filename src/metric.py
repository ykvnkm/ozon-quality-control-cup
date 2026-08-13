"""Метрика соревнования и парсинг формата ответа.

Формулировка организаторов: "Macro Averaged F1 score. По обеим категориям
считается F1 мера, после чего оба результата метрики усредняются."

Это допускает два прочтения, поэтому считаем оба:
  * `binary_by_cat`  — binary F1 (positive=1) внутри каждой категории, среднее двух;
  * `macro_by_cat`   — f1_score(average='macro') внутри каждой категории, среднее двух;
  * `macro_global`   — f1_score(average='macro') по всему датасету (контрольный).

Бейзлайн организаторов подбирает порог по binary F1 внутри категории, что
косвенно указывает на `binary_by_cat`. До подтверждения на лидерборде
оптимизируемся так, чтобы не проседать ни по одному варианту.
"""

from __future__ import annotations

import re
from typing import Dict, Iterable, Sequence

import numpy as np
import pandas as pd
from sklearn.metrics import f1_score

# Соответствие вердикта и метки взято из бейзлайна организаторов
# (src/utils_postprocess.py): {1: "не бан", 0: "бан"}.
LABEL_TO_VERDICT = {1: "не бан", 0: "бан"}
VERDICT_TO_LABEL = {"не бан": 1, "бан": 0}

MIN_COMMENT_LEN = 50
MAX_COMMENT_LEN = 300

_RESULT_RE = re.compile(r"^<комментарий>(?P<comment>.*)<вердикт>(?P<verdict>бан|не бан)$", re.DOTALL)


def parse_result(result: str) -> tuple[str, int]:
    """Разобрать строку `<комментарий>...<вердикт>...` в (комментарий, метка)."""
    m = _RESULT_RE.match(result)
    if m is None:
        raise ValueError(f"Строка не соответствует формату: {result[:120]!r}")
    return m.group("comment"), VERDICT_TO_LABEL[m.group("verdict")]


def validate_submission(sub: pd.DataFrame, expected_ids: Iterable[int] | None = None) -> None:
    """Проверить сабмит по правилам Result-стадии. Бросает ValueError при нарушении."""
    if list(sub.columns) != ["id", "result"]:
        raise ValueError(f"Ожидались колонки ['id','result'], получено {list(sub.columns)}")
    if sub["id"].duplicated().any():
        raise ValueError("Дубликаты id в сабмите")
    if sub["result"].isna().any():
        raise ValueError("Пустые result в сабмите")

    for i, res in zip(sub["id"], sub["result"]):
        comment, _ = parse_result(res)
        n = len(comment)
        if not (MIN_COMMENT_LEN <= n <= MAX_COMMENT_LEN):
            raise ValueError(f"id={i}: длина комментария {n} вне [50, 300]")

    if expected_ids is not None:
        expected = set(expected_ids)
        got = set(sub["id"])
        if expected != got:
            raise ValueError(f"Не совпадают id: нет {len(expected - got)}, лишних {len(got - expected)}")


def score(y_true: Sequence[int], y_pred: Sequence[int], categories: Sequence[str]) -> Dict[str, float]:
    """Все варианты метрики + диагностика по категориям."""
    y_true = np.asarray(y_true)
    y_pred = np.asarray(y_pred)
    categories = np.asarray(categories)

    out: Dict[str, float] = {}
    binary_parts, macro_parts = [], []
    for cat in sorted(set(categories.tolist())):
        m = categories == cat
        b = f1_score(y_true[m], y_pred[m], zero_division=0)
        mc = f1_score(y_true[m], y_pred[m], average="macro", zero_division=0)
        out[f"binary_f1[{cat}]"] = b
        out[f"macro_f1[{cat}]"] = mc
        binary_parts.append(b)
        macro_parts.append(mc)

    out["binary_by_cat"] = float(np.mean(binary_parts))
    out["macro_by_cat"] = float(np.mean(macro_parts))
    out["macro_global"] = f1_score(y_true, y_pred, average="macro", zero_division=0)
    return out


def format_score(s: Dict[str, float]) -> str:
    main = [k for k in ("binary_by_cat", "macro_by_cat", "macro_global")]
    rest = [k for k in s if k not in main]
    lines = [f"  {k:<34s} {s[k]:.4f}" for k in main]
    lines.append("  " + "-" * 42)
    lines += [f"  {k:<34s} {s[k]:.4f}" for k in sorted(rest)]
    return "\n".join(lines)
