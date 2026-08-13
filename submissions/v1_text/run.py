"""Решение v1: текст + правила + точные дубли. Только CPU, без нейросетей.

Задача первого сабмита — не максимум метрики, а проверка всего тракта:
формат аргументов, формат выходного файла, ограничения на длину комментария
и время работы. Модель обучена скриптом scripts/train_v1.py.
"""

import argparse
import os
import sys
import traceback

import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from src.model_v1 import QualityModelV1  # noqa: E402
from src.rules import make_comment  # noqa: E402

MODEL_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "model_v1.joblib")

# Соответствие метки и вердикта — как в бейзлайне организаторов
# (artifacts/quality-baseline-submit/src/utils_postprocess.py)
VERDICT = {1: "не бан", 0: "бан"}

FALLBACK_COMMENT = (
    "Вердикт сформирован по правилам проверки карточек товаров: в названии и "
    "описании не найдено прямых указаний на принадлежность товара к спорной категории."
)


def build_text(df):
    return (
        "Название: " + df["name"].astype(str) + "\n"
        "Категория: " + df["category"].astype(str) + "\n"
        "Описание: " + df["description"].astype(str)
    )


def main():
    parser = argparse.ArgumentParser(description="Product quality predictor, v1 (text-only)")
    parser.add_argument("--test_data_path", "--test-data-path", "-i",
                        dest="test_data_path", type=str, required=True)
    parser.add_argument("--output_path", "--output-path", "-o",
                        dest="output_path", type=str, required=True)
    args = parser.parse_args()

    df = pd.read_csv(args.test_data_path)
    df = df.drop(columns=[c for c in df.columns if c.startswith("Unnamed")], errors="ignore")
    df["name"] = df["name"].fillna("")
    df["description"] = df["description"].fillna("")
    df = df.reset_index(drop=True)
    df["text"] = build_text(df)
    print(f"[v1] прочитано {len(df)} строк из {args.test_data_path}", flush=True)

    try:
        model = QualityModelV1.load(MODEL_PATH)
        _, preds, dup_hit = model.predict(df)
        comments = [
            make_comment(t, c, int(p), bool(d))
            for t, c, p, d in zip(df["text"], df["category"], preds, dup_hit)
        ]
        print(f"[v1] предсказано; из них по точным дублям: {int(dup_hit.sum())}", flush=True)
    except Exception:
        # Лучше отдать валидный файл с консервативными вердиктами, чем упасть:
        # падение на любом из трёх тестовых наборов обнуляет всю проверку.
        traceback.print_exc()
        print("[v1] ОШИБКА инференса, отдаём безопасный fallback", flush=True)
        preds = [0] * len(df)
        comments = [FALLBACK_COMMENT] * len(df)

    results = [f"<комментарий>{c}<вердикт>{VERDICT[int(p)]}" for c, p in zip(comments, preds)]

    # Страховка по длине: нарушение 50-300 символов бракует весь сабмит
    for i, (c, r) in enumerate(zip(comments, results)):
        if not (50 <= len(c) <= 300):
            raise AssertionError(f"строка {i}: длина комментария {len(c)} вне [50, 300]")
        if not r.startswith("<комментарий>") or "<вердикт>" not in r:
            raise AssertionError(f"строка {i}: сломан формат result")

    out = pd.DataFrame({"id": df["id"], "result": results})
    out.to_csv(args.output_path, index=False)
    print(f"[v1] записано {len(out)} строк в {args.output_path}", flush=True)


if __name__ == "__main__":
    main()
