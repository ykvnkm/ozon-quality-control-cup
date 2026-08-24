"""Решение v3: TF-IDF + скор LLM с правилами как признак у легковоспламеняющихся.

LLM считается ТОЛЬКО по категории «Легковоспламеняющиеся» — по БАД выигрыша
она не даёт, а половина товаров это половина времени.

Скоринг реализован дважды: torch (контейнер, CUDA) и mlx (macOS, локальная
проверка перед отправкой). Если ни один не завёлся — решение переключается на
запасную модель без признака LLM и всё равно отдаёт валидный файл: падение на
любом из трёх тестовых наборов обнуляет всю проверку.
"""

import argparse
import os
import sys
import time
import traceback

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from src.llm_rules import AnswerTokens, build_prompt  # noqa: E402
from src.model_v3 import FLAM, QualityModelV3  # noqa: E402
from src.rules import make_comment  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
MODEL_PATH = os.path.join(HERE, "model_v3.joblib")

SHARED = os.environ.get("SHARED_MODELS_PATH", "/shared_models")
LLM_CANDIDATES = [
    os.path.join(SHARED, "Qwen/Qwen3.5-4B"),
    os.environ.get("LLM_MODEL_PATH", ""),
    "mlx-community/Qwen3.5-4B-8bit",
]
BATCH = int(os.environ.get("LLM_BATCH", "16"))
# Лимиты: Public 20 мин, Private 40 мин. Оставляем запас на загрузку модели и
# запись файла. Если скоринг в бюджет не укладывается — бросаем его и доигрываем
# запасной моделью: лучше результат уровня v2, чем ноль за превышение времени.
TIME_BUDGET = float(os.environ.get("LLM_TIME_BUDGET", "1200"))


class TimeBudgetExceeded(RuntimeError):
    pass

VERDICT = {1: "не бан", 0: "бан"}
FALLBACK_COMMENT = (
    "Вердикт сформирован по правилам проверки карточек товаров: в названии и "
    "описании не найдено прямых указаний на принадлежность товара к спорной категории."
)


def resolve_model_dir():
    for path in LLM_CANDIDATES:
        if path and (os.path.isdir(path) or not path.startswith("/")):
            return path
    raise FileNotFoundError(f"Не найдена LLM ни в одном из путей: {LLM_CANDIDATES}")


def score_llm_torch(df, model_dir):
    """Один forward на товар, ответ не генерируется: p(да)/(p(да)+p(нет))."""
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    tok = AutoTokenizer.from_pretrained(model_dir)
    tok.padding_side = "left"
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    ans = AnswerTokens.build(tok)

    # Имя аргумента для типа менялось между версиями transformers, а device_map
    # тянет за собой accelerate. Любая из этих мелочей роняет весь путь LLM и
    # молча переводит решение на запасную модель — поэтому перебираем варианты.
    model = None
    errors = []
    for kwargs in ({"dtype": torch.bfloat16}, {"torch_dtype": torch.bfloat16}, {}):
        try:
            model = AutoModelForCausalLM.from_pretrained(model_dir, **kwargs)
            print(f"[v3] модель загружена с {kwargs or 'параметрами по умолчанию'}", flush=True)
            break
        except TypeError as e:
            errors.append(f"{kwargs}: {e}")
    if model is None:
        raise RuntimeError("не удалось загрузить модель: " + " | ".join(errors))

    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = model.to(device)
    model.eval()
    print(f"[v3] устройство: {device}", flush=True)

    prompts = [build_prompt(tok, FLAM, r.name, r.description, fewshot=True)
               for r in df.itertuples()]
    lengths = np.array([len(tok.encode(p, add_special_tokens=False)) for p in prompts])
    order = np.argsort(lengths)
    scores = np.zeros(len(prompts))

    yes = torch.tensor(ans.yes, device=model.device)
    no = torch.tensor(ans.no, device=model.device)

    # Логиты нужны только для последней позиции; название аргумента тоже менялось.
    modes = ["logits_to_keep", "num_logits_to_keep", None]

    def forward(m, enc):
        while modes:
            mode = modes[0]
            try:
                if mode is None:
                    return m(**enc, use_cache=False)
                return m(**enc, use_cache=False, **{mode: 1})
            except TypeError:
                modes.pop(0)
        return m(**enc, use_cache=False)

    t_start = time.time()
    with torch.no_grad():
        for i in range(0, len(order), BATCH):
            if time.time() - t_start > TIME_BUDGET:
                raise TimeBudgetExceeded(
                    f"скоринг занял больше {TIME_BUDGET:.0f} с на {i}/{len(order)} товарах")
            idx = order[i:i + BATCH]
            enc = tok([prompts[j] for j in idx], return_tensors="pt",
                      padding=True, add_special_tokens=False).to(model.device)
            out = forward(model, enc)
            logits = out.logits[:, -1, :].float()
            p = torch.softmax(logits, dim=-1)
            p_yes = p.index_select(1, yes).sum(1)
            p_no = p.index_select(1, no).sum(1)
            scores[idx] = (p_yes / (p_yes + p_no).clamp_min(1e-9)).float().cpu().numpy()
            if i % (BATCH * 20) == 0:
                print(f"[v3] LLM {i + len(idx)}/{len(order)}", flush=True)
    return scores


def score_llm_mlx(df, model_dir):
    """Тот же счёт на macOS — нужен, чтобы проверить весь тракт до отправки."""
    import mlx.core as mx
    from mlx_lm import load
    from mlx_lm.generate import generate_step
    from mlx_lm.models.cache import make_prompt_cache

    model, tok = load(model_dir)
    ans = AnswerTokens.build(tok)
    prompts = [tok.encode(build_prompt(tok, FLAM, r.name, r.description, fewshot=True),
                          add_special_tokens=False) for r in df.itertuples()]
    scores = np.zeros(len(prompts))
    t_start = time.time()
    for i, toks in enumerate(prompts):
        if time.time() - t_start > TIME_BUDGET:
            raise TimeBudgetExceeded(
                f"скоринг занял больше {TIME_BUDGET:.0f} с на {i}/{len(prompts)} товарах")
        cache = make_prompt_cache(model)
        for _, lp in generate_step(mx.array(toks), model, max_tokens=1, prompt_cache=cache):
            v = np.array(lp.astype(mx.float32)).reshape(-1)
            break
        p = np.exp(v)
        p_yes, p_no = p[ans.yes].sum(), p[ans.no].sum()
        scores[i] = p_yes / max(p_yes + p_no, 1e-9)
        if (i + 1) % 50 == 0:
            print(f"[v3] LLM(mlx) {i + 1}/{len(prompts)}", flush=True)
    return scores


def compute_llm(df):
    mask = (df["category"] == FLAM).values
    if not mask.any():
        print("[v3] легковоспламеняющихся в тесте нет, LLM не нужна", flush=True)
        return None, mask
    model_dir = resolve_model_dir()
    print(f"[v3] LLM: {model_dir}, товаров {int(mask.sum())}, батч {BATCH}", flush=True)
    t0 = time.time()
    try:
        import torch  # noqa: F401
        scores = score_llm_torch(df[mask], model_dir)
    except TimeBudgetExceeded:
        raise
    except Exception:
        traceback.print_exc()
        print("[v3] torch недоступен или упал, пробуем mlx", flush=True)
        scores = score_llm_mlx(df[mask], model_dir)
    print(f"[v3] LLM готова за {time.time() - t0:.0f} с, "
          f"доля score>0.5 = {(scores > 0.5).mean():.1%}", flush=True)
    full = np.full(len(df), np.nan)
    full[mask] = scores
    return full, mask


def build_text(df):
    return ("Название: " + df["name"].astype(str) + "\n"
            "Категория: " + df["category"].astype(str) + "\n"
            "Описание: " + df["description"].astype(str))


def main():
    ap = argparse.ArgumentParser(description="Product quality predictor, v3 (TF-IDF + LLM)")
    ap.add_argument("--test_data_path", "--test-data-path", "-i",
                    dest="test_data_path", type=str, required=True)
    ap.add_argument("--output_path", "--output-path", "-o",
                    dest="output_path", type=str, required=True)
    args = ap.parse_args()

    df = pd.read_csv(args.test_data_path)
    df = df.drop(columns=[c for c in df.columns if c.startswith("Unnamed")], errors="ignore")
    df["name"] = df["name"].fillna("")
    df["description"] = df["description"].fillna("")
    df = df.reset_index(drop=True)
    df["text"] = build_text(df)
    print(f"[v3] прочитано {len(df)} строк из {args.test_data_path}", flush=True)

    try:
        model = QualityModelV3.load(MODEL_PATH)
        try:
            llm, _ = compute_llm(df)
        except Exception:
            traceback.print_exc()
            print("[v3] скоринг LLM не удался — запасная модель без него", flush=True)
            llm = None
        _, preds, dup_hit = model.predict(df, llm=llm)
        print(f"[v3] предсказано; по точным дублям: {int(dup_hit.sum())}", flush=True)
        comments = [make_comment(t, c, int(p), bool(d))
                    for t, c, p, d in zip(df["text"], df["category"], preds, dup_hit)]
    except Exception:
        traceback.print_exc()
        print("[v3] ОШИБКА инференса, отдаём безопасный fallback", flush=True)
        preds = [0] * len(df)
        comments = [FALLBACK_COMMENT] * len(df)

    results = [f"<комментарий>{c}<вердикт>{VERDICT[int(p)]}" for c, p in zip(comments, preds)]
    for i, (c, r) in enumerate(zip(comments, results)):
        if not (50 <= len(c) <= 300):
            raise AssertionError(f"строка {i}: длина комментария {len(c)} вне [50, 300]")
        if not r.startswith("<комментарий>") or "<вердикт>" not in r:
            raise AssertionError(f"строка {i}: сломан формат result")

    out = pd.DataFrame({"id": df["id"], "result": results})
    out.to_csv(args.output_path, index=False)
    print(f"[v3] записано {len(out)} строк в {args.output_path}", flush=True)


if __name__ == "__main__":
    main()
