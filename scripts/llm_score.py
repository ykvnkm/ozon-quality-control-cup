"""Прогон LLM с правилами в промпте: для каждого товара — p(относится к категории).

Правила одинаковы для всех товаров, поэтому их KV-кэш считается один раз и
переиспользуется: посчитанный общий префикс — это ~60% промпта, без него прогон
на ноутбуке вдвое дольше.

Ответ не генерируется: берётся распределение первого токена и считается
p(да)/(p(да)+p(нет)). Результат — непрерывный score, его потом можно и порогом
резать, и подмешивать к TF-IDF.

  python scripts/llm_score.py --category Легковоспламеняющиеся --limit 200
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.data import load_train  # noqa: E402
from src.llm_rules import AnswerTokens, build_prompt, score_from_logprobs  # noqa: E402

DEFAULT_MODEL = "mlx-community/Qwen3.5-4B-8bit"


def prefill(model, tokens, make_prompt_cache, mx, chunk: int = 512):
    """Прогнать префикс и снять состояние кэша.

    Через `generate_step` нельзя: он дописывает в кэш ещё и сгенерированный
    токен, и снимок оказывается на одну позицию длиннее префикса. Зовём модель
    напрямую; логиты не нужны, поэтому идём кусками и сразу их отпускаем.
    """
    cache = make_prompt_cache(model)
    x = mx.array(tokens)[None]
    for i in range(0, x.shape[1], chunk):
        model(x[:, i:i + chunk], cache=cache)
        mx.eval([c.state for c in cache])
    return cache, [c.state for c in cache]


def cache_from(model, snapshot, make_prompt_cache):
    """Свежий кэш с состоянием префикса.

    Подрезать кэш нельзя: у гибридной модели часть слоёв держит рекуррентное
    состояние (`ArraysCache`), у которого нет позиции, чтобы к ней вернуться.
    Поэтому не подрезаем, а каждый раз восстанавливаем состояние из снимка.

    Копировать сами массивы не нужно: `KVCache` при следующей записи всегда
    перевыделяет буфер (снимок отдаётся ровно по длине offset, свободного места
    в нём нет), так что в чужую память он не пишет. А вот список `ArraysCache`
    отдаётся по ссылке и меняется на месте — его копируем.
    """
    cache = make_prompt_cache(model)
    for c, s in zip(cache, snapshot):
        c.state = list(s) if isinstance(s, list) else s
    return cache


def longest_common_prefix(seqs: list[list[int]]) -> int:
    """Длина общего префикса всех промптов = блок с правилами (плюс шаблон чата).

    Считаем по факту, а не по разметке шаблона: так не нужно знать, как именно
    конкретная модель оформляет system-сообщение.
    """
    if not seqs:
        return 0
    n = min(len(s) for s in seqs)
    ref = seqs[0]
    for i in range(n):
        tok = ref[i]
        if any(s[i] != tok for s in seqs):
            return i
    return n


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--category", default="Легковоспламеняющиеся")
    ap.add_argument("--model", default=DEFAULT_MODEL)
    ap.add_argument("--limit", type=int, default=0, help="0 = все товары категории")
    ap.add_argument("--sample", choices=["head", "balanced"], default="balanced",
                    help="balanced: все позитивы + случайные негативы (для пилота)")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--out", default="")
    ap.add_argument("--no-cache", action="store_true", help="без общего префикса (для замера)")
    ap.add_argument("--debug", type=int, default=0, help="показать топ-токены для N первых товаров")
    ap.add_argument("--fewshot", action="store_true", help="добавить разбор пограничных случаев")
    ap.add_argument("--split", choices=["all", "dev", "test"], default="all",
                    help="dev — на нём крутим промпт, test — только финальная проверка")
    ap.add_argument("--tag", default="", help="суффикс имени файла с результатом")
    args = ap.parse_args()

    import mlx.core as mx
    from mlx_lm import load
    from mlx_lm.generate import generate_step
    from mlx_lm.models.cache import make_prompt_cache

    df = load_train()
    df = df[df["category"] == args.category].sort_values("id").reset_index(drop=True)

    if args.split != "all":
        # Промпт мы подбираем руками, глядя на цифры, — значит подбор надо вести
        # на одной половине, а отчитываться по другой, иначе оценка завышена.
        h = df["id"].astype(str).map(
            lambda x: int(hashlib.md5(x.encode()).hexdigest()[:8], 16) % 2)
        df = df[h == (0 if args.split == "dev" else 1)].reset_index(drop=True)
        print(f"Половина «{args.split}»: {len(df)} товаров", flush=True)

    if args.limit and args.limit < len(df):
        if args.sample == "head":
            df = df.head(args.limit)
        else:
            pos = df[df.label == 1]
            neg = df[df.label == 0].sample(
                max(args.limit - len(pos), 0), random_state=args.seed)
            df = df.loc[sorted(pos.index.tolist() + neg.index.tolist())].reset_index(drop=True)
    print(f"Товаров: {len(df)}, позитивов: {int(df.label.sum())}", flush=True)

    print(f"Загрузка {args.model} …", flush=True)
    t0 = time.time()
    model, tokenizer = load(args.model)
    print(f"  загружено за {time.time() - t0:.1f} с", flush=True)

    ans = AnswerTokens.build(tokenizer)
    print(f"  токены да={ans.yes} нет={ans.no}", flush=True)

    prompts = []
    for r in df.itertuples():
        text = build_prompt(tokenizer, args.category, r.name, r.description,
                            fewshot=args.fewshot)
        prompts.append(tokenizer.encode(text, add_special_tokens=False))

    n_prefix = 0 if args.no_cache else longest_common_prefix(prompts)
    lens = np.array([len(p) for p in prompts])
    print(f"Промпт: медиана {int(np.median(lens))} токенов, общий префикс {n_prefix}", flush=True)

    snapshot = None
    if n_prefix:
        base, snapshot = prefill(model, prompts[0][:n_prefix], make_prompt_cache, mx)
        got = [c.offset for c in base if hasattr(c, "offset")]
        if got and set(got) != {n_prefix}:
            raise RuntimeError(f"Кэш префикса {sorted(set(got))} != {n_prefix}")

    scores = np.zeros(len(df))
    masses = np.zeros(len(df))
    t0 = time.time()
    for i, toks in enumerate(prompts):
        suffix = toks[n_prefix:] if n_prefix else toks
        cache = cache_from(model, snapshot, make_prompt_cache) if n_prefix \
            else make_prompt_cache(model)
        for _, logprobs in generate_step(mx.array(suffix), model, max_tokens=1,
                                         prompt_cache=cache):
            # mlx отдаёт bfloat16, который numpy не умеет читать напрямую
            lp = np.array(logprobs.astype(mx.float32)).reshape(-1)
            break
        scores[i], masses[i] = score_from_logprobs(lp, ans)
        if i < args.debug:
            top = np.argsort(lp)[::-1][:5]
            pretty = ", ".join(f"{tokenizer.decode([int(t)])!r}:{np.exp(lp[t]):.3f}" for t in top)
            print(f"    [{i}] label={int(df.label.iloc[i])} score={scores[i]:.3f} "
                  f"масса={masses[i]:.3f} | {pretty}", flush=True)
        if (i + 1) % 25 == 0 or i + 1 == len(df):
            el = time.time() - t0
            print(f"  {i + 1}/{len(df)}  {el / (i + 1):.2f} с/товар  "
                  f"осталось ~{el / (i + 1) * (len(df) - i - 1) / 60:.1f} мин", flush=True)

    tag = args.tag or ("few" if args.fewshot else "zero")
    out = Path(args.out) if args.out else Path(
        f"data/processed/llm_{'flam' if args.category != 'БАД' else 'bad'}"
        f"_{tag}_{args.split}_{len(df)}.npz")
    out.parent.mkdir(parents=True, exist_ok=True)
    np.savez(out, id=df["id"].values, label=df["label"].values,
             score=scores, mass=masses, n_prefix=n_prefix,
             meta=json.dumps({"model": args.model, "category": args.category,
                              "fewshot": args.fewshot, "split": args.split},
                             ensure_ascii=False))
    print(f"Сохранено: {out}")

    lo = masses < 0.5
    if lo.any():
        print(f"⚠ у {lo.sum()} товаров масса да/нет < 0.5 — модель отвечает не по формату")


if __name__ == "__main__":
    main()
