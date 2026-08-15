"""Классификация правилами организаторов через LLM — без генерации, по логитам.

Идея: вместо авторегрессионной генерации делаем один forward и сравниваем
логиты токенов «Да» и «Нет» в позиции первого ответа. Это даёт
  * скорость: один проход вместо десятков шагов декодирования;
  * непрерывную вероятность, которую можно порогом настроить и ансамблировать
    с TF-IDF ровно так же, как любую другую модель.

Правила в промпте — дословно из условия задачи. Это принципиально другой тип
решения, чем мешок н-грамм: модель может применить «горелка без баллона не
считается», чего лексические признаки не умеют (см. EXPERIMENTS.md, E3).

  python scripts/llm_rules.py --category Легковоспламеняющиеся --limit 300
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.data import add_folds, load_train  # noqa: E402

RULES = {
    "Легковоспламеняющиеся": """Товар ЯВЛЯЕТСЯ легковоспламеняющимся, если выполнено хотя бы одно:
- товар является самостоятельным источником воспламенения, его основное назначение — создание или поддержание открытого огня (спички, зажигалки, свечи, пиротехника, хлопушки);
- товар содержит горючее вещество, легковоспламеняющуюся жидкость или горючий газ (растопка, средства для розжига, топливные брикеты, сухое горючее, заправленные газовые баллоны);
- в комплект товара входит легковоспламеняющийся предмет.

Товар НЕ является легковоспламеняющимся, если:
- товар не содержит источника воспламенения или горючего вещества; устройство, предназначенное для использования с огнём, само по себе не является легковоспламеняющимся (мангалы, грили, газовые плиты);
- легковоспламеняющимся является содержимое, а не сама конструкция, и содержимое отсутствует (горелка без баллона, спичечница без спичек);
- источник воспламенения встроен в изделие;
- горючий материал используется лишь как компонент другого изделия (активированный уголь в фильтрах, уголь для рисования);
- легковоспламеняющийся предмет не входит в комплект.""",
    "БАД": """Товар ЯВЛЯЕТСЯ биологически активной добавкой, если:
- в описании или на изображении есть прямое указание, что товар является биологически активной добавкой (БАД, dietary supplement).

Товар НЕ является биологически активной добавкой, если:
- товар является спортивным питанием (аминокислоты, BCAA, L-карнитин, протеин) или иным товаром с прямым указанием на принадлежность к спортивному питанию;
- в описании явно указано, что товар не является биологически активной добавкой;
- товар не содержит маркировок биологически активной добавки (БАД, dietary supplement).""",
}

QUESTION = {
    "Легковоспламеняющиеся": "Является ли этот товар легковоспламеняющимся?",
    "БАД": "Является ли этот товар биологически активной добавкой?",
}


def pick_device() -> str:
    if torch.cuda.is_available():
        return "cuda"
    if torch.backends.mps.is_available():
        return "mps"
    return "cpu"


def build_prompt(tok, category: str, name: str, description: str, desc_chars: int) -> str:
    user = (
        f"Правила проверки карточек товаров:\n\n{RULES[category]}\n\n"
        f"Карточка товара:\nНазвание: {name}\nОписание: {str(description)[:desc_chars]}\n\n"
        f"{QUESTION[category]} Ответь одним словом: Да или Нет."
    )
    messages = [
        {"role": "system", "content": "Ты модератор маркетплейса. Отвечай строго одним словом."},
        {"role": "user", "content": user},
    ]
    return tok.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="models/qwen2.5-3b-instruct")
    ap.add_argument("--category", default="Легковоспламеняющиеся")
    ap.add_argument("--limit", type=int, default=None, help="сколько карточек взять (случайно)")
    ap.add_argument("--batch", type=int, default=4)
    ap.add_argument("--desc-chars", type=int, default=400)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--out", default=None)
    args = ap.parse_args()

    from transformers import AutoModelForCausalLM, AutoTokenizer

    device = pick_device()
    tok = AutoTokenizer.from_pretrained(args.model)
    tok.padding_side = "left"  # логит ответа берём из последней позиции
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    dtype = torch.float16 if device != "cpu" else torch.float32
    model = AutoModelForCausalLM.from_pretrained(args.model, torch_dtype=dtype).to(device).eval()
    print(f"устройство {device}, модель {args.model}", flush=True)

    # Токены ответов: берём первый токен каждого варианта
    yes_ids = {tok.encode(w, add_special_tokens=False)[0] for w in ("Да", "да", " Да")}
    no_ids = {tok.encode(w, add_special_tokens=False)[0] for w in ("Нет", "нет", " Нет")}
    yes_ids, no_ids = sorted(yes_ids), sorted(no_ids)
    print(f"токены «Да»: {yes_ids}, «Нет»: {no_ids}", flush=True)

    base = load_train()
    df = add_folds(base, grouped=True, seed=42).reset_index(drop=True)
    sub = df[df.category == args.category]
    if args.limit:
        sub = sub.sample(min(args.limit, len(sub)), random_state=args.seed)
    print(f"карточек {len(sub)}, позитивов {sub.label.sum()} ({sub.label.mean():.1%})", flush=True)

    prompts = [build_prompt(tok, args.category, r["name"], r["description"], args.desc_chars)
               for _, r in sub.iterrows()]

    probs = []
    t0 = time.time()
    with torch.no_grad():
        for i in range(0, len(prompts), args.batch):
            enc = tok(prompts[i:i + args.batch], return_tensors="pt", padding=True,
                      truncation=True, max_length=2048).to(device)
            logits = model(**enc).logits[:, -1, :].float()
            yes = torch.logsumexp(logits[:, yes_ids], dim=-1)
            no = torch.logsumexp(logits[:, no_ids], dim=-1)
            probs.append(torch.sigmoid(yes - no).cpu().numpy())
            if i % (args.batch * 10) == 0:
                done = i + args.batch
                sp = done / max(time.time() - t0, 1e-9)
                print(f"  {done}/{len(prompts)}, {sp:.2f} карт/с, "
                      f"осталось ~{(len(prompts) - done) / max(sp, 1e-9) / 60:.0f} мин", flush=True)

    p = np.concatenate(probs)
    y = sub.label.values

    from sklearn.metrics import f1_score, roc_auc_score
    grid = np.linspace(0.02, 0.98, 97)
    f1s = [f1_score(y, (p >= t).astype(int), zero_division=0) for t in grid]
    best_i = int(np.argmax(f1s))
    print(f"\n=== {args.category}, {args.model} ===")
    print(f"  ROC-AUC                    {roc_auc_score(y, p):.4f}")
    print(f"  F1 при пороге 0.5          {f1_score(y, (p >= 0.5).astype(int), zero_division=0):.4f}")
    print(f"  F1 при лучшем пороге {grid[best_i]:.2f}  {f1s[best_i]:.4f}")
    print(f"  доля ответов «Да»          {(p >= 0.5).mean():.3f} при истинной {y.mean():.3f}")

    out = args.out or f"data/processed/llm_{args.category}_{len(sub)}.npz"
    Path(out).parent.mkdir(parents=True, exist_ok=True)
    np.savez(out, probs=p, ids=sub["id"].values, labels=y)
    print(f"\nсохранено: {out} (за {(time.time() - t0) / 60:.1f} мин)")


if __name__ == "__main__":
    main()
