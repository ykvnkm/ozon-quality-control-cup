"""Сравнение способов подсказки для LLM: статичный разбор случаев против соседей из трейна.

Гипотеза. Сейчас конвенции площадки (§8 FINDINGS) вписаны в промпт двадцатью
строками, написанными глазами по трейну. Они покрывают только те границы, которые
удалось заметить. Альтернатива — подбирать примеры под каждый товар: находить
ближайшие карточки обучающей выборки по названию и класть их в промпт с метками.
Тогда модель получает конвенции не как двадцать угаданных правил, а как реальную
разметку именно этого участка пространства товаров.

Почему это не то же самое, что провалившаяся LoRA (E19): там 154 позитива не
смогли передать правило градиентом. Здесь то же знание передаётся текстом, а
текстом оно передаётся хорошо — это и показал E13.

Меряем AUC: он не зависит от доли позитивов, поэтому сравним между схемами и
переносим на полную категорию (E14, урок про PR-AUC и F1).

  python scripts/llm_probe.py --limit 400 --k 10
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.data import load_train  # noqa: E402
from src.featurizer import TfidfFeaturizer  # noqa: E402
from src.llm_rules import RULES, FEWSHOT, QUESTION, MAX_DESC, MAX_NAME  # noqa: E402

FLAM = "Легковоспламеняющиеся"


def pick_device() -> str:
    if torch.cuda.is_available():
        return "cuda"
    if torch.backends.mps.is_available():
        return "mps"
    return "cpu"


def card_text(name: str, description: str, max_desc: int) -> str:
    desc = str(description).strip()
    if len(desc) > max_desc:
        desc = desc[:max_desc] + "…"
    return f"Название: {str(name).strip()[:MAX_NAME]}\nОписание: {desc}"


def neighbour_block(names: list[str], labels: np.ndarray) -> str:
    """Соседи из трейна с их метками — компактно, только названия."""
    lines = [f"- «{n[:120]}» — {'да' if y else 'нет'}" for n, y in zip(names, labels)]
    return ("Как площадка разметила похожие товары:\n" + "\n".join(lines))


def build_messages(mode: str, name: str, desc: str, max_desc: int,
                   nb_names=None, nb_labels=None) -> list[dict]:
    system = RULES[FLAM]
    if mode == "static":
        system += "\n\n" + FEWSHOT[FLAM]
    user = card_text(name, desc, max_desc)
    if mode == "knn":
        user = neighbour_block(nb_names, nb_labels) + "\n\n" + user
    return [{"role": "system", "content": system},
            {"role": "user", "content": f"{user}\n\n{QUESTION}"}]


def answer_token_ids(tok):
    def ids(forms, expect):
        out = set()
        for f in forms:
            enc = tok.encode(f, add_special_tokens=False)
            if enc and tok.decode([enc[0]]).strip().lower() == expect:
                out.add(int(enc[0]))
        return sorted(out)
    yes, no = ids(["да", "Да", " да", " Да"], "да"), ids(["нет", "Нет", " нет", " Нет"], "нет")
    if not yes or not no or set(yes) & set(no):
        raise ValueError(f"токены да/нет негодны: {yes} / {no}")
    return yes, no


def score_prompts(model, tok, prompts, yes_ids, no_ids, batch, tag):
    # Батчи собираем из промптов близкой длины: при левом паддинге разнобой длин
    # раздувает каждый батч до самого длинного элемента.
    order = np.argsort([len(p) for p in prompts])
    ordered = [prompts[j] for j in order]

    scores, masses = [], []
    t0 = time.time()
    with torch.no_grad():
        for i in range(0, len(ordered), batch):
            enc = tok(ordered[i:i + batch], return_tensors="pt", padding=True,
                      truncation=True, max_length=3072).to(model.device)
            # num_logits_to_keep=1 обязателен: иначе lm_head считает логиты для всех
            # ~1400 позиций промпта на 152k словаря и это мгновенный OOM (E16).
            logits = model(**enc, num_logits_to_keep=1).logits[:, -1, :].float()
            p = torch.softmax(logits, dim=-1)
            py = p[:, yes_ids].sum(-1)
            pn = p[:, no_ids].sum(-1)
            mass = (py + pn).clamp(min=1e-9)
            scores.append((py / mass).cpu().numpy())
            masses.append(mass.cpu().numpy())
            if i % (batch * 10) == 0:
                done = i + batch
                sp = done / max(time.time() - t0, 1e-9)
                print(f"  [{tag}] {done}/{len(ordered)}, {sp:.2f}/с, "
                      f"осталось ~{(len(ordered) - done) / max(sp, 1e-9) / 60:.0f} мин", flush=True)

    s, m = np.concatenate(scores), np.concatenate(masses)
    inv = np.empty_like(order)
    inv[order] = np.arange(len(order))  # возвращаем исходный порядок товаров
    return s[inv], m[inv]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="models/qwen2.5-3b-instruct")
    ap.add_argument("--limit", type=int, default=400, help="товаров в оценочной половине")
    ap.add_argument("--k", type=int, default=10, help="сколько соседей в промпт")
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--desc-chars", type=int, default=600)
    ap.add_argument("--modes", nargs="+", default=["static", "knn"])
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    from transformers import AutoModelForCausalLM, AutoTokenizer

    df = load_train()
    fl = df[df.category == FLAM].reset_index(drop=True)

    # Половины разведены хешем id, как у соавтора: соседи берутся только из ref,
    # иначе товар нашёл бы сам себя и оценка была бы бессмысленной.
    is_ref = (fl["id"] % 2 == 0).values
    ref, ev = fl[is_ref], fl[~is_ref]
    print(f"ref {len(ref)} ({ref.label.sum()} поз.), eval {len(ev)} ({ev.label.sum()} поз.)")

    # Оценочная выборка: все позитивы eval + случайные негативы до limit
    rng = np.random.default_rng(args.seed)
    pos = ev[ev.label == 1]
    neg = ev[ev.label == 0]
    n_neg = max(args.limit - len(pos), 0)
    neg = neg.iloc[rng.choice(len(neg), min(n_neg, len(neg)), replace=False)]
    sample = pd.concat([pos, neg]).sample(frac=1.0, random_state=args.seed)
    print(f"оценочная выборка: {len(sample)}, позитивов {sample.label.sum()}", flush=True)

    # Поиск соседей: символьные н-граммы по названию, косинус (векторы l2-нормированы)
    fz = TfidfFeaturizer(min_df=1, analyzer="char").fit(ref["name"].tolist())
    R = fz.transform(ref["name"].tolist())
    Q = fz.transform(sample["name"].tolist())
    sims = (Q @ R.T).toarray()
    top = np.argsort(-sims, axis=1)[:, :args.k]
    ref_names = ref["name"].tolist()
    ref_labels = ref["label"].values

    device = pick_device()
    tok = AutoTokenizer.from_pretrained(args.model)
    tok.padding_side = "left"
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    model = AutoModelForCausalLM.from_pretrained(
        args.model, torch_dtype=torch.float16 if device != "cpu" else torch.float32).to(device).eval()
    yes_ids, no_ids = answer_token_ids(tok)
    print(f"устройство {device}, токены да={yes_ids} нет={no_ids}", flush=True)

    from sklearn.metrics import average_precision_score, roc_auc_score
    y = sample["label"].values
    out = {}

    for mode in args.modes:
        prompts = []
        for row_i, (_, r) in enumerate(sample.iterrows()):
            idx = top[row_i]
            msgs = build_messages(mode, r["name"], r["description"], args.desc_chars,
                                  [ref_names[j] for j in idx], ref_labels[idx])
            prompts.append(tok.apply_chat_template(msgs, add_generation_prompt=True, tokenize=False))
        ntok = np.mean([len(tok.encode(p)) for p in prompts[:20]])
        print(f"\n[{mode}] средняя длина промпта ~{ntok:.0f} токенов", flush=True)

        s, mass = score_prompts(model, tok, prompts, yes_ids, no_ids, args.batch, mode)
        out[mode] = s
        print(f"[{mode}] AUC {roc_auc_score(y, s):.4f}  PR-AUC {average_precision_score(y, s):.4f}  "
              f"масса да+нет: медиана {np.median(mass):.3f}, доля <0.8: {(mass < 0.8).mean():.2f}")

    if len(out) > 1:
        from scipy.stats import rankdata, spearmanr
        keys = list(out)
        print(f"\nкорреляция схем: {spearmanr(out[keys[0]], out[keys[1]]).statistic:.3f}")
        blend = sum(rankdata(out[k]) for k in keys) / len(keys)
        print(f"смесь рангов: AUC {roc_auc_score(y, blend):.4f}  "
              f"PR-AUC {average_precision_score(y, blend):.4f}")

    np.savez("data/processed/llm_probe.npz", ids=sample["id"].values, labels=y,
             **{f"score_{k}": v for k, v in out.items()})
    print("\nсохранено: data/processed/llm_probe.npz")


if __name__ == "__main__":
    main()
