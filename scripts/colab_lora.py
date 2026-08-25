"""LoRA-адаптер для легковоспламеняющихся. Один фолд строгой валидации.

Замысел: сейчас конвенции площадки заданы двадцатью правилами, которые написаны
руками по меткам трейна (E13). Смещение CV↔LB в −0.18 вероятно оттуда. Адаптер
учит те же конвенции с меток напрямую — если версия верна, смещение должно уйти.

Постановка урезана под бесплатный T4, каждое сокращение обосновано:
  * промпт БЕЗ разбора пограничных случаев — адаптер учит их сам, а промпт
    худеет с ~1290 токенов до ~700;
  * описания до 600 символов — сигнал в названии и начале описания;
  * негативы не все: 5304 против 198 позитивов, берём трудные (те, что путает
    текущая модель) плюс немного случайных.

Оценка ТОЛЬКО на отложенном фолде строгой группировки — иначе получим ту же
иллюзию, что с v2 и v3.

  !python colab_lora.py --fold 0
"""

import argparse, json, os, time
os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")

import numpy as np
import pandas as pd
import torch
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import average_precision_score, f1_score, roc_auc_score
from sklearn.model_selection import StratifiedGroupKFold
from scipy.sparse.csgraph import connected_components

WORK = "/content"
DRIVE = "/content/drive/MyDrive/ecup"          # контрольные точки переживут обрыв
DATA_URL = "https://storage.yandexcloud.net/ozon-ecup-2026/Quality/data.csv"
MODEL_ID = "Qwen/Qwen3.5-4B"
FLAM = "Легковоспламеняющиеся"
MAX_DESC, MAX_NAME = 600, 200

RULES = """Ты модератор маркетплейса. Определи, является ли товар ЛЕГКОВОСПЛАМЕНЯЮЩИМСЯ по правилам площадки.

Товар ЯВЛЯЕТСЯ легковоспламеняющимся, если:
- Товар является самостоятельным источником воспламенения (спички, зажигалки);
- Товар содержит горючее вещество, легковоспламеняющиеся вещества или горючие газы;
- В комплект товара входит легковоспламеняющийся товар.

Товар НЕ ЯВЛЯЕТСЯ легковоспламеняющимся, если:
- Нет источника воспламенения или горючего вещества (мангалы, грили, газовые плиты);
- Легковоспламеняющимся является содержимое, а не конструкция, и содержимого нет;
- Источник воспламенения встроен в изделие;
- Горючий материал используется лишь как компонент другого изделия;
- Легковоспламеняющийся предмет не входит в комплект."""
QUESTION = "Ответь строго одним словом: да или нет."


def messages(name, desc):
    d = str(desc).strip()
    if len(d) > MAX_DESC:
        d = d[:MAX_DESC] + "…"
    card = f"Название: {str(name).strip()[:MAX_NAME]}\nОписание: {d}"
    return [{"role": "system", "content": RULES},
            {"role": "user", "content": f"{card}\n\n{QUESTION}"}]


def chat(tok, msgs):
    try:
        return tok.apply_chat_template(msgs, add_generation_prompt=True,
                                       tokenize=False, enable_thinking=False)
    except TypeError:
        return tok.apply_chat_template(msgs, add_generation_prompt=True, tokenize=False)


def strict_groups(names, thr=0.7):
    v = TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5), min_df=2, sublinear_tf=True)
    X = v.fit_transform([str(n).lower() for n in names])
    S = (X @ X.T).tocsr()
    S.data = (S.data >= thr).astype(np.int8)
    S.eliminate_zeros()
    return connected_components(S, directed=False)[1]


def build_train(f, tr_mask, base_score, neg_per_pos=4, seed=0):
    """Все позитивы + трудные негативы + случайные.

    Трудные — те, которым текущая модель даёт высокий скор, но метка 0. Именно
    на них живут конвенции площадки; случайные негативы («мангал», «плита»)
    модель и так не путает, учить на них нечему.
    """
    rng = np.random.default_rng(seed)
    idx = np.where(tr_mask)[0]
    y = f.label.values
    pos = idx[y[idx] == 1]
    neg = idx[y[idx] == 0]
    n_hard = min(len(neg), len(pos) * neg_per_pos // 2)
    hard = neg[np.argsort(-base_score[neg])[:n_hard]]
    rest = np.setdiff1d(neg, hard)
    n_rand = min(len(rest), len(pos) * neg_per_pos - n_hard)
    rand = rng.choice(rest, n_rand, replace=False)
    out = np.concatenate([pos, hard, rand])
    rng.shuffle(out)
    print(f"  обучающих: {len(out)} = {len(pos)} позитивов + {len(hard)} трудных "
          f"+ {len(rand)} случайных негативов")
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--fold", type=int, default=0)
    ap.add_argument("--rank", type=int, default=8)
    ap.add_argument("--epochs", type=float, default=2.0)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--neg-per-pos", type=int, default=4)
    a = ap.parse_args()

    from transformers import (AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig,
                              Trainer, TrainingArguments)
    from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training

    os.makedirs(DRIVE, exist_ok=True)
    csv = f"{WORK}/data.csv"
    if not os.path.exists(csv):
        import urllib.request
        urllib.request.urlretrieve(DATA_URL, csv)
    df = pd.read_csv(csv)
    f = df[df.category == FLAM].sort_values("id").reset_index(drop=True)
    f["name"] = f["name"].fillna(""); f["description"] = f["description"].fillna("")
    y = f.label.values
    print(f"товаров {len(f)}, позитивов {int(y.sum())}")

    groups = strict_groups(f["name"].values)
    sk = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=42)
    folds = np.full(len(f), -1)
    for i, (_, va) in enumerate(sk.split(f, y, groups=groups)):
        folds[va] = i
    tr_mask, va_mask = folds != a.fold, folds == a.fold
    print(f"фолд {a.fold}: обучение {tr_mask.sum()}, отложено {va_mask.sum()} "
          f"(позитивов там {int(y[va_mask].sum())})")

    # трудность негативов — по скору текущей модели, если он выгружен рядом
    sc_path = f"{WORK}/llm_flam_few_all_5502.npz"
    if os.path.exists(sc_path):
        d = np.load(sc_path, allow_pickle=True)
        m = dict(zip(d["id"].tolist(), d["score"].tolist()))
        base = np.array([m.get(i, 0.5) for i in f["id"]])
        print("  трудные негативы выбираются по скору текущей модели")
    else:
        base = np.random.default_rng(0).random(len(f))
        print("  ⚠ файла со скорами нет, трудные негативы выбраны случайно")

    tr_idx = build_train(f, tr_mask, base, a.neg_per_pos)

    tok = AutoTokenizer.from_pretrained(MODEL_ID)
    tok.padding_side = "right"
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    YES = tok.encode(" да", add_special_tokens=False)[0]
    NO = tok.encode(" нет", add_special_tokens=False)[0]
    print(f"  токены ответа: да={YES}, нет={NO}")

    class DS(torch.utils.data.Dataset):
        def __init__(self, rows):
            self.rows = rows
        def __len__(self):
            return len(self.rows)
        def __getitem__(self, k):
            r = f.iloc[self.rows[k]]
            ids = tok(chat(tok, messages(r["name"], r["description"])),
                      add_special_tokens=False)["input_ids"]
            ans = YES if r["label"] == 1 else NO
            ids = ids + [ans]
            labels = [-100] * (len(ids) - 1) + [ans]   # учим только сам ответ
            return {"input_ids": ids, "labels": labels}

    def collate(batch):
        n = max(len(b["input_ids"]) for b in batch)
        out = {"input_ids": [], "attention_mask": [], "labels": []}
        for b in batch:
            pad = n - len(b["input_ids"])
            out["input_ids"].append(b["input_ids"] + [tok.pad_token_id] * pad)
            out["attention_mask"].append([1] * len(b["input_ids"]) + [0] * pad)
            out["labels"].append(b["labels"] + [-100] * pad)
        return {k: torch.tensor(v) for k, v in out.items()}

    bnb = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4",
                             bnb_4bit_compute_dtype=torch.float16,
                             bnb_4bit_use_double_quant=True)
    model = AutoModelForCausalLM.from_pretrained(MODEL_ID, quantization_config=bnb,
                                                 device_map={"": 0})
    model = prepare_model_for_kbit_training(model, use_gradient_checkpointing=True)
    model = get_peft_model(model, LoraConfig(
        r=a.rank, lora_alpha=a.rank * 2, lora_dropout=0.05, bias="none",
        task_type="CAUSAL_LM",
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj"]))
    model.print_trainable_parameters()

    out_dir = f"{DRIVE}/lora_fold{a.fold}"

    # Состав TrainingArguments заметно менялся между версиями transformers
    # (в 5.x, например, нет warmup_ratio). Отбираем по фактической сигнатуре,
    # чтобы очередное переименование не роняло прогон целиком.
    import inspect
    wanted = dict(
        output_dir=out_dir, num_train_epochs=a.epochs,
        per_device_train_batch_size=1, gradient_accumulation_steps=8,
        learning_rate=a.lr, warmup_ratio=0.05, warmup_steps=10,
        lr_scheduler_type="cosine", fp16=True, logging_steps=20,
        save_steps=200, save_total_limit=2, report_to=[],
        gradient_checkpointing=True, optim="paged_adamw_8bit")
    allowed = set(inspect.signature(TrainingArguments.__init__).parameters)
    if "warmup_ratio" in allowed:
        wanted.pop("warmup_steps", None)
    else:
        wanted.pop("warmup_ratio", None)
    dropped = [k for k in wanted if k not in allowed]
    kwargs = {k: v for k, v in wanted.items() if k in allowed}
    if dropped:
        print(f"  эта версия transformers не знает: {dropped} — пропущены", flush=True)

    trainer = Trainer(
        model=model, train_dataset=DS(tr_idx), data_collator=collate,
        args=TrainingArguments(**kwargs))
    t0 = time.time()
    trainer.train()
    print(f"обучение заняло {(time.time()-t0)/60:.0f} мин")
    model.save_pretrained(out_dir)

    # --- оценка на отложенном фолде ---
    model.eval()
    va_idx = np.where(va_mask)[0]
    scores = np.zeros(len(va_idx))
    with torch.no_grad():
        for k, j in enumerate(va_idx):
            r = f.iloc[j]
            enc = tok(chat(tok, messages(r["name"], r["description"])),
                      return_tensors="pt", add_special_tokens=False).to(model.device)
            lg = model(**enc, use_cache=False).logits[0, -1].float()
            p = torch.softmax(lg, -1)
            scores[k] = (p[YES] / (p[YES] + p[NO]).clamp_min(1e-9)).item()
            if k % 200 == 0:
                print(f"  оценка {k}/{len(va_idx)}", flush=True)
    yv = y[va_mask]
    thr = np.linspace(0.01, 0.99, 197)
    best = max(f1_score(yv, (scores >= t).astype(int), zero_division=0) for t in thr)
    res = {"fold": a.fold, "auc": float(roc_auc_score(yv, scores)),
           "pr_auc": float(average_precision_score(yv, scores)), "f1_best": float(best),
           "n_val": int(len(yv)), "n_pos": int(yv.sum())}
    print("\n=== адаптер на отложенном фолде ===")
    print(json.dumps(res, ensure_ascii=False, indent=2))
    if os.path.exists(sc_path):
        b = base[va_mask]
        print(f"  для сравнения, ручной промпт: AUC={roc_auc_score(yv,b):.4f}  "
              f"PR-AUC={average_precision_score(yv,b):.4f}")
    np.savez(f"{DRIVE}/lora_fold{a.fold}_scores.npz",
             id=f["id"].values[va_mask], score=scores, label=yv)
    with open(f"{DRIVE}/lora_fold{a.fold}_result.json", "w") as fh:
        json.dump(res, fh, ensure_ascii=False, indent=2)


if __name__ == "__main__":
    main()
