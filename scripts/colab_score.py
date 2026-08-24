"""E-CUP 2026 — счёт скоров LLM и VLM на GPU (Google Colab).

Что делает и зачем:
  ШАГ 2  текстовая LLM в bf16 — та же модель и тот же промпт, что считались
         локально в 8 битах. Даёт скоры В ТОЙ ЖЕ ТОЧНОСТИ, что и контейнер,
         и заодно закрывает вопрос, не поехали ли значения из-за квантования.
  ШАГ 3  VLM по первой картинке товара — новый сигнал: по правилам многое
         видно только на фото (горелка С баллоном, мангал С углём в комплекте,
         набор, ВНУТРИ которого спички).

Считаем только категорию «Легковоспламеняющиеся» — 5502 товара. По БАД выигрыша
от этого нет, а это ещё 7469 товаров времени.

Ответ не генерируется: берём распределение первого токена и считаем
p(да)/(p(да)+p(нет)). Один forward вместо генерации.

Результат сохраняется кусками — Colab рвёт сессии, и терять час счёта нельзя.
"""

# ============ ШАГ 0. Зависимости (выполнить первым) ============
# !pip -q install "transformers>=4.57" accelerate pillow

import os, time, json, zipfile, urllib.request
os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
import numpy as np
import pandas as pd
import torch
from PIL import Image
from transformers import AutoTokenizer, AutoModelForCausalLM, AutoProcessor

DATA_URL = "https://storage.yandexcloud.net/ozon-ecup-2026/Quality/data.csv"
IMAGES_URL = "https://storage.yandexcloud.net/ozon-ecup-2026/Quality/images.zip"
WORK = "/content"
FLAM = "Легковоспламеняющиеся"
DEV = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# T4 (Turing, compute 7.5) не умеет bf16 аппаратно — там он эмулируется и всё
# ползёт. Берём fp16: к bf16 он куда ближе, чем 8-битное квантование, а вопрос
# про рассогласование точности всё равно закрывает.
if torch.cuda.is_available():
    _cap = torch.cuda.get_device_capability(0)
    DTYPE = torch.bfloat16 if _cap[0] >= 8 else torch.float16
    print("устройство:", torch.cuda.get_device_name(0), "| тип:", DTYPE)
else:
    DTYPE = torch.float32
    print("устройство: cpu")


def forward_last(model, enc):
    """Логиты только для последней позиции.

    Без этого lm_head считает их для ВСЕХ позиций промпта: батч 16 × 1300
    токенов × 152 тыс. словаря — это гигабайты и мгновенный OOM на T4.
    """
    try:
        return model(**enc, use_cache=False, logits_to_keep=1)
    except TypeError:
        try:
            return model(**enc, use_cache=False, num_logits_to_keep=1)
        except TypeError:
            return model(**enc, use_cache=False)

# ============ Промпты (дословно как в локальном прогоне) ============

RULES_FLAMMABLE = 'Ты модератор маркетплейса. Определи, является ли товар ЛЕГКОВОСПЛАМЕНЯЮЩИМСЯ по правилам площадки.\n\nТовар ЯВЛЯЕТСЯ легковоспламеняющимся, если:\n- Товар является самостоятельным источником воспламенения. К таким товарам относятся изделия, основное назначение которых — создание или поддержание открытого огня. Например, спички, зажигалки;\n- Товар содержит горючее вещество, легковоспламеняющиеся вещества или горючие газы;\n- В комплект товара входит легковоспламеняющийся товар.\n\nТовар НЕ ЯВЛЯЕТСЯ легковоспламеняющимся, если:\n- Товар не содержит источника воспламенения или горючего вещества. Устройство, предназначенное для использования с огнем или горючими веществами, само по себе не является легковоспламеняющимся. Например мангалы, грили, газовые плиты;\n- Легковоспламеняющимся является содержимое, а не сама конструкция. Товар не считается легковоспламеняющимся при отсутствии содержимого;\n- Источник воспламенения встроен в изделие;\n- Потенциально легковоспламеняющийся материал используется как компонент изделия. Если горючий материал используется только как часть другого изделия и не является самостоятельным товаром, товар не считается легковоспламеняющимся. Например, активированный уголь в фильтрах, уголь для рисования;\n- Легковоспламеняющийся предмет не входит в комплект.'

FEWSHOT_FLAMMABLE = 'Разбор пограничных случаев (так размечает площадка):\n- «Спички хозяйственные, блок 10 коробков» — да: самостоятельный источник огня.\n- «Сувенирная спичечница без спичек», «Держатель для спичек», «Контейнер для спичек» — нет: содержимого нет.\n- «Спичка вечная, огниво, брелок» — нет: источник воспламенения встроен в изделие.\n- «Газ бутан для заправки зажигалок, 250 мл» — да: горючий газ как самостоятельный товар.\n- «Бензин, топливо для зажигалок Zippo, 125 мл» — нет.\n- «Сухое горючее в таблетках, 10 шт» — нет.\n- «Растворитель, уайт-спирит, ацетон» — нет.\n- «Горелка газовая с пьезоподжигом», «Настольная газовая плита» — нет: баллон в комплект не входит.\n- «Мини-горелка с возможностью перезаправки», «Горелка туристическая с баллоном» — да: горючее в комплекте или внутри.\n- «Уголь древесный берёзовый», «Брикеты для гриля» — да: горючее вещество как самостоятельный товар.\n- «Уголь для рисования» — нет: горючий материал как компонент изделия.\n- «Мангал одноразовый, в комплекте уголь и решётка» — да: в комплект входит горючее.\n- «Мангал складной», «Набор шампуров» — нет: устройство для использования с огнём.\n- «Растопка, супер-роллы для розжига, разогреватель для розжига» — да.\n- «Цветной дым», «Дымовая шашка», «Хлопушка пиротехническая», «Бенгальская свеча» — да.\n- «Пневмохлопушка на сжатом воздухе» — нет: горючего вещества нет.\n- «Свечи для торта», «Свеча-фонтан» — да: изделие для создания открытого огня.\n- «Подсвечник», «Открытка с рисунком салюта» — нет.\n- «Подарочный или туристический набор, внутри спички или зажигалка» — да: в комплект входит легковоспламеняющийся товар.\n- «Дрова, уголь для кальяна в описании чужого товара» — нет, если сам товар не является горючим.'

QUESTION = 'Ответь строго одним словом: да или нет.'
MAX_NAME, MAX_DESC = 250, 1500
YES_FORMS = ['да', 'Да', ' да', ' Да']
NO_FORMS = ['нет', 'Нет', ' нет', ' Нет']


def build_messages(name, description, with_image=False, fewshot=True):
    desc = str(description).strip()
    if len(desc) > MAX_DESC:
        desc = desc[:MAX_DESC] + "…"
    card = f"Название: {str(name).strip()[:MAX_NAME]}\nОписание: {desc}"
    system = RULES_FLAMMABLE + ("\n\n" + FEWSHOT_FLAMMABLE if fewshot else "")
    if with_image:
        user = [{"type": "image"},
                {"type": "text", "text": f"{card}\n\nНа фото — этот товар. {QUESTION}"}]
    else:
        user = f"{card}\n\n{QUESTION}"
    return [{"role": "system", "content": system}, {"role": "user", "content": user}]


def answer_token_ids(tok):
    """id первых токенов «да»/«нет»; обрывки слов отбрасываем по декодированию."""
    out = []
    for forms, expect in ((YES_FORMS, "да"), (NO_FORMS, "нет")):
        ids = set()
        for f in forms:
            enc = tok.encode(f, add_special_tokens=False)
            if enc and tok.decode([int(enc[0])]).strip().lower() == expect:
                ids.add(int(enc[0]))
        out.append(sorted(ids))
    assert out[0] and out[1] and not (set(out[0]) & set(out[1])), "токены да/нет плохи"
    return out


def scores_from_logits(logits, yes, no):
    """Возвращает (скор, масса). Масса = p(да)+p(нет).

    Масса — обязательная диагностика. Если модель отвечает не «да/нет» (например
    промпт заканчивается внутри блока рассуждения), обе вероятности ничтожны,
    их отношение — чистый шум, и скор выглядит правдоподобно, будучи мусором.
    """
    p = torch.softmax(logits.float(), dim=-1)
    py = p[:, yes].sum(1)
    pn = p[:, no].sum(1)
    mass = (py + pn)
    return (py / mass.clamp_min(1e-9)).cpu().numpy(), mass.cpu().numpy()


def chat_prompt(tok, messages):
    """Промпт без режима рассуждения — иначе первый токен не «да»/«нет»."""
    try:
        return tok.apply_chat_template(messages, add_generation_prompt=True,
                                       tokenize=False, enable_thinking=False)
    except TypeError:
        return tok.apply_chat_template(messages, add_generation_prompt=True, tokenize=False)


def load_to_gpu(cls, model_id):
    """Грузить веса сразу на видеокарту, минуя полную копию в оперативке.

    `from_pretrained(...).to(cuda)` сначала разворачивает всю модель в RAM.
    Для 4B это ~8 ГБ при ~12.7 ГБ у бесплатного Colab — процесс убивают на
    середине загрузки. device_map кладёт тензоры на GPU по мере чтения.
    """
    import gc
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
        for kw in ({"device_map": {"": 0}, "low_cpu_mem_usage": True},
                   {"device_map": "auto", "low_cpu_mem_usage": True},
                   {"low_cpu_mem_usage": True}):
            try:
                m = cls.from_pretrained(model_id, dtype=DTYPE, **kw)
                if not hasattr(m, "hf_device_map"):
                    m = m.to(DEV)
                print(f"  веса загружены: {kw}", flush=True)
                return m.eval()
            except (TypeError, ValueError, ImportError) as e:
                print(f"  вариант {kw} не подошёл: {type(e).__name__}", flush=True)
    return cls.from_pretrained(model_id, dtype=DTYPE).to(DEV).eval()


# ============ ШАГ 1. Данные ============

def fetch(need_images=True):
    csv = f"{WORK}/data.csv"
    if not os.path.exists(csv):
        print("качаю data.csv …"); urllib.request.urlretrieve(DATA_URL, csv)
    if need_images and not os.path.isdir(f"{WORK}/images"):
        zp = f"{WORK}/images.zip"
        if not os.path.exists(zp):
            print("качаю images.zip (9.2 ГБ, ~5-10 мин) …")
            urllib.request.urlretrieve(IMAGES_URL, zp)
        print("распаковываю …")
        with zipfile.ZipFile(zp) as z:
            z.extractall(WORK)
    df = pd.read_csv(csv)
    df = df.drop(columns=[c for c in df.columns if c.startswith("Unnamed")], errors="ignore")
    df["name"] = df["name"].fillna(""); df["description"] = df["description"].fillna("")
    f = df[df.category == FLAM].sort_values("id").reset_index(drop=True)
    print(f"легковоспламеняющихся: {len(f)}, позитивов {int(f.label.sum())}")
    return f


def image_path(pid):
    for root in (f"{WORK}/images/{pid}", f"{WORK}/images/images/{pid}"):
        if os.path.isdir(root):
            files = sorted(os.listdir(root))
            if files:
                return os.path.join(root, files[0])
    return None


def save(path, ids, scores, done, masses=None):
    np.savez(path, id=np.asarray(ids), score=np.asarray(scores), done=done,
             mass=np.asarray(masses if masses is not None else []))
    print(f"  сохранено {done}/{len(ids)} -> {path}", flush=True)


# ============ ШАГ 2. Текстовая LLM в bf16 ============

def run_text(f, model_id="Qwen/Qwen3.5-4B", batch=8, out=f"{WORK}/llm_flam_bf16.npz"):
    tok = AutoTokenizer.from_pretrained(model_id)
    tok.padding_side = "left"
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    yes, no = answer_token_ids(tok)
    model = load_to_gpu(AutoModelForCausalLM, model_id)

    prompts = [chat_prompt(tok, build_messages(r.name, r.description))
               for r in f.itertuples()]
    order = np.argsort([len(p) for p in prompts])      # похожие длины в один батч
    scores = np.zeros(len(prompts)); masses = np.zeros(len(prompts)); t0 = time.time()
    with torch.no_grad():
        for i in range(0, len(order), batch):
            idx = order[i:i + batch]
            enc = tok([prompts[j] for j in idx], return_tensors="pt",
                      padding=True, add_special_tokens=False).to(DEV)
            out_ = forward_last(model, enc)
            scores[idx], masses[idx] = scores_from_logits(out_.logits[:, -1, :], yes, no)
            if i == 0:
                m = float(np.median(masses[idx]))
                print(f"  проверка: масса да/нет = {m:.3f}, "
                      f"доля «да» = {(scores[idx] > 0.5).mean():.0%}", flush=True)
                if m < 0.5:
                    raise RuntimeError(
                        f"масса да/нет всего {m:.3f} — модель отвечает не по формату. "
                        "Скоры были бы мусором, прогон остановлен.")
            if (i // batch) % 20 == 0:
                el = time.time() - t0
                print(f"  {i+len(idx)}/{len(order)}  {el/(i+len(idx)):.3f} с/товар  "
                      f"осталось ~{el/(i+len(idx))*(len(order)-i-len(idx))/60:.1f} мин", flush=True)
                save(out, f["id"].values, scores, i + len(idx))
    save(out, f["id"].values, scores, len(order), masses)
    print(f"  итог: масса медиана {np.median(masses):.3f}, "
          f"доля score>0.5 = {(scores > 0.5).mean():.1%}")
    del model
    import gc; gc.collect(); torch.cuda.empty_cache()
    return scores


# ============ ШАГ 3. VLM по первой картинке ============

def run_vlm(f, model_id="Qwen/Qwen3-VL-2B-Instruct", batch=4, max_side=512,
            out=f"{WORK}/vlm_flam.npz"):
    # Класс для VLM назывался по-разному в разных версиях transformers
    VLM = None
    for nm in ("AutoModelForImageTextToText", "AutoModelForVision2Seq",
               "Qwen3VLForConditionalGeneration"):
        try:
            VLM = getattr(__import__("transformers", fromlist=[nm]), nm)
            print(f"  класс VLM: {nm}", flush=True)
            break
        except AttributeError:
            continue
    if VLM is None:
        raise ImportError("не найден класс для загрузки VLM")
    proc = AutoProcessor.from_pretrained(model_id)
    tok = proc.tokenizer
    tok.padding_side = "left"
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    yes, no = answer_token_ids(tok)
    model = load_to_gpu(VLM, model_id)

    scores = np.zeros(len(f)); masses = np.zeros(len(f)); t0 = time.time()
    with torch.no_grad():
        for i in range(0, len(f), batch):
            sub = f.iloc[i:i + batch]
            texts, images = [], []
            for r in sub.itertuples():
                p = image_path(r.id)
                im = Image.open(p).convert("RGB") if p else Image.new("RGB", (64, 64))
                im.thumbnail((max_side, max_side))       # меньше визуальных токенов
                images.append(im)
                texts.append(chat_prompt(
                    proc, build_messages(r.name, r.description, with_image=True)))
            enc = proc(text=texts, images=images, return_tensors="pt", padding=True).to(DEV)
            out_ = forward_last(model, enc)
            scores[i:i + len(sub)], masses[i:i + len(sub)] = scores_from_logits(
                out_.logits[:, -1, :], yes, no)
            if i == 0:
                m = float(np.median(masses[:len(sub)]))
                print(f"  проверка: масса да/нет = {m:.3f}, "
                      f"доля «да» = {(scores[:len(sub)] > 0.5).mean():.0%}", flush=True)
                if m < 0.5:
                    raise RuntimeError(
                        f"масса да/нет всего {m:.3f} — VLM отвечает не по формату, "
                        "прогон остановлен.")
            if (i // batch) % 20 == 0:
                el = time.time() - t0
                print(f"  {i+len(sub)}/{len(f)}  {el/(i+len(sub)):.3f} с/товар  "
                      f"осталось ~{el/(i+len(sub))*(len(f)-i-len(sub))/60:.1f} мин", flush=True)
                save(out, f["id"].values, scores, i + len(sub))
    save(out, f["id"].values, scores, len(f), masses)
    print(f"  итог: масса медиана {np.median(masses):.3f}, "
          f"доля score>0.5 = {(scores > 0.5).mean():.1%}")
    return scores


# ============ ШАГ 4. Скрытые состояния для обучаемой головы ============

def run_embed(f, model_id="Qwen/Qwen3.5-4B", batch=4, out=f"{WORK}/emb_flam.npy"):
    """Вектор последнего токена промпта для каждого товара.

    Зачем: промпт с правилами задаёт модели вопрос, а мы вместо её ответа берём
    внутреннее представление. Поверх него локально обучается логрег на метках —
    он выучит конвенции площадки сам, вместо двадцати правил, выписанных руками.
    Дешёвая проверка той же гипотезы, что и LoRA: один проход вместо часов
    обучения.
    """
    tok = AutoTokenizer.from_pretrained(model_id)
    tok.padding_side = "left"
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    model = load_to_gpu(AutoModelForCausalLM, model_id)

    # Разбор пограничных случаев нужен, чтобы модель верно ответила «да/нет».
    # Для представления он бесполезен и лишь удваивает длину промпта.
    prompts = [chat_prompt(tok, build_messages(r.name, r.description, fewshot=False))
               for r in f.itertuples()]
    order = np.argsort([len(p) for p in prompts])
    emb = None
    t0 = time.time()
    with torch.no_grad():
        for i in range(0, len(order), batch):
            idx = order[i:i + batch]
            enc = tok([prompts[j] for j in idx], return_tensors="pt",
                      padding=True, add_special_tokens=False).to(DEV)
            # Только выход базовой модели: output_hidden_states хранит состояния
            # ВСЕХ 36 слоёв (≈2 ГБ на батч), а lm_head тут вообще не нужен.
            base = getattr(model, "model", model)
            out_ = base(**enc, use_cache=False)
            h = out_.last_hidden_state[:, -1, :].float().cpu().numpy()
            if emb is None:
                emb = np.zeros((len(prompts), h.shape[1]), dtype=np.float32)
                print(f"  размерность вектора: {h.shape[1]}", flush=True)
            emb[idx] = h
            if (i // batch) % 20 == 0:
                el = time.time() - t0
                print(f"  {i+len(idx)}/{len(order)}  "
                      f"осталось ~{el/(i+len(idx))*(len(order)-i-len(idx))/60:.1f} мин",
                      flush=True)
                np.save(out, emb)
    np.save(out, emb)
    np.save(f"{WORK}/emb_flam_ids.npy", f["id"].values)
    print(f"  сохранено: {out}  {emb.shape}")
    return emb


# ============ ЗАПУСК ============
if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--only", choices=["vlm", "text", "both", "embed"], default="embed",
                    help="что считать; по умолчанию только VLM — это новый сигнал")
    a = ap.parse_args()

    f = fetch(need_images=a.only in ("vlm", "both"))
    if a.only == "embed":
        run_embed(f)
        print("\nСкачать:  files.download('/content/emb_flam.npy')")
        raise SystemExit(0)
    if a.only in ("text", "both"):
        s_text = run_text(f)
        print("текст готов, доля score>0.5 =", (s_text > 0.5).mean())
    if a.only in ("vlm", "both"):
        s_vlm = run_vlm(f)
        print("VLM готов, доля score>0.5 =", (s_vlm > 0.5).mean())
    print("\nСкачать файлы:")
    print("  from google.colab import files")
    print("  files.download('/content/llm_flam_bf16.npz')")
    print("  files.download('/content/vlm_flam.npz')")
