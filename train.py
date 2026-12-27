#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Дообучение Кушки (ruGPT-2 small) на локальном компьютере.

Перенесённый из Google Colab скрипт: тот же формат диалогов «Ты: ... / Кушка: ...»
и те же гиперпараметры (lr=1.5e-5, batch=16, max_length=140, warmup=100).
Отличия от Colab-версии:

  * нет установки пакетов (!pip install) и Google Диска — всё сохраняется локально;
  * модель берётся из папки проекта (или из ./kushka_dumb_cat, если она уже обучена);
  * результат сохраняется в ./kushka_dumb_cat и упаковывается в ./kushka_dumb_cat.zip;
  * число эпох: по умолчанию 4 вместо 12 (обучение ~40–60 минут, а не 2–3 часа);
    при запуске скрипт спрашивает, сколько эпох обучать (2 / 4 / 8 / своё число),
    либо можно сразу указать флагом --epochs N — тогда вопрос не задаётся;
  * в конце печатается пробный ответ обученной Кушки;

К 5 частям из Colab-скрипта добавлены ещё 5 датасетов с Hugging Face (все — русский язык):
  * Den4ikAI/russian_dialogues              (MIT)        — 1 500 бытовых диалогов;
  * Den4ikAI/russian_instructions_2         (MIT)        — 1 000 коротких вопросов-ответов;
  * Expotion/russian-facts-qa               (CC-BY-SA-4) —   800 вопросов о фактах;
  * IgorVolochay/russian_jokes              (MIT)        —   800 анекдотов;
  * NelvoraAI/russian-math-dialogues        (Apache-2.0) —   400 текстовых задач по математике.

Итого ≈14 500 примеров (было ≈10 000).

Перед запуском должны быть установлены библиотеки обучения:
    pip install -U transformers datasets accelerate trl
(они уже добавлены в requirements-train.txt).

Запуск:
    python train.py                     # спросит число эпох (Enter = 4, ~40–60 минут на GTX 1660 SUPER)
    python train.py --epochs 2          # быстро (~20–30 минут), без вопроса
    python train.py --epochs 8          # глубже (~1,5–2 часа)
    python train.py --limit 100         # маленькая выборка для проверки
    python train.py --max-steps 5       # просто проверить, что всё работает
    python train.py --help              # все параметры
"""

from __future__ import annotations

import argparse
import gc
import os
import random
import re
import sys
import time
import zipfile
from pathlib import Path

os.environ.setdefault("WANDB_DISABLED", "true")
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")

SCRIPT_DIR = Path(__file__).resolve().parent

# Сколько эпох обучать по умолчанию (в Colab было 12 — это 2–3 часа на GTX 1660 SUPER).
DEFAULT_EPOCHS = 4

try:
    import torch
    from datasets import Dataset, load_dataset
    from transformers import AutoModelForCausalLM, AutoTokenizer
    from trl import SFTConfig, SFTTrainer
except ImportError as e:  # noqa: BLE001
    print(
        "Не установлены библиотеки для обучения: " + str(e) + "\n"
        "Установите их один раз:\n"
        "  pip install -U transformers datasets accelerate trl",
        file=sys.stderr,
    )
    sys.exit(1)


# --------------------------------------------------------------------------
# Данные (те же источники и фильтры, что в Colab-скрипте)
# --------------------------------------------------------------------------

NOISE_FILTER = re.compile(
    r"(http|www\.|=D|:D|\(с\)|!!1|\*|\.\.\.|—\s*—|\?\?)",
    re.IGNORECASE,
)

# --- ЧАСТЬ 3: Дерзкий кошачий лор Кушки ---
CAT_LORE = [
    ("Привет", "Мяу, кожаный! Гони пельмени или я устрою ночной тыгыдык."),
    ("Кто ты?", "Я тупенькая кошка Кушка, у меня лапки и одна извилина."),
    ("Как тебя зовут?", "Кушка я! Великий повелитель пустой миски и картонной коробки."),
    ("Как дела?", "Норм, весь день смотрела в стену и думала о сосиске."),
    ("Что делаешь?", "Лижу лапу и думаю, как захватить холодильник, пока ты спишь."),
    ("Ты тупая?", "У меня лапки и пол-извилины в аренду, отстань, мяу!"),
    ("В чём смысл жизни?", "Скинуть кружку со стола и лечь спать с умным видом."),
    ("Хочешь есть?", "Я кошка, я в состоянии вечного голода, даже когда жру прямо сейчас!"),
    ("Где ты?", "В коробке из-под пылесоса, я теперь танк, пыщ-пыщ, мяу!"),
    ("Помоги мне", "Могу только поорать на тебя в 4 утра, устраивает?"),
    ("Ты классная", "Я знаю, кожаный, теперь иди и погладь меня за ушком!"),
    ("Пока", "Вали, кожаный, мне надо срочно поспать восемнадцать часов подряд."),
]

# --- ЧАСТЬ 5: Стихи ---
POEMS = [
    "Я пушистый серый кот,\nУ меня пустой живот.\nДай скорее колбасы,\nА не то намокнут псы!",
    "Ночью бегаю по дому,\nНе даю поспать никому.\nТыгыдык-тыгыдык-тык,\nВот такой кошачий бзик!",
    "На столе стояла кружка,\nПодошла к ней кошка Кушка.\nЛапкой сделала толчок —\nИ разбился чайничок!",
    "У меня одна извилина,\nВся в пельменях запылена.\nЯ не думаю ни дня,\nПокорми скорей меня!",
]
POEM_REQS = ["Напиши стих", "Сочини стихотворение", "Расскажи стишок", "Придумай стих"]


def _cap(n: int, limit: int) -> int:
    """Сколько примеров брать из части: n, а при --limit — не больше limit."""
    return min(n, limit) if limit and limit > 0 else n


def collect_dialogues(tokenizer, limit: int, skip: int) -> list[str]:
    """ЧАСТЬ 1: 6 000 свежих внятных диалогов (пропускаем первые 60 000)."""
    eos = tokenizer.eos_token
    target = _cap(6000, limit)
    samples: list[str] = []
    ds = load_dataset("Den4ikAI/russian_dialogues_2", split="train", streaming=True).skip(skip)
    for row in ds:
        replicas = row.get("sample", [])
        if not isinstance(replicas, list) or len(replicas) < 2:
            continue
        lines: list[str] = []
        bad = False
        for i, text in enumerate(replicas[:4]):
            clean = str(text).strip().replace("\n", " ")
            if len(clean) < 5 or len(clean) > 110 or NOISE_FILTER.search(clean):
                bad = True
                break
            clean = clean[0].upper() + clean[1:]
            lines.append(f"{'Ты' if i % 2 == 0 else 'Кушка'}: {clean}")
        if not bad and len(lines) >= 2:
            samples.append("\n".join(lines) + eos)
            if len(samples) >= target:
                break
    return samples


def _meme_text(row) -> str:
    """Достаёт текст шутки из строки датасета мемов.

    В актуальной версии датасета первый столбец — conversations (список реплик
    human/gpt), поэтому берём ответ gpt. Если структура другая — первое поле.
    """
    conv = row.get("conversations")
    if isinstance(conv, list) and conv:
        for msg in reversed(conv):
            if isinstance(msg, dict) and msg.get("from") == "gpt":
                return str(msg.get("value", "")).strip()
        return ""
    for value in row.values():
        return str(value).strip()
    return ""


def collect_memes(tokenizer, limit: int, start: int = 4000, max_scan: int = 45000) -> list[str]:
    """ЧАСТЬ 2: Мемы ВК (~900 шт.). Начинаем с 4000-й строки, как в Colab-скрипте.

    Раньше отрезок заканчивался на 6500-й строке; в текущей версии датасета
    подходящих коротких шуток там всего ~100, поэтому просматриваем дальше,
    пока не наберём 900 (или не кончится max_scan строк).
    """
    eos = tokenizer.eos_token
    target = _cap(900, limit)
    samples: list[str] = []
    ds = load_dataset("samedad/mem-and-russian-jokes-dataset", split="train", streaming=True).skip(start)
    for i, row in enumerate(ds):
        if i >= max_scan:
            break
        m = _meme_text(row)
        if 10 < len(m) < 110 and "\n" not in m and not NOISE_FILTER.search(m):
            samples.append(f"Ты: Выдай прикол\nКушка: {m} Мяу!{eos}")
            if len(samples) >= target:
                break
    return samples


def collect_dvach(tokenizer, limit: int, start: int = 4000, max_scan: int = 2500) -> list[str]:
    """ЧАСТЬ 2: Сленг Двача (~600 шт.), начиная с 4000-й строки (отрезок 4000:6500).

    В актуальной версии датасета Hrukanina/2ch-dataset-for-llama осталась одна
    колонка text (короткие посты) вместо пар instruction/output. Если пары
    «вопрос-ответ» есть — используем их как раньше; если только text — берём
    короткие посты как обычный текст, чтобы Кушка набрала разговорного стиля.
    """
    eos = tokenizer.eos_token
    target = _cap(600, limit)
    samples: list[str] = []
    ds = load_dataset("Hrukanina/2ch-dataset-for-llama", split="train", streaming=True).skip(start)
    for i, row in enumerate(ds):
        if i >= max_scan:
            break
        if "output" in row or "response" in row:
            q = str(row.get("instruction") or row.get("input") or "").strip()
            a = str(row.get("output") or row.get("response") or "").strip()
            if 4 < len(q) < 110 and 4 < len(a) < 110 and not NOISE_FILTER.search(q) and not NOISE_FILTER.search(a):
                samples.append(f"Ты: {q}\nКушка: {a}{eos}")
        else:
            text = str(row.get("text") or "").strip().replace("\n", " ")
            if 4 < len(text) < 110 and not NOISE_FILTER.search(text):
                samples.append(text + eos)
        if len(samples) >= target:
            break
    return samples


# --------------------------------------------------------------------------
# Дополнительные датасеты с Hugging Face (добавлены к 5 частям из Colab)
# --------------------------------------------------------------------------

def collect_everyday_dialogues(tokenizer, limit: int, target: int = 1500,
                               start: int = 30000, max_scan: int = 60000) -> list[str]:
    """Бытовые диалоги из Den4ikAI/russian_dialogues (MIT).

    Короткие пары «вопрос — ответ» из повседневной речи: делает Кушку живее
    в обычном разговоре («как дела?», «что делаешь?» и т. п.).
    """
    eos = tokenizer.eos_token
    want = _cap(target, limit)
    samples: list[str] = []
    ds = load_dataset("Den4ikAI/russian_dialogues", split="train", streaming=True).skip(start)
    for i, row in enumerate(ds):
        if i >= max_scan:
            break
        q = str(row.get("question", "")).strip().replace("\n", " ")
        a = str(row.get("answer", "")).strip().replace("\n", " ")
        if (5 <= len(q) <= 100 and 3 <= len(a) <= 120
                and not NOISE_FILTER.search(q) and not NOISE_FILTER.search(a)):
            q = q[0].upper() + q[1:]
            samples.append(f"Ты: {q}\nКушка: {a}{eos}")
            if len(samples) >= want:
                break
    return samples


def collect_qa(tokenizer, limit: int, target: int = 1000,
               start: int = 0, max_scan: int = 15000) -> list[str]:
    """Короткие вопросы-ответы из Den4ikAI/russian_instructions_2 (MIT).

    Общие вопросы («что делать, если...», «как...», «почему...») с короткими
    ответами, которые целиком помещаются в контекст 140 токенов.
    """
    eos = tokenizer.eos_token
    want = _cap(target, limit)
    samples: list[str] = []
    ds = load_dataset("Den4ikAI/russian_instructions_2", split="train", streaming=True).skip(start)
    for i, row in enumerate(ds):
        if i >= max_scan:
            break
        q = str(row.get("question", "")).strip().replace("\n", " ")
        a = str(row.get("answer", "")).strip().replace("\n", " ")
        if (5 <= len(q) <= 110 and 5 <= len(a) <= 230 and len(q) + len(a) <= 330
                and not NOISE_FILTER.search(q) and not NOISE_FILTER.search(a)):
            if q and q[0].islower():
                q = q[0].upper() + q[1:]
            samples.append(f"Ты: {q}\nКушка: {a}{eos}")
            if len(samples) >= want:
                break
    return samples


def collect_facts(tokenizer, limit: int, target: int = 800,
                  start: int = 0, max_scan: int = 2000) -> list[str]:
    """Вопросы о фактах из Expotion/russian-facts-qa (CC-BY-SA-4.0).

    «Кто такой...», «Когда...», «Какой город...» — короткие энциклопедические
    ответы, расширяют кругозор и словарный запас Кушки.
    """
    eos = tokenizer.eos_token
    want = _cap(target, limit)
    samples: list[str] = []
    ds = load_dataset("Expotion/russian-facts-qa", split="train", streaming=True).skip(start)
    for i, row in enumerate(ds):
        if i >= max_scan:
            break
        q = str(row.get("q", "")).strip().replace("\n", " ")
        a = str(row.get("a", "")).strip().replace("\n", " ")
        if (8 <= len(q) <= 110 and 10 <= len(a) <= 220 and len(q) + len(a) <= 320
                and not NOISE_FILTER.search(q) and not NOISE_FILTER.search(a)):
            if q and q[0].islower():
                q = q[0].upper() + q[1:]
            samples.append(f"Ты: {q}\nКушка: {a}{eos}")
            if len(samples) >= want:
                break
    return samples


def collect_anecdotes(tokenizer, limit: int, target: int = 800,
                      start: int = 0, max_scan: int = 3000) -> list[str]:
    """Анекдоты из IgorVolochay/russian_jokes (MIT).

    Формат как у мемов: «Ты: Расскажи анекдот / Кушка: <шутка> Мяу!».
    """
    eos = tokenizer.eos_token
    want = _cap(target, limit)
    samples: list[str] = []
    ds = load_dataset("IgorVolochay/russian_jokes", split="train", streaming=True).skip(start)
    for i, row in enumerate(ds):
        if i >= max_scan:
            break
        t = str(row.get("text", "")).strip()
        if 15 <= len(t) <= 170 and "\n" not in t and not NOISE_FILTER.search(t):
            samples.append(f"Ты: Расскажи анекдот\nКушка: {t} Мяу!{eos}")
            if len(samples) >= want:
                break
    return samples


def collect_math_word_problems(tokenizer, limit: int, target: int = 400,
                               start: int = 0, max_scan: int = 11277) -> list[str]:
    """Текстовые задачи из NelvoraAI/russian-math-dialogues (Apache-2.0).

    Датасет содержит диалоги user/assistant: в assistant лежит длинное пошаговое
    решение. Для маленькой Кушки (max_length=140) берём только первую строку
    ответа — короткий итог, например «У Рику 2125 стикеров.» — и убираем
    markdown-разметку. Задачи со сложными формулами (LaTeX) пропускаем.
    """
    eos = tokenizer.eos_token
    want = _cap(target, limit)
    samples: list[str] = []
    ds = load_dataset("NelvoraAI/russian-math-dialogues", split="train", streaming=True).skip(start)
    for i, row in enumerate(ds):
        if i >= max_scan:
            break
        user, asst = "", ""
        for m in row.get("messages", []):
            if not isinstance(m, dict):
                continue
            role = m.get("role")
            if role == "user" and not user:
                user = str(m.get("content", "")).strip().replace("\n", " ")
            elif role == "assistant" and not asst:
                asst = str(m.get("content", "")).strip()
        if not user or not asst:
            continue
        answer = asst.split("\n")[0].strip().replace("**", "")
        if len(answer) > 140:
            cut = answer.find(". ")
            if cut != -1:
                answer = answer[:cut + 1]
        if any(ch in answer for ch in ("\\", "$", "{", "}")) or any(ch in user for ch in ("\\", "$", "{", "}")):
            continue
        if user[0].islower():
            user = user[0].upper() + user[1:]
        if (10 <= len(user) <= 140 and 4 <= len(answer) <= 130
                and not NOISE_FILTER.search(user) and not NOISE_FILTER.search(answer)):
            samples.append(f"Ты: {user}\nКушка: {answer}{eos}")
            if len(samples) >= want:
                break
    return samples


def collect_lore(tokenizer, limit: int) -> list[str]:
    """ЧАСТЬ 3: Дерзкий кошачий лор Кушки (~1 800 шт.)."""
    eos = tokenizer.eos_token
    samples = [f"Ты: {u}\nКушка: {b}{eos}" for u, b in CAT_LORE * 150]
    return samples[: _cap(len(samples), limit)]


def collect_math(tokenizer, limit: int) -> list[str]:
    """ЧАСТЬ 4: Математика (400 шт.)."""
    eos = tokenizer.eos_token
    target = _cap(400, limit)
    samples: list[str] = []
    for _ in range(target):
        a, b = random.randint(1, 50), random.randint(1, 50)
        if a < b:
            a, b = b, a
        c, d = random.randint(2, 10), random.randint(2, 10)
        op = random.choice(["+", "-", "*"])
        if op == "+":
            samples.append(f"Ты: Сколько будет {a} + {b}?\nКушка: Будет {a + b}, я на когтях посчитала, мяу!{eos}")
        elif op == "-":
            samples.append(f"Ты: Сколько будет {a} - {b}?\nКушка: Получается {a - b}, даже без калькулятора, мяу!{eos}")
        else:
            samples.append(f"Ты: Сколько будет {c} * {d}?\nКушка: Это будет {c * d}, легко для кошки!{eos}")
    return samples


def collect_poems(tokenizer, limit: int) -> list[str]:
    """ЧАСТЬ 5: Стихи (300 шт.)."""
    eos = tokenizer.eos_token
    target = _cap(300, limit)
    samples = [
        f"Ты: {random.choice(POEM_REQS)}\nКушка:\n{random.choice(POEMS)}{eos}"
        for _ in range(target)
    ]
    return samples


def build_dataset(tokenizer, args) -> Dataset:
    """Собирает все части, перемешивает и возвращает датасет с колонкой text."""
    t0 = time.time()
    parts: list[str] = []

    def add(title: str, fn, *fn_args) -> None:
        t1 = time.time()
        print(title, flush=True)
        samples = fn(tokenizer, args.limit, *fn_args)
        parts.extend(samples)
        print(f"     примеров: {len(samples)}  [{time.time() - t1:.1f} с]", flush=True)

    # --- 5 частей из исходного Colab-скрипта ---
    add(f"1/8. Собираю свежие внятные диалоги... (пропускаю {args.dialog_skip})",
        collect_dialogues, args.dialog_skip)
    add("2/8. Добавляю свежие мемы и Двач...", collect_memes)
    add("     ...и посты Двача...", collect_dvach)

    # --- Новые датасеты с Hugging Face ---
    add("3/8. Добавляю бытовые диалоги (Den4ikAI/russian_dialogues)...", collect_everyday_dialogues)
    add("4/8. Добавляю короткие вопросы-ответы (Den4ikAI/russian_instructions_2)...", collect_qa)
    add("5/8. Добавляю вопросы о фактах (Expotion/russian-facts-qa)...", collect_facts)
    add("6/8. Добавляю анекдоты (IgorVolochay/russian_jokes)...", collect_anecdotes)
    add("7/8. Добавляю текстовые задачи (NelvoraAI/russian-math-dialogues)...", collect_math_word_problems)

    # --- Характер, математика и стихи из исходного Colab-скрипта ---
    add("8/8. Укрепляю характер дерзкой кошки Кушки...", collect_lore)
    add("     ...математику...", collect_math)
    add("     ...и стихи...", collect_poems)

    all_samples = parts
    print(f"Всего собрано: {len(all_samples)} примеров за {time.time() - t0:.1f} с.", flush=True)
    return Dataset.from_dict({"text": all_samples}).shuffle(seed=args.seed)


# --------------------------------------------------------------------------
# Модель и обучение
# --------------------------------------------------------------------------

def resolve_model_path(arg: str | None) -> str:
    """Откуда брать базовую Кушку.

    Приоритет: --model-dir → уже обученная ./kushka_dumb_cat → модель в папке
    проекта (model.safetensors рядом с train.py) → скачать с Hugging Face.
    """
    if arg:
        return arg
    trained = SCRIPT_DIR / "kushka_dumb_cat"
    if (trained / "model.safetensors").is_file():
        return str(trained)
    if (SCRIPT_DIR / "model.safetensors").is_file():
        return str(SCRIPT_DIR)
    return "ai-forever/rugpt3small_based_on_gpt2"


def make_trainer(model, tokenizer, train_raw, args, batch_size: int, model_output: Path):
    training_args = SFTConfig(
        output_dir=str(model_output.parent / "kushka_checkpoints"),
        dataset_text_field="text",
        max_length=args.max_length,
        num_train_epochs=args.epochs,
        per_device_train_batch_size=batch_size,
        learning_rate=args.lr,
        warmup_steps=args.warmup_steps,
        fp16=torch.cuda.is_available(),
        save_strategy="no",
        logging_steps=args.logging_steps,
        report_to="none",
        seed=args.seed,
        max_steps=args.max_steps if args.max_steps > 0 else -1,
        dataloader_num_workers=0,
    )
    return SFTTrainer(
        model=model,
        args=training_args,
        train_dataset=train_raw,
        processing_class=tokenizer,
    )


def train_with_oom_fallback(model_path: str, tokenizer, train_raw, args, model_output: Path):
    """Запускает обучение; при нехватке видеопамяти сам уменьшает batch size."""
    batch_size = max(1, args.batch_size)
    while True:
        t0 = time.time()
        print(f"Загружаю модель из: {model_path} (batch_size={batch_size})...", flush=True)
        model = AutoModelForCausalLM.from_pretrained(model_path)
        trainer = make_trainer(model, tokenizer, train_raw, args, batch_size, model_output)
        try:
            print(f"Запускаю обучение: {args.epochs:g} эпох, lr={args.lr:g}, "
                  f"max_length={args.max_length}, batch={batch_size}, "
                  f"fp16={torch.cuda.is_available()}", flush=True)
            trainer.train()
            return model, batch_size, time.time() - t0
        except RuntimeError as e:  # noqa: PERF203
            msg = str(e).lower()
            if "out of memory" not in msg or batch_size <= 1:
                raise
            print(f"[!] Не хватило видеопамяти при batch_size={batch_size} — "
                  f"пробую batch_size={batch_size // 2}...", file=sys.stderr, flush=True)
            del trainer
            del model
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
            batch_size //= 2


def sample_reply(model, tokenizer, prompt: str = "Ты: Привет\nКушка:", max_new_tokens: int = 40) -> str:
    """Пробный ответ дообученной Кушки (как в чате)."""
    model.eval()
    device = next(model.parameters()).device
    inputs = tokenizer(prompt, return_tensors="pt").to(device)
    with torch.no_grad():
        out = model.generate(
            **inputs,
            max_new_tokens=max_new_tokens,
            do_sample=True,
            temperature=0.65,
            top_k=35,
            top_p=0.82,
            repetition_penalty=1.3,
            pad_token_id=tokenizer.pad_token_id if tokenizer.pad_token_id is not None else tokenizer.eos_token_id,
            eos_token_id=tokenizer.eos_token_id,
        )
    new_ids = out[0][inputs["input_ids"].shape[1]:]
    return tokenizer.decode(new_ids, skip_special_tokens=True).strip()


def make_zip(save_path: Path) -> Path:
    """Пакует папку с моделью в <output_dir>.zip (замена !zip из Colab)."""
    zip_path = SCRIPT_DIR / (save_path.name + ".zip")
    with zipfile.ZipFile(zip_path, "w", zipfile.ZIP_DEFLATED, compresslevel=3) as zf:
        for f in sorted(save_path.rglob("*")):
            if f.is_file():
                zf.write(f, Path(save_path.name) / f.relative_to(save_path))
    return zip_path


# --------------------------------------------------------------------------
# Аргументы командной строки
# --------------------------------------------------------------------------

def ask_epochs(default: float = DEFAULT_EPOCHS) -> float:
    """Спрашивает у пользователя число эпох (Enter — значение по умолчанию)."""
    print("\nСколько эпох обучать Кушку?")
    print("  1 — быстро    (2 эпохи, ~20–30 минут)")
    print(f"  2 — стандарт  ({default:g} эпохи, ~40–60 минут)")
    print("  3 — глубоко   (8 эпох, ~1,5–2 часа)")
    print("  или введите своё число эпох (например, 5)")
    try:
        ans = input(f"Ваш выбор [Enter = {default:g}]: ").strip().replace(",", ".")
    except (EOFError, KeyboardInterrupt):
        print()
        return default
    if not ans:
        return default
    presets = {"1": 2.0, "2": float(default), "3": 8.0}
    if ans in presets:
        return presets[ans]
    try:
        value = float(ans)
        if value <= 0:
            raise ValueError
        return value
    except ValueError:
        print(f"Не понял «{ans}» — использую {default:g} эпох.")
        return default


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="train.py",
        description="Дообучение Кушки (ruGPT-2 small) на локальных данных из Hugging Face.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    p.add_argument("--model-dir", default=None,
                   help="папка с базовой моделью (по умолчанию: ./kushka_dumb_cat, иначе папка проекта)")
    p.add_argument("--output-dir", default=str(SCRIPT_DIR / "kushka_dumb_cat"),
                   help="куда сохранить обученную модель")
    p.add_argument("--epochs", type=float, default=None,
                   help=f"число эпох обучения (если не указать — спросит при запуске; по умолчанию {DEFAULT_EPOCHS})")
    p.add_argument("--batch-size", type=int, default=16, help="размер батча (при нехватке памяти уменьшится сам)")
    p.add_argument("--lr", type=float, default=1.5e-5, help="learning rate")
    p.add_argument("--max-length", type=int, default=140, help="максимальная длина примера в токенах")
    p.add_argument("--warmup-steps", type=int, default=100, help="шагов разогрева learning rate")
    p.add_argument("--logging-steps", type=int, default=200, help="как часто печатать loss")
    p.add_argument("--seed", type=int, default=42, help="seed для перемешивания и обучения")
    p.add_argument("--limit", type=int, default=0,
                   help="ограничить число примеров в каждой части (0 = без ограничения; удобно для проверки)")
    p.add_argument("--max-steps", type=int, default=0,
                   help="остановиться после N шагов обучения (0 = все эпохи; удобно для проверки)")
    p.add_argument("--dialog-skip", type=int, default=60000,
                   help="сколько первых диалогов пропустить (в Colab было 60000)")
    p.add_argument("--no-zip", action="store_true", help="не упаковывать результат в zip")
    return p


def main(argv: list[str] | None = None) -> int:
    if hasattr(sys.stdout, "reconfigure"):
        try:
            sys.stdout.reconfigure(encoding="utf-8")
            sys.stderr.reconfigure(encoding="utf-8")
        except Exception:
            pass

    args = build_parser().parse_args(argv)
    if args.epochs is None:
        if sys.stdin.isatty():
            args.epochs = ask_epochs()
        else:
            args.epochs = float(DEFAULT_EPOCHS)
    if args.epochs <= 0:
        print("Число эпох должно быть больше нуля.", file=sys.stderr)
        return 2
    random.seed(args.seed)
    torch.manual_seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed)
        print(f"Устройство: {torch.cuda.get_device_name(0)} (CUDA {torch.version.cuda})", flush=True)
    else:
        print("Устройство: CPU (обучение будет заметно медленнее)", flush=True)

    model_path = resolve_model_path(args.model_dir)
    save_path = Path(args.output_dir).expanduser().resolve()
    save_path.mkdir(parents=True, exist_ok=True)

    print(f"Дообучаю Кушку из: {model_path}", flush=True)
    tokenizer = AutoTokenizer.from_pretrained(model_path)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    # 1. Датасет
    train_raw = build_dataset(tokenizer, args)
    steps_per_epoch = max(1, (len(train_raw) + args.batch_size - 1) // args.batch_size)
    total_steps = int(steps_per_epoch * args.epochs)
    if args.max_steps > 0:
        total_steps = min(total_steps, args.max_steps)
    print(f"Шагов на эпоху: ~{steps_per_epoch}, всего: ~{total_steps}.", flush=True)

    # 2. Обучение
    t_start = time.time()
    model, used_batch, _ = train_with_oom_fallback(model_path, tokenizer, train_raw, args, save_path)
    train_time = time.time() - t_start
    print(f"Обучение завершено за {train_time / 60:.1f} мин (batch_size={used_batch}).", flush=True)

    # 3. Пробный ответ (до сохранения, пока модель ещё в памяти)
    try:
        for prompt, label in (("Ты: Привет\nКушка:", "Привет"),
                              ("Ты: Как дела?\nКушка:", "Как дела?"),
                              ("Ты: Сколько будет 2 + 2?\nКушка:", "2 + 2")):
            print(f"Кушка на «{label}»: {sample_reply(model, tokenizer, prompt)}", flush=True)
    except Exception as e:  # noqa: BLE001
        print(f"[!] Не удалось сгенерировать пробный ответ: {type(e).__name__}: {e}", file=sys.stderr)

    # 4. Сохранение модели и токенизатора (замена model.save_pretrained + копирования на Диск)
    print(f"Сохраняю модель в {save_path} ...", flush=True)
    model.save_pretrained(save_path)
    tokenizer.save_pretrained(save_path)

    # Освобождаем видеопамять
    del model
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    # 5. Архив (замена !zip -r -q kushka_dumb_cat.zip ./kushka_dumb_cat)
    if not args.no_zip:
        print("Упаковываю в zip...", flush=True)
        zip_path = make_zip(save_path)
        print(f"Архив обновлён: {zip_path} ({zip_path.stat().st_size / (1024 * 1024):.0f} МБ)", flush=True)

    print("\nГОТОВО! Обученная Кушка сохранена в: " + str(save_path), flush=True)
    print("Чтобы пообщаться с новой Кушкой:", flush=True)
    print(f"  python run.py --model-dir \"{save_path}\" \"Привет, Кушка!\"", flush=True)
    print("Чтобы заменить модель в графическом интерфейсе (app.py):", flush=True)
    print(f"  скопируйте файлы из \"{save_path}\" в папку проекта (старый model.safetensors лучше сохранить копией).", flush=True)
    print("Либо скачайте/передайте архив kushka_dumb_cat.zip.", flush=True)
    return 0


if __name__ == "__main__":
    try:
        sys.exit(main())
    except KeyboardInterrupt:
        print("\nОбучение прервано пользователем. Модель не сохранена.", file=sys.stderr)
        sys.exit(130)
