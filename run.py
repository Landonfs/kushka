#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
run.py — запуск локальной языковой модели (GPT-2) в терминале.

Примеры:
    python run.py                              # чат с Кушкой (интерактивно)
    python run.py "Привет, как дела?"          # один ответ Кушки и выход
    python run.py "Сколько будет 2+2?" -t 0.35 -n 60
    python run.py --raw "Жил-был старик"       # обычное продолжение текста без диалога
    python run.py "..." --quiet > result.txt   # без статистики, чистый текст

Нужны пакеты: torch, tokenizers, safetensors.
Модель берётся из папки рядом со скриптом (или из --model-dir).

По умолчанию включены параметры обычного общения:
    temperature=0.72, top_k=50, top_p=0.9, repetition_penalty=1.22,
    max_new_tokens=45, min_new_tokens=2 (no_repeat_ngram_size выключен).
Модель загружается в float16 (на GPU; на CPU — float32, там он быстрее).

В режиме чата диалог подаётся модели в формате «Ты: ... / Кушка: ...»,
в контекст идут только последние 4 сообщения (2 обмена), ответ обрезается
после второго предложения, а генерация останавливается, как только модель
пытается начать реплику «Ты:».
"""

from __future__ import annotations

import argparse
import gc
import importlib.util
import json
import os
import re
import shutil
import sys
import time
from dataclasses import dataclass, fields
from pathlib import Path

SCRIPT_DIR = Path(__file__).resolve().parent

# UTF-8 в Windows-консоли и при перенаправлении вывода
for _stream in (sys.stdin, sys.stdout, sys.stderr):
    try:
        _stream.reconfigure(encoding="utf-8", errors="replace")
    except Exception:
        pass


# --------------------------------------------------------------------------
# Цвета и оформление терминала
# --------------------------------------------------------------------------

COLOR_OUT = False      # раскрашивать stdout (только если это терминал)
COLOR_ERR = False      # раскрашивать stderr
ANSI_OK = False        # терминал умеет управляющие ANSI-последовательности
IS_WIN_CONSOLE = False # stdin/stdout — настоящая консоль Windows (не mintty/pipe)

RESET = "\033[0m"
BOLD = "\033[1m"
DIM = "\033[2m"
FG_RED = "\033[91m"
FG_GREEN = "\033[92m"
FG_YELLOW = "\033[93m"
FG_PINK = "\033[95m"
FG_CYAN = "\033[96m"
FG_WHITE = "\033[97m"
FG_GRAY = "\033[90m"


def _enable_windows_ansi() -> bool:
    """Включает VT-последовательности в консоли Windows 10+.
    Заодно запоминает, настоящая ли это консоль Windows (нужно для kbhit)."""
    global IS_WIN_CONSOLE
    if sys.platform != "win32":
        return True
    try:
        import ctypes
        kernel32 = ctypes.windll.kernel32
        in_handle = kernel32.GetStdHandle(-10)  # stdin
        in_mode = ctypes.c_uint32()
        IS_WIN_CONSOLE = bool(
            in_handle and kernel32.GetConsoleMode(in_handle, ctypes.byref(in_mode))
        )
        ok = False
        for std_id in (-11, -12):  # stdout, stderr
            handle = kernel32.GetStdHandle(std_id)
            mode = ctypes.c_uint32()
            if handle and kernel32.GetConsoleMode(handle, ctypes.byref(mode)):
                if kernel32.SetConsoleMode(handle, mode.value | 0x0004):
                    ok = True
        return ok
    except Exception:
        return False


def setup_color(no_color: bool = False) -> None:
    global COLOR_OUT, COLOR_ERR, ANSI_OK
    ANSI_OK = _enable_windows_ansi()
    if (sys.platform == "win32" and not ANSI_OK and sys.stdout.isatty()
            and os.environ.get("TERM", "").lower() not in ("", "dumb")):
        ANSI_OK = True   # mintty / MSYS-псевдотерминал: ANSI умеет, но kbhit там не работает
    if no_color or os.environ.get("NO_COLOR"):
        COLOR_OUT = COLOR_ERR = False
        return
    if os.environ.get("FORCE_COLOR"):
        COLOR_OUT = COLOR_ERR = True
        return
    COLOR_OUT = bool(ANSI_OK and sys.stdout.isatty())
    COLOR_ERR = bool(ANSI_OK and sys.stderr.isatty())


def out_fmt(text: str, codes: str = "") -> str:
    if COLOR_OUT and codes:
        return f"{codes}{text}{RESET}"
    return text


def err_fmt(text: str, codes: str = "") -> str:
    if COLOR_ERR and codes:
        return f"{codes}{text}{RESET}"
    return text


# --------------------------------------------------------------------------
# Проверка зависимостей
# --------------------------------------------------------------------------

def _check_deps() -> None:
    required = {"torch": "torch", "tokenizers": "tokenizers", "safetensors": "safetensors"}
    missing = [pkg for pkg, mod in required.items() if importlib.util.find_spec(mod) is None]
    if missing:
        print(
            "Не установлены зависимости: " + ", ".join(missing) + "\n"
            "Установите их (пример для Windows с видеокартой NVIDIA):\n"
            "  python -m pip install torch --index-url https://download.pytorch.org/whl/cu126\n"
            "  python -m pip install tokenizers safetensors\n"
            "Если видеокарты NVIDIA нет — просто: python -m pip install torch tokenizers safetensors",
            file=sys.stderr,
        )
        sys.exit(1)


_check_deps()

import torch  # noqa: E402
import torch.nn as nn  # noqa: E402
import torch.nn.functional as F  # noqa: E402
from safetensors.torch import load_file as load_safetensors  # noqa: E402
from tokenizers import Tokenizer  # noqa: E402


# --------------------------------------------------------------------------
# Архитектура GPT-2 (веса HuggingFace: transformer.wte / h.N / ln_f)
# --------------------------------------------------------------------------

class Attention(nn.Module):
    def __init__(self, n_embd: int, n_head: int):
        super().__init__()
        self.n_embd = n_embd
        self.n_head = n_head
        self.head_dim = n_embd // n_head
        self.c_attn = nn.Linear(n_embd, 3 * n_embd)   # q, k, v одним слоем
        self.c_proj = nn.Linear(n_embd, n_embd)

    def forward(self, x: torch.Tensor, k_cache: torch.Tensor, v_cache: torch.Tensor, pos: int):
        b, t, c = x.shape
        qkv = self.c_attn(x)
        q, k, v = qkv.split(c, dim=2)
        q = q.view(b, t, self.n_head, self.head_dim).transpose(1, 2)
        k = k.view(b, t, self.n_head, self.head_dim).transpose(1, 2)
        v = v.view(b, t, self.n_head, self.head_dim).transpose(1, 2)

        end = pos + t
        k_cache[:, :, pos:end, :] = k
        v_cache[:, :, pos:end, :] = v

        # При t > 1 это первичная обработка промпта (pos == 0) — нужна каузальная маска.
        # При t == 1 (генерация по одному токену) маска не нужна: запрос один и он в конце.
        y = F.scaled_dot_product_attention(
            q, k_cache[:, :, :end, :], v_cache[:, :, :end, :], is_causal=(t > 1)
        )
        y = y.transpose(1, 2).contiguous().view(b, t, c)
        return self.c_proj(y)


class MLP(nn.Module):
    def __init__(self, n_embd: int, n_inner: int):
        super().__init__()
        self.c_fc = nn.Linear(n_embd, n_inner)
        self.c_proj = nn.Linear(n_inner, n_embd)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.c_proj(F.gelu(self.c_fc(x), approximate="tanh"))


class Block(nn.Module):
    def __init__(self, n_embd: int, n_head: int, n_inner: int, eps: float):
        super().__init__()
        self.ln_1 = nn.LayerNorm(n_embd, eps=eps)
        self.attn = Attention(n_embd, n_head)
        self.ln_2 = nn.LayerNorm(n_embd, eps=eps)
        self.mlp = MLP(n_embd, n_inner)


class GPT2(nn.Module):
    def __init__(self, cfg: dict):
        super().__init__()
        n_embd = int(cfg["n_embd"])
        n_head = int(cfg["n_head"])
        n_layer = int(cfg["n_layer"])
        vocab = int(cfg["vocab_size"])
        n_positions = int(cfg["n_positions"])
        n_ctx = min(int(cfg.get("n_ctx", n_positions)), n_positions)
        eps = float(cfg.get("layer_norm_epsilon", 1e-5))
        n_inner = int(cfg.get("n_inner") or 4 * n_embd)

        self.n_embd = n_embd
        self.n_head = n_head
        self.n_layer = n_layer
        self.n_ctx = n_ctx
        self.vocab_size = vocab
        self.head_dim = n_embd // n_head

        self.wte = nn.Embedding(vocab, n_embd)
        self.wpe = nn.Embedding(n_positions, n_embd)
        self.h = nn.ModuleList([Block(n_embd, n_head, n_inner, eps) for _ in range(n_layer)])
        self.ln_f = nn.LayerNorm(n_embd, eps=eps)

    def make_cache(self) -> list[tuple[torch.Tensor, torch.Tensor]]:
        """KV-кэш на весь контекст: [1, n_head, n_ctx, head_dim] на слой."""
        dev = self.wte.weight.device
        dt = self.wte.weight.dtype
        shape = (1, self.n_head, self.n_ctx, self.head_dim)
        return [(torch.empty(shape, device=dev, dtype=dt), torch.empty(shape, device=dev, dtype=dt))
                for _ in range(self.n_layer)]

    def forward(self, input_ids: torch.Tensor, cache, pos: int = 0) -> torch.Tensor:
        """Возвращает логиты только для последней позиции: [batch, vocab]."""
        t = input_ids.shape[1]
        positions = torch.arange(pos, pos + t, device=input_ids.device)
        x = self.wte(input_ids) + self.wpe(positions)
        for block, (k_cache, v_cache) in zip(self.h, cache):
            x = x + block.attn(block.ln_1(x), k_cache, v_cache, pos)
            x = x + block.mlp(block.ln_2(x))
        x = self.ln_f(x)
        # lm_head привязан к эмбеддингам (tie_word_embeddings), отдельного веса нет
        return F.linear(x[:, -1, :], self.wte.weight)


# --------------------------------------------------------------------------
# Загрузка модели
# --------------------------------------------------------------------------

def _load_tokenizer(tok_path: Path):
    """tokenizers >= 1.0 требует compile(); старые версии работают напрямую."""
    tok = Tokenizer.from_file(str(tok_path))
    if hasattr(tok, "compile") and not hasattr(tok, "encode"):
        tok = tok.compile()
    return tok


class TokenStream:
    """Потоковая детокенизация: печатает текст, как только байты сложились в целые символы."""

    def __init__(self, tok, skip_special_tokens: bool = True):
        decode_stream = getattr(tok, "decode_stream", None)
        self._stream = decode_stream(skip_special_tokens=skip_special_tokens) if decode_stream else None
        self._tok = tok
        self._ids: list[int] = []
        self._shown = 0

    def add(self, token_id: int) -> str:
        if self._stream is not None:
            return self._stream.step(token_id) or ""
        # запасной путь для tokenizers < 1.0: декодируем всё накопленное
        self._ids.append(token_id)
        text = self._tok.decode(self._ids, skip_special_tokens=True)
        bad = text.find("\ufffd", self._shown)
        end = bad if bad != -1 else len(text)
        delta = text[self._shown:end]
        self._shown = end
        return delta

    def flush(self) -> str:
        if self._stream is not None:
            return ""
        text = self._tok.decode(self._ids, skip_special_tokens=True)
        tail = text[self._shown:].replace("\ufffd", "")
        self._shown = len(text)
        return tail


def _dtype_from_name(name: str) -> torch.dtype:
    return {"float32": torch.float32, "float16": torch.float16, "bfloat16": torch.bfloat16}[name]


def _dtype_candidates(dtype_pref: str, device_type: str) -> list[torch.dtype]:
    if dtype_pref != "auto":
        dt = _dtype_from_name(dtype_pref)
        if device_type == "cpu" and dt == torch.float16:
            print("[!] float16 на CPU медленный — использую float32.", file=sys.stderr)
            dt = torch.float32
        return [dt]
    # По умолчанию — float16 на GPU (меньше памяти и быстрее на средней модели),
    # с запасным float32, если float16 почему-то не заведётся.
    # На CPU float16 медленный, поэтому там сразу float32.
    if device_type == "cuda":
        return [torch.float16, torch.float32]
    return [torch.float32]


def _load_on_device(cfg: dict, weights_path: Path, device: torch.device, dtype: torch.dtype) -> GPT2:
    with torch.device("meta"):
        model = GPT2(cfg)

    state = load_safetensors(str(weights_path), device=str(device))
    processed: dict[str, torch.Tensor] = {}
    for key, tensor in state.items():
        # Ключи HF-чекпоинта: transformer.wte.weight, transformer.h.N..., transformer.ln_f...
        if key.startswith("transformer."):
            key = key[len("transformer."):]
        if key == "lm_head.weight":
            continue  # привязан к wte.weight
        # В HF-чекпоинте веса Conv1D хранятся как [in, out], а nn.Linear ждёт [out, in]
        if key.endswith((".c_attn.weight", ".c_proj.weight", ".c_fc.weight")):
            tensor = tensor.t().contiguous()
        if tensor.is_floating_point() and tensor.dtype != dtype:
            tensor = tensor.to(dtype)
        processed[key] = tensor
    del state

    missing, unexpected = model.load_state_dict(processed, strict=False, assign=True)
    if missing or unexpected:
        raise RuntimeError(
            "веса не совпали с архитектурой GPT-2 "
            f"(не хватает: {missing[:5]}, лишние: {unexpected[:5]})"
        )
    for param in model.parameters():
        param.requires_grad_(False)
    model.eval()
    return model


def _smoke_test(model: GPT2, tokenizer: Tokenizer, device: torch.device) -> None:
    """Небольшой прогон: ловит нерабочую CUDA и NaN/Inf в весах."""
    cache = model.make_cache()
    n = min(2, model.n_ctx - 1)
    ids = tokenizer.encode("Привет", add_special_tokens=False).ids[:n] or [0]
    ids = (ids + [0] * n)[:n]
    inp = torch.tensor([ids], dtype=torch.long, device=device)
    with torch.inference_mode():
        logits = model(inp, cache, 0)
        if not torch.isfinite(logits).all():
            raise RuntimeError("NaN/Inf в логитах")
        if model.n_ctx > n:
            logits = model(inp[:, :1], cache, n)
            if not torch.isfinite(logits).all():
                raise RuntimeError("NaN/Inf в логитах при генерации")


def load_model(model_dir: Path, device_pref: str, dtype_pref: str):
    cfg_path = model_dir / "config.json"
    weights_path = model_dir / "model.safetensors"
    tok_path = model_dir / "tokenizer.json"
    for path in (cfg_path, weights_path, tok_path):
        if not path.is_file():
            raise FileNotFoundError(f"не найден файл {path}")

    with open(cfg_path, "r", encoding="utf-8") as f:
        cfg = json.load(f)
    arch = cfg.get("architectures") or []
    if arch and "GPT2LMHeadModel" not in arch:
        print(f"[!] Неожиданная архитектура в config.json: {arch}", file=sys.stderr)
    tokenizer = _load_tokenizer(tok_path)

    if device_pref == "auto":
        devices = ["cuda", "cpu"] if torch.cuda.is_available() else ["cpu"]
    elif device_pref == "cuda":
        if torch.cuda.is_available():
            devices = ["cuda"]
        else:
            print("[!] CUDA недоступна — запускаю на CPU.", file=sys.stderr)
            devices = ["cpu"]
    else:
        devices = ["cpu"]

    last_error: Exception | None = None
    for dev_name in devices:
        dtypes = _dtype_candidates(dtype_pref, dev_name)
        for i, dtype in enumerate(dtypes):
            device = torch.device(dev_name)
            try:
                model = _load_on_device(cfg, weights_path, device, dtype)
                _smoke_test(model, tokenizer, device)
                return model, tokenizer, cfg, device, dtype
            except Exception as e:  # noqa: BLE001
                last_error = e
                gc.collect()
                if dev_name == "cuda":
                    try:
                        torch.cuda.empty_cache()
                    except Exception:
                        pass
                print(f"[!] Не удалось запустить на {dev_name}/{dtype}: {type(e).__name__}: {e}",
                      file=sys.stderr)
                if i + 1 < len(dtypes):
                    continue
                if dev_name == "cuda" and "cpu" in devices:
                    print("[!] Переключаюсь на CPU...", file=sys.stderr)
                    break
                raise RuntimeError(f"не удалось загрузить модель на {dev_name}/{dtype}: {e}") from e
    raise RuntimeError(f"не удалось загрузить модель: {last_error}")


# --------------------------------------------------------------------------
# Генерация
# --------------------------------------------------------------------------

@dataclass
class GenParams:
    # Параметры «обычного общения» из настроек модели (Кушка medium v4)
    max_tokens: int = 45
    min_tokens: int = 2
    temperature: float = 0.72
    top_k: int = 50
    top_p: float = 0.9
    rep: float = 1.22
    no_repeat_ngram: int = 0
    seed: int | None = None


MAX_REPLY_SENTENCES = 2  # ответ обрезается после второго предложения


USER_NAME = "Ты"
BOT_NAME = "Кушка"

# Начало реплики пользователя с новой строки: «Ты:» (допускаются пробелы вокруг).
# Если модель начинает писать за пользователя — обрезаем текст и останавливаем генерацию.
USER_TURN_RE = re.compile(r"(?:^|\n)[ \t]*Ты[ \t]*:")


def _is_user_turn_prefix(s: str) -> bool:
    """True, если s — начало (возможно, неполное) реплики «\\nТы:»."""
    if s.startswith("\n"):
        s = s[1:]
    s = s.lstrip(" \t")
    if s in ("", "Т"):
        return True
    if not s.startswith("Ты"):
        return False
    return all(ch in " \t" for ch in s[2:])


REASON_TEXT = {
    "eos": "стоп-токен",
    "length": "лимит длины",
    "context": "конец контекста",
    "interrupted": "прервано",
    "empty": "пусто",
    "user_turn": "начало реплики «Ты:»",
    "sentences": "два предложения",
}

# Концы предложений: . ! ? (возможно, несколько подряд или с закрывающей кавычкой/скобкой)
_SENTENCE_END_RE = re.compile(r"(?:(?<!\d)\.(?!\d)|[!?])+[»\"')\]]*")


def _sentence_cut_index(text: str, max_sentences: int = MAX_REPLY_SENTENCES) -> int | None:
    """Индекс сразу после max_sentences-го конца предложения или None, если их меньше."""
    if max_sentences <= 0:
        return None
    for i, m in enumerate(_SENTENCE_END_RE.finditer(text), start=1):
        if i == max_sentences:
            return m.end()
    return None


class Generator:
    def __init__(self, model: GPT2, tokenizer: Tokenizer, cfg: dict,
                 device: torch.device, dtype: torch.dtype):
        self.model = model
        self.tok = tokenizer
        self.device = device
        self.dtype = dtype
        self.n_ctx = model.n_ctx
        self.vocab_size = model.vocab_size

        eos = cfg.get("eos_token_id", 2)
        self.eos_ids = {int(x) for x in eos} if isinstance(eos, (list, tuple)) else {int(eos)}

        # Запрещаем сэмплировать служебные и несуществующие токены (EOS разрешён)
        n_real = min(int(self.tok.get_vocab_size(with_added_tokens=True)), self.vocab_size)
        banned = list(range(n_real, self.vocab_size))
        special_ids = [cfg.get("pad_token_id", 0), cfg.get("bos_token_id", 1)]
        for token in ("<unk>", "<mask>", "<s>", "<pad>"):
            special_ids.append(self.tok.token_to_id(token))
        for sid in special_ids:
            if sid is not None and int(sid) not in self.eos_ids:
                banned.append(int(sid))
        self.banned_mask = torch.zeros(self.vocab_size, dtype=torch.bool, device=device)
        if banned:
            self.banned_mask[torch.tensor(sorted(set(banned)), dtype=torch.long, device=device)] = True

        self.cache = model.make_cache()
        self.seen = torch.zeros(self.vocab_size, dtype=torch.bool, device=device)

    def _sample(self, logits: torch.Tensor, p: GenParams, banned_ngram=(), forbid_eos: bool = False) -> int:
        logits = logits.float().masked_fill(self.banned_mask, float("-inf"))
        if forbid_eos:
            # min_new_tokens: первые токены не могут быть стоп-токеном
            logits[list(self.eos_ids)] = float("-inf")
        if p.rep != 1.0:
            penalized = torch.where(logits > 0, logits / p.rep, logits * p.rep)
            logits = torch.where(self.seen, penalized, logits)
        if banned_ngram:
            # no_repeat_ngram_size: запрещаем токены, которые повторят уже встречавшуюся n-грамму
            idx = torch.tensor(list(banned_ngram), dtype=torch.long, device=logits.device)
            logits = logits.index_fill(0, idx, float("-inf"))
        if p.temperature <= 0.0:
            return int(torch.argmax(logits).item())

        logits = logits / p.temperature
        if 0 < p.top_k < logits.numel():
            values, indices = torch.topk(logits, p.top_k)
        else:
            values, indices = torch.sort(logits, descending=True)
        probs = F.softmax(values, dim=-1)

        if 0.0 < p.top_p < 1.0:
            cum = torch.cumsum(probs, dim=-1)
            keep = (cum - probs) <= p.top_p   # первый токен остаётся всегда
            probs = probs * keep
            total = probs.sum()
            if float(total) <= 0.0:
                return int(indices[0].item())
            probs = probs / total

        choice = torch.multinomial(probs, num_samples=1)
        return int(indices[choice].item())

    def generate(self, prompt: str, p: GenParams, on_text=None) -> tuple[str, dict]:
        """Продолжает prompt. on_text(кусок_текста) вызывается по мере печати.

        Генерация останавливается на EOS (но не раньше min_tokens токенов), лимите
        токенов/контекста, после двух предложений или когда модель начинает новую
        реплику пользователя («Ты:» с новой строки) — чтобы не отвечать за него.
        Возвращает (напечатанный_текст, статистика).
        """
        t0 = time.perf_counter()
        if p.seed is not None:
            torch.manual_seed(p.seed)

        ids = self.tok.encode(prompt, add_special_tokens=False).ids
        limit = self.n_ctx - 1
        truncated = max(0, len(ids) - limit)
        if truncated:
            ids = ids[-limit:]
        if not ids:
            return "", {"tokens": 0, "seconds": 0.0, "speed": 0.0, "reason": "empty", "truncated": 0}

        max_new = max(0, min(p.max_tokens, self.n_ctx - len(ids)))
        input_ids = torch.tensor([ids], dtype=torch.long, device=self.device)
        self.seen.zero_()
        self.seen[input_ids] = True

        generated: list[int] = []
        reason = "length"
        stream = TokenStream(self.tok, skip_special_tokens=True)

        # Для no_repeat_ngram_size: префикс из (n-1) токенов -> какие токены уже шли после него
        all_ids: list[int] = list(ids)
        ng = p.no_repeat_ngram
        ngram_next: dict[tuple, set[int]] = {}
        if ng > 0:
            for i in range(len(all_ids) - ng + 1):
                key = tuple(all_ids[i:i + ng - 1]) if ng > 1 else ()
                ngram_next.setdefault(key, set()).add(all_ids[i + ng - 1])

        # acc — весь декодированный текст; emitted — сколько символов уже отдано в on_text.
        # Хвост, который может оказаться началом «\nТы:», придерживаем до следующего токена.
        acc = ""
        emitted = 0
        stopped = False

        def push(text: str) -> None:
            nonlocal emitted
            if text:
                emitted += len(text)
                if on_text is not None:
                    on_text(text)

        with torch.inference_mode():
            logits = self.model(input_ids, self.cache, 0)[0]
            pos = len(ids)
            try:
                for step in range(max_new):
                    banned_ngram = ()
                    if ng > 0:
                        key = tuple(all_ids[-(ng - 1):]) if ng > 1 else ()
                        banned_ngram = ngram_next.get(key, ())
                    next_id = self._sample(logits, p, banned_ngram,
                                           forbid_eos=(len(generated) < p.min_tokens))
                    if next_id in self.eos_ids:
                        reason = "eos"
                        break
                    generated.append(next_id)
                    self.seen[next_id] = True
                    all_ids.append(next_id)
                    if ng > 0 and len(all_ids) >= ng:
                        key = tuple(all_ids[-ng:-1]) if ng > 1 else ()
                        ngram_next.setdefault(key, set()).add(next_id)

                    # Печатаем только завершённые символы (UTF-8 может занимать несколько токенов)
                    delta = stream.add(next_id)
                    if delta:
                        acc += delta
                        match = USER_TURN_RE.search(acc)
                        sent_end = _sentence_cut_index(acc)
                        if match is not None or sent_end is not None:
                            if match is not None and (sent_end is None or match.start() <= sent_end):
                                # Модель начала реплику пользователя («Ты:») — обрезаем и выходим
                                push(acc[emitted:match.start()])
                                reason = "user_turn"
                            else:
                                # Уже два предложения — дальше не генерируем
                                push(acc[emitted:sent_end])
                                reason = "sentences"
                            stopped = True
                            break
                        pending = acc[emitted:]
                        hold_from = len(pending)
                        nl = pending.rfind("\n")
                        if nl != -1 and _is_user_turn_prefix(pending[nl:]):
                            hold_from = nl
                        if emitted == 0 and _is_user_turn_prefix(pending):
                            hold_from = 0
                        push(pending[:hold_from])

                    if step + 1 >= max_new:
                        reason = "length"
                        break
                    if pos >= self.n_ctx:
                        reason = "context"
                        break
                    next_input = torch.tensor([[next_id]], dtype=torch.long, device=self.device)
                    logits = self.model(next_input, self.cache, pos)[0]
                    pos += 1
            except KeyboardInterrupt:
                reason = "interrupted"

        tail = stream.flush()
        if tail:
            acc += tail
        if not stopped and emitted < len(acc):
            push(acc[emitted:])
        out_text = acc[:emitted] if stopped else acc

        seconds = max(time.perf_counter() - t0, 1e-9)
        info = {
            "tokens": len(generated),
            "seconds": seconds,
            "speed": len(generated) / seconds,
            "reason": reason,
            "truncated": truncated,
        }
        return out_text, info


# --------------------------------------------------------------------------
# Параметры, команды, вывод
# --------------------------------------------------------------------------

def describe_params(p: GenParams) -> str:
    seed = "случайный" if p.seed is None else str(p.seed)
    return (f"длина={p.max_tokens}, минимум={p.min_tokens}, температура={p.temperature:g}, "
            f"top_k={p.top_k}, top_p={p.top_p:g}, штраф повторов={p.rep:g}, "
            f"запрет повтора n-грамм={p.no_repeat_ngram}, seed={seed}")


# Попытка написать реплику пользователя «Ты: ...» — в начале строки, после
# знака препинания или с новой строки (но не внутри слова вроде «мечты:»).
_USER_ATTEMPT_RE = re.compile(r"(?<![\w])Ты[ \t]*:")


def clean_and_shorten(text: str, max_sentences: int = MAX_REPLY_SENTENCES) -> str:
    """Чистит ответ Кушки.

    Убирает заголовок «Кушка:», попытки дописать реплику пользователя
    («Ты: ...») и обрезает ответ после max_sentences-го конца предложения
    (., !, ?), чтобы не обрывать на полуслове.
    """
    t = text.strip()
    while t.startswith(BOT_NAME + ":"):
        t = t[len(BOT_NAME) + 1:].strip()
    m = _USER_ATTEMPT_RE.search(t)
    if m is not None:
        t = t[:m.start()].rstrip()
    end = _sentence_cut_index(t, max_sentences)
    if end is not None:
        t = t[:end]
    return t.strip()


def clean_bot_reply(text: str) -> str:
    """Ответ для чата: clean_and_shorten с двумя предложениями по умолчанию."""
    return clean_and_shorten(text, MAX_REPLY_SENTENCES)


class ChatSession:
    """Память диалога: храним последние 20 сообщений (10 обменов),
    а в промпт подаём только последние 4 сообщения (2 обмена), чтобы модель не сбивалась."""

    max_stored_turns = 10   # 10 обменов «вопрос-ответ» = 20 сообщений
    max_prompt_turns = 2    # 2 последних обмена = 4 сообщения идут в контекст модели

    def __init__(self):
        self.turns: list[tuple[str, str]] = []

    def clear(self) -> None:
        self.turns.clear()

    def build_prompt(self, user_text: str) -> str:
        lines: list[str] = []
        for user_msg, bot_msg in self.turns[-self.max_prompt_turns:]:
            lines.append(f"{USER_NAME}: {user_msg}")
            lines.append(f"{BOT_NAME}: {bot_msg}")
        lines.append(f"{USER_NAME}: {user_text}")
        lines.append(f"{BOT_NAME}:")
        return "\n".join(lines)

    def add(self, user_text: str, reply: str) -> None:
        self.turns.append((user_text, reply))
        if len(self.turns) > self.max_stored_turns:
            self.turns = self.turns[-self.max_stored_turns:]


def format_stats(info: dict) -> str:
    """Строка статистики генерации (печатается в stderr)."""
    reason = REASON_TEXT.get(info["reason"], info["reason"])
    if info["tokens"] <= 0:
        return (err_fmt("[", DIM) + err_fmt("0 токенов", FG_YELLOW)
                + err_fmt(" · остановка: ", DIM) + err_fmt(reason, FG_PINK) + err_fmt("]", DIM))
    return (
        err_fmt("[", DIM)
        + err_fmt(f"{info['tokens']} ток.", FG_YELLOW)
        + err_fmt(" · ", DIM)
        + err_fmt(f"{info['seconds']:.2f} с", FG_CYAN)
        + err_fmt(" · ", DIM)
        + err_fmt(f"{info['speed']:.1f} ток/с", FG_GREEN)
        + err_fmt(" · стоп: ", DIM)
        + err_fmt(reason, FG_PINK)
        + err_fmt("]", DIM)
    )


def settings_box(p: GenParams) -> str:
    """Красивая рамка с текущими параметрами генерации."""
    seed = "случайный" if p.seed is None else str(p.seed)
    rows = [
        ("Длина ответа", f"{p.max_tokens} ток."),
        ("Минимум токенов", str(p.min_tokens)),
        ("Температура", _fmt_num(p.temperature) + (" (жадно)" if p.temperature == 0 else "")),
        ("top-k", str(p.top_k) + (" (выкл.)" if p.top_k == 0 else "")),
        ("top-p", _fmt_num(p.top_p) + (" (выкл.)" if p.top_p == 1.0 else "")),
        ("Штраф повторов", _fmt_num(p.rep) + (" (выкл.)" if p.rep == 1.0 else "")),
        ("Запрет n-грамм", str(p.no_repeat_ngram) + (" (выкл.)" if p.no_repeat_ngram == 0 else "")),
        ("Seed", seed),
    ]
    title = "Настройки Кушки"
    label_w = max(len(k) for k, _ in rows)
    value_w = max(len(v) for _, v in rows)
    inner_w = max(len(title), label_w + 2 + value_w)
    top = out_fmt("╭" + "─" * (inner_w + 2) + "╮", FG_PINK)
    mid = out_fmt("├" + "─" * (inner_w + 2) + "┤", FG_PINK)
    bot = out_fmt("╰" + "─" * (inner_w + 2) + "╯", FG_PINK)
    lines = [
        top,
        out_fmt("│ ", FG_PINK) + out_fmt(title.ljust(inner_w), BOLD + FG_YELLOW) + out_fmt(" │", FG_PINK),
        mid,
    ]
    for k, v in rows:
        lines.append(
            out_fmt("│ ", FG_PINK)
            + out_fmt(k.ljust(label_w), FG_GRAY)
            + "  "
            + out_fmt(v.ljust(value_w), FG_WHITE)
            + out_fmt(" │", FG_PINK)
        )
    lines.append(bot)
    return "\n".join(lines)


def build_banner(title: str, info_lines: list[str]) -> str:
    """Приветственная рамка с котиком."""
    cat = [r"  /\_/\  ", r" ( o.o ) ", r"  > ^ <  "]
    left_w = max(len(c) for c in cat)
    rows: list[tuple[str, str, bool]] = [(cat[0], title, True)]
    for i, text_line in enumerate(info_lines):
        left = cat[i + 1] if i + 1 < len(cat) else " " * left_w
        rows.append((left, text_line, False))
    while len(rows) < len(cat):
        rows.append((cat[len(rows)], "", False))
    right_w = max(len(text) for _, text, _ in rows)
    border = "─" * (left_w + right_w + 4)
    out = [out_fmt("╭" + border + "╮", FG_PINK)]
    for left, right, is_title in rows:
        l_cell = out_fmt(left.ljust(left_w), BOLD + FG_PINK)
        r_cell = (out_fmt(right.ljust(right_w), BOLD + FG_YELLOW) if is_title
                  else out_fmt(right.ljust(right_w), FG_WHITE))
        out.append(out_fmt("│ ", FG_PINK) + l_cell + "  " + r_cell + out_fmt(" │", FG_PINK))
    out.append(out_fmt("╰" + border + "╯", FG_PINK))
    return "\n".join(out)


def print_help() -> None:
    for ln in HELP_TEXT.splitlines():
        if ln.startswith("Команды:"):
            print(out_fmt(ln, BOLD + FG_YELLOW))
        elif ln.lstrip().startswith("/") and " — " in ln:
            left, right = ln.split(" — ", 1)
            print(out_fmt(f"  {left.strip():<15}", BOLD + FG_CYAN) + out_fmt(" — " + right, ""))
        elif ln.strip():
            print(out_fmt(ln, DIM))


def print_command_message(status: str, message: str) -> None:
    if status == "err":
        print(err_fmt("  ✗ " + message, FG_RED), file=sys.stderr)
    elif status == "ok":
        print("  " + out_fmt("✓ ", BOLD + FG_GREEN) + out_fmt(message, FG_GREEN))
    else:
        print("  " + out_fmt("› ", FG_CYAN) + message)


# --------------------------------------------------------------------------
# Большой анимированный котик
# --------------------------------------------------------------------------

CAT_H = 13           # высота кадра в строках
CAT_W = 48           # ширина кадра: котик + поле для реплик и сердечек
CAT_BODY_W = 39      # ширина самого котика
CAT_FRAME_DELAY = 0.11


def _cat_put(row: str, col: int, text: str) -> str:
    """Кладёт text в строку начиная с колонки col (холст CAT_W)."""
    buf = list(row.ljust(CAT_W)[:CAT_W])
    for i, ch in enumerate(text):
        if 0 <= col + i < CAT_W:
            buf[col + i] = ch
    return "".join(buf)


def _cat_canvas(eye_l: str = "●", eye_r: str = "●", mouth: str = "ω",
                tail: int = 0, ear: int = 0) -> list[str]:
    """Рисует котика нужной мимикой/хвостом/ушками (без цветов)."""
    rows = [
        " " * (12 + ear) + "/\\___________/\\" + " " * (12 - ear),
        " " * 9 + "/" + " " * 19 + "\\" + " " * 9,
        " " * 7 + "/" + " " * 5 + eye_l + " " * 11 + eye_r + " " * 5 + "\\" + " " * 7,
        "  =   |" + " " * 12 + mouth + " " * 12 + "|   =  ",
        " " * 7 + "\\" + " " * 5 + "~" + " " * 11 + "~" + " " * 5 + "/" + " " * 7,
        " " * 9 + "\\" + " " * 19 + "/" + " " * 9,
        " " * 11 + "\\_______________/" + " " * 11,
        " " * 12 + "/" + "   |     |   " + "\\" + " " * 12,
        " " * 11 + "/" + "    |     |    " + "\\" + " " * 11,
        " " * 10 + "(" + "    (       )    " + ")" + " " * 10,
        " " * 11 + "\\____\\     /____/" + " " * 11,
        " " * 16 + "|" + " " * 5 + "|" + " " * 16,
        " " * 14 + "(___) (___)" + " " * 14,
    ]
    rows = [r.ljust(CAT_W) for r in rows]
    # Хвостик: основание всегда на месте, а кончик плавно качается влево-вправо
    rows[9] = _cat_put(rows[9], 29, "\\___/")
    if tail == 0:
        rows[8] = _cat_put(rows[8], 34, "|")
        rows[7] = _cat_put(rows[7], 34, "|")
    elif tail == 1:
        rows[8] = _cat_put(rows[8], 33, "\\")
        rows[7] = _cat_put(rows[7], 32, "\\")
    else:
        rows[8] = _cat_put(rows[8], 34, "/")
        rows[7] = _cat_put(rows[7], 35, "/")
    return rows


def _cat_frame(t: float) -> list[str]:
    """Кадр анимации на момент времени t (сек): мигает, виляет хвостом, мурчит."""
    phase = t % 7.0
    eye_l = eye_r = "●"
    bubble = ""
    ear = 0
    tail = (0, 1, 0, 2)[int(t * 2.8) % 4]

    if 0.60 <= phase < 0.78 or 3.10 <= phase < 3.26:
        eye_l = eye_r = "-"            # моргает
    elif 4.80 <= phase < 5.04:
        eye_r = "^"                    # подмигивает
    elif 1.70 <= phase < 2.75:
        eye_l = eye_r = "^"            # жмурится от радости
        bubble = "Мяу!"
    elif 5.60 <= phase < 6.40:
        eye_l = eye_r = "^" if phase < 5.85 else "●"
        bubble = "мур~"
    elif 3.75 <= phase < 4.02 or 6.55 <= phase < 6.78:
        ear = 1                        # дёргает ушками

    rows = _cat_canvas(eye_l=eye_l, eye_r=eye_r, tail=tail, ear=ear)

    if 1.55 <= phase < 3.05:           # сердечки всплывают слева
        p = (phase - 1.55) / 1.50
        for k, col in enumerate((1, 4)):
            q = (p + 0.35 * k) % 1.0
            row = 10 - int(q * 8)
            rows[row] = _cat_put(rows[row], col, "♥")
    if 5.50 <= phase < 6.50:           # сердечко при мурчании
        p = (phase - 5.50) / 1.00
        row = 9 - int(p * 6)
        rows[row] = _cat_put(rows[row], 3, "♥")
    if bubble:
        rows[3] = _cat_put(rows[3], 41, bubble)
    return rows


def _cat_colorize(rows: list[str]) -> list[str]:
    """Раскрашивает готовый кадр (или просто убирает хвостовые пробелы)."""
    if not COLOR_OUT:
        return [r.rstrip() for r in rows]

    def code_at(ri: int, ci: int, ch: str) -> str:
        if ch == " ":
            return ""
        if ch == "♥":
            return BOLD + FG_RED
        if ci >= CAT_BODY_W:
            return BOLD + FG_CYAN
        if ri == 2 and ci in (13, 25):
            return BOLD + FG_YELLOW
        if ri == 3 and ci in (2, 19, 36):
            return BOLD + FG_YELLOW
        return FG_PINK

    result: list[str] = []
    for ri, row in enumerate(rows):
        parts: list[str] = []
        cur = None
        buf: list[str] = []

        def flush() -> None:
            nonlocal buf
            if buf:
                chunk = "".join(buf)
                parts.append((cur + chunk + RESET) if cur else chunk)
                buf = []

        for ci, ch in enumerate(row):
            code = code_at(ri, ci, ch)
            if code != cur:
                flush()
                cur = code
            buf.append(ch)
        flush()
        result.append("".join(parts).rstrip())
    return result


def _key_pressed() -> bool:
    """True, если в буфере ввода уже есть нажатая клавиша (не съедая её)."""
    if os.name == "nt":
        try:
            import msvcrt
            return bool(msvcrt.kbhit())
        except Exception:
            return False
    try:
        import select
        ready, _, _ = select.select([sys.stdin], [], [], 0)
        return bool(ready)
    except Exception:
        return False


def can_animate_cat() -> bool:
    if sys.platform == "win32" and not IS_WIN_CONSOLE:
        return False   # в mintty/pipe kbhit не увидит ввод — анимация зависла бы
    return bool(
        ANSI_OK
        and sys.stdin.isatty()
        and sys.stdout.isatty()
        and os.environ.get("TERM", "").lower() != "dumb"
        and shutil.get_terminal_size((80, 24)).columns >= CAT_W + 4
    )


def ask_user_pinned(term_rows: int, prompt_fancy: str) -> str:
    """Котик анимируется в закреплённой шапке сверху (строки 1..CAT_H),
    а ввод находится на нижней строке экрана."""
    out = sys.stdout
    start = time.perf_counter() - 0.35
    while True:
        lines = _cat_colorize(_cat_frame(time.perf_counter() - start))
        buf = []
        for i, ln in enumerate(lines, start=1):
            buf.append(f"\x1b[{i};1H\x1b[2K{ln}")
        buf.append(f"\x1b[{term_rows};1H\x1b[2K{prompt_fancy}")
        out.write("".join(buf))
        out.flush()
        if _key_pressed():
            break
        frame_end = time.perf_counter() + CAT_FRAME_DELAY
        while time.perf_counter() < frame_end:
            if _key_pressed():
                break
            time.sleep(0.015)
        if _key_pressed():
            break
    return input("")


def ask_user_animated(prompt_visible: str, prompt_fancy: str, term_cols: int) -> str:
    """Большой котик анимируется над строкой ввода, пока пользователь не начал печатать.
    Затем вызывается обычный input() — со всем редактированием и вставкой."""
    out = sys.stdout
    h = CAT_H
    start = time.perf_counter() - 0.35   # чуть ближе к первому морганию
    first = True

    while True:
        elapsed = time.perf_counter() - start
        lines = _cat_colorize(_cat_frame(elapsed))
        if first:
            out.write("\r\n" * h + f"\x1b[{h}A")
            first = False
        else:
            out.write(f"\r\x1b[{h}A")
        for ln in lines:
            out.write("\x1b[2K" + ln + "\r\n")
        out.write("\x1b[2K" + prompt_fancy)
        out.flush()

        if _key_pressed():
            break
        frame_end = time.perf_counter() + CAT_FRAME_DELAY
        while time.perf_counter() < frame_end:
            if _key_pressed():
                break
            time.sleep(0.015)
        if _key_pressed():
            break

    line = input("")
    # Стираем котика, оставляя строку с набранным сообщением (если ввод не переносился)
    if "\n" not in line and "\r" not in line and len(prompt_visible) + len(line) < term_cols - 1:
        out.write(f"\r\x1b[{h + 1}A")
        for _ in range(h):
            out.write("\x1b[2K\x1b[1B\r")
        out.write("\x1b[1B\r")
        out.flush()
    return line


HELP_TEXT = """Команды:
  /help                — эта справка
  /exit                — выход (также /quit, /q)
  /clear               — очистить память диалога (в режиме чата)
  /settings            — показать текущие параметры
  /len N               — максимум новых токенов (по умолчанию 45; для стихов можно 80)
  /min N               — минимум новых токенов до стоп-токена (по умолчанию 2)
  /temp X              — температура: 0 = жадно, 0.72 = обычно, >1 = креативнее
  /top_k N             — top-k сэмплирование (по умолчанию 50; 0 = выключить)
  /top_p X             — nucleus sampling, 0 < X <= 1 (по умолчанию 0.9; 1 = выключить)
  /rep X               — штраф за повторы, X > 0 (по умолчанию 1.22; 1 = выключить)
  /ngram N             — запрет повтора n-грамм подряд (по умолчанию 0 = выключен)
  /seed N              — фиксированный seed; /seed без числа — случайный
  /reset               — вернуть параметры по умолчанию
Русские псевдонимы: /помощь, /выход, /очистить, /настройки, /длина, /температура, /повтор, /сид, /сброс."""


def _fmt_num(x: float) -> str:
    return f"{x:g}"


def apply_command(line: str, p: GenParams, defaults: GenParams):
    """Возвращает ('exit', None) | ('msg', текст) | ('ok', текст)."""
    parts = line.split(maxsplit=1)
    cmd = parts[0].lower()
    arg = parts[1].strip() if len(parts) > 1 else ""

    if cmd in ("/exit", "/quit", "/q", "/выход"):
        return "exit", None
    if cmd in ("/help", "/h", "/?", "/помощь"):
        return "msg", HELP_TEXT
    if cmd in ("/settings", "/настройки", "/параметры"):
        return "msg", "Параметры: " + describe_params(p)
    if cmd in ("/clear", "/очистить", "/память"):
        return "clear", "Память диалога очищена."
    if cmd in ("/reset", "/сброс"):
        for f in fields(GenParams):
            setattr(p, f.name, getattr(defaults, f.name))
        return "ok", "Параметры сброшены: " + describe_params(p)

    if cmd in ("/len", "/max", "/длина"):
        if not arg:
            return "msg", f"Максимум новых токенов = {p.max_tokens}"
        try:
            v = int(arg)
        except ValueError:
            return "err", "Нужно целое число: /len 60"
        if v < 1:
            return "err", "Длина должна быть >= 1."
        p.max_tokens = v
        if p.min_tokens > p.max_tokens:
            p.min_tokens = p.max_tokens
        return "ok", f"Максимум новых токенов = {v}"

    if cmd in ("/min", "/min_tokens", "/минимум"):
        if not arg:
            return "msg", f"Минимум новых токенов = {p.min_tokens}"
        try:
            v = int(arg)
        except ValueError:
            return "err", "Нужно целое число: /min 2"
        if v < 0:
            return "err", "Минимум должен быть >= 0."
        if v > p.max_tokens:
            return "err", f"Минимум не может быть больше максимума ({p.max_tokens})."
        p.min_tokens = v
        return "ok", f"Минимум новых токенов = {v}"

    if cmd in ("/temp", "/temperature", "/температура", "/т"):
        if not arg:
            return "msg", f"Температура = {_fmt_num(p.temperature)}"
        try:
            v = float(arg.replace(",", "."))
        except ValueError:
            return "err", "Нужно число: /temp 0.72"
        if v < 0:
            return "err", "Температура не может быть отрицательной."
        p.temperature = v
        return "ok", f"Температура = {_fmt_num(v)}" + (" (жадная генерация)" if v == 0 else "")

    if cmd in ("/top_k", "/топ_к"):
        if not arg:
            return "msg", f"top_k = {p.top_k}"
        try:
            v = int(arg)
        except ValueError:
            return "err", "Нужно целое число: /top_k 50"
        if v < 0:
            return "err", "top_k должен быть >= 0 (0 = выключить)."
        p.top_k = v
        return "ok", f"top_k = {v}" + (" (выключен)" if v == 0 else "")

    if cmd in ("/top_p", "/топ_п"):
        if not arg:
            return "msg", f"top_p = {_fmt_num(p.top_p)}"
        try:
            v = float(arg.replace(",", "."))
        except ValueError:
            return "err", "Нужно число: /top_p 0.9"
        if not (0.0 < v <= 1.0):
            return "err", "top_p должен быть в диапазоне (0, 1]."
        p.top_p = v
        return "ok", f"top_p = {_fmt_num(v)}" + (" (выключен)" if v == 1.0 else "")

    if cmd in ("/rep", "/повтор"):
        if not arg:
            return "msg", f"Штраф за повторы = {_fmt_num(p.rep)}"
        try:
            v = float(arg.replace(",", "."))
        except ValueError:
            return "err", "Нужно число: /rep 1.22"
        if v <= 0:
            return "err", "Штраф за повторы должен быть > 0."
        p.rep = v
        return "ok", f"Штраф за повторы = {_fmt_num(v)}" + (" (выключен)" if v == 1.0 else "")

    if cmd in ("/ngram", "/no_repeat_ngram", "/нграм"):
        if not arg:
            return "msg", f"Запрет повтора n-грамм = {p.no_repeat_ngram}"
        try:
            v = int(arg)
        except ValueError:
            return "err", "Нужно целое число: /ngram 3 (0 = выключить)"
        if v < 0:
            return "err", "Значение должно быть >= 0 (0 = выключить)."
        p.no_repeat_ngram = v
        return "ok", f"Запрет повтора n-грамм = {v}" + (" (выключен)" if v == 0 else "")

    if cmd in ("/seed", "/сид"):
        if not arg or arg.lower() in ("random", "none", "rand", "случайный"):
            p.seed = None
            return "ok", "Seed = случайный"
        try:
            v = int(arg)
        except ValueError:
            return "err", "Нужно целое число: /seed 42 (или /seed без числа — случайный)"
        p.seed = v
        return "ok", f"Seed = {v}"

    return "err", "Неизвестная команда. Введите /help."


def generate_with_output(gen: Generator, prompt: str, p: GenParams,
                         echo_prompt: bool, quiet: bool) -> dict:
    """Печатает ответ (с промптом или без) и статистику. Возвращает info."""
    if echo_prompt:
        sys.stdout.write(out_fmt(prompt, BOLD + FG_CYAN))
        sys.stdout.flush()

    def emit(delta: str) -> None:
        sys.stdout.write(delta)
        sys.stdout.flush()

    _, info = gen.generate(prompt, p, on_text=emit)
    sys.stdout.write("\n")
    sys.stdout.flush()

    if not quiet:
        if info["truncated"]:
            print(err_fmt(f"  ! Промпт длиннее контекста ({gen.n_ctx} ток.): обрезано {info['truncated']} ток. с начала.",
                          FG_YELLOW), file=sys.stderr)
        print("  " + format_stats(info), file=sys.stderr)
    return info


def run_chat_turn(gen: Generator, session: ChatSession, user_text: str,
                  p: GenParams, quiet: bool = False, echo_user: bool = False) -> dict:
    """Один ход диалога: сообщение пользователя -> ответ Кушки (со стримингом)."""
    prompt = session.build_prompt(user_text)
    if echo_user:
        print(out_fmt(f"{USER_NAME} › ", BOLD + FG_CYAN) + user_text)
    prefix = out_fmt(f"{BOT_NAME} › ", BOLD + FG_PINK) if COLOR_OUT else f"{BOT_NAME}: "
    started = False
    pending = ""

    def emit(delta: str) -> None:
        nonlocal started, pending
        if started:
            sys.stdout.write(delta)
            sys.stdout.flush()
            return
        # Ждём первый непробельный символ, чтобы не напечатать лишний пробел/перенос
        pending += delta
        visible = pending.lstrip()
        if visible:
            sys.stdout.write(prefix + visible)
            sys.stdout.flush()
            started = True
            pending = ""

    text, info = gen.generate(prompt, p, on_text=emit)
    reply = clean_bot_reply(text)
    if reply:
        if started:
            sys.stdout.write("\n")
        else:
            sys.stdout.write(prefix + reply + "\n")
        sys.stdout.flush()
        session.add(user_text, reply)
    else:
        if started:
            sys.stdout.write("\n")
        if info["reason"] == "interrupted":
            sys.stdout.write(prefix + out_fmt("(прервано)", DIM) + "\n")
        else:
            sys.stdout.write(prefix + out_fmt("(промолчала)", DIM) + "\n")
        sys.stdout.flush()

    if not quiet:
        if info["truncated"]:
            print(err_fmt(f"  ! Промпт длиннее контекста ({gen.n_ctx} ток.): обрезано {info['truncated']} ток. с начала.",
                          FG_YELLOW), file=sys.stderr)
        print("  " + format_stats(info), file=sys.stderr)
    return info


def interactive(gen: Generator, cfg: dict, device: torch.device, dtype: torch.dtype,
                params: GenParams, load_time: float, raw: bool = False) -> None:
    defaults = GenParams()
    dev_name = torch.cuda.get_device_name(device) if device.type == "cuda" else "процессор"
    n_params = sum(p.numel() for p in gen.model.parameters())
    dtype_str = str(dtype).replace("torch.", "")

    session = ChatSession()
    is_tty = sys.stdout.isatty()
    tsize = shutil.get_terminal_size((80, 24))
    term_cols, term_rows = tsize.columns, tsize.lines
    animate = can_animate_cat()
    pinned = bool(animate and term_rows >= CAT_H + 8)

    if pinned:
        # Котик закрепляется сверху: строки 1..CAT_H — шапка, ниже — прокручиваемый чат
        out = sys.stdout
        parts = ["\x1b[2J\x1b[H"]
        for i, ln in enumerate(_cat_colorize(_cat_frame(0.35)), start=1):
            parts.append(f"\x1b[{i};1H\x1b[2K{ln}")
        parts.append(f"\x1b[{CAT_H + 1};{term_rows}r")
        parts.append(f"\x1b[{CAT_H + 1};1H")
        out.write("".join(parts))
        out.flush()

    print(build_banner(
        "Кушка — локальный ИИ-кот",
        [
            f"GPT-2 · {cfg['n_layer']} слоёв · {n_params / 1e6:.1f} млн параметров",
            f"{device.type} · {dev_name} · {dtype_str} · загрузка {load_time:.1f} с",
        ],
    ))
    if raw:
        print(out_fmt("  Режим: ", DIM) + out_fmt("продолжение текста (--raw)", BOLD + FG_CYAN))
    else:
        print(out_fmt("  Режим: ", DIM)
              + out_fmt(f"диалог с Кушкой · помню {ChatSession.max_prompt_turns} последних обмена",
                        BOLD + FG_CYAN))
    print(out_fmt("  /help — команды · /settings — настройки · /clear — очистить память · /exit — выход",
                  DIM))

    while True:
        if raw:
            prompt_plain = ">>> "
            prompt_col = " › "
        else:
            prompt_plain = f"{USER_NAME}: "
            prompt_col = f" {USER_NAME} › "
        prompt_fancy = out_fmt(prompt_col, BOLD + FG_CYAN) if COLOR_OUT else prompt_plain
        try:
            if pinned:
                line = ask_user_pinned(term_rows, prompt_fancy)
            elif animate:
                visible_prompt = prompt_col if COLOR_OUT else prompt_plain
                line = ask_user_animated(visible_prompt, prompt_fancy, term_cols)
            else:
                line = input("\n" + prompt_fancy)
        except (EOFError, KeyboardInterrupt):
            print()
            if is_tty:
                print(out_fmt("  Пока-пока! Кушка ушла спать. =^.^=", BOLD + FG_YELLOW))
            break
        line = line.strip()
        if not line:
            continue
        if line.startswith("/"):
            cmd = line.split(maxsplit=1)[0].lower()
            status, message = apply_command(line, params, defaults)
            if status == "exit":
                if is_tty:
                    print(out_fmt("\n  Пока-пока! Кушка ушла спать. =^.^=", BOLD + FG_YELLOW))
                break
            if status == "clear":
                session.clear()
            if cmd in ("/help", "/h", "/?", "/помощь"):
                print_help()
            elif cmd in ("/settings", "/настройки", "/параметры"):
                print()
                print(settings_box(params))
            elif message:
                print_command_message(status, message)
            continue
        try:
            print()
            if raw:
                generate_with_output(gen, line, params, echo_prompt=False, quiet=False)
            else:
                run_chat_turn(gen, session, line, params, quiet=False)
        except KeyboardInterrupt:
            print(err_fmt("\n  ⚠ прервано", FG_YELLOW), file=sys.stderr)
        except Exception as e:  # noqa: BLE001
            print(err_fmt(f"\n  ✗ ошибка генерации: {type(e).__name__}: {e}", FG_RED), file=sys.stderr)
            gc.collect()
            if device.type == "cuda":
                try:
                    torch.cuda.empty_cache()
                except Exception:
                    pass

    if pinned:
        try:
            sys.stdout.write("\x1b[r\n")
            sys.stdout.flush()
        except Exception:
            pass


# --------------------------------------------------------------------------
# CLI
# --------------------------------------------------------------------------

def build_parser() -> argparse.ArgumentParser:
    d = GenParams()
    p = argparse.ArgumentParser(
        prog="run.py",
        description="Локальный запуск языковой модели (GPT-2) в терминале: чат с Кушкой или продолжение текста.",
        epilog='Примеры: python run.py  |  python run.py "Привет, как дела?"  |  '
               'python run.py --raw "Жил-был старик" -n 80 -t 0.9',
    )
    p.add_argument("prompt", nargs="*",
                   help="сообщение для Кушки (или начало текста в режиме --raw); без него — интерактивный режим")
    p.add_argument("-r", "--raw", action="store_true",
                   help="режим продолжения текста без диалога (модель продолжает введённый текст)")
    p.add_argument("-n", "--max-tokens", type=int, default=d.max_tokens,
                   help=f"максимум новых токенов (по умолчанию {d.max_tokens})")
    p.add_argument("--min-tokens", type=int, default=d.min_tokens,
                   help=f"минимум новых токенов до стоп-токена (по умолчанию {d.min_tokens})")
    p.add_argument("-t", "--temperature", type=float, default=d.temperature,
                   help=f"температура, 0 = жадно (по умолчанию {d.temperature})")
    p.add_argument("--top-k", type=int, default=d.top_k,
                   help=f"top-k, 0 = выключить (по умолчанию {d.top_k})")
    p.add_argument("--top-p", type=float, default=d.top_p,
                   help=f"top-p, 1 = выключить (по умолчанию {d.top_p})")
    p.add_argument("--rep", "--repetition-penalty", dest="rep", type=float, default=d.rep,
                   help=f"штраф за повторы, 1 = выключить (по умолчанию {d.rep})")
    p.add_argument("--no-repeat-ngram", "--ngram", dest="no_repeat_ngram", type=int,
                   default=d.no_repeat_ngram, metavar="N",
                   help=f"запрет повтора n-грамм подряд, 0 = выключить (по умолчанию {d.no_repeat_ngram})")
    p.add_argument("--seed", type=int, default=d.seed, help="seed для воспроизводимости")
    p.add_argument("--device", choices=["auto", "cuda", "cpu"], default="auto",
                   help="где считать: auto = CUDA если доступна, иначе CPU (по умолчанию auto)")
    p.add_argument("--dtype", choices=["auto", "float32", "float16", "bfloat16"], default="auto",
                   help="точность вычислений: auto = float16 на CUDA, float32 на CPU")
    p.add_argument("--model-dir", default=str(SCRIPT_DIR),
                   help="папка с config.json, model.safetensors, tokenizer.json (по умолчанию папка скрипта)")
    p.add_argument("--quiet", action="store_true", help="не выводить статистику и служебные сообщения")
    p.add_argument("-i", "--interactive", action="store_true",
                   help="всегда запускать интерактивный режим (даже если ввод подан через pipe)")
    p.add_argument("--no-color", action="store_true",
                   help="отключить цвета и рамки (также отключается переменной NO_COLOR)")
    return p


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    setup_color(args.no_color)

    if args.max_tokens < 1:
        parser.error("--max-tokens должен быть >= 1")
    if args.min_tokens < 0:
        parser.error("--min-tokens должен быть >= 0")
    if args.min_tokens > args.max_tokens:
        parser.error("--min-tokens не может быть больше --max-tokens")
    if args.temperature < 0:
        parser.error("--temperature не может быть отрицательной")
    if args.top_k < 0:
        parser.error("--top-k должен быть >= 0")
    if not (0.0 < args.top_p <= 1.0):
        parser.error("--top-p должен быть в диапазоне (0, 1]")
    if args.rep <= 0:
        parser.error("--rep должен быть > 0")
    if args.no_repeat_ngram < 0:
        parser.error("--no-repeat-ngram должен быть >= 0")

    # --quiet не должен ломать argparse.error (он пишет в stderr), поэтому глушим только свои выводы
    def log(msg: str) -> None:
        if not args.quiet:
            print(msg, file=sys.stderr)

    model_dir = Path(args.model_dir).expanduser().resolve()
    t_load = time.perf_counter()
    log(err_fmt("  Кушка просыпается... (загрузка модели)", DIM))
    try:
        model, tokenizer, cfg, device, dtype = load_model(model_dir, args.device, args.dtype)
    except Exception as e:  # noqa: BLE001
        print(err_fmt(f"Ошибка загрузки модели: {e}", FG_RED), file=sys.stderr)
        return 1
    load_time = time.perf_counter() - t_load
    gen = Generator(model, tokenizer, cfg, device, dtype)

    defaults = GenParams()
    params = GenParams(
        max_tokens=args.max_tokens,
        min_tokens=args.min_tokens,
        temperature=args.temperature,
        top_k=args.top_k,
        top_p=args.top_p,
        rep=args.rep,
        no_repeat_ngram=args.no_repeat_ngram,
        seed=args.seed,
    )

    prompt = " ".join(args.prompt) if args.prompt else ""
    if not prompt and not args.interactive and not sys.stdin.isatty():
        try:
            prompt = sys.stdin.read().strip()
        except Exception:
            prompt = ""

    if prompt:
        prompt = prompt.strip()
        try:
            if args.raw:
                generate_with_output(gen, prompt, params, echo_prompt=True, quiet=args.quiet)
            else:
                run_chat_turn(gen, ChatSession(), prompt, params, quiet=args.quiet,
                              echo_user=sys.stdout.isatty())
        except KeyboardInterrupt:
            print(err_fmt("\n  ⚠ прервано", FG_YELLOW), file=sys.stderr)
            return 130
        except Exception as e:  # noqa: BLE001
            print(err_fmt(f"\n  ✗ Ошибка генерации: {type(e).__name__}: {e}", FG_RED), file=sys.stderr)
            return 1
        return 0

    interactive(gen, cfg, device, dtype, params, load_time, raw=args.raw)
    return 0


if __name__ == "__main__":
    try:
        sys.exit(main())
    except BrokenPipeError:
        # вывод перенаправили в head/less и закрыли трубу — выходим тихо
        try:
            sys.stdout.close()
        except Exception:
            pass
        sys.exit(0)
