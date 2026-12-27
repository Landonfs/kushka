# -*- coding: utf-8 -*-
"""Кушка GUI — красивая интерфейсная версия локального ИИ-кота (tkinter + Pillow).

Запуск:  python app.py
Бэкенд (модель, генерация, память диалога) берётся из run.py.
"""
import ctypes
import gc
import math
import os
import queue
import random
import sys
import threading
import time
from dataclasses import replace
from pathlib import Path

import tkinter as tk
import tkinter.font as tkfont
from PIL import Image, ImageChops, ImageDraw, ImageFilter, ImageFont, ImageTk

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

try:
    import run as backend
    BACKEND_ERR = ""
except Exception as exc:  # noqa: BLE001
    backend = None
    BACKEND_ERR = f"{type(exc).__name__}: {exc}"

# --------------------------------------------------------------------------
# Палитра и шрифты
# --------------------------------------------------------------------------
BG_DEEP = (11, 8, 26)
TXT = (245, 243, 255)
TXT_MUTED = (165, 160, 198)
TXT_DIM = (120, 114, 158)
ACCENT = (255, 95, 162)       # розовый
ACCENT_LIGHT = (255, 143, 190)
VIOLET = (139, 92, 246)
CYAN = (56, 189, 248)
AMBER = (251, 191, 36)
GREEN = (74, 222, 128)
RED = (248, 113, 113)
PANEL_BOT = (36, 29, 73)
PANEL_BOT_BORDER = (64, 54, 112)

FONT_DIR = Path(os.environ.get("WINDIR", r"C:\Windows")) / "Fonts"
_FONT_FILES = {
    "regular": FONT_DIR / "segoeui.ttf",
    "semibold": FONT_DIR / "seguisb.ttf",
    "bold": FONT_DIR / "segoeuib.ttf",
    "italic": FONT_DIR / "segoeuii.ttf",
}
_font_cache = {}


def pil_font(size, weight="regular"):
    key = (int(size), weight)
    f = _font_cache.get(key)
    if f is None:
        try:
            f = ImageFont.truetype(str(_FONT_FILES.get(weight, _FONT_FILES["regular"])), int(size))
        except Exception:
            f = ImageFont.load_default()
        _font_cache[key] = f
    return f


def tk_font(size, weight="normal", slant="roman"):
    fam = "Segoe UI Semibold" if weight == "semibold" else "Segoe UI"
    return (fam, int(size), (weight if weight != "semibold" else "normal")) if slant == "roman" else (fam, int(size), "italic")


# --------------------------------------------------------------------------
# Геометрия окна
# --------------------------------------------------------------------------
M = 20
SW = 316
GAP = 14
CAT_SIZE = 248


def geometry(W, H):
    CX0 = M + SW + GAP
    CX1 = W - M
    CY0 = M
    CY1 = H - M
    cat_y = CY0 + 42
    pill_cy = cat_y + CAT_SIZE + 22
    title_y = pill_cy + 36
    sub_y = title_y + 44
    quip_y = sub_y + 28
    div_y = quip_y + 26
    info_y0 = div_y + 16
    info_y1 = info_y0 + 104
    btn_h = 44
    btn_bottom = CY1 - 18
    return {
        "W": W, "H": H,
        "CX0": CX0, "CX1": CX1, "CY0": CY0, "CY1": CY1,
        "cat_x": M + (SW - CAT_SIZE) // 2, "cat_y": cat_y,
        "pill_cy": pill_cy, "title_y": title_y, "sub_y": sub_y,
        "quip_y": quip_y, "div_y": div_y,
        "info_x0": M + 18, "info_x1": M + SW - 18, "info_y0": info_y0, "info_y1": info_y1,
        "btn_x0": M + 18, "btn_x1": M + SW - 18, "btn_h": btn_h,
        "btn1_y0": btn_bottom - btn_h, "btn1_y1": btn_bottom,
        "btn2_y0": btn_bottom - 2 * btn_h - 10, "btn2_y1": btn_bottom - btn_h - 10,
        "vx0": CX0 + 2, "vy0": CY0 + 78, "vx1": CX1 - 2, "vy1": CY1 - 90,
        "entry_x0": CX0 + 22, "entry_x1": CX1 - 86,
        "entry_y0": CY1 - 70, "entry_y1": CY1 - 22,
        "send_x0": CX1 - 74, "send_x1": CX1 - 22,
        "send_y0": CY1 - 72, "send_y1": CY1 - 20,
    }


# --------------------------------------------------------------------------
# Помощники для картинок
# --------------------------------------------------------------------------
_mask_cache = {}
_image_cache = {}


def rrect_mask(size, radius, ss=4):
    key = (size, radius)
    m = _mask_cache.get(key)
    if m is None:
        big = Image.new("L", (size * ss, size * ss), 0)
        ImageDraw.Draw(big).rounded_rectangle(
            [0, 0, size * ss - 1, size * ss - 1], radius=radius * ss, fill=255)
        m = big.resize((size, size), Image.LANCZOS)
        _mask_cache[key] = m
    return m


def rounded_image(w, h, r, fill, outline=None, ow=1, ss=4):
    """Антиалиасный прямоугольник со скруглёнными углами (RGBA)."""
    w, h = max(1, int(w)), max(1, int(h))
    key = ("rr", w, h, r, fill, outline, ow)
    img = _image_cache.get(key)
    if img is not None:
        return img
    big = Image.new("RGBA", (w * ss, h * ss), (0, 0, 0, 0))
    d = ImageDraw.Draw(big)
    d.rounded_rectangle([0, 0, w * ss - 1, h * ss - 1], radius=r * ss,
                        fill=fill, outline=outline, width=ow * ss if outline else 0)
    img = big.resize((w, h), Image.LANCZOS)
    _image_cache[key] = img
    return img


def gradient_image(w, h, r, c1, c2, angle="diag"):
    """Градиентная плашка со скруглёнными углами (RGBA)."""
    w, h = max(1, int(w)), max(1, int(h))
    key = ("grad", w, h, r, c1, c2, angle)
    img = _image_cache.get(key)
    if img is not None:
        return img
    small_w, small_h = 64, 64
    grad = Image.new("RGB", (small_w, small_h))
    px = grad.load()
    for y in range(small_h):
        for x in range(small_w):
            if angle == "diag":
                t = (x / (small_w - 1) * 0.55 + y / (small_h - 1) * 0.45)
            elif angle == "h":
                t = x / (small_w - 1)
            else:
                t = y / (small_h - 1)
            px[x, y] = tuple(int(c1[i] + (c2[i] - c1[i]) * t) for i in range(3))
    grad = grad.resize((w, h), Image.BICUBIC).convert("RGBA")
    ss = 4
    big = Image.new("L", (w * ss, h * ss), 0)
    ImageDraw.Draw(big).rounded_rectangle([0, 0, w * ss - 1, h * ss - 1], radius=r * ss, fill=255)
    grad.putalpha(big.resize((w, h), Image.LANCZOS))
    _image_cache[key] = grad
    return grad


def fit_text(draw, text, font, max_w):
    """Обрезает строку многоточием, чтобы влезла в max_w."""
    if draw.textlength(text, font=font) <= max_w:
        return text
    while len(text) > 1 and draw.textlength(text + "…", font=font) > max_w:
        text = text[:-1]
    return text.rstrip() + "…"


def wrap_text(text, font, max_w):
    """Перенос текста по словам (учитывает \\n и длинные слова)."""
    out = []
    for para in str(text).split("\n"):
        if not para.strip():
            out.append("")
            continue
        words = para.split(" ")
        line = ""
        for word in words:
            trial = word if not line else line + " " + word
            if font.getlength(trial) <= max_w:
                line = trial
                continue
            if line:
                out.append(line)
                line = ""
            while font.getlength(word) > max_w:
                cut = len(word)
                while cut > 1 and font.getlength(word[:cut]) > max_w:
                    cut -= 1
                out.append(word[:cut])
                word = word[cut:]
            line = word
        if line or not words:
            out.append(line)
    return out or [""]


def load_gif_frames():
    """Читает 4 гифки, обрезает в квадрат, скругляет и прореживает кадры."""
    specs = {
        "idle": ("ничего не делает.gif", 2),
        "happy": ("веселый.gif", 2),
        "write": ("пишет.gif", 1),
        "action": ("рандом действие.gif", 2),
        "pet": ("приятно.gif", 2),
    }
    result = {}
    for key, (name, step) in specs.items():
        path = SCRIPT_DIR / name
        frames, durs = [], []
        try:
            im = Image.open(path)
            n = getattr(im, "n_frames", 1)
            for i in range(0, n, step):
                im.seek(i)
                dur = int(im.info.get("duration", 60) or 60) * step
                fr = im.convert("RGBA")
                w, h = fr.size
                side = min(w, h)
                l, t = (w - side) // 2, (h - side) // 2
                fr = fr.crop((l, t, l + side, t + side)).resize((CAT_SIZE, CAT_SIZE), Image.LANCZOS)
                alpha = ImageChops.multiply(fr.getchannel("A"), rrect_mask(CAT_SIZE, 30))
                fr.putalpha(alpha)
                frames.append(fr)
                durs.append(max(45, dur))
        except Exception as exc:  # noqa: BLE001
            print(f"[gui] не удалось прочитать {name}: {exc}", file=sys.stderr)
        result[key] = (frames, durs)
    return result


def circular_avatar(frame, size):
    av = frame.resize((size, size), Image.LANCZOS).copy()
    mask = Image.new("L", (size * 4, size * 4), 0)
    ImageDraw.Draw(mask).ellipse([0, 0, size * 4 - 1, size * 4 - 1], fill=255)
    mask = mask.resize((size, size), Image.LANCZOS)
    if av.getchannel("A").getextrema() != (255, 255):
        mask = ImageChops.multiply(mask, av.getchannel("A"))
    av.putalpha(mask)
    return av


def _glow(arr, xx, yy, cx, cy, radius, color, strength):
    import numpy as np
    d2 = ((xx - cx) ** 2 + (yy - cy) ** 2) / float(radius * radius)
    f = np.exp(-d2 * 2.2) * strength
    arr += f[..., None] * np.array(color, np.float32)


def build_background(W, H, g, avatar=None):
    """Рисует фон, панели и статичные надписи. Возвращает PIL RGBA."""
    import numpy as np
    yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)
    t = (xx / max(1, W)) * 0.32 + (yy / max(1, H)) * 0.68
    c1 = np.array((10, 7, 24), np.float32)
    c2 = np.array((24, 16, 54), np.float32)
    arr = c1 + (c2 - c1) * t[..., None]
    _glow(arr, xx, yy, W * 0.08, H * 0.10, W * 0.42, (255, 80, 162), 0.36)
    _glow(arr, xx, yy, W * 0.92, H * 0.88, W * 0.48, (116, 80, 255), 0.40)
    _glow(arr, xx, yy, W * 0.55, H * 0.00, W * 0.36, (56, 170, 255), 0.16)
    _glow(arr, xx, yy, M + SW * 0.5, g["cat_y"] + CAT_SIZE * 0.45, CAT_SIZE * 0.92, (255, 80, 170), 0.26)
    arr = np.clip(arr, 0, 255).astype("uint8")
    base = Image.fromarray(arr, "RGB").convert("RGBA")

    # Панели (полупрозрачные, с тонкой светлой обводкой)
    layer = Image.new("RGBA", (W, H), (0, 0, 0, 0))
    d = ImageDraw.Draw(layer)
    d.rounded_rectangle([M, M, M + SW, H - M], radius=30, fill=(24, 19, 50, 228),
                        outline=(255, 255, 255, 24), width=2)
    d.rounded_rectangle([g["CX0"], g["CY0"], g["CX1"], g["CY1"]], radius=30, fill=(14, 11, 32, 232),
                        outline=(255, 255, 255, 20), width=2)
    # мягкий блик сверху панелей
    gloss = Image.new("RGBA", (W, H), (0, 0, 0, 0))
    gd = ImageDraw.Draw(gloss)
    gd.ellipse([M - 160, M - 200, M + SW + 120, M + 130], fill=(255, 255, 255, 12))
    gloss = gloss.filter(ImageFilter.GaussianBlur(46))
    # обрезаем блик панелью сайдбара
    pmask = Image.new("L", (W, H), 0)
    ImageDraw.Draw(pmask).rounded_rectangle([M, M, M + SW, H - M], radius=30, fill=255)
    layer.paste(Image.alpha_composite(layer, gloss), (0, 0), pmask)
    base = Image.alpha_composite(base, layer)

    over = Image.new("RGBA", (W, H), (0, 0, 0, 0))
    d = ImageDraw.Draw(over)
    # шапка чата
    d.line([(g["CX0"] + 26, g["CY0"] + 76), (g["CX1"] - 26, g["CY0"] + 76)], fill=(255, 255, 255, 22), width=1)
    if avatar is not None:
        av = circular_avatar(avatar, 48)
        over.alpha_composite(av, (g["CX0"] + 22, g["CY0"] + 14))
    else:
        d.ellipse([g["CX0"] + 22, g["CY0"] + 14, g["CX0"] + 70, g["CY0"] + 62], fill=(60, 45, 110, 255))
    d.text((g["CX0"] + 84, g["CY0"] + 16), "Кушка", font=pil_font(18, "bold"), fill=TXT + (255,))
    d.ellipse([g["CX0"] + 86, g["CY0"] + 50, g["CX0"] + 94, g["CY0"] + 58], fill=GREEN + (255,))
    d.text((g["CX0"] + 100, g["CY0"] + 45), "онлайн · локальная GPT-2", font=pil_font(11), fill=TXT_MUTED + (255,))

    # сайдбар: статичные надписи
    sx = M + SW // 2
    d.text((sx, g["title_y"]), "Кушка", font=pil_font(31, "bold"), fill=TXT + (255,), anchor="ma")
    d.text((sx, g["sub_y"]), "локальный ИИ-кот · GPT-2", font=pil_font(11), fill=TXT_MUTED + (255,), anchor="ma")
    d.line([(g["info_x0"], g["div_y"]), (g["info_x1"], g["div_y"])], fill=(255, 255, 255, 22), width=1)
    d.rounded_rectangle([g["info_x0"], g["info_y0"], g["info_x1"], g["info_y1"]], radius=18,
                        fill=(255, 255, 255, 12), outline=(255, 255, 255, 20), width=1)
    d.text((g["info_x0"] + 16, g["info_y0"] + 12), "МОДЕЛЬ И УСТРОЙСТВО", font=pil_font(9, "semibold"),
           fill=(150, 144, 190, 255))

    # композер: поле ввода, разделитель, подсказка
    d.line([(g["CX0"] + 26, g["CY1"] - 90), (g["CX1"] - 26, g["CY1"] - 90)], fill=(255, 255, 255, 16), width=1)
    d.rounded_rectangle([g["entry_x0"], g["entry_y0"], g["entry_x1"], g["entry_y1"]], radius=25,
                        fill=(31, 25, 62, 255), outline=(255, 255, 255, 30), width=1)
    d.rounded_rectangle([g["entry_x0"] + 1, g["entry_y0"] + 1, g["entry_x1"] - 1, g["entry_y1"] - 1], radius=24,
                        outline=(255, 255, 255, 10), width=1)
    d.text(((g["CX0"] + g["CX1"]) // 2, g["CY1"] - 15),
           "Кушка отвечает локально · твои сообщения никуда не отправляются",
           font=pil_font(9), fill=(128, 122, 168, 255), anchor="mm")
    base = Image.alpha_composite(base, over)
    return base


def render_button(label, w, h, r, kind="secondary", hover=False, size=12, weight="semibold"):
    """Красивая кнопка (PIL RGBA) с градиентом/стеклянным стилем."""
    if kind == "primary":
        c1 = (255, 124, 178) if hover else (255, 95, 162)
        c2 = (166, 118, 255) if hover else (139, 92, 246)
        img = gradient_image(w, h, r, c1, c2).copy()
        # лёгкий блик сверху
        gloss = Image.new("RGBA", (w, h), (0, 0, 0, 0))
        ImageDraw.Draw(gloss).rounded_rectangle([1, 1, w - 2, h // 2], radius=max(1, r - 2),
                                                fill=(255, 255, 255, 24))
        img = Image.alpha_composite(img, gloss)
        color = (255, 255, 255, 255)
    elif kind == "chip":
        base = rounded_image(w, h, r, (32, 26, 64, 255), (255, 95, 162, 255) if hover else (70, 60, 120, 255), 1)
        img = base.copy()
        color = (255, 220, 236, 255) if hover else (226, 220, 250, 255)
    elif kind == "danger":
        base = rounded_image(w, h, r, (70, 32, 60, 255) if hover else (46, 27, 58, 255), (255, 95, 162, 255), 1)
        img = base.copy()
        color = (255, 230, 240, 255)
    else:
        base = rounded_image(w, h, r, (58, 48, 104, 255) if hover else (40, 33, 78, 255), (255, 255, 255, 40), 1)
        img = base.copy()
        color = TXT + (255,)
    d = ImageDraw.Draw(img)
    d.text((w // 2, h // 2 - 1), label, font=pil_font(size, weight), fill=color, anchor="mm")
    return img


class SoundPlayer:
    """Озвучка через Windows MCI (mp3 без сторонних библиотек)."""

    def __init__(self):
        self._mci = None
        self._aliases = {}
        if sys.platform == "win32":
            try:
                self._mci = ctypes.windll.winmm.mciSendStringW
            except Exception:
                self._mci = None

    def _send(self, cmd):
        if self._mci is None:
            return 1
        try:
            buf = ctypes.create_unicode_buffer(256)
            return self._mci(cmd, buf, 255, None)
        except Exception:
            return 1

    def add(self, name, path):
        if self._mci is None:
            return
        path = Path(path)
        if not path.is_file():
            return
        alias = f"kushka_{name}"
        self._send(f"close {alias}")
        if self._send(f'open "{path}" type mpegvideo alias {alias}') == 0:
            self._aliases[name] = alias

    def play(self, name):
        alias = self._aliases.get(name)
        if alias:
            self._send(f"play {alias} from 0")

    def close(self):
        for alias in list(self._aliases.values()):
            self._send(f"close {alias}")
        self._aliases.clear()


def _rgb(c):
    return "#%02x%02x%02x" % (int(c[0]), int(c[1]), int(c[2]))


STATES = {
    "loading": {"gif": "write", "status": "просыпается…", "pill": (78, 58, 150), "dot": (216, 200, 255),
                "quips": ["загружаю модель..."]},
    "idle": {"gif": "idle", "status": "ничего не делает", "pill": (46, 38, 92), "dot": (56, 189, 248),
             "quips": ["мурчит себе под нос", "смотрит в окно на птичек", "умывается лапкой",
                       "ждёт твоего сообщения", "греет тёплый процессор"]},
    "writing": {"gif": "write", "status": "пишет ответ…", "pill": (104, 40, 84), "dot": (255, 143, 190),
                "quips": ["подбирает нужные слова…", "печатает лапками по клавишам", "думает, что ответить…"]},
    "happy": {"gif": "happy", "status": "веселится!", "pill": (104, 76, 30), "dot": (251, 191, 36),
              "quips": ["Мяу! Хорошее настроение", "мурчит от радости", "ловит солнечные зайчики"]},
    "action": {"gif": "action", "status": "шалит!", "pill": (30, 76, 108), "dot": (56, 189, 248),
               "quips": ["ловит свой хвост!", "кувыркается от скуки", "прячется в коробке"]},
    "pet": {"gif": "pet", "status": "мурчит от удовольствия", "pill": (96, 42, 86), "dot": (255, 150, 190),
            "quips": ["тебе приятно? и мне!", "мур-р-р... ещё разок", "гладь меня почаще"]},
    "error": {"gif": "idle", "status": "что-то сломалось", "pill": (98, 34, 44), "dot": (248, 113, 113),
              "quips": ["модель не загрузилась :("]},
}

CHIPS = [
    "Привет! Как дела?",
    "Расскажи о себе",
    "Что ты любишь кушать?",
    "Помурчи мне, пожалуйста",
]


class KushkaApp:
    def __init__(self, root):
        self.root = root
        self.W = 1180
        self.H = 780
        self.g = geometry(self.W, self.H)

        # --- гифки ---
        pil = load_gif_frames()
        self.gif_photos = {}
        for key, (frames, durs) in pil.items():
            self.gif_photos[key] = ([ImageTk.PhotoImage(fr) for fr in frames], durs)
        avatar_frame = pil["idle"][0][0] if pil.get("idle") and pil["idle"][0] else None
        self._avatar_src = avatar_frame
        self._avatar36 = circular_avatar(avatar_frame, 36) if avatar_frame is not None else None
        self._ph_active = False

        # --- состояние ---
        self.state = "loading"
        self.quip = STATES["loading"]["quips"][0]
        self.model_ready = False
        self.load_error = ""
        self.gen = None
        self.session = None
        self.cfg = {}
        self.device = None
        self.dtype = None
        self.load_time = 0.0
        self.device_name = ""
        self.params = backend.GenParams() if backend is not None else None

        self.messages = []
        self.busy = False
        self.sounds = SoundPlayer()
        self.sounds.add("click", SCRIPT_DIR / "click.mp3")
        self.sounds.add("meow", SCRIPT_DIR / "мяу.mp3")
        self.scroll = 0
        self.max_scroll = 0
        self.auto_follow = True
        self.vp_h = 1
        self.content_h = 0
        self.chip_regions = []
        self.hover_chip = -1
        self.typing_phase = 0
        self._render_job = None
        self._typing_job = None
        self._typing_idx = -1
        self._resize_job = None
        self._anim_job = None
        self._anim_token = 0
        self.frame_idx = 0
        self.idle_job = None
        self.temp_job = None
        self.after_job = None

        # --- модалка настроек ---
        self.settings_open = False
        self.drag_slider = None
        self.slider_geom = {}
        self.modal_buttons = {}
        self.modal_values = {}
        self.card_x0 = self.card_y0 = self.card_x1 = self.card_y1 = 0
        self.hover_btn = ""
        self._seed_syncing = False

        self.q = queue.Queue()
        self.photo_refs = {}

        # --- виджеты ---
        self.cv = tk.Canvas(root, highlightthickness=0, bd=0, bg="#0b081a", cursor="arrow")
        self.cv.pack(fill="both", expand=True)
        self.entry = tk.Entry(
            root, bd=0, relief="flat", bg="#1f193e", fg="#f5f3ff", insertbackground="#ff5fa2",
            disabledbackground="#1f193e", disabledforeground="#8a84ad",
            font=("Segoe UI", 12), highlightthickness=0, selectbackground="#ff5fa2",
            selectforeground="#ffffff",
        )
        self.seed_var = tk.StringVar()
        self.seed_entry = tk.Entry(
            root, textvariable=self.seed_var, bd=0, relief="flat", bg="#241d49", fg="#f5f3ff",
            insertbackground="#ff5fa2", font=("Segoe UI", 11), highlightthickness=0,
            justify="center", selectbackground="#ff5fa2", selectforeground="#ffffff",
            disabledbackground="#241d49", disabledforeground="#8a84ad",
        )
        self._seed_win = None
        self.seed_entry.bind("<KeyRelease>", self._on_seed_changed)
        self.seed_entry.bind("<FocusOut>", self._on_seed_changed)
        self.seed_entry.bind("<Return>", lambda e: self._close_modal())
        self.entry.bind("<Return>", self._on_send_key)
        self.entry.bind("<FocusIn>", self._on_entry_focus_in)
        self.entry.bind("<FocusOut>", self._on_entry_focus_out)

        self.cat_item = None
        self.chat_item = None
        self.entry_win = None
        self.placeholder_item = None
        self.base_pil = None

        self.root.bind("<Configure>", self._on_configure)
        self.root.bind("<Escape>", lambda e: self._close_modal() if self.settings_open else None)
        self.cv.bind("<Button-1>", self._on_click)
        self.cv.bind("<B1-Motion>", self._on_drag)
        self.cv.bind("<ButtonRelease-1>", self._on_release)
        self.cv.bind("<Motion>", self._on_motion)
        self.cv.bind("<Leave>", lambda e: self._set_hover("", -1))
        self.cv.bind("<MouseWheel>", self._on_wheel)

        self._build_ui()
        self._start_anim()
        self.root.after(40, self._poll)
        self._start_load()

    # ------------------------------------------------------------------
    # Загрузка модели в фоне
    # ------------------------------------------------------------------
    def _start_load(self):
        if backend is None:
            self.q.put(("load_error", f"не импортируется run.py: {BACKEND_ERR}"))
            return
        threading.Thread(target=self._load_worker, daemon=True).start()

    def _load_worker(self):
        try:
            t0 = time.perf_counter()
            model, tokenizer, cfg, device, dtype = backend.load_model(SCRIPT_DIR, "auto", "auto")
            gen = backend.Generator(model, tokenizer, cfg, device, dtype)
            load_time = time.perf_counter() - t0
            self.q.put(("loaded", gen, cfg, device, dtype, load_time))
        except Exception as exc:  # noqa: BLE001
            gc.collect()
            self.q.put(("load_error", f"{type(exc).__name__}: {exc}"))

    # ------------------------------------------------------------------
    # Построение интерфейса
    # ------------------------------------------------------------------
    def _build_ui(self):
        cv = self.cv
        g = self.g
        self.vp_rect = (g["vx0"], g["vy0"], g["vx1"], g["vy1"])
        cv.delete("all")
        self.photo_refs.clear()

        avatar = self._avatar_pil()
        self.base_pil = build_background(self.W, self.H, g, avatar)
        self.bg_photo = ImageTk.PhotoImage(self.base_pil)
        self.photo_refs["bg"] = self.bg_photo
        cv.create_image(0, 0, anchor="nw", image=self.bg_photo)

        # гифка кота
        key = STATES[self.state]["gif"]
        frames = self.gif_photos.get(key, ([], []))[0]
        img = frames[self.frame_idx % len(frames)] if frames else None
        self.cat_item = cv.create_image(g["cat_x"], g["cat_y"], anchor="nw", image=img)

        # кнопки сайдбара и отправки
        bw = g["btn_x1"] - g["btn_x0"]
        bh = g["btn_h"]
        self.btn_photos = {
            "clear": [ImageTk.PhotoImage(render_button("Очистить чат", bw, bh, 15, "secondary", h, 11))
                      for h in (False, True)],
            "settings": [ImageTk.PhotoImage(render_button("Настройки", bw, bh, 15, "primary", h, 11))
                         for h in (False, True)],
            "send": [ImageTk.PhotoImage(render_button("↑", g["send_x1"] - g["send_x0"],
                                                      g["send_y1"] - g["send_y0"], 18, "primary", h, 21, "bold"))
                     for h in (False, True)],
        }
        self.btn_items = {
            "clear": cv.create_image(g["btn_x0"], g["btn1_y0"], anchor="nw",
                                     image=self.btn_photos["clear"][0]),
            "settings": cv.create_image(g["btn_x0"], g["btn2_y0"], anchor="nw",
                                        image=self.btn_photos["settings"][0]),
            "send": cv.create_image(g["send_x0"], g["send_y0"], anchor="nw",
                                    image=self.btn_photos["send"][0]),
        }
        self.hover_btn = ""

        # поле ввода
        self.entry.configure(width=1)
        cy = (g["entry_y0"] + g["entry_y1"]) // 2
        self.entry_win = cv.create_window(g["entry_x0"] + 20, cy, anchor="w", window=self.entry,
                                          width=max(20, g["entry_x1"] - g["entry_x0"] - 40), height=34)
        if not self.model_ready:
            self.entry.configure(state="disabled")
        if self._ph_active:
            self._set_placeholder(True)
        else:
            self._update_placeholder()

        # область чата
        self.chat_item = cv.create_image(g["vx0"], g["vy0"], anchor="nw")

        self._draw_scrollbar()
        self._update_sidebar()
        self.hover_chip = -1
        self.render_chat(force=True)
        if self.settings_open:
            self._draw_modal()

    def _avatar_pil(self):
        return self._avatar_src

    # ------------------------------------------------------------------
    # Анимация гифок и состояния котика
    # ------------------------------------------------------------------
    def _start_anim(self):
        self._anim_token += 1
        tok = self._anim_token
        if self._anim_job is not None:
            try:
                self.root.after_cancel(self._anim_job)
            except Exception:
                pass
            self._anim_job = None
        key = STATES[self.state]["gif"]
        frames, _ = self.gif_photos.get(key, ([], []))
        if not frames:
            return
        self.frame_idx = 0
        self._show_frame(key, 0)
        self._anim_job = self.root.after(30, lambda: self._anim_step(tok, key, 1))

    def _show_frame(self, key, idx):
        frames, _ = self.gif_photos.get(key, ([], []))
        if not frames or self.cat_item is None:
            return
        idx %= len(frames)
        self.frame_idx = idx
        try:
            self.cv.itemconfig(self.cat_item, image=frames[idx])
        except tk.TclError:
            pass

    def _anim_step(self, tok, key, idx):
        if tok != self._anim_token:
            return
        frames, durs = self.gif_photos.get(key, ([], []))
        if not frames:
            return
        self._show_frame(key, idx)
        delay = durs[idx % len(durs)] if durs else 70
        self._anim_job = self.root.after(max(30, int(delay)), lambda: self._anim_step(tok, key, idx + 1))

    def set_state(self, state, quip=None):
        self.state = state
        self.quip = quip or random.choice(STATES[state]["quips"])
        self._start_anim()
        self._update_sidebar()

    def _cancel_jobs(self):
        for attr in ("idle_job", "temp_job", "after_job"):
            job = getattr(self, attr)
            if job is not None:
                try:
                    self.root.after_cancel(job)
                except Exception:
                    pass
                setattr(self, attr, None)

    def _schedule_idle_event(self, lo=6000, hi=13000):
        if self.idle_job is not None:
            try:
                self.root.after_cancel(self.idle_job)
            except Exception:
                pass
        self.idle_job = None
        if not self.model_ready:
            return
        self.idle_job = self.root.after(random.randint(lo, hi), self._on_idle_event)

    def _on_idle_event(self):
        self.idle_job = None
        if not self.model_ready or self.busy or self.settings_open or self.state != "idle":
            if self.state == "idle" and self.model_ready and not self.busy:
                self._schedule_idle_event(2500, 5000)
            return
        self._enter_temp("happy" if random.random() < 0.55 else "action")

    def _enter_temp(self, kind, delay=0):
        for attr in ("idle_job", "after_job", "temp_job"):
            job = getattr(self, attr)
            if job is not None:
                try:
                    self.root.after_cancel(job)
                except Exception:
                    pass
                setattr(self, attr, None)
        if kind == "happy":
            dur = random.randint(2700, 4300)
        elif kind == "pet":
            dur = random.randint(3200, 4600)
        else:
            dur = random.randint(2400, 3200)
        self.set_state(kind)

        def end():
            self.temp_job = None
            if self.state == kind and not self.busy:
                self.set_state("idle")
                self._schedule_idle_event()
        self.temp_job = self.root.after(dur, end)

    def _on_cat_click(self):
        self.sounds.play("meow")
        if self.busy or not self.model_ready or self.settings_open or self.state in ("loading", "error"):
            return
        self._enter_temp("pet")

    def _after_reply_mood(self):
        if random.random() < 0.40:
            if self.after_job is not None:
                try:
                    self.root.after_cancel(self.after_job)
                except Exception:
                    pass
            self.after_job = self.root.after(700, lambda: (setattr(self, "after_job", None),
                                                           self._enter_temp(random.choice(("happy", "action")))))
        else:
            self._schedule_idle_event(4500, 9500)

    # ------------------------------------------------------------------
    # Боковая панель
    # ------------------------------------------------------------------
    def _info_rows(self):
        if self.model_ready and self.gen is not None:
            try:
                n_params = sum(p.numel() for p in self.gen.model.parameters())
            except Exception:
                n_params = 0
            nl = self.cfg.get("n_layer", 12)
            dtype_str = str(self.dtype).replace("torch.", "")
            dev = str(self.device)
            return [
                f"GPT-2 · {nl} слоёв · {n_params / 1e6:.1f} млн",
                self.device_name or dev,
                f"{dev} · {dtype_str} · загрузка {self.load_time:.1f} с",
            ]
        if self.load_error:
            err = self.load_error
            if len(err) > 34:
                err = err[:33] + "…"
            return ["модель не загрузилась", err, "проверь файлы модели рядом"]
        return ["загружаю модель…", "GPT-2 medium · 24 слоя · 355 млн", "cuda или cpu · float16 на GPU"]

    def _badge_text(self):
        if self.model_ready and self.device is not None:
            return f"{self.device} · {str(self.dtype).replace('torch.', '')}"
        if self.load_error:
            return "ошибка загрузки"
        return "загрузка…"

    def _rrect(self, x0, y0, x1, y1, r, **kw):
        pts = [x0 + r, y0, x1 - r, y0, x1, y0, x1, y0 + r, x1, y1 - r, x1, y1,
               x1 - r, y1, x0 + r, y1, x0, y1, x0, y1 - r, x0, y0 + r, x0, y0]
        fill = kw.get("fill")
        kw.setdefault("outline", fill)
        return self.cv.create_polygon(pts, smooth=True, splinesteps=28, **kw)

    def _update_sidebar(self):
        cv = self.cv
        g = self.g
        cv.delete("dyn")
        st = STATES[self.state]
        sx = M + SW // 2
        status = st["status"]
        try:
            tw = tkfont.Font(family="Segoe UI", size=10, weight="bold").measure(status)
        except Exception:
            tw = int(len(status) * 7.4)
        pw = max(168, tw + 54)
        x0, x1 = sx - pw // 2, sx + pw // 2
        y0, y1 = g["pill_cy"] - 15, g["pill_cy"] + 15
        pill = _rgb(st["pill"])
        self._rrect(x0, y0, x1, y1, 15, fill=pill, outline=pill, tags="dyn")
        cv.create_oval(x0 + 16, g["pill_cy"] - 4, x0 + 24, g["pill_cy"] + 4,
                       fill=_rgb(st["dot"]), outline=_rgb(st["dot"]), tags="dyn")
        cv.create_text(sx + 6, g["pill_cy"] - 1, text=status, fill="#f5f3ff",
                       font=("Segoe UI", 10, "bold"), anchor="center", tags="dyn")
        cv.create_text(sx, g["quip_y"], text=self.quip, fill="#ffa8cc",
                       font=("Segoe UI", 10, "italic"), anchor="center", tags="dyn")
        cv.create_text(g["CX1"] - 28, g["CY0"] + 38, text=self._badge_text(), fill="#a7a0c8",
                       font=("Segoe UI", 9), anchor="e", tags="dyn")
        for i, row in enumerate(self._info_rows()[:3]):
            cv.create_text(g["info_x0"] + 16, g["info_y0"] + 36 + i * 21, text=row,
                           fill="#ece7ff" if i == 0 else "#b3accf",
                           font=("Segoe UI", 9, "bold" if i == 0 else "normal"),
                           anchor="nw", tags="dyn")

    def _update_placeholder(self):
        if self.placeholder_item is None:
            return
        try:
            empty = not self.entry.get()
        except Exception:
            empty = True
        if self.load_error:
            txt = "Модель не загрузилась :("
        elif not self.model_ready:
            txt = "Кушка просыпается…"
        elif self.busy:
            txt = "Кушка печатает…"
        else:
            txt = "Напиши Кушке сообщение…"
        self.cv.itemconfig(self.placeholder_item, text=txt if empty else "")

        # ------------------------------------------------------------------
    # Отрисовка чата (PIL → картинка на канвасе)
    # ------------------------------------------------------------------
    def _reason_text(self, info):
        reason = info.get("reason", "")
        if backend is not None:
            reason = getattr(backend, "REASON_TEXT", {}).get(reason, reason)
        return reason

    def _meta_text(self, info):
        if not info:
            return ""
        return (f"{info.get('tokens', 0)} ток. · {info.get('seconds', 0.0):.2f} с · "
                f"{info.get('speed', 0.0):.1f} ток/с · стоп: {self._reason_text(info)}")

    def _render_content(self, Wc, Vh):
        """Возвращает (PIL RGBA контент, высота контента, регионы чипсов)."""
        d = ImageDraw.Draw(Image.new("RGBA", (1, 1)))
        pad_x = 22
        if not self.messages:
            return self._render_welcome(Wc, Vh, pad_x)

        f_body = pil_font(15)
        f_ital = pil_font(15, "italic")
        f_name = pil_font(12, "semibold")
        f_meta = pil_font(10)
        f_ts = pil_font(10)
        line_h = 22
        bubble_pad_x, bubble_pad_y = 18, 12
        user_max_w = int(Wc * 0.66) - bubble_pad_x * 2
        bot_max_w = int(Wc * 0.68) - bubble_pad_x * 2
        avatar36 = getattr(self, "_avatar36", None)

        descs = []
        y = 16
        for i, msg in enumerate(self.messages):
            if msg["role"] == "user":
                lines = wrap_text(msg["text"], f_body, max(120, user_max_w))
                text_w = max(d.textlength(ln, font=f_body) for ln in lines)
                bw = int(max(64, text_w)) + bubble_pad_x * 2
                bh = len(lines) * line_h + bubble_pad_y * 2 - 2
                descs.append({"kind": "user", "y": y, "lines": lines, "bw": bw, "bh": bh})
                y += bh + 22 + 16
            else:
                streaming = bool(msg.get("streaming"))
                text = msg.get("text", "")
                meta = msg.get("meta")
                is_error = bool(msg.get("error"))
                if streaming and not text:
                    dots = "." * ((self.typing_phase % 3) + 1)
                    lines = ["Кушка печатает" + dots]
                    bw = int(max(160, d.textlength(lines[0], font=f_ital))) + bubble_pad_x * 2
                    bh = line_h + bubble_pad_y * 2 + 4
                    descs.append({"kind": "bot", "y": y, "lines": lines, "bw": bw, "bh": bh,
                                  "streaming": True, "typing": True, "meta": "", "error": False})
                    y += 22 + bh + 24 + 14
                    continue
                font = f_body
                if streaming:
                    shown = text
                elif not text:
                    shown = "…промолчала"
                    font = f_ital
                else:
                    shown = text
                lines = wrap_text(shown, font, max(140, bot_max_w))
                text_w = max(d.textlength(ln, font=font) for ln in lines)
                bw = int(max(64, text_w)) + bubble_pad_x * 2
                bh = len(lines) * line_h + bubble_pad_y * 2 - 2
                if streaming:
                    meta_str = "печатает…"
                elif meta is not None:
                    meta_str = self._meta_text(meta)
                else:
                    meta_str = ""
                descs.append({"kind": "bot", "y": y, "lines": lines, "bw": bw, "bh": bh,
                              "streaming": streaming, "typing": False, "meta": meta_str,
                              "error": is_error, "empty": (not text and not streaming),
                              "cursor": streaming})
                y += 22 + bh + (24 if meta_str else 10) + 14
        total_h = max(y + 6, Vh)
        content = Image.new("RGBA", (Wc, total_h), (0, 0, 0, 0))
        dc = ImageDraw.Draw(content)

        for ds in descs:
            y0 = ds["y"]
            bh = ds["bh"]
            bw = ds["bw"]
            lines = ds["lines"]
            if ds["kind"] == "user":
                x1 = Wc - pad_x
                x0 = x1 - bw
                bub = gradient_image(bw, bh, 18, (255, 95, 162), (139, 92, 246))
                content.alpha_composite(bub, (x0, y0))
                for li, ln in enumerate(lines):
                    dc.text((x0 + bubble_pad_x, y0 + bubble_pad_y + li * line_h), ln,
                            font=f_body, fill=(255, 255, 255, 255))

        # второй проход: боты (и время у сообщений пользователя)
        bi = 0
        for i, msg in enumerate(self.messages):
            if msg["role"] == "user":
                ds = descs[bi]
                y0, bh, bw, lines = ds["y"], ds["bh"], ds["bw"], ds["lines"]
                x1 = Wc - pad_x
                ts = msg.get("ts", "")
                if ts:
                    dc.text((x1, y0 + bh + 5), ts, font=f_ts, fill=(126, 119, 168, 255), anchor="ra")
            else:
                ds = descs[bi]
                y0, bh, bw, lines = ds["y"], ds["bh"], ds["bw"], ds["lines"]
                ax = pad_x
                if avatar36 is not None:
                    content.alpha_composite(avatar36, (ax, y0))
                else:
                    dc.ellipse([ax, y0, ax + 36, y0 + 36], fill=(70, 55, 125, 255))
                tx = ax + 48
                dc.text((tx, y0 - 1), backend.BOT_NAME if backend is not None else "Кушка",
                        font=f_name, fill=(255, 156, 198, 255))
                by = y0 + 21
                if ds["error"]:
                    fill, outline, tcol = (62, 28, 48, 255), (140, 62, 84, 255), (255, 222, 228, 255)
                elif ds["typing"]:
                    fill, outline, tcol = (30, 25, 62, 255), (64, 54, 112, 255), (196, 188, 232, 255)
                elif ds.get("empty"):
                    fill, outline, tcol = (30, 25, 62, 255), (64, 54, 112, 255), (150, 143, 190, 255)
                else:
                    fill, outline, tcol = (36, 29, 73, 255), (64, 54, 112, 255), (241, 238, 255, 255)
                dc.rounded_rectangle([tx, by, tx + bw, by + bh], radius=18, fill=fill, outline=outline, width=1)
                fnt = f_ital if (ds.get("empty") or ds["typing"]) else f_body
                for li, ln in enumerate(lines):
                    dc.text((tx + bubble_pad_x, by + bubble_pad_y + li * line_h), ln,
                            font=fnt, fill=tcol)
                if ds.get("cursor") and lines:
                    lw = d.textlength(lines[-1], font=f_body)
                    cx0 = tx + bubble_pad_x + int(lw) + 3
                    cy0 = by + bubble_pad_y + (len(lines) - 1) * line_h + 2
                    dc.rounded_rectangle([cx0, cy0, cx0 + 3, cy0 + 18], radius=1, fill=(255, 143, 190, 255))
                if ds["meta"]:
                    mcol = (255, 156, 198, 255) if ds["streaming"] else (132, 125, 172, 255)
                    dc.text((tx + 4, by + bh + 7), ds["meta"], font=f_meta, fill=mcol)
            bi += 1
        return content, total_h, []

    def _render_welcome(self, Wc, Vh, pad_x):
        f_title = pil_font(30, "bold")
        f_sub = pil_font(13)
        f_small = pil_font(11, "semibold")
        f_chip = pil_font(13, "semibold")
        d = ImageDraw.Draw(Image.new("RGBA", (1, 1)))

        if self.load_error:
            title = "Кушка не смогла проснуться"
            sub = ("Не удалось загрузить модель.\n"
                   "Проверь, что файлы модели лежат рядом с app.py, и перезапусти приложение.")
        elif not self.model_ready:
            title = "Кушка просыпается…"
            sub = "Загружаю локальную модель GPT-2 — это займёт пару секунд."
        else:
            title = "Привет, я Кушка"
            sub = ("Локальный кот-собеседник на GPT-2.\n"
                   "Спроси что-нибудь — я отвечу и, может быть, даже помурчу.")
        sub_lines = wrap_text(sub, f_sub, min(520, Wc - 80))
        sub_lh = 21

        # чипсы 2x2
        chip_h, chip_gap = 44, 12
        widths = [int(d.textlength(t, font=f_chip)) + 40 for t in CHIPS]
        rows = [(0, 1), (2, 3)]
        row_widths = [widths[a] + widths[b] + chip_gap for a, b in rows]
        chip_area_h = len(rows) * chip_h + (len(rows) - 1) * chip_gap

        icon_sz = 70
        title_h = 42
        sub_h = len(sub_lines) * sub_lh
        total_h = icon_sz + 16 + title_h + 10 + sub_h + 26 + 16 + 12 + chip_area_h
        top = max(20, (Vh - total_h) // 2 - 6)
        total_content_h = max(Vh, top + total_h + 24)
        content = Image.new("RGBA", (Wc, total_content_h), (0, 0, 0, 0))
        dc = ImageDraw.Draw(content)
        cx = Wc // 2

        icon = gradient_image(icon_sz, icon_sz, icon_sz // 2, (255, 118, 172), (139, 92, 246))
        content.alpha_composite(icon, (cx - icon_sz // 2, top))
        # сердечко (векторное, чтобы не зависеть от шрифтовых глифов)
        hcx, hcy, hs = cx, top + icon_sz // 2 - 1, 21.0
        hpts = []
        for k in range(48):
            ang = 2 * math.pi * k / 48
            hx = 16 * math.sin(ang) ** 3
            hy = -(13 * math.cos(ang) - 5 * math.cos(2 * ang) - 2 * math.cos(3 * ang) - math.cos(4 * ang))
            hpts.append((hcx + hx * hs / 17.0, hcy + hy * hs / 17.0 - 1))
        dc.polygon(hpts, fill=(255, 255, 255, 245))

        ty = top + icon_sz + 16
        dc.text((cx, ty), title, font=f_title, fill=TXT + (255,), anchor="ma")
        sy = ty + title_h + 10
        for i, ln in enumerate(sub_lines):
            dc.text((cx, sy + i * sub_lh), ln, font=f_sub, fill=TXT_MUTED + (255,), anchor="ma")
        hy = sy + sub_h + 22
        dc.text((cx, hy), "С ЧЕГО НАЧАТЬ", font=f_small, fill=(150, 143, 195, 255), anchor="ma")
        cy0 = hy + 16 + 12

        chips = []
        for ri, (a, b) in enumerate(rows):
            rw = row_widths[ri]
            x = cx - rw // 2
            yy = cy0 + ri * (chip_h + chip_gap)
            for ci in (a, b):
                text = CHIPS[ci]
                w = widths[ci]
                hover = (ci == self.hover_chip) and self.model_ready
                if not self.model_ready:
                    fill, outline, tcol = (28, 23, 56, 255), (55, 47, 96, 255), (122, 115, 158, 255)
                elif hover:
                    fill, outline, tcol = (72, 48, 108, 255), (255, 95, 162, 255), (255, 226, 240, 255)
                else:
                    fill, outline, tcol = (34, 27, 68, 255), (72, 61, 124, 255), (228, 222, 252, 255)
                dc.rounded_rectangle([x, yy, x + w, yy + chip_h], radius=16, fill=fill, outline=outline, width=1)
                dc.text((x + w // 2, yy + chip_h // 2 - 1), text, font=f_chip, fill=tcol, anchor="mm")
                chips.append((x, yy, x + w, yy + chip_h, text))
                x += w + chip_gap
        return content, total_content_h, chips

    def render_chat(self, force=False):
        self._render_job = None
        cv = self.cv
        g = self.g
        if self.chat_item is None:
            return
        Wc = g["vx1"] - g["vx0"]
        Vh = g["vy1"] - g["vy0"]
        if Wc < 60 or Vh < 60:
            return
        self.vp_h = Vh
        content, content_h, chips = self._render_content(Wc, Vh)
        self.content_h = content_h
        self.chip_regions = chips
        self.max_scroll = max(0, content_h - Vh)
        if self.auto_follow:
            self.scroll = self.max_scroll
        self.scroll = max(0, min(self.scroll, self.max_scroll))
        off = int(self.scroll)
        view = content.crop((0, off, Wc, off + Vh))
        bg_crop = self.base_pil.crop((g["vx0"], g["vy0"], g["vx1"], g["vy1"])).convert("RGBA")
        bg_crop.alpha_composite(view, (0, 0))
        photo = ImageTk.PhotoImage(bg_crop.convert("RGB"))
        self.photo_refs["chat"] = photo
        try:
            cv.itemconfig(self.chat_item, image=photo)
        except tk.TclError:
            return
        self._update_scrollbar()

    def _update_scrollbar(self):
        cv = self.cv
        g = self.g
        cv.delete("sbar")
        if self.max_scroll <= 0 or self.content_h <= 0:
            return
        x0, x1 = g["CX1"] - 14, g["CX1"] - 8
        y0, y1 = g["vy0"] + 4, g["vy1"] - 4
        track = _rgb((32, 26, 62))
        self._rrect(x0, y0, x1, y1, 3, fill=track, outline=track, tags="sbar")
        th = y1 - y0
        hh = max(40, int(th * self.vp_h / self.content_h))
        frac = self.scroll / max(1, self.max_scroll)
        hy0 = y0 + int((th - hh) * frac)
        col = _rgb((110, 94, 185))
        self._rrect(x0, hy0, x1, hy0 + hh, 3, fill=col, outline=col, tags="sbar")

    def _draw_scrollbar(self):
        self._update_scrollbar()

    # ------------------------------------------------------------------
    # Прокрутка и наведение
    # ------------------------------------------------------------------
    def _on_wheel(self, event):
        if self.settings_open or self.max_scroll <= 0:
            return
        steps = -int(event.delta / 120) if abs(event.delta) >= 120 else (-1 if event.delta > 0 else 1)
        new_scroll = max(0, min(self.max_scroll, self.scroll - steps * 70))
        if new_scroll == self.scroll:
            return
        self.scroll = new_scroll
        self.auto_follow = self.scroll >= self.max_scroll - 3
        self.render_chat()

    def _hit(self, x, y):
        g = self.g
        if self.settings_open:
            for key, (x0, y0, x1, y1) in self.modal_buttons.items():
                if x0 <= x <= x1 and y0 <= y <= y1:
                    return "mbtn:" + key
            for name, (x0, x1, yy) in self.slider_geom.items():
                if x0 - 14 <= x <= x1 + 14 and yy - 16 <= y <= yy + 16:
                    return "slider:" + name
            if self.card_x0 <= x <= self.card_x1 and self.card_y0 <= y <= self.card_y1:
                return "card"
            return "scrim"

        def inside(r):
            return r[0] <= x <= r[2] and r[1] <= y <= r[3]

        if inside((g["btn_x0"], g["btn1_y0"], g["btn_x1"], g["btn1_y1"])):
            return "clear"
        if inside((g["btn_x0"], g["btn2_y0"], g["btn_x1"], g["btn2_y1"])):
            return "settings"
        if inside((g["send_x0"], g["send_y0"], g["send_x1"], g["send_y1"])):
            return "send"
        if inside((g["cat_x"], g["cat_y"], g["cat_x"] + CAT_SIZE, g["cat_y"] + CAT_SIZE)):
            return "cat"
        if inside(self.vp_rect):
            return "chat"
        return ""

    def _chip_at(self, x, y):
        if self.messages or not self.model_ready:
            return -1
        g = self.g
        if not (g["vx0"] <= x <= g["vx1"] and g["vy0"] <= y <= g["vy1"]):
            return -1
        lx = x - g["vx0"]
        ly = y - g["vy0"] + self.scroll
        for idx, (x0, y0, x1, y1, _t) in enumerate(self.chip_regions):
            if x0 <= lx <= x1 and y0 <= ly <= y1:
                return idx
        return -1

    def _set_hover(self, btn, chip):
        changed = False
        if btn != self.hover_btn:
            self.hover_btn = btn
            for key in ("clear", "settings", "send"):
                item = self.btn_items.get(key)
                if item is not None:
                    try:
                        self.cv.itemconfig(item, image=self.btn_photos[key][1 if key == btn else 0])
                    except Exception:
                        pass
        if chip != self.hover_chip:
            if self.hover_chip != -1 or chip != -1:
                changed = True
            self.hover_chip = chip
            if changed and not self.messages:
                self.render_chat()

    def _on_motion(self, event):
        if self.drag_slider is not None:
            self._drag_slider(event.x)
            return
        hit = self._hit(event.x, event.y)
        btn = hit if hit in ("clear", "settings", "send") else ""
        chip = self._chip_at(event.x, event.y) if hit == "chat" else -1
        self._set_hover(btn, chip)
        cur = "hand2" if (btn or chip >= 0 or hit == "cat" or hit.startswith("mbtn:") or hit.startswith("slider:")) else (
            "xterm" if hit == "chat" else "arrow")
        try:
            self.cv.configure(cursor=cur)
        except Exception:
            pass

    # ------------------------------------------------------------------
    # Настройки (модальное окно на канвасе)
    # ------------------------------------------------------------------
    def _modal_card_image(self, w, h, r=26, pad=36):
        key = ("modal_card", w, h, r, pad)
        img = _image_cache.get(key)
        if img is not None:
            return img, pad
        img = Image.new("RGBA", (w + pad * 2, h + pad * 2), (0, 0, 0, 0))
        shadow = Image.new("RGBA", img.size, (0, 0, 0, 0))
        ImageDraw.Draw(shadow).rounded_rectangle(
            [pad + 4, pad + 12, pad + w + 4, pad + h + 12], radius=r, fill=(0, 0, 0, 160))
        shadow = shadow.filter(ImageFilter.GaussianBlur(18))
        img = Image.alpha_composite(img, shadow)
        card = rounded_image(w, h, r, (27, 22, 56, 252), (255, 255, 255, 30), 1)
        img.alpha_composite(card, (pad, pad))
        _image_cache[key] = img
        return img, pad

    def _open_settings(self):
        if self.settings_open or self.params is None:
            return
        self.settings_open = True
        self.drag_slider = None
        self._set_hover("", -1)
        self.seed_var.set("" if self.params.seed is None else str(self.params.seed))
        self._draw_modal()
        try:
            self.cv.focus_set()
        except tk.TclError:
            pass

    def _close_modal(self):
        if not self.settings_open:
            return
        self._parse_seed()
        self.settings_open = False
        self.drag_slider = None
        self.cv.delete("modal")
        self.cv.delete("modal_ctrl")
        try:
            self.cv.configure(cursor="arrow")
        except tk.TclError:
            pass
        try:
            self.entry.focus_set()
        except tk.TclError:
            pass
        if (self.model_ready and not self.busy and self.idle_job is None
                and self.temp_job is None and self.after_job is None):
            self._schedule_idle_event(5000, 10000)

    def _draw_modal(self):
        cv = self.cv
        W, H = self.W, self.H
        cv.delete("modal")
        cv.delete("modal_ctrl")
        self.modal_buttons = {}
        cw, ch = 560, 598
        x0 = (W - cw) // 2
        y0 = max(14, (H - ch) // 2)
        x1, y1 = x0 + cw, y0 + ch
        self.card_x0, self.card_y0, self.card_x1, self.card_y1 = x0, y0, x1, y1

        card, pad = self._modal_card_image(cw, ch)
        photo = ImageTk.PhotoImage(card)
        self.photo_refs["modal_card"] = photo
        cv.create_image(x0 - pad, y0 - pad, anchor="nw", image=photo, tags="modal")

        cv.create_text(x0 + 30, y0 + 26, text="Настройки Кушки", fill="#f5f3ff",
                       font=("Segoe UI", 17, "bold"), anchor="nw", tags="modal")
        cv.create_text(x0 + 30, y0 + 56, text="Применяются сразу · влияют на следующие ответы",
                       fill="#a7a0c8", font=("Segoe UI", 10), anchor="nw", tags="modal")
        cx, cy = x1 - 40, y0 + 38
        cv.create_oval(cx - 15, cy - 15, cx + 15, cy + 15, fill="#2b2356", outline="#4a3f84", tags="modal")
        cv.create_text(cx, cy - 1, text="✕", fill="#d9d2ff", font=("Segoe UI", 10, "bold"), tags="modal")
        self.modal_buttons["xclose"] = (cx - 18, cy - 18, cx + 18, cy + 18)
        cv.create_line(x0 + 28, y0 + 84, x1 - 28, y0 + 84, fill="#332b60", tags="modal")

        self.slider_geom = {}
        self._slider_specs = {}
        ty0 = y0 + 104
        for i, (name, label, vmin, vmax, step, fmt, suffix) in enumerate(SLIDERS):
            ry = ty0 + i * 58
            cv.create_text(x0 + 30, ry, text=label, fill="#e9e4ff", font=("Segoe UI", 11, "bold"),
                           anchor="nw", tags="modal")
            tx0, tx1 = x0 + 30, x1 - 30
            self.slider_geom[name] = (tx0, tx1, ry + 28)
            self._slider_specs[name] = (vmin, vmax, step, fmt, suffix)

        sy = ty0 + len(SLIDERS) * 58 + 6
        cv.create_text(x0 + 30, sy, text="Seed", fill="#e9e4ff", font=("Segoe UI", 11, "bold"),
                       anchor="nw", tags="modal")
        cv.create_text(x0 + 78, sy + 3, text="пусто — случайный", fill="#8a84ad", font=("Segoe UI", 9),
                       anchor="nw", tags="modal")
        bw, bh = 170, 34
        ex0, ey0 = x1 - 30 - bw, sy - 3
        seed_box = rounded_image(bw, bh, 12, (36, 29, 73, 255), (78, 66, 136, 255), 1)
        sb_photo = ImageTk.PhotoImage(seed_box)
        self.photo_refs["seedbox"] = sb_photo
        cv.create_image(ex0, ey0, anchor="nw", image=sb_photo, tags="modal")
        self.seed_entry.configure(state="normal", bg="#241d49", fg="#f5f3ff")
        cv.create_window(ex0 + bw // 2, ey0 + bh // 2, anchor="center", window=self.seed_entry,
                         width=bw - 22, height=24, tags="modal")

        by0, bh2 = y1 - 60, 40
        rw, dw = 170, 150
        rp = ImageTk.PhotoImage(render_button("Сбросить", rw, bh2, 13, "secondary", False, 11))
        dp = ImageTk.PhotoImage(render_button("Готово", dw, bh2, 13, "primary", False, 11))
        self.photo_refs["m_reset"] = rp
        self.photo_refs["m_done"] = dp
        cv.create_image(x0 + 30, by0, anchor="nw", image=rp, tags="modal")
        cv.create_image(x1 - 30 - dw, by0, anchor="nw", image=dp, tags="modal")
        self.modal_buttons["reset"] = (x0 + 30, by0, x0 + 30 + rw, by0 + bh2)
        self.modal_buttons["done"] = (x1 - 30 - dw, by0, x1 - 30, by0 + bh2)
        self._refresh_modal()

    def _refresh_modal(self):
        if not self.settings_open:
            return
        cv = self.cv
        cv.delete("modal_ctrl")
        for name, (vmin, vmax, step, fmt, suffix) in self._slider_specs.items():
            tx0, tx1, ty = self.slider_geom[name]
            val = getattr(self.params, name)
            frac = 0.0 if vmax == vmin else max(0.0, min(1.0, (float(val) - vmin) / (vmax - vmin)))
            hx = int(round(tx0 + frac * (tx1 - tx0)))
            self._rrect(tx0, ty - 4, tx1, ty + 4, 4, fill="#2b2456", outline="#2b2456", tags="modal_ctrl")
            if hx > tx0 + 1:
                self._rrect(tx0, ty - 4, hx, ty + 4, 4, fill="#ff5fa2", outline="#ff5fa2", tags="modal_ctrl")
            cv.create_oval(hx - 11, ty - 11, hx + 11, ty + 11, fill="#ff5fa2", outline="", tags="modal_ctrl")
            cv.create_oval(hx - 7, ty - 7, hx + 7, ty + 7, fill="#fff5fb", outline="", tags="modal_ctrl")
            txt = fmt.format(val) + ((" " + suffix) if suffix else "")
            cv.create_text(tx1, ty - 28, text=txt, fill="#ff9cc6", font=("Segoe UI", 11, "bold"),
                           anchor="ne", tags="modal_ctrl")

    def _drag_slider(self, x):
        name = self.drag_slider
        if not name or name not in self.slider_geom:
            return
        tx0, tx1, _ty = self.slider_geom[name]
        vmin, vmax, step = self._slider_specs[name][:3]
        frac = max(0.0, min(1.0, (x - tx0) / max(1, tx1 - tx0)))
        n = round(frac * (vmax - vmin) / step)
        val = vmin + n * step
        val = int(round(val)) if step >= 1 else round(float(val), 2)
        val = max(vmin, min(vmax, val))
        setattr(self.params, name, val)
        self._refresh_modal()

    def _parse_seed(self):
        if self.params is None:
            return
        txt = (self.seed_var.get() or "").strip()
        if txt == "":
            self.params.seed = None
            return
        try:
            self.params.seed = int(txt)
        except ValueError:
            pass

    def _on_seed_changed(self, _event=None):
        if self.settings_open:
            self._parse_seed()

    # ------------------------------------------------------------------
    # События мыши
    # ------------------------------------------------------------------
    def _on_click(self, event):
        x, y = event.x, event.y
        hit = self._hit(x, y)
        if self.settings_open:
            if hit.startswith("mbtn:"):
                self.sounds.play("click")
            if hit in ("mbtn:xclose", "mbtn:done"):
                self._close_modal()
            elif hit == "mbtn:reset":
                if backend is not None:
                    self.params = backend.GenParams()
                self.seed_var.set("")
                self._parse_seed()
                self._refresh_modal()
            elif hit.startswith("slider:"):
                self.drag_slider = hit.split(":", 1)[1]
                self._drag_slider(x)
            elif hit == "scrim":
                self._close_modal()
            return
        if hit == "cat":
            self._on_cat_click()
            return
        if hit in ("clear", "settings", "send"):
            self.sounds.play("click")
        if hit == "clear":
            self._clear_chat()
            try:
                self.cv.focus_set()
            except tk.TclError:
                pass
        elif hit == "settings":
            self._open_settings()
        elif hit == "send":
            self._send()
        elif hit == "chat":
            ci = self._chip_at(x, y)
            if ci >= 0:
                self.sounds.play("click")
                self._send(self.chip_regions[ci][4])

    def _on_drag(self, event):
        if self.settings_open and self.drag_slider is not None:
            self._drag_slider(event.x)
            return
        self._on_motion(event)

    def _on_release(self, _event):
        if self.drag_slider is not None:
            self.drag_slider = None

    def _clear_chat(self):
        if self.busy:
            self.quip = "сначала дождись ответа…"
            self._update_sidebar()
            return
        if not self.messages:
            return
        self.messages.clear()
        self.scroll = 0
        self.auto_follow = True
        self.hover_chip = -1
        self._stop_typing()
        if self.session is not None:
            self.session.clear()
        self._cancel_jobs()
        if self.model_ready:
            self.set_state("idle", "память очищена")
            self._schedule_idle_event(5000, 10000)
        self.render_chat(force=True)

    # ------------------------------------------------------------------
    # Ввод и отправка
    # ------------------------------------------------------------------
    def _placeholder_text(self):
        if self.load_error:
            return "Модель не загрузилась :("
        if not self.model_ready:
            return "Кушка просыпается…"
        return "Напиши Кушке сообщение…"

    def _set_placeholder(self, active):
        try:
            st = self.entry.cget("state")
            self.entry.configure(state="normal")
            if active:
                self.entry.delete(0, "end")
                self.entry.insert(0, self._placeholder_text())
                self.entry.configure(fg="#8a84ad", state=st)
                self._ph_active = True
            else:
                if self._ph_active:
                    self.entry.delete(0, "end")
                    self.entry.configure(fg="#f5f3ff")
                self._ph_active = False
                self.entry.configure(state=st)
        except tk.TclError:
            pass

    def _clear_entry(self):
        try:
            st = self.entry.cget("state")
            self.entry.configure(state="normal")
            self.entry.delete(0, "end")
            self.entry.configure(fg="#f5f3ff", state=st)
        except tk.TclError:
            pass
        self._ph_active = False

    def _update_placeholder(self):
        if self._ph_active:
            self._set_placeholder(True)
            return
        try:
            focused = self.root.focus_get() is self.entry
        except Exception:
            focused = False
        try:
            has_text = bool(self.entry.get())
        except tk.TclError:
            return
        if not focused and not has_text:
            self._set_placeholder(True)

    def _on_entry_focus_in(self, _event=None):
        if self._ph_active:
            self._set_placeholder(False)

    def _on_entry_focus_out(self, _event=None):
        self._update_placeholder()

    def _on_entry_key(self, _event=None):
        pass

    def _on_send_key(self, _event=None):
        self._send()
        return "break"

    def _stop_typing(self):
        if self._typing_job is not None:
            try:
                self.root.after_cancel(self._typing_job)
            except Exception:
                pass
            self._typing_job = None
        self._typing_idx = -1

    def _typing_tick(self, idx):
        self._typing_job = None
        if idx != self._typing_idx or idx >= len(self.messages):
            return
        msg = self.messages[idx]
        if not msg.get("streaming") or msg.get("text"):
            return
        self.typing_phase += 1
        self.render_chat()
        self._typing_job = self.root.after(230, lambda: self._typing_tick(idx))

    def _queue_render(self):
        if self._render_job is None:
            self._render_job = self.root.after(33, self.render_chat)

    def _send(self, text=None):
        from_entry = text is None
        if from_entry:
            if self._ph_active:
                return
            try:
                text = self.entry.get()
            except tk.TclError:
                return
        text = (text or "").strip()
        if not text or self.busy or not self.model_ready or self.gen is None or self.session is None:
            return
        if from_entry:
            self._clear_entry()
        self._cancel_jobs()
        self._stop_typing()
        ts = time.strftime("%H:%M")
        self.messages.append({"role": "user", "text": text, "ts": ts})
        idx = len(self.messages)
        self.messages.append({"role": "bot", "text": "", "streaming": True, "meta": None, "ts": ts,
                              "user": text, "error": False})
        self.busy = True
        self.typing_phase = 0
        self.auto_follow = True
        self.hover_chip = -1
        self.set_state("writing")
        prompt = self.session.build_prompt(text)
        params = replace(self.params)
        try:
            self.entry.focus_set()
        except tk.TclError:
            pass
        self._typing_idx = idx
        self._typing_job = self.root.after(160, lambda: self._typing_tick(idx))
        self.render_chat(force=True)
        threading.Thread(target=self._gen_worker, args=(idx, prompt, params), daemon=True).start()

    def _gen_worker(self, idx, prompt, params):
        try:
            def on_text(delta):
                self.q.put(("delta", idx, delta))
            text, info = self.gen.generate(prompt, params, on_text=on_text)
            reply = backend.clean_bot_reply(text)
            self.q.put(("done", idx, reply, info))
        except Exception as exc:  # noqa: BLE001
            gc.collect()
            self.q.put(("error", idx, f"{type(exc).__name__}: {exc}"))

    # ------------------------------------------------------------------
    # Очередь событий из фоновых потоков
    # ------------------------------------------------------------------
    def _poll(self):
        try:
            while True:
                self._handle_event(self.q.get_nowait())
        except queue.Empty:
            pass
        except Exception as exc:  # noqa: BLE001
            print(f"[gui] ошибка обработки события: {exc}", file=sys.stderr)
        try:
            self.root.after(35, self._poll)
        except tk.TclError:
            pass

    def _device_name(self, device):
        try:
            if str(device) == "cuda" and backend is not None:
                return backend.torch.cuda.get_device_name(0)
        except Exception:
            pass
        return "CPU"

    def _handle_event(self, ev):
        kind = ev[0]
        if kind == "loaded":
            _, gen, cfg, device, dtype, load_time = ev
            self.gen, self.cfg, self.device, self.dtype = gen, cfg, device, dtype
            self.load_time = load_time
            self.device_name = self._device_name(device)
            self.session = backend.ChatSession()
            self.model_ready = True
            self._clear_entry()
            self.entry.configure(state="normal")
            self.set_state("idle")
            self._schedule_idle_event(7000, 13000)
            try:
                self.entry.focus_set()
            except tk.TclError:
                pass
            self._update_placeholder()
            self.render_chat(force=True)
        elif kind == "load_error":
            self.load_error = str(ev[1])
            self.set_state("error")
            self._clear_entry()
            self.entry.configure(state="disabled")
            self._ph_active = False
            self._set_placeholder(True)
            self.render_chat(force=True)
        elif kind == "delta":
            _, idx, text = ev
            if 0 <= idx < len(self.messages):
                msg = self.messages[idx]
                if msg.get("role") == "bot" and msg.get("streaming"):
                    if not msg["text"]:
                        self._stop_typing()
                    msg["text"] += text
                    self._queue_render()
        elif kind == "done":
            _, idx, reply, info = ev
            self._stop_typing()
            if 0 <= idx < len(self.messages):
                msg = self.messages[idx]
                msg["streaming"] = False
                msg["text"] = reply
                msg["meta"] = info
                msg["error"] = False
                if reply and self.session is not None:
                    self.session.add(msg.get("user", ""), reply)
            self.busy = False
            self.set_state("idle")
            self._after_reply_mood()
            self._update_placeholder()
            self.render_chat(force=True)
        elif kind == "error":
            _, idx, err = ev
            self._stop_typing()
            if 0 <= idx < len(self.messages):
                msg = self.messages[idx]
                msg["streaming"] = False
                msg["error"] = True
                msg["meta"] = None
                msg["text"] = f"Ой… что-то пошло не так: {err}"
            self.busy = False
            self.set_state("idle", "что-то пошло не так…")
            self._schedule_idle_event(6000, 10000)
            self._update_placeholder()
            self.render_chat(force=True)

    # ------------------------------------------------------------------
    # Ресайз и закрытие
    # ------------------------------------------------------------------
    def _on_configure(self, event):
        if event.widget is not self.root:
            return
        if (event.width, event.height) == (self.W, self.H):
            return
        if self._resize_job is not None:
            try:
                self.root.after_cancel(self._resize_job)
            except Exception:
                pass
        self._resize_job = self.root.after(45, self._apply_resize)

    def _apply_resize(self):
        self._resize_job = None
        try:
            W, H = self.root.winfo_width(), self.root.winfo_height()
        except tk.TclError:
            return
        if (W, H) == (self.W, self.H) or W < 100 or H < 100:
            return
        self.W, self.H = W, H
        self.g = geometry(W, H)
        self._build_ui()

    def _on_close(self):
        self.sounds.close()
        self._cancel_jobs()
        self._stop_typing()
        for job in (self._render_job, self._resize_job, self._anim_job):
            if job is not None:
                try:
                    self.root.after_cancel(job)
                except Exception:
                    pass
        try:
            self.root.destroy()
        except tk.TclError:
            pass


SLIDERS = [
    ("max_tokens", "Длина ответа", 8, 120, 1, "{:.0f}", "ток."),
    ("temperature", "Температура", 0.1, 1.5, 0.05, "{:.2f}", ""),
    ("top_k", "top-k", 0, 200, 1, "{:.0f}", ""),
    ("top_p", "top-p", 0.1, 1.0, 0.01, "{:.2f}", ""),
    ("rep", "Штраф повторов", 1.0, 2.0, 0.05, "{:.2f}", ""),
    ("no_repeat_ngram", "Запрет повтора n-грамм", 0, 8, 1, "{:.0f}", ""),
]


def enable_dpi_awareness():
    if sys.platform != "win32":
        return
    try:
        import ctypes
        try:
            ctypes.windll.shcore.SetProcessDpiAwareness(1)
        except Exception:
            ctypes.windll.user32.SetProcessDPIAware()
    except Exception:
        pass


def main():
    enable_dpi_awareness()
    root = tk.Tk()
    root.title("Кушка — локальный ИИ-кот")
    root.geometry("1180x790")
    root.minsize(1020, 730)
    root.configure(bg="#0b081a")
    app = KushkaApp(root)
    root.protocol("WM_DELETE_WINDOW", app._on_close)
    try:
        ico_frames = app.gif_photos.get("idle", ([], []))[0]
        if ico_frames:
            root.iconphoto(True, ico_frames[0])
    except Exception:
        pass
    root.mainloop()


if __name__ == "__main__":
    main()




