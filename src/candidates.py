"""Извлекаем и нормализуем упоминания цены в диалогах"""
from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import List, Optional


SPACE_CHARS = " \u00a0\u202f\u202f"
CORE_RE = re.compile(r"\d+(?:[" + re.escape(SPACE_CHARS) + r"\'’.,]\d+)*")
NUM_RE = re.compile(r"\d+(?:[.,]\d+)?")
TOKEN_RE = re.compile(r"[A-Za-zА-Яа-яЁё₽$€][A-Za-zА-Яа-яЁё₽$€./]*")

THOUSANDS_RE = re.compile(
    r"^\d{1,3}(?:[" + re.escape(SPACE_CHARS) + r"]\d{3})+$"
)

_MILLION_STEMS = (
    "млн", "мл", "мил", "милл", "миллион", "милион", "лимон", "лям", "мр",
    "млр",
)
_BILLION_STEMS = ("млрд", "миллиард", "милиард")


def _norm_token(tok: str) -> str:
    return (
        tok.lower()
        .replace(" ", "")
        .replace("\u00a0", "")
        .replace("\u202f", "")
        .strip(".")
    )


_UNIT_PATTERNS = [
    re.compile(p)
    for p in (
        r"^т$", r"^тр$", r"^ть$", r"^к$", r"^кк$", r"^ку$",
        r"^м$", r"^мр$", r"^р$", r"^рэ$", r"^нал$", r"^лур$",
        r"^тыс(?:[а-яё]*)?$", r"^тысяч[а-яё]*$", r"^тыщ[а-яё]*$",
        r"^тысч[а-яё]*$", r"^тыч[а-яё]*$", r"^тиш[а-яё]*$",
        r"^мл(?:н|р|рд)?$", r"^мил(?:л)?$", r"^мил(?:л)?ион[а-яё]*$",
        r"^мил(?:л)?иард[а-яё]*$", r"^лимон[а-яё]*$", r"^лям[а-яё]*$",
        r"^руб(?:л[а-яё]*)?$", r"^дирхам[а-яё]*$", r"^сот[а-яё]*$",
        r"^мес(?:яц[а-яё]*)?$", r"^квадр[а-яё]*$",
        r"^тыс[₽$€]$", r"^млн$",
    )
]


def is_unit_token(tok: str) -> bool:
    n = (
        tok.lower()
        .replace(" ", "")
        .replace("\u00a0", "")
        .replace("\u202f", "")
        .rstrip(".")
    )
    if not n:
        return False
    if n in {"₽", "$", "€", "р", "т", "к", "м", "мр", "ку", "кк", "тр", "ть", "нал", "лур", "рэ"}:
        return True
    if "/" in n:
        parts = [p.rstrip(".") for p in n.split("/") if p.strip(".")]
        return bool(parts) and all(is_unit_token(p) for p in parts)
    if "." in n:
        parts = [p for p in n.split(".") if p]
        if not parts:
            return False
        return len(parts) <= 3 and all(is_unit_token(p) for p in parts)
    if any(p.match(n) for p in _UNIT_PATTERNS):
        return True
    return False


# ---------------------------------------------------------------------------
# Парсинг числовых данных
# ---------------------------------------------------------------------------

def parse_number_core(core: str) -> Optional[float]:
    s = core
    for ch in SPACE_CHARS:
        s = s.replace(ch, " ")
    s = s.replace("’", "'").replace("'", " ")
    s = re.sub(r"\s+", " ", s).strip()
    t = s.replace(" ", "")
    if not t:
        return None

    try:
        if "." in t and "," in t:
            if t.rfind(".") > t.rfind(","):
                t2 = t.replace(",", "")
                parts = t2.split(".")
            else:
                t2 = t.replace(".", "")
                parts = t2.split(",")
            if len(parts) > 2:
                t2 = "".join(parts)
            elif len(parts) == 2:
                t2 = parts[0] + "." + parts[1]
            else:
                t2 = parts[0]
        elif "." in t or "," in t:
            sep = "." if "." in t else ","
            parts = t.split(sep)
            if len(parts) > 2:
                t2 = "".join(parts)
            elif len(parts) == 2:
                left, right = parts
                if right and len(right) >= 3 and len(left) <= 3:
                    t2 = left + right
                elif len(right) >= 3:
                    t2 = left + right
                else:
                    t2 = left + "." + right
            else:
                t2 = parts[0]
        else:
            t2 = t
        return float(t2)
    except ValueError:
        return None


def detect_scale(suffix: str) -> float:
    n = suffix.lower().replace(" ", "").replace("\u00a0", "").replace("\u202f", "")
    if "/" in n:
        n = n.split("/")[0]
    if not n:
        return 1.0

    if any(stem in n for stem in _BILLION_STEMS):
        return 1_000_000_000.0
    if any(stem in n for stem in _MILLION_STEMS):
        return 1_000_000.0
    n_stripped = n.strip(".")
    if n_stripped == "м":
        return 1_000_000.0

    if any(stem in n for stem in ("тыс", "тысяч", "тыщ", "тысч", "тыч", "тиш")):
        return 1_000.0
    if n_stripped in {"т", "тр", "т.р", "к", "кк", "ку"}:
        return 1_000.0
    if n_stripped.startswith(("т.р", "тр")):
        return 1_000.0
    if "сот" in n:
        return 100.0
    return 1.0


def parse_digit_value(core: str, suffix: str) -> Optional[float]:
    base = parse_number_core(core)
    if base is None:
        return None
    return base * detect_scale(suffix)


# ---------------------------------------------------------------------------
# Если названия чиселками
# ---------------------------------------------------------------------------

_SMALL_WORDS = {
    "ноль": 0, "нуль": 0, "один": 1, "одна": 1, "одно": 1, "одну": 1,
    "одного": 1, "одной": 1, "два": 2, "две": 2, "двух": 2,
    "три": 3, "трех": 3, "трёх": 3, "четыре": 4, "четырех": 4, "четырёх": 4,
    "пять": 5, "пяти": 5, "шесть": 6, "шести": 6, "семь": 7, "семи": 7,
    "восемь": 8, "восьми": 8, "девять": 9, "девяти": 9, "десять": 10,
    "десяти": 10, "одиннадцать": 11, "двенадцать": 12, "тринадцать": 13,
    "четырнадцать": 14, "пятнадцать": 15, "шестнадцать": 16,
    "семнадцать": 17, "восемнадцать": 18, "девятнадцать": 19,
    "двадцать": 20, "двадцати": 20, "тридцать": 30, "тридцати": 30,
    "сорок": 40, "сорока": 40, "пятьдесят": 50, "пятьдесяти": 50,
    "шестьдесят": 60, "шестьдесяти": 60, "семьдесят": 70,
    "семьдесяти": 70, "восемьдесят": 80, "восемьдесяти": 80,
    "девяносто": 90, "девяноста": 90, "сто": 100, "ста": 100,
    "двести": 200, "двухсот": 200, "триста": 300, "трехсот": 300,
    "трёхсот": 300, "четыреста": 400, "четырехсот": 400,
    "четырёхсот": 400, "пятьсот": 500, "пятисот": 500,
    "шестьсот": 600, "шестисот": 600, "семьсот": 700,
    "семисот": 700, "восемьсот": 800, "восьмисот": 800,
    "девятьсот": 900, "девятисот": 900,
    "полтора": 1.5, "полторы": 1.5, "пару": 2, "пара": 2,
    "полтинник": 50, "сотка": 100, "сотку": 100, "сотки": 100,
    "сотен": 100, "сотня": 100, "сотни": 100, "пятёрку": 5, "пятерку": 5,
    "десятку": 10, "единичку": 1,
}
_SCALE_WORDS = {
    "тысяча": 1_000.0, "тысячи": 1_000.0, "тысяч": 1_000.0,
    "тысячу": 1_000.0, "тысяще": 1_000.0, "тыщу": 1_000.0,
    "тыс": 1_000.0, "тыщ": 1_000.0, "тысч": 1_000.0, "тыч": 1_000.0,
    "тиш": 1_000.0, "т": 1_000.0, "тр": 1_000.0, "к": 1_000.0, "ку": 1_000.0,
    "миллион": 1_000_000.0, "миллиона": 1_000_000.0,
    "миллионов": 1_000_000.0, "миллионе": 1_000_000.0,
    "милион": 1_000_000.0, "милиона": 1_000_000.0,
    "милионов": 1_000_000.0, "лимон": 1_000_000.0,
    "лимона": 1_000_000.0, "лимонов": 1_000_000.0,
    "лям": 1_000_000.0, "ляма": 1_000_000.0, "лямов": 1_000_000.0,
    "миллиард": 1_000_000_000.0, "миллиарда": 1_000_000_000.0,
    "миллиардов": 1_000_000_000.0,
}
_FLAT_WORDS = {
    "полмиллиона": 500_000.0, "полмиллиарда": 500_000_000.0,
    "миллиончик": 1_000_000.0, "лимончик": 1_000_000.0,
    "полцены": None, "полцены": None,
}
_MISC_WORDS = {
    "рублей", "рубля", "рубль", "руб", "р", "р.", "рэ", "нал", "лур",
    "дирхам", "дирхама", "дирхамов", "мес", "месяц", "месяца", "квадрат",
    "кв", "м", "м.", "баксов", "доллар", "доллара", "долларов", "евро",
    "₽", "$", "€",
}
WORD_NUMBER_TOKENS = (
    set(_SMALL_WORDS) | set(_SCALE_WORDS) | set(_FLAT_WORDS) | _MISC_WORDS
)


def parse_word_value(raw: str) -> Optional[float]:
    tokens = re.findall(r"[A-Za-zА-Яа-яЁё]+|\d+(?:[.,]\d+)?", raw.lower())
    if not tokens:
        return None
    total = 0.0
    current = 0.0
    used = False
    for tok in tokens:
        if re.fullmatch(r"\d+(?:[.,]\d+)?", tok):
            try:
                current += float(tok.replace(",", "."))
                used = True
            except ValueError:
                pass
        elif tok in _FLAT_WORDS:
            val = _FLAT_WORDS[tok]
            if val is not None:
                current += val
                used = True
        elif tok in _SCALE_WORDS:
            scale = _SCALE_WORDS[tok]
            total += (current if current else 1.0) * scale
            current = 0.0
            used = True
        elif tok in _SMALL_WORDS:
            current += float(_SMALL_WORDS[tok])
            used = True
        # игнорируем неизвестное
    total += current
    return total if used else None


# ---------------------------------------------------------------------------
# Датакласс кандидатов
# ---------------------------------------------------------------------------

@dataclass
class Candidate:
    raw: str
    start: int
    end: int
    kind: str  # "digit" или "word"
    value: Optional[float]
    msg_idx: int = -1
    text: str = ""
    has_unit: bool = False
    scale: float = 1.0
    unit: str = ""
    core: str = ""
    meta: dict = field(default_factory=dict)

    def context(self, radius: int = 30) -> str:
        left = self.text[max(0, self.start - radius):self.start]
        right = self.text[self.end:self.end + radius]
        return (left + " ⟦" + self.raw + "⟧ " + right).lower()


def _add_candidate(
    out: List[Candidate],
    seen: set,
    text: str,
    raw: str,
    start: int,
    end: int,
    kind: str,
    value: Optional[float],
    has_unit: bool,
    scale: float,
    unit: str,
    core: str,
):
    raw = raw.strip()
    if not raw:
        return
    # Удаляем все, что не относится к цене
    raw = raw.strip(" \t\r\n\u00a0\u202f,;:!?()[]{}«»")
    if not raw or not any(ch.isdigit() or ch.isalpha() for ch in raw):
        return
    key = (raw, start, end)
    if key in seen:
        return
    seen.add(key)
    out.append(
        Candidate(
            raw=raw,
            start=start,
            end=end,
            kind=kind,
            value=value,
            text=text,
            has_unit=has_unit,
            scale=scale,
            unit=unit,
            core=core,
        )
    )


def _add_number_variants(
    out: List[Candidate],
    seen: set,
    text: str,
    cs: int,
    ce: int,
    suffix_end: int,
    core_on_slice: str,
    has_unit: bool,
    unit_str: str,
    kind: str = "digit",
):
    """Добавляем нормализованный вариант: число + суффикс (тыс., млн.)"""
    full_raw = text[cs:suffix_end].strip()
    if not full_raw:
        return
    value = parse_digit_value(core_on_slice, unit_str) if kind == "digit" else None
    scale = detect_scale(unit_str) if kind == "digit" else 1.0

    variants = {full_raw}
    variants.add(full_raw.rstrip(" ."))
    if "/" in full_raw:
        variants.add(full_raw.split("/")[0].rstrip(" ."))
    if "." in core_on_slice and suffix_end < len(text) and text[suffix_end] == ".":
        variants.add(full_raw + ".")
    # Нормализуем ввод
    # например, "500тыс" -> "500 тыс"
    core_raw = text[cs:ce].strip()
    if unit_str and suffix_end > ce:
        unit_raw = text[ce:suffix_end]
        variants.add((core_raw + " " + unit_raw.strip()).strip())

    for v in variants:
        v = v.strip()
        if v:
            _add_candidate(
                out, seen, text, v, cs, suffix_end, kind, value,
                has_unit, scale, unit_str, core_raw,
            )


def _extend_units(text: str, ce: int):
    """Вернуть список расширений вида (end_pos, unit_string) после ядра числа"""
    extensions = []
    pos = ce
    last_scale = False
    for _ in range(3):
        # Спец фразы после суффикса "50 в месяц".
        vm = re.match(
            r"[ \u00a0\u202f]+в[ \u00a0\u202f]+(?:месяц|мес|год|день|неделю|сутки)\b",
            text[pos:], re.I,
        )
        if vm:
            extensions.append((pos + vm.end(), text[ce:pos + vm.end()]))
            break
        p = pos
        while p < len(text) and text[p] in SPACE_CHARS:
            p += 1
        # Есть числовое продолжение, например, "1 млн 50".
        nm = NUM_RE.match(text, p) if last_scale else None
        if nm:
            extensions.append((nm.end(), text[ce:nm.end()]))
            pos = nm.end()
            last_scale = False
            continue
        tm = TOKEN_RE.match(text, p)
        if not tm:
            break
        tok = tm.group(0)
        if not is_unit_token(tok):
            # Убираем склеивания ("руб.у меня").
            cut = None
            for i in range(len(tok) - 1, 0, -1):
                if tok[i] in "./-":
                    pref = tok[:i]
                    if is_unit_token(pref):
                        cut = i
                        break
            if cut is None:
                break
            pref = tok[:cut]
            extensions.append((p + cut, text[ce:p + cut]))
            pos = p + cut
            break
        extensions.append((tm.end(), text[ce:tm.end()]))
        # Записываем префиксы внутри токена "т.р." or "руб/мес".
        for i in range(1, len(tok) + 1):
            pref = tok[:i]
            if is_unit_token(pref) and i < len(tok):
                extensions.append((p + i, text[ce:p + i]))
        pos = tm.end()
        last_scale = _norm_token(tok) in {
            "т", "тр", "т.р", "тыс", "тысяч", "тыщ", "тысч", "тыч", "тиш",
            "к", "кк", "ку", "млн", "мл", "мил", "милл", "миллион",
            "миллиона", "миллионов", "милион", "лимон", "лям", "лямон",
            "миллиард", "млрд", "м",
        }
    return extensions


def _extract_digit_candidates(text: str) -> List[Candidate]:
    out: List[Candidate] = []
    seen: set = set()
    for m in CORE_RE.finditer(text):
        cs, ce = m.start(), m.end()
        core_raw = text[cs:ce]

        # Кандидат без единицы измерения
        _add_number_variants(out, seen, text, cs, ce, ce, core_raw, False, "")

        # Расширения по токенам единиц измерения
        for end_pos, unit_str in _extend_units(text, ce):
            _add_number_variants(out, seen, text, cs, ce, end_pos, core_raw, True, unit_str)

        # Подгруппы внутри, разделённын пробелами, например: “2107 4000 р”
        if not THOUSANDS_RE.match(core_raw):
            groups = list(re.finditer(r"\d+(?:[.,]\d+)?", core_raw))
            if len(groups) > 1:
                for gm in groups:
                    g_start = cs + gm.start()
                    g_end = cs + gm.end()
                    g_raw = gm.group(0)
                    # Только последняя группа может нести следующую за ней единицу
                    if g_end == ce:
                        for end_pos, unit_str in _extend_units(text, ce):
                            _add_number_variants(
                                out, seen, text, g_start, g_end, end_pos,
                                g_raw, True, unit_str,
                            )
                    _add_number_variants(
                        out, seen, text, g_start, g_end, g_end,
                        g_raw, False, "",
                    )
    return out


def _clean_word_token(tok: str) -> str:
    return tok.strip(".,;:!?()[]{}«»\"'—–-+").lower().replace("ё", "е")


def _extract_word_candidates(text: str) -> List[Candidate]:
    out: List[Candidate] = []
    seen: set = set()
    tokens = []
    for m in re.finditer(r"\S+", text):
        raw_tok = m.group(0)
        start = m.start()
        end = m.end()
        # Удаляем пунктуацию с обеих сторон
        left_trim = len(raw_tok) - len(raw_tok.lstrip(".,;:!?()[]{}«»\"'—–-+"))
        right_trim = len(raw_tok) - len(raw_tok.rstrip(".,;:!?()[]{}«»\"'—–-+"))
        clean = _clean_word_token(raw_tok)
        tokens.append((start + left_trim, end - right_trim, raw_tok, clean))

    def is_part(tok: str) -> bool:
        if not tok:
            return False
        if tok in WORD_NUMBER_TOKENS:
            return True
        if tok.startswith(("руб", "тыс", "тысяч", "тыщ", "миллион", "милион",
                           "лимон", "лям", "миллиард", "дирхам", "сот", "квадр")):
            return True
        if tok in {"нал", "лур", "рэ", "кк", "ку", "тр", "ть", "тиш", "тыч"}:
            return True
        if re.fullmatch(r"\d+(?:[.,]\d+)?", tok):
            return True
        return False

    def has_numword(tok: str) -> bool:
        return tok in WORD_NUMBER_TOKENS or tok in _SMALL_WORDS or tok in _SCALE_WORDS

    n = len(tokens)
    i = 0
    while i < n:
        if not is_part(tokens[i][3]):
            i += 1
            continue
        j = i
        while j + 1 < n and is_part(tokens[j + 1][3]) and (j - i + 1) < 6:
            # Не склеиваем токены вдали друг от друга
            gap = text[tokens[j][1]:tokens[j + 1][0]]
            if "\n" in gap or len(gap) > 2:
                break
            j += 1
        # Сгенерируем все подпоследовательности, содержащие слово-число
        for a in range(i, j + 1):
            for b in range(a, min(j + 1, a + 4)):
                sub = tokens[a:b + 1]
                if not any(has_numword(t[3]) for t in sub):
                    continue
                # Пропустить одиночное слово-единицу, такое как “рублей”
                if b == a and not has_numword(sub[0][3]):
                    continue
                raw = text[sub[0][0]:sub[-1][1]].strip()
                if not raw:
                    continue
                val = parse_word_value(raw)
                _add_candidate(
                    out, seen, text, raw,
                    sub[0][0], sub[-1][1],
                    "word", val, True, 1.0, "", raw,
                )
        i = j + 1
    return out


def extract_candidates(text: str) -> List[Candidate]:
    """Вычленяем всех цено-кандидатов из сообщения"""
    if not text:
        return []
    cands = _extract_digit_candidates(text) + _extract_word_candidates(text)
    # Убираем дубликаты
    unique = []
    seen = set()
    for c in cands:
        key = (c.raw, c.start, c.end)
        if key in seen:
            continue
        seen.add(key)
        unique.append(c)
    return unique


def extract_dialogue_candidates(messages: list) -> List[Candidate]:
    """Кандидаты из сообщений покупателя"""
    all_cands: List[Candidate] = []
    for idx, msg in enumerate(messages):
        if msg.get("side", False):
            continue
        text = msg.get("text") or ""
        for c in extract_candidates(text):
            c.msg_idx = idx
            all_cands.append(c)
    return all_cands


def extract_seller_values(messages: list) -> List[float]:
    """Ценовые данне продавца (для контекста)"""
    vals: List[float] = []
    for msg in messages:
        if not msg.get("side", False):
            continue
        text = msg.get("text") or ""
        for c in extract_candidates(text):
            if c.value is not None and c.value >= 10:
                vals.append(c.value)
    return vals
