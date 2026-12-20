"""Feature engineering для ранжирования кандидатов."""
from __future__ import annotations

import math
import re
from typing import Sequence

from candidates import Candidate, THOUSANDS_RE, extract_seller_values

PREP_PATTERNS = {
    "za": re.compile(r"(?<![а-яёa-z])за[\s,:=~-]{0,3}$"),
    "do": re.compile(r"(?<![а-яёa-z])до[\s,:=~-]{0,3}$"),
    "ot": re.compile(r"(?<![а-яёa-z])от[\s,:=~-]{0,3}$"),
    "po": re.compile(r"(?<![а-яёa-z])по[\s,:=~-]{0,3}$"),
    "maks": re.compile(r"максим\w*[^.!?]{0,18}$"),
    "budget": re.compile(r"бюджет\w*[^.!?]{0,18}$"),
    "gotov": re.compile(r"готов\w*[^.!?]{0,18}$"),
    "mogu": re.compile(r"могу[^.!?]{0,18}$"),
    "zaberu": re.compile(r"заберу[^.!?]{0,18}$"),
    "otdam": re.compile(r"отдам[^.!?]{0,18}$"),
    "otdadite": re.compile(r"отдад\w*[^.!?]{0,18}$"),
    "predlozhu": re.compile(r"предлож\w*[^.!?]{0,18}$"),
    "rassmotr": re.compile(r"рассмотр\w*[^.!?]{0,18}$"),
    "ustoit": re.compile(r"устро\w*[^.!?]{0,18}$"),
    "cena": re.compile(r"цен[аыуеой][^.!?]{0,18}$"),
    "skolko": re.compile(r"сколько[^.!?]{0,18}$"),
    "est": re.compile(r"(?<![а-яёa-z])есть[\s,:=~-]{0,6}$"),
}

OFFER_WORDS = (
    "готов", "предлож", "рассмотр", "заберу", "забрать", "куплю", "покупаю",
    "возьму", "отдам", "отдадите", "отдашь", "уступ", "договор", "могу",
    "бюджет", "потолок", "располагаю", "расчет", "рассчитыва", "ориентир",
    "планиру", "хочу", "ищу", "интерес", "оплач", "налич", "налом",
    "переведу", "закажу", "цена", "стоит", "стоить", "сколько", "столько",
    "торг", "максим", "макс", "есть", "заберу", "устроит", "устрою",
)

NEG_PATTERNS = {
    "delivery": ("доставк", "доставк", "отправк", "пересылк", "самовывоз"),
    "discount": ("скидк", "скидка", "скидку", "скидкой"),
    "exchange": ("обмен", "доплат", "доплата", "доплачу"),
    "tax": ("налог", "пошлин", "комисси", "сбор"),
    "deposit": ("залог", "предоплат", "аванс", "задаток", "бронь"),
    "credit": ("кредит", "рассрочк", "ипотек"),
    "percent": ("процент", "%"),
    "area": ("кв", "м²", "м2", "квадрат", "метр", "сотк", "гектар", "соток"),
    "quantity": ("штук", " шт", "шт.", "человек", "пассажир", "мест", "кг",
                 "литр", "литров", "тонн"),
    "time": ("час", "минут", "день", "сутк", "недел", "месяц", "мес."),
    "year": ("год", "лет", "года", "году", "годы", "летн"),
    "income": ("зарплат", "оклад", "доход", "выручк", "прибыл"),
    "phone": ("телефон", "номер", "звон", "ватсап", "whatsapp", "telegram"),
}

MAX_KW = ("максим", "макс", "потолок", "не больше", "не более", "верхн",
          "не дороже", "дешевле", "минимум", "мини")

def _has_word(text: str, words: Sequence[str]) -> bool:
    return any(w in text for w in words)


def _safe_log(x: float) -> float:
    return math.log1p(max(0.0, x))


def _cand_context(c: Candidate, radius: int = 55):
    t = c.text
    left = t[max(0, c.start - radius):c.start].lower()
    right = t[c.end:c.end + radius].lower()
    return left, right


def _dialogue_meta(messages: list):
    n_msgs = len(messages)
    buyer_indices = [i for i, m in enumerate(messages) if not m.get("side", False)]
    seller_indices = [i for i, m in enumerate(messages) if m.get("side", False)]
    return n_msgs, buyer_indices, seller_indices


def build_dialogue_candidates(vertical: str, messages: list):
    """Вернуть (candidates, features). Кандидаты со значением None отбрасываются."""
    from candidates import extract_dialogue_candidates

    cands = [
        c for c in extract_dialogue_candidates(messages)
        if c.value is not None and c.value > 0
    ]
    if not cands:
        return [], []

    seller_vals = extract_seller_values(messages)
    n_msgs, buyer_indices, seller_indices = _dialogue_meta(messages)
    buyer_pos = {idx: k for k, idx in enumerate(buyer_indices)}
    n_buyer = len(buyer_indices)
    n_seller = len(seller_indices)

    # Кандидаты до начала диалога
    values = [c.value for c in cands if c.value is not None]
    v_max = max(values) if values else 0.0
    v_min = min(values) if values else 0.0
    v_sum = sum(values) if values else 0.0
    n_cands = len(cands)
    n_digit = sum(1 for c in cands if c.kind == "digit")
    n_word = n_cands - n_digit
    n_unit = sum(1 for c in cands if c.has_unit)

    # Данные продавца
    seller_min = min(seller_vals) if seller_vals else 0.0
    seller_max = max(seller_vals) if seller_vals else 0.0
    seller_count = len(seller_vals)

    # Для последующего ответа продавца
    seller_after_by_msg = {}
    seller_price_after_by_msg = {}
    for i in range(n_msgs):
        after = [j for j in seller_indices if j > i]
        seller_after_by_msg[i] = int(bool(after))
        seller_price_after_by_msg[i] = int(any(bool(messages[j].get("text")) for j in after))

    # Кандидаты для каждого сообщения
    msg_cand_count = {}
    for c in cands:
        msg_cand_count[c.msg_idx] = msg_cand_count.get(c.msg_idx, 0) + 1

    feats = []
    for ci, c in enumerate(cands):
        val = float(c.value) if c.value is not None else -1.0
        left, right = _cand_context(c)
        ctx = left + " " + right
        msg = c.text
        msg_lower = msg.lower()
        raw_lower = c.raw.lower()
        unit_lower = (c.unit or "").lower()

        # Флаги контекста
        preceded_za = bool(PREP_PATTERNS["za"].search(left))
        preceded_do = bool(PREP_PATTERNS["do"].search(left))
        preceded_ot = bool(PREP_PATTERNS["ot"].search(left))
        preceded_po = bool(PREP_PATTERNS["po"].search(left))
        preceded_maks = bool(PREP_PATTERNS["maks"].search(left))
        preceded_budget = bool(PREP_PATTERNS["budget"].search(left))
        preceded_gotov = bool(PREP_PATTERNS["gotov"].search(left))
        preceded_mogu = bool(PREP_PATTERNS["mogu"].search(left))
        preceded_zaberu = bool(PREP_PATTERNS["zaberu"].search(left))
        preceded_otdam = bool(PREP_PATTERNS["otdam"].search(left))
        preceded_otdadite = bool(PREP_PATTERNS["otdadite"].search(left))
        preceded_predlozhu = bool(PREP_PATTERNS["predlozhu"].search(left))
        preceded_rassmotr = bool(PREP_PATTERNS["rassmotr"].search(left))
        preceded_ustoit = bool(PREP_PATTERNS["ustoit"].search(left))
        preceded_cena = bool(PREP_PATTERNS["cena"].search(left))
        preceded_skolko = bool(PREP_PATTERNS["skolko"].search(left))
        preceded_est = bool(PREP_PATTERNS["est"].search(left))

        followed_question = bool(re.match(r"[\s,.;:!-]{0,6}\?", right))
        question_in_msg = "?" in msg
        exclamation_in_msg = "!" in msg
        is_last_in_msg = c.end >= len(msg) - 2
        has_plus_near = "+" in left[-8:] or "+" in right[:8] or "+" in raw_lower
        has_dash_near = bool(re.search(r"\d\s*[-–—]\s*$", left)) or bool(
            re.match(r"\s*[-–—]\s*\d", right)
        )
        is_range_upper = preceded_do
        is_range_lower = preceded_ot

        # Слова в контексте
        offer_ctx = _has_word(ctx, OFFER_WORDS)
        offer_msg = _has_word(msg_lower, OFFER_WORDS)
        max_ctx = _has_word(ctx, MAX_KW)
        max_msg = _has_word(msg_lower, MAX_KW)
        neg_flags = {k: int(_has_word(ctx, words)) for k, words in NEG_PATTERNS.items()}
        neg_msg_flags = {k: int(_has_word(msg_lower, words)) for k, words in NEG_PATTERNS.items()}
        neg_count = sum(neg_flags.values())
        neg_msg_count = sum(neg_msg_flags.values())
        delivery = int("доставк" in msg_lower or "отправк" in msg_lower)
        discount = int("скидк" in msg_lower)
        exchange = int("обмен" in msg_lower or "доплат" in msg_lower)
        tax = int("налог" in msg_lower or "комисси" in msg_lower or "пошлин" in msg_lower)
        per_month = int("месяц" in ctx or "/мес" in raw_lower or " в месяц" in raw_lower)
        area_ctx = neg_flags["area"]
        year_ctx = neg_flags["year"]
        quantity_ctx = neg_flags["quantity"]
        time_ctx = neg_flags["time"]

        # Фичи продавца
        if seller_vals:
            nearest = min(seller_vals, key=lambda x: abs(x - val))
            nearest_ratio = val / nearest if nearest > 0 else 1.0
            nearest_diff = val - nearest
            seller_count_f = seller_count
            seller_min_f = seller_min
            seller_max_f = seller_max
            seller_ratio_log = _safe_log(abs(nearest_ratio)) if nearest_ratio > 0 else 0.0
            below_seller = int(val < nearest * 0.999)
            above_seller = int(val > nearest * 1.001)
            same_seller = int(abs(nearest_ratio - 1.0) < 0.01)
        else:
            nearest = nearest_ratio = nearest_diff = 0.0
            seller_count_f = seller_min_f = seller_max_f = 0.0
            seller_ratio_log = 0.0
            below_seller = above_seller = same_seller = 0

        # Ценовой ранг
        if val >= 0:
            rank_asc = sum(1 for x in values if x < val)
            rank_desc = sum(1 for x in values if x > val)
            ratio_max = val / v_max if v_max > 0 else 0.0
            ratio_sum = val / v_sum if v_sum > 0 else 0.0
            is_max = int(val >= v_max - 1e-9)
            is_min = int(val <= v_min + 1e-9)
        else:
            rank_asc = rank_desc = 0
            ratio_max = ratio_sum = 0.0
            is_max = is_min = 0

        # Уровень сообщения
        cand_pos = c.start / max(1, len(msg))
        cand_pos_from_end = (len(msg) - c.end) / max(1, len(msg))
        cand_len = len(c.raw)
        word_count = len(c.raw.split())
        n_in_msg = msg_cand_count.get(c.msg_idx, 1)
        bpos = buyer_pos.get(c.msg_idx, 0)
        n_buyer_after = max(0, n_buyer - 1 - bpos)
        n_seller_after = sum(1 for j in seller_indices if j > c.msg_idx)
        seller_responded_after = seller_after_by_msg.get(c.msg_idx, 0)
        seller_price_after = seller_price_after_by_msg.get(c.msg_idx, 0)
        msg_idx = c.msg_idx
        msg_rel = msg_idx / max(1, n_msgs - 1) if n_msgs > 1 else 0.0

        # Валюта
        has_thousand = int(c.scale == 1000.0)
        has_million = int(c.scale == 1_000_000.0)
        has_rub = int(
            "руб" in unit_lower or "р" == unit_lower.strip(" .") or "₽" in raw_lower
            or "рэ" in unit_lower or "лур" in unit_lower
        )
        has_k = int(unit_lower.strip(" .") in {"к", "кк", "ку"} or raw_lower.endswith("к") or raw_lower.endswith("кк"))
        has_currency = int(any(ch in raw_lower for ch in "₽$€") or has_rub)
        has_unit = int(c.has_unit)
        is_word = int(c.kind == "word")
        is_digit = int(c.kind == "digit")
        is_bare = int(not c.has_unit)
        digit_count = sum(ch.isdigit() for ch in c.raw)
        is_long_number = int(digit_count >= 7)
        is_phone_like = int(digit_count >= 10)
        has_trailing_dot = int(c.raw.rstrip().endswith("."))
        has_comma = int("," in c.raw or "." in c.raw)
        raw_spaces = c.raw.count(" ")
        has_nbsp = int("\u00a0" in c.raw or "\u202f" in c.raw)
        raw_has_letter = int(any(ch.isalpha() for ch in c.raw))
        raw_has_digit = int(any(ch.isdigit() for ch in c.raw))
        digits_part = re.sub(r"[^\d \u00a0\u202f]", "", c.raw).strip()
        nonstandard_grouping = int(
            bool(re.search(r"\d[ \u00a0\u202f]+\d", digits_part))
            and not THOUSANDS_RE.match(digits_part)
        )
        contiguous_in_text = int(c.raw in c.text)
        raw_near_start = int(c.start <= 1)
        raw_at_end = int(c.end >= len(c.text) - 1)

        # Хочет ли продавец реально продать
        offer_score = (
            int(preceded_za) + int(preceded_gotov) + int(preceded_predlozhu)
            + int(preceded_mogu) + int(preceded_zaberu) + int(preceded_otdam)
            + int(preceded_otdadite) + int(preceded_rassmotr)
            + int(preceded_ustoit) + int(preceded_budget) + int(preceded_maks)
            + int(has_plus_near)
        )
        non_offer_score = (
            neg_count + int(delivery) + int(discount) + int(exchange)
            + int(tax) + int(per_month) + int(year_ctx) + int(area_ctx)
            + int(quantity_ctx) + int(time_ctx)
        )

        row = {
            # dialogue / vertical
            "vertical": vertical,
            "is_Goods": int(vertical == "Goods"),
            "is_Transport": int(vertical == "Transport"),
            "is_Realty": int(vertical == "Realty"),
            "is_Services": int(vertical == "Services"),
            # candidate basics
            "value": val,
            "log_value": _safe_log(val),
            "is_word": is_word,
            "is_digit": is_digit,
            "is_bare": is_bare,
            "has_unit": has_unit,
            "scale": c.scale,
            "has_thousand": has_thousand,
            "has_million": has_million,
            "has_rub": has_rub,
            "has_k": has_k,
            "has_currency": has_currency,
            "cand_len": cand_len,
            "word_count": word_count,
            "digit_count": digit_count,
            "is_long_number": is_long_number,
            "is_phone_like": is_phone_like,
            "has_trailing_dot": has_trailing_dot,
            "has_comma": has_comma,
            "raw_spaces": raw_spaces,
            "has_nbsp": has_nbsp,
            "raw_has_letter": raw_has_letter,
            "raw_has_digit": raw_has_digit,
            "nonstandard_grouping": nonstandard_grouping,
            "contiguous_in_text": contiguous_in_text,
            "raw_near_start": raw_near_start,
            "raw_at_end": raw_at_end,
            # position
            "msg_idx": msg_idx,
            "msg_rel": msg_rel,
            "cand_pos": cand_pos,
            "cand_pos_from_end": cand_pos_from_end,
            "is_last_in_msg": int(is_last_in_msg),
            "n_in_msg": n_in_msg,
            "n_msgs": n_msgs,
            "n_buyer": n_buyer,
            "n_seller": n_seller,
            "bpos": bpos,
            "bpos_rel": bpos / max(1, n_buyer - 1) if n_buyer > 1 else 0.0,
            "n_buyer_after": n_buyer_after,
            "n_seller_after": n_seller_after,
            "seller_responded_after": seller_responded_after,
            "seller_price_after": seller_price_after,
            # dialogue candidate stats
            "n_cands": n_cands,
            "n_digit_cands": n_digit,
            "n_word_cands": n_word,
            "n_unit_cands": n_unit,
            "cand_idx": ci,
            "cand_idx_from_end": n_cands - 1 - ci,
            "rank_asc": rank_asc,
            "rank_desc": rank_desc,
            "is_max_value": is_max,
            "is_min_value": is_min,
            "ratio_to_max": ratio_max,
            "ratio_to_sum": ratio_sum,
            # context flags
            "prev_za": int(preceded_za),
            "prev_do": int(preceded_do),
            "prev_ot": int(preceded_ot),
            "prev_po": int(preceded_po),
            "prev_maks": int(preceded_maks),
            "prev_budget": int(preceded_budget),
            "prev_gotov": int(preceded_gotov),
            "prev_mogu": int(preceded_mogu),
            "prev_zaberu": int(preceded_zaberu),
            "prev_otdam": int(preceded_otdam),
            "prev_otdadite": int(preceded_otdadite),
            "prev_predlozhu": int(preceded_predlozhu),
            "prev_rassmotr": int(preceded_rassmotr),
            "prev_ustoit": int(preceded_ustoit),
            "prev_cena": int(preceded_cena),
            "prev_skolko": int(preceded_skolko),
            "prev_est": int(preceded_est),
            "followed_question": int(followed_question),
            "question_in_msg": int(question_in_msg),
            "exclamation_in_msg": int(exclamation_in_msg),
            "has_plus_near": int(has_plus_near),
            "has_dash_near": int(has_dash_near),
            "is_range_upper": int(is_range_upper),
            "is_range_lower": int(is_range_lower),
            "offer_ctx": int(offer_ctx),
            "offer_msg": int(offer_msg),
            "max_ctx": int(max_ctx),
            "max_msg": int(max_msg),
            "offer_score": offer_score,
            "non_offer_score": non_offer_score,
            "neg_count": neg_count,
            "neg_msg_count": neg_msg_count,
            "delivery": delivery,
            "discount": discount,
            "exchange": exchange,
            "tax": tax,
            "per_month": per_month,
            # detailed negative flags
            **{f"neg_{k}": v for k, v in neg_flags.items()},
            **{f"neg_msg_{k}": v for k, v in neg_msg_flags.items()},
            # seller features
            "seller_count": seller_count_f,
            "seller_min": seller_min_f,
            "seller_max": seller_max_f,
            "seller_nearest": nearest,
            "seller_ratio": nearest_ratio,
            "seller_ratio_log": seller_ratio_log,
            "seller_diff": nearest_diff,
            "below_seller": below_seller,
            "above_seller": above_seller,
            "same_seller": same_seller,
            # misc
            "value_is_none": int(c.value is None),
        }
        feats.append(row)
    return cands, feats
