"""суммы покупателя и их контекст"""

import re
from collections.abc import Iterator

from prices import amounts
from context import extra

Message = tuple[bool, str]  # флаг продавца и текст
FeatureMap = dict[str, int]

# скрываем теги и коды эмодзи
MASK = re.compile(r"<[^<>]+>|\\u[0-9a-fA-F]{4}")
TOKEN = re.compile(r"[а-яa-z]+|#")

PATTERNS = [
    re.compile(pattern)
    for pattern in (
        # покупка и продажа
        r"отда|отдя|отд[оа]|отдат|отда[лм]|уступ|продад|прод[ао]|сделае|скине|отпуст|отд$|з[ао]б[ие]|возьм|беру|куп[ил]|взя[лт]|приобре|готов|выкуп|забр|возму|взял",
        # торг
        r"договор|договори|торг|предл[оа]|реальн|налич|заинтерес|интересно|нал\b|надума|рассмотр|рассмат|кра[йя]|забра|согла|устро|сойде|сойдет|возможн|можно|получится|устраив|пойдет|давай|соглас|рассчита|договорим|сразу|заберу|без торга|скид",
        # бюджет
        r"бюдж|макс|денег|деньг|предел|улож|рас[сч]|потолок|на руках|располаг|имею|могу|можем|смогу|хотел|планир|есть только|готов|хотелось|ориентир|тяну|сумм|дороже|больше|наберу|хватит|примерно",
        # цена и валюта
        r"руб|₽|тыс|лям|млн|миллион|цена|стоим|торг|цену|цене|ценник|дешевле|дорог",
        # доставка и доплаты
        r"обмен|доплат|поменя|рассроч|переплат|перв[а-я]+ взнос|взнос|доплач|кредит|доставк|брон|аванс|задато|предопл|залог|комисси|скидк|сбро|скину|скине|скид|сниж|уступ",
        # характеристики
        r"размер|длина|высот|объем|фото|пробег|время|метр|час|года|лет|работа|дня|дней|срок|делать|площад|этаж|км|мест|замен|дорог|покаж|сколько сто|установ",
        # реакция на цену
        r"не[т ]|мал[оа]|дешев|край|извин|спасибо|дороже|смешно|торг|мало|миним|низк|никак|отдам|окончат|цена|дорого|вечер|не готов|соглас|не интерес|уступ|вряд|предла|откаж|ниже|продам|забир|#|давай|хорошо",
        # вопрос о бюджете
        r"бюджет|предл|сколько|поч[её]м|ваш[аи]|какую|сумм|планиру|рассчит|готов|цена|хоти|цену|желае|стоит",
        # предложение цены
        r"д[ао]говор|забер|налич|за\b|отда|беру|продад|куплю|предл|устрои|бюдж|улож|деньг|скин|забра|цена|цену|сделае|уступ|выкуп|скидк|реально",
        # даты и единицы измерения
        r"^ *(?:шт|чел|лет|год|метр|сут|км|см|мм|дн|[мк]\d|год|меся|кг|кв|раз|фото|мин|янв|февр|март|апрел|мая|июн|июл|авг|сент|окт|ноя|дек|л\.|комн|штук|лит|дн|час|%|[:хx]#|я |го\b|ого|день|шт|сот|двер|ч\b|доставк|гр\b|проц|шт\b|соток|л\b)",
    )
]


def normalize(text: str) -> str:
    """нормализуем только контекст"""
    text = MASK.sub("¤", text)
    text = re.sub(r"[¤\s]+", " ", text).lower().replace("ё", "е")
    return re.sub(r"\d+", "#", text).strip()


def candidates(messages: list[Message]):
    for index, (is_seller, text) in enumerate(messages):
        if not is_seller:
            safe_text = MASK.sub("¤", text)
            for match in amounts(safe_text):
                yield index, safe_text, match


def features(vertical: str, messages: list[Message]) -> Iterator[tuple[str, int, FeatureMap]]:
    """отдельная строка на каждую сумму"""
    spans = list(candidates(messages))
    if not spans:
        return
    texts = [normalize(s) for _, s in messages]
    buyer = " | ".join(t for t, (seller, _) in zip(texts, messages) if not seller)

    for position, (j, text, match) in enumerate(spans):
        surface, number, unit = match[0], match[1], (match[2] or "").lower()
        digits = re.sub(r"\D", "", number) or "0"
        start, end = match.span()
        left, right = normalize(text[:start]), normalize(text[end:])
        before = [t for t, (seller, _) in zip(texts[:j], messages[:j]) if seller]
        after = [t for t, (seller, _) in zip(texts[j + 1 :], messages[j + 1 :]) if seller]
        previous = " ".join(before)[-110:]
        following = " ".join(after)[:125]
        message = texts[j]
        left_words = TOKEN.findall(left)
        right_words = TOKEN.findall(right)
        values: FeatureMap = {}

        def flag(prefix, value):
            values[prefix + str(value)] = 1

        flag("vert", vertical[0])
        flag("cur", unit)
        flag("digit", len(digits))
        flag("money", digits[:2])
        flag("punc", re.sub(r"\d+", "N", number))
        values.update(
            has_unit=bool(unit),
            digits=len(digits),
            magnitude=int(digits[:8]),
            trailing_zeros=len(digits) - len(digits.rstrip("0")),
            leading_zero=digits.startswith("0"),
            separators=len(number) - len(digits),
            year=bool(re.match(r"(?:19|20)[0-9]{2}$", digits)),
            right_length=len(right),
            left_length=len(left),
            message_length=len(message),
            num_spans=len(spans),
            message_number=j,
            messages_remaining=len(texts) - j - 1,
            is_first=j == 0,
            no_previous_seller=not " ".join(before),
            buyer_length=len(buyer),
            message_count=len(texts),
            span_number=position,
            spans_remaining=len(spans) - position - 1,
            left_tokens=len(left_words),
            right_tokens=len(right_words),
            left_numbers=left.count("#"),
            right_numbers=right.count("#"),
            previous_numbers=previous.count("#"),
            following_numbers=following.count("#"),
            question="?" in message,
            adjacent_question=right.startswith("?"),
            quoted_before=surface in " ".join(s for b, s in messages[:j] if b),
            repeated_after=surface in " ".join(s for b, s in messages[j + 1 :] if b),
            previous_length=len(previous),
            following_length=len(following),
            round_number=int(digits[:4]) % 5 == 0,
            another_unit=any(other[2] and other != match for _, _, other in spans),
        )

        # ближайшие слова идут первыми
        windows = [
            left_words[::-1],
            right_words,
            TOKEN.findall(previous)[::-1],
            TOKEN.findall(following),
        ]
        for k, words in enumerate(windows):
            if not words:
                continue
            for n in (1, 3, 5):
                flag(f"{k}ff{n}", words[0][:n])
            for offset, word in enumerate(words[:5]):
                if offset < 2:
                    flag(f"{k}x{offset}:", word)
                flag(f"{k}g", word[:4])
        for k, part in enumerate([left[::-1], right]):
            for n in range(1, 6):
                flag(f"{k}gg{n}", part[:n])

        # фиксируем порядок слов из set
        for k, part in enumerate([message, previous, following, buyer]):
            for word in sorted(set(TOKEN.findall(part))):
                flag(f"all{k}", word[:4])

        context = [left[-33:], right[:33], message, previous, following, buyer]
        for k, pattern in enumerate(PATTERNS):
            for region, part in enumerate(context):
                if k == len(PATTERNS) - 1 and region != 1:
                    continue
                if pattern.search(part):
                    values[f"zz{k}/{region}"] = 1
        extra(values, spans, position, texts, messages, left, right, previous, following)
        yield surface, j, values
