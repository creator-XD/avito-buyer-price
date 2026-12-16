"""контекст торга и сравнение сумм"""

import re

INTENTS = [
    r"бюдж|макс|потолок|не больше|расс?чит|край|предел|улож|ближе к|на руках|располага|готов.{0,8}плат|могу.{0,8}да[тм]|по карману|могу себе",
    r"заберу|заберем|куплю|купим|возьм|беру|берем|выкуплю|готов|прие[хд]|подъе[хд]|устроит|интересн|соглас|предл[оа]|давай|сойдем",
    r"отда[лдите]|продад|уступ|сделае|можно|договор|рассмот|рассмат|поедет|пойдет|получится|можете|возможн",
    r"отдам|продам|прода[ею]|продать|скуп|выкуп|заберете|возьмете|хотите|предложите",
    r"сколько|почем|стоимост|уточн|стои[тл]|ценник|какая цена|скольк|расценк|означа|указа|в описани|в объявлен|цена за|имеете в виду|правильно|получается|выходит|итого",
    r"размер|метраж|пробег|стаж|площадь|время|в наличии|дат[ауые]|запис|во сколько|на сколько|количеств|до скольки|открыт",
    r"доплат|обмен|взнос|доставк|залог|предопл|аванс|комисси|брон|задат|первонач|рассроч|торг на|скидк|снизить на|скин.{0,5} на",
    r"продан|купил|взял|заплатил|отдал|уже|продал|мне предл|там|нашел|други[хем]|заказал|рынк|обошл|новы[ейх]|авито оценка",
    r"дорог|перебор|кусается|многовато|не потян|не готов|не могу|дешевле|цен[ыу].{0,6}сниз|подешевле|торг|обсуди",
    r"не[т ]|мало|ниже|миним|дешево|не интерес|никак|откаж|вряд|окончат|извини|к сожал|не смо|не готов|не по[лй]|за такие|смешно|не устро",
    r"соглас|идет|договор|забирай|хорошо|подойдет|устро|конечно|при[её]зж|давай|пишите|выбирай",
    r"сколько хотите|ваша цена|ваш.{0,12}бюдж|какую сумму|на какую|рассчит|предлаг|ваш.{0,6}цен|почем|за сколько|сколько да[её]|хотели бы",
    r"бюджет на услугу|на какой бюджет|на услугу до|сколько готов|готов.{0,5}заплатить|сумма до|стоимость до",
]
PATTERNS = [re.compile(p) for p in INTENTS]
STARTS_UNIT = re.compile(
    r"^[ .,:-]*(?:мин|см|мм|[чмглдк]|метр|м2|м²|км|шт|лист|[а-я]г|штук|кг|час|дн|ден|недел|месяц|вечер|утра|утром|врем|лет|год|л[ие]тр|раз|чел|персон|гост|квадрат|кв|этаж|страниц|соток|янв|фев|март|апр|мая|июн|июл|авг|сент|окт|ноя|дек)(?:\b|[а-я]{2,5}\b)|^[:*%хx²]"
)
RANGE = re.compile(r"(?:#\s*(?:тыс|[кт])?\s*[-–—/]|от\s*#.{0,8}до)\s*$")
MILLION = re.compile(r"млн|мил|лям|лимон|мл|кк|^м$")
THOUSAND = re.compile(r"ты[сщ]|^[ктk]")
NUM = re.compile(r"\d+(?:[.,'’]\d+)*")


def number_value(match):
    s = match[1].lower().replace(" ", "").replace("\xa0", "")
    m = NUM.search(s)
    if not m:
        return 0
    pieces = re.split("[.,’']", m[0])
    if len(pieces) == 2 and len(pieces[-1]) <= 2:
        value = float(".".join(pieces))
    else:
        value = float("".join(pieces)[:12])
    unit = (match[2] or "").lower()
    if MILLION.search(unit):
        value *= 1e6
    elif THOUSAND.search(unit):
        value *= 1e3
    return value


def extra(values, spans, position, texts, messages, left, right, previous, following):
    j, text, match = spans[position]
    num = number_value(match)
    plain = match[0].lower()
    prefix, suffix = text[: match.start()], text[match.end() :]
    nl = left[-40:]
    nr = right[:40]
    near = nl + " @ " + nr
    prev_buyer = " ".join(t for t, (seller, _) in zip(texts[:j], messages[:j]) if not seller)[-90:]
    next_buyer = " ".join(
        t for t, (seller, _) in zip(texts[j + 1 :], messages[j + 1 :]) if not seller
    )[:90]
    for k, pattern in enumerate(PATTERNS):
        for i, part in enumerate([nl, nr, texts[j], previous, following, prev_buyer, next_buyer]):
            if pattern.search(part):
                values[f"intent{k}_{i}"] = 1

    last = next((t for t in reversed(texts[:j]) if t), "")
    seller_before = " ".join(s.lower() for seller, s in messages[:j] if seller)
    seller_after = " ".join(s.lower() for seller, s in messages[j + 1 :] if seller)
    same = re.compile(r"(?<!\d)" + re.escape(match[1].lower()) + r"(?!\d)")

    values.update(
        with_words=bool(re.search("[а-я]", match[1], re.I)),
        cash_unit=bool(re.search(r"₽|руб|тыс|млн|лям|[ктр]$", plain)),
        before_za=bool(re.search(r"\bза\s*$", nl)),
        before_do=bool(re.search(r"\bдо\s*$", nl)),
        lower_bound=bool(re.search(r"\bот\s*$", nl)),
        before_v=bool(re.search(r"\bв\s*$", nl)),
        near_currency=bool(re.search(r"руб|₽|тыс|млн|[т]р\b", near)),
        alone=not re.search("[а-яa-z#]", near),
        first_in_reply=not re.search("[а-яa-z#]", nl),
        last_in_reply=not re.search("[а-яa-z#]", nr),
        nonprice_unit=bool(STARTS_UNIT.search(nr)),
        range_high=bool(RANGE.search(left)),
        range_low=bool(re.search(r"^\s*(?:[-–—/]|до)\s*#", right)),
        dimensions=bool(
            re.search(r"[xх*:№+а-яa-z]$", prefix.lower()) or re.search(r"^[xх*:°%]", suffix.lower())
        ),
        after_number=bool(re.search(r"#\D{0,4}$", nl)),
        before_number=bool(re.search(r"^\D{0,4}#", nr)),
        seller_number_before=bool(same.search(seller_before)),
        seller_number_after=bool(same.search(seller_after)),
        buyer_repeats=sum(t[2][0].lower() == plain for t in spans) - 1,
        message_position=(j + 1) / len(texts),
        last_question="?" in last,
        prev_buyer_numbers=prev_buyer.count("#"),
        nearly_round=bool(num and num % 100 == 0),
        is_time=bool(re.fullmatch(r"(?:[01]?\d|2[0-3])[\.:][0-5]\d", plain)),
        is_month=bool(re.fullmatch(r"[0-3]?\d\.[01]\d(?:\.\d{2,4})?", plain)),
        num_in_message=sum(k == j for k, _, _ in spans),
        later_in_message=sum(k == j for k, _, _ in spans[position + 1 :]),
    )

    # сравниваем суммы одного порядка
    if num:
        others = [number_value(m) for _, _, m in spans]
        comparable = [v for v in others if 0.5 * num < v < 2 * num]
        values["higher"] = sum(v > num for v in comparable)
        values["lower"] = sum(v < num for v in comparable)
        values["increased"] = sum(0.5 * num < v < num for v in others[:position])
        values["raised_later"] = sum(num < v < 2 * num for v in others[position + 1 :])


HINTS = (
    r"наш[её]л|нашл[аи]|предложили|мне предлаг|где.то|в другом месте|другие|у других|дешевле есть|уже .{0,12}наш",
    r"брал[аи]? за|покупал|купил|взял|брал[аи]? по|продавал|продал|продан|уехал|делал|было|обошл|отдал[аи]? за|раньше|платил|выставлял|стоила|нашли за|брали по",
    r"обмен|поменя|меняю|доплат|перв[а-я]* взнос|в рассроч|залог|аванс|предопл|кредит|ипотек|доставк[ауи]|доставить|торг на|скидк[уаи]|скидыва",
    r"итого|выходит|получается|правильно|понимаю|получится всего|это с |уточн|стоит|цена такая|актуальн|объявлени|как написано|в описани|сейчас цена|по прайс|у вас цена",
    r"бюдж|потолок|макс|денег|деньг|предел|имею|на руках|расс?чит|хотел.{0,8}в |есть только|не больше|не более|улож|рассматр.{0,12} до|располага|готов.{0,5}плат|реально до|до [@].{0,15}можно",
    r"\bза\s*@.{0,8}$|^за\s*@|@.{0,3}за все|по\s*@",
    r"хочу|да[мю]\b|возьму|заберу|предлагаю|могу предлож|давайте|готов.{0,8}отда|могу дать|готов.{0,8}за\b|давай\b|согласны|заплачу|надумаете|даешь|интересует за|реальн.{0,12}за @",
    r"врем[яе]|сегодня[^\d]{0,15}в @|в @.{0,5}час|запиш|завтра в|утром|вечером|часов|по времени|встреча",
    r"@ *(?:кг|лет|см|мм|чел|метр|час|мин|месяц|соток|кв|штук|шт|лист|дн|год|км|этаж|раза|квадрат|км|дней|сантиметр|комнат|ч\b|км|гб|гц|класс|литр|[хx%:²])|(?:[хx*:])\s*@",
    r"(?:сколько|какая цена|какие цены|сориентируйте|предлагаете|стоимость|подскажите).{0,25}@",
    r"другой|другую|другая|в магазине|на авито|на озон|оценивает|по рынку|у нас |за такую цену|стоят|уже есть|новая|новый|зачем|кто будет|не готов|не буду|вряд ли",
    r"отда[лдите]|продад|сделае|можно|реально|уступите|куплю|да[её]те|отпустите|рассмотрите|рассматриваете|возможн|не хотите|готовы|устроит|поедет|сойдем",
)
HINTS = tuple(re.compile(v) for v in HINTS)
