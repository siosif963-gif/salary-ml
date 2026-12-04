"""Слова-грейды в названиях вакансий: единственный источник для EDA, признаков и baseline.

find_grades(title)      -> множество грейдов, слова которых есть в названии
mask_grade_words(title) -> название без этих слов (режим masked в признаках)
"""
import re

# --- Исправление латинских двойников -----------------------------------------
# В некоторых названиях русские слова набраны смесью алфавитов: «Cтарший» (латинская C
# + кириллица), «cтажер». Для человека это одно слово, для кода - разные символы,
# и слово-грейд не находится (в train таких названий ~5).
# Берём только визуально одинаковые пары.
_LAT = "acepxykACEHKMOPTXYB"
_CYR = "асерхукАСЕНКМОРТХУВ"
_LATIN_TO_CYR = str.maketrans(_LAT, _CYR)
_CYR_TO_LATIN = str.maketrans(_CYR, _LAT)
_WORD_RE = re.compile(r"[^\W_]+")  # буквы и цифры без «_»: иначе «ABAP_Аутстафф» склеится в одно слово
_CYRILLIC_RE = re.compile(r"[а-яёА-ЯЁ]")
_LATIN_RE = re.compile(r"[a-zA-Z]")


def fix_homoglyphs(text):
    """В словах со смесью алфавитов заменяет двойники на тот алфавит, которого в слове больше.

    «Cтарший» (1 латинская, 5 кириллических) -> кириллица, «DevSeСops» (одна кириллическая
    С среди латиницы) -> латиница. Слова целиком на одном алфавите не трогаем.
    """
    def fix_word(match):
        word = match.group()
        n_cyr, n_lat = len(_CYRILLIC_RE.findall(word)), len(_LATIN_RE.findall(word))
        if n_cyr == 0 or n_lat == 0:
            return word
        # при равенстве выбираем кириллицу: вакансии русскоязычные
        return word.translate(_LATIN_TO_CYR if n_cyr >= n_lat else _CYR_TO_LATIN)
    return _WORD_RE.sub(fix_word, text)


# --- Словарь слов-грейдов -----------------------------------------------------
# Слово (в нижнем регистре, ё -> е) -> грейд.
# Спорные решения: «ведущий» -> lead (решено по train: ведущ- -> lead в 35/53),
# «principal» -> lead.
GRADE_WORDS = {
    # junior
    "junior": "junior", "jr": "junior", "intern": "junior", "trainee": "junior",
    "младший": "junior", "стажер": "junior", "начинающий": "junior",
    # middle
    "middle": "middle", "mid": "middle", "мидл": "middle",
    # senior
    "senior": "senior", "sr": "senior", "старший": "senior",
    # lead ("team lead" покрывается словом lead; "лид", "начальник" добавлены по train)
    "lead": "lead", "ведущий": "lead", "teamlead": "lead", "тимлид": "lead", "техлид": "lead", "head": "lead",
    "руководитель": "lead", "principal": "lead", "лид": "lead", "начальник": "lead",
}

# Русские слова склоняются (старшая, ведущего, стажеры, руководителя, тимлида), поэтому для них
# ловим ещё и по основе. Основы подобраны так, чтобы не задеть другие слова
# («руководител», а не «руковод» - иначе поймаем «руководство»).
GRADE_STEMS = {
    "младш": "junior", "стаж": "junior", "начинающ": "junior",
    "старш": "senior", "ведущ": "lead",
    "руководител": "lead", "начальник": "lead",
    "тимлид": "lead", "техлид": "lead", "лидер": "lead",  # «лидогенерация» не ловится
}

# Слова, которые только вырезаются в mask_grade_words, но грейд по ним find_grades не
# возвращает: режим masked должен убирать любые подсказки о старшинстве, а в find_grades
# попадают только слова с надёжным соответствием грейду («главный» и «эксперт» в train
# встречаются у всех грейдов).
MASK_ONLY_STEMS = ("главн", "эксперт", "директор")


# «team lead», «tech lead», «тим-лид», «тех лид» (через пробел или дефис, регистр любой)
_TEAM_LEAD_RE = re.compile(r"(?<![^\W_])(?:team|tech|тим|тех)[\s-]*(?:lead|лид)(?![^\W_])", re.IGNORECASE)


# «Head of Sales»: вырезаем «head of» целиком, иначе останется «of»
_HEAD_OF_RE = re.compile(r"(?<![^\W_])head[\s-]+of(?![^\W_])[\s-]*", re.IGNORECASE)


def _normalize(text):
    return fix_homoglyphs(str(text)).lower().replace("ё", "е")


def _word_grade(word):
    """Грейд слова (уже в нижнем регистре) или None."""
    if word in GRADE_WORDS:
        return GRADE_WORDS[word]
    for stem, grade in GRADE_STEMS.items():
        if word.startswith(stem):
            return grade
    return None


def _is_masked_word(word):
    return _word_grade(word) is not None or word.startswith(MASK_ONLY_STEMS)


def find_grades(title):
    """Множество грейдов, слова которых встречаются в названии (поиск по целым словам)."""
    grades = {_word_grade(w) for w in _WORD_RE.findall(_normalize(title))}
    grades.discard(None)
    return grades


def mask_grade_words(title):
    """Вырезает слова-грейды и MASK_ONLY (вместе с хвостовым «+»), остальное сохраняет."""
    def drop(match):
        word = match.group(1).lower().replace("ё", "е")
        return " " if _is_masked_word(word) else match.group(0)

    original = fix_homoglyphs(str(title))
    # фразы целиком до пословного поиска, иначе от «Team Lead» останется «team», от «Head of» - «of»
    text = _HEAD_OF_RE.sub(" ", _TEAM_LEAD_RE.sub(" ", original))
    masked = re.sub(r"([^\W_]+)\+?", drop, text)
    if masked == original:
        return original  # слов-грейдов нет: название не трогаем
    # убираем остатки: скобки и разделители, оставшиеся без слов («( / )», «, ,», «/» по краям)
    masked = re.sub(r"\(\s*[/|,;:\s–—-]*\)", " ", masked)       # пустые скобки
    masked = re.sub(r"\(\s*[/|,;:–—-]+\s*", "(", masked)         # «(/ Python)» -> «(Python)»
    masked = re.sub(r"\s*[/|,;:–—-]+\s*\)", ")", masked)         # «(Python /)» -> «(Python)»
    masked = re.sub(r"([/|,;:])(\s*[/|,;:])+", r"\1", masked)    # «, ,» -> «,»
    masked = re.sub(r"\s+", " ", masked)
    return masked.strip(" /|,-–—:;")
