import pytest

from src.data import load_grade_train
from src.grade_words import find_grades, fix_homoglyphs, mask_grade_words


def test_fix_homoglyphs():
    assert fix_homoglyphs("Cтарший") == "Старший"   # латинская C
    assert fix_homoglyphs("cтажер") == "стажер"
    assert fix_homoglyphs("Senior Python") == "Senior Python"  # латиницу не трогаем
    assert fix_homoglyphs("C++ Developer") == "C++ Developer"
    assert fix_homoglyphs("DevSe\u0421ops") == "DevSeCops"   # кириллическая С среди латиницы -> латиница
    assert fix_homoglyphs("Backend (c\u0442ажер)") == "Backend (стажер)"


@pytest.mark.parametrize("title, expected", [
    ("Senior Python Developer", {"senior"}),
    ("Product Analyst | Cтарший продуктовый аналитик", {"senior"}),
    ("Backend-разработчик BItrix/PHP (cтажер)", {"junior"}),
    ("Стажёр-аналитик", {"junior"}),
    ("Senior/Lead Developer", {"senior", "lead"}),
    ("Team Lead Python", {"lead"}),
    ("Тимлид разработки", {"lead"}),
    ("Middle+ QA", {"middle"}),
    ("Junior+ разработчик", {"junior"}),
    ("Python (Middle)", {"middle"}),
    ("Ведущая разработчица", {"lead"}),        # женский род, по основе
    ("Старшего аналитика ищем", {"senior"}),     # склонение
    ("Руководитель группы разработки", {"lead"}),
    ("Технический лидер", {"lead"}),
    ("Лидера команды ищем", {"lead"}),
    ("Тимлида ищем", {"lead"}),
    ("Работаем с техлидом", {"lead"}),
    ("Главный инженер", set()),       # MASK_ONLY: грейд не назначается
    ("Эксперт по ИБ", set()),
    ("Python Developer", set()),
])
def test_find_grades(title, expected):
    assert find_grades(title) == expected


@pytest.mark.parametrize("title", [
    "Leading engineer", "Headhunter", "Midjourney designer", "Руководство проектом",
    "International sales", "Лидогенерация", "Junior-like", "Stagger",
])
def test_no_false_positives(title):
    # «Junior-like» содержит целое слово junior (дефис - разделитель), остальные - нет
    expected = {"junior"} if title == "Junior-like" else set()
    assert find_grades(title) == expected


@pytest.mark.parametrize("title, expected", [
    ("Senior Python Developer", "Python Developer"),
    ("Python Developer (Senior)", "Python Developer"),
    ("Middle+ QA", "QA"),
    ("Senior/Lead Developer", "Developer"),
    ("Cтарший аналитик 1С", "аналитик 1С"),
    ("Python Developer", "Python Developer"),
    ("C++ Developer", "C++ Developer"),
    ("Главный инженер", "инженер"),   # MASK_ONLY вырезается
    ("Эксперт (директор) по ИБ", "по ИБ"),
    ("Технический лидер", "Технический"),
])
def test_mask(title, expected):
    assert mask_grade_words(title) == expected


# Независимый детектор: не использует словарь модуля, поэтому ловит его пропуски.
DETECTOR = ["senior", "junior", "middle", "lead", "лид", "старш", "младш", "ведущ", "стаж",
            "тимлид", "главн", "эксперт", "директор", "руковод"]
# законные исключения: слова с этими подстроками, не связанные со старшинством
DETECTOR_ALLOWED = {
    "лидоген": "лидогенерация/лидогенератор (продажи), не грейд",
}


def test_mask_leaves_no_detector_substrings_on_train():
    leftovers = []
    for title in load_grade_train()["title"]:
        masked = mask_grade_words(title).lower().replace("ё", "е")
        for word in masked.split():
            if any(d in word for d in DETECTOR) and not any(word.startswith(a) for a in DETECTOR_ALLOWED):
                leftovers.append((title, word))
    assert not leftovers, leftovers[:10]


def test_mask_removes_all_grade_words_on_train():
    titles = load_grade_train()["title"]  # только train
    assert all(find_grades(mask_grade_words(t)) == set() for t in titles)
