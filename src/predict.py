"""Предсказание грейда для ОДНОЙ вакансии (общая логика для CLI и Streamlit-демо).

    python -m src.predict "Senior Python-разработчик" --city Москва --skills Python,Django --remote

Модели берутся из models/ (их создаёт `make all`). Данные test здесь не нужны.
"""
import argparse

import joblib
import numpy as np
import pandas as pd

from catboost import Pool

from src.features import CITY_MISSING, CITY_OTHER, FEATURE_COLUMNS, SEP, get_feature_names
from src.grade_words import mask_grade_words
from src.train_grade import CLASSES, MODELS_DIR

MODES = ("full", "masked")
EMPLOYMENT_VALUES = ("full_time", "part_time")  # как в данных; пусто = не указано


class ModelsNotFound(FileNotFoundError):
    """Нет сохранённых моделей: нужно сначала запустить пайплайн."""


def make_row(title, city=None, skills=(), is_remote=False, employment=None):
    """Поля формы -> DataFrame из одной строки в том же формате, что видели модели при обучении.

    Формат взят из CSV: навыки и города - строки через "; " (SEP из features.py),
    пустые навыки/город/занятость - np.nan (именно NaN, не None: SimpleImputer None не видит). Колонки и их порядок = FEATURE_COLUMNS.
    Разбор строк (регистр, повторы) делает сам пайплайн (split_list), здесь не дублируем.
    """
    if isinstance(skills, str):  # на случай "Python, Django" из командной строки
        skills = skills.split(",")
    skills = [s.strip() for s in skills if s and s.strip()]
    row = {
        "title": title,
        "skills": SEP.join(skills) if skills else np.nan,
        "cities": city.strip() if city and city.strip() else np.nan,
        "is_remote": bool(is_remote),
        "employment": employment or np.nan,
    }
    return pd.DataFrame([row], columns=FEATURE_COLUMNS)


def load_models():
    """{'full': пайплайн, 'masked': пайплайн}; понятная ошибка, если файлов нет."""
    paths = {mode: MODELS_DIR / f"grade_{mode}.joblib" for mode in MODES}
    if not all(p.exists() for p in paths.values()):
        raise ModelsNotFound("Модели не найдены в models/: сначала запустите `make all`.")
    return {mode: joblib.load(p) for mode, p in paths.items()}


def predict_grade(row, models=None):
    """Вероятности четырёх грейдов для обеих моделей.

    Возвращает (таблица, название для masked-модели). В таблице строки = CLASSES,
    столбцы = full, masked; в каждом столбце сумма 1.
    """
    models = models or load_models()
    probs = {}
    for mode, model in models.items():
        # порядок столбцов predict_proba - model.classes_ (алфавитный), приводим к CLASSES
        p = pd.Series(model.predict_proba(row)[0], index=model.classes_)
        probs[mode] = p[CLASSES].to_numpy()
    table = pd.DataFrame(probs, index=CLASSES)
    return table, mask_grade_words(row["title"].iloc[0])


# --- Что модель вообще знает ---------------------------------------------------------

def known_values(models, column):
    """Навыки (column='skills') или города ('cities'), которые модель различает по отдельности.

    Это топ самых частых значений train, запомненный при обучении (TopMultiHot.vocabulary_,
    в нижнем регистре): 50 навыков и 5 городов. Остальные навыки модель по названию не узнаёт
    (они влияют только на счётчик «сколько навыков указано»), а прочие города для неё - «другой город».
    Обе модели обучены на одном train, поэтому списки совпадают; на всякий случай берём общее.
    """
    vocabs = [m.named_steps["features"].named_transformers_[column].vocabulary_ for m in models.values()]
    return [v for v in vocabs[0] if all(v in vocab for vocab in vocabs)]


def split_by_known(items, known):
    """['Python', 'FastAPI'] -> (['Python'], ['FastAPI']). Сравнение без учёта регистра, как в модели."""
    known = set(known)
    found, missing = [], []
    for item in items:
        item = item.strip()
        if item:
            (found if item.lower() in known else missing).append(item)
    return found, missing


# --- Почему модель так ответила ------------------------------------------------------

EMPLOYMENT_RU = {"full_time": "полная занятость", "part_time": "частичная занятость", "unknown": "занятость не указана"}


def readable_feature(name, row, numeric):
    """Имя признака из пайплайна -> понятная подпись для человека.

    numeric - исходные (до масштабирования) значения числовых признаков: {'n_skills': 2, 'title_words': 3}.

    'title__python разработчик' -> 'в названии: «python разработчик»', 'skills__docker' -> 'навык: docker'.
    """
    block, _, value = name.partition("__")
    if block == "title":
        return f"в названии: «{value}»"
    if block == "skills":
        return f"навык: {value}"
    if block == "cities":
        return value if value in (CITY_OTHER, CITY_MISSING) else f"город: {value.title()}"
    if block == "remote":
        return "удалёнка" if bool(row["is_remote"].iloc[0]) else "без удалёнки"
    if block == "employment":
        return EMPLOYMENT_RU[value.removeprefix("employment_")]
    if value == "n_skills":
        return f"навыков указано: {numeric['n_skills']:.0f}"
    return f"слов в названии: {numeric['title_words']:.0f}"  # numeric__title_words


def explain(row, model, grade, top_n=3):
    """Что в этой вакансии сильнее всего толкало модель К грейду grade и ОТ него.

    Для каждого признака считаем «вклад» в оценку грейда:
    - логрегрессия (masked): значение признака × его коэффициент для грейда;
    - CatBoost (full): SHAP-значения - тот же смысл «сколько признак добавил», посчитанный для деревьев.
    Вклад центрируем по четырём грейдам (вычитаем среднее): нас интересует, чем признак
    выделяет ИМЕННО этот грейд среди остальных, а не общий сдвиг для всех.
    Берём только признаки, которые есть в вакансии (слово в названии, навык, город...);
    удалёнка (есть или нет) и два числовых признака есть у любой вакансии.
    Возвращает два списка подписей: (за, против).
    """
    features, clf = model.named_steps["features"], model.named_steps["model"]
    names = get_feature_names(features)
    X = features.transform(row)
    k = list(clf.classes_).index(grade)
    if hasattr(clf, "coef_"):  # логрегрессия
        x = X.toarray()[0]
        contrib = clf.coef_ * x  # (грейды, признаки)
    else:  # CatBoost
        contrib = clf.get_feature_importance(Pool(X), type="ShapValues")[0][:, :-1]  # без свободного члена
        x = X.toarray()[0]
    centered = contrib[k] - contrib.mean(axis=0)
    # исходные числа (до StandardScaler), чтобы подписать «навыков указано: 2», а не «-0.7»
    raw = features.named_transformers_["numeric"].named_steps["num"].transform(row)[0]
    numeric = {"n_skills": raw[0], "title_words": raw[1]}
    present = (x != 0) | np.array([n.split("__")[0] in ("remote", "numeric") for n in names])
    order = np.argsort(-centered)
    pros = [readable_feature(names[j], row, numeric) for j in order if present[j] and centered[j] > 0][:top_n]
    cons = [readable_feature(names[j], row, numeric) for j in order[::-1] if present[j] and centered[j] < 0][:top_n]
    return pros, cons


def main(argv=None):
    ap = argparse.ArgumentParser(description="Грейд вакансии по названию и навыкам (учебная модель)")
    ap.add_argument("title", help="название вакансии")
    ap.add_argument("--city", help="город, например Москва")
    ap.add_argument("--skills", default="", help="навыки через запятую: Python,Django")
    ap.add_argument("--remote", action="store_true", help="удалённая работа")
    ap.add_argument("--employment", choices=EMPLOYMENT_VALUES, help="тип занятости")
    args = ap.parse_args(argv)

    try:
        table, masked_title = predict_grade(
            make_row(args.title, args.city, args.skills, args.remote, args.employment))
    except ModelsNotFound as e:
        raise SystemExit(str(e))
    print(f"Название для masked-модели: {masked_title!r}\n")
    print(table.round(3).to_string())
    print("\nУчебная модель: качество и оговорки см. README.")


if __name__ == "__main__":
    main()
