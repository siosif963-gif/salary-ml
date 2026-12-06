"""Предсказание грейда для ОДНОЙ вакансии (общая логика для CLI и Streamlit-демо).

    python -m src.predict "Senior Python-разработчик" --city Москва --skills Python,Django --remote

Модели берутся из models/ (их создаёт `make all`). Данные test здесь не нужны.
"""
import argparse

import joblib
import numpy as np
import pandas as pd

from src.features import FEATURE_COLUMNS, SEP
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
