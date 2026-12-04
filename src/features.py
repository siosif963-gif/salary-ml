"""Признаки для классификации грейда: название (TF-IDF), навыки, город, удалёнка,
занятость, числовые. Всё собирается в один ColumnTransformer: build_features(mode).

Два режима:
  full   - название как есть (после исправления латинских двойников и нижнего регистра);
  masked - то же, но слова-грейды вырезаны (senior, lead, стажер...), чтобы увидеть,
           что модель угадывает по остальному.
Режимы отличаются ТОЛЬКО вырезанными словами-грейдами. Исключение: IDF и StandardScaler
обучаются в каждом режиме на своём корпусе, поэтому значения при одинаковом тексте могут
слегка отличаться.
"""
import re

import numpy as np
import pandas as pd
from scipy import sparse
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.compose import ColumnTransformer
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, OneHotEncoder, StandardScaler

from src.grade_words import fix_homoglyphs, mask_grade_words

MODES = ("full", "masked")

# Токен = слово, возможно с точками внутри и в начале, и с "++"/"#" на конце:
# c++, c#, f#, .net, asp.net, node.js, 1с, go, python. Знаки ".", "+", "#" оставляем,
# потому что normalize_text из data.py превращает "C++" и "C#" в одно "c".
# "\w" без "_": подчёркивание разделяет слова. Одиночный "+" ("Middle+") в токен не входит.
TOKEN_PATTERN = r"\.?[^\W_]+(?:\.[^\W_]+)*(?:\+\+|#)?"


def prepare_title(title, mode):
    """Подготовка названия: общая для режимов, в masked дополнительно без слов-грейдов."""
    if mode not in MODES:
        raise ValueError(f"mode должен быть одним из {MODES}, получено {mode!r}")
    text = mask_grade_words(title) if mode == "masked" else title
    # mask_grade_words уже чинит двойники; в full делаем это явно, чтобы режимы совпадали
    text = fix_homoglyphs(text).lower().replace("ё", "е")
    # «С++» / «С#», набранные кириллической «с», превращаем в латинские c++ / c#
    text = re.sub(r"(?<![^\W_])с(?=\+\+|#)", "c", text)
    return " ".join(text.split())  # пробелы схлопываем в обоих режимах


def prepare_titles(titles, mode):
    """Применяет prepare_title к набору названий (шаг пайплайна)."""
    return [prepare_title(t, mode) for t in titles]


def make_title_vectorizer():
    """TF-IDF по словам и парам слов подготовленного названия."""
    return TfidfVectorizer(
        token_pattern=TOKEN_PATTERN,
        lowercase=False,       # нижний регистр уже сделан в prepare_title
        ngram_range=(1, 2),
        # min_df=2: слова из одного названия модель запомнит, а не обобщит
        min_df=2,
        sublinear_tf=True,
    )


def make_title_pipeline(mode):
    """Подготовка названия -> TF-IDF. fit только на train, дальше transform."""
    return Pipeline([
        ("prepare", FunctionTransformer(prepare_titles, kw_args={"mode": mode}, feature_names_out="one-to-one")),
        ("tfidf", make_title_vectorizer()),
    ])


# --- Списочные признаки: навыки и города ------------------------------------------

SEP = "; "
CITY_OTHER = "другой город"
CITY_MISSING = "город не указан"


def split_list(value):
    """'Python; SQL; python' -> {'python', 'sql'}: множество, порядок и повторы не важны."""
    if value is None or (isinstance(value, float) and np.isnan(value)):
        return set()
    return {x.strip().lower() for x in str(value).split(SEP) if x.strip()}


class TopMultiHot(BaseEstimator, TransformerMixin):
    """Multi-hot по top_n самым частым значениям списочной колонки.

    Свой класс, а не CountVectorizer: нужны ещё два служебных столбца для городов
    («другой город», «город не указан»), а топ с явной сортировкой (-частота, имя)
    делает результат детерминированным. fit запоминает топ только на обучающих данных;
    значения вне топа в transform не ломают, а считаются «другими».
    """

    def __init__(self, top_n=50, add_other=False, add_missing=False):
        self.top_n = top_n
        self.add_other = add_other
        self.add_missing = add_missing

    def fit(self, X, y=None):
        counts = {}
        for value in np.asarray(X).ravel():
            for item in split_list(value):  # множество: считаем документы, а не повторы
                counts[item] = counts.get(item, 0) + 1
        ranked = sorted(counts, key=lambda k: (-counts[k], k))
        self.vocabulary_ = ranked[: self.top_n]
        self.index_ = {v: i for i, v in enumerate(self.vocabulary_)}
        return self

    def transform(self, X):
        n_top = len(self.vocabulary_)
        rows, cols = [], []
        for r, value in enumerate(np.asarray(X).ravel()):
            items = split_list(value)
            known = [self.index_[i] for i in items if i in self.index_]
            rows += [r] * len(known)
            cols += known
            if self.add_other and any(i not in self.index_ for i in items):
                rows.append(r); cols.append(n_top)
            if self.add_missing and not items:
                rows.append(r); cols.append(n_top + int(self.add_other))
        n_cols = n_top + int(self.add_other) + int(self.add_missing)
        data = np.ones(len(rows))
        return sparse.csr_matrix((data, (rows, cols)), shape=(len(np.asarray(X).ravel()), n_cols))

    def get_feature_names_out(self, input_features=None):
        names = list(self.vocabulary_)
        if self.add_other:
            names.append(CITY_OTHER)
        if self.add_missing:
            names.append(CITY_MISSING)
        return np.array(names, dtype=object)


# --- Числовые признаки -----------------------------------------------------------

class NumericFeatures(BaseEstimator, TransformerMixin):
    """Число навыков и длина названия в словах (по подготовленному названию режима)."""

    def __init__(self, mode="full"):
        self.mode = mode

    def fit(self, X, y=None):
        return self

    def transform(self, X):
        n_skills = X["skills"].map(lambda v: len(split_list(v)))
        # длина в токенах - так же, как считает TF-IDF; остатки пунктуации не считаются
        title_words = [len(re.findall(TOKEN_PATTERN, t)) for t in prepare_titles(X["title"], self.mode)]
        return np.column_stack([n_skills, title_words]).astype(float)

    def get_feature_names_out(self, input_features=None):
        return np.array(["n_skills", "title_words"], dtype=object)


def _bool_to_int(X):
    return np.asarray(X).astype(int)


# Только эти колонки идут в модель. НЕ признаки: experience_level и experience_label (это
# ответ), group и ключи source/external_id (служебные), company (иначе модель запомнит
# работодателя: у «Яндекс AI-тренеры» все вакансии middle), published_at и last_seen
# (иначе учим «когда собран снимок»), url и прочее.
FEATURE_COLUMNS = ["title", "skills", "cities", "is_remote", "employment"]


def build_features(mode, top_skills=50, top_cities=5):
    """ColumnTransformer: название (TF-IDF), навыки, города, удалёнка, занятость, числовые.

    fit только на train, затем transform. Выход разреженный (sparse_threshold=1.0).
    Числовые масштабируем StandardScaler: логистическая регрессия чувствительна к масштабу
    (для CatBoost масштаб не нужен, но и не мешает).
    """
    return ColumnTransformer(
        [
            ("title", make_title_pipeline(mode), "title"),
            ("skills", TopMultiHot(top_n=top_skills), "skills"),
            ("cities", TopMultiHot(top_n=top_cities, add_other=True, add_missing=True), "cities"),
            ("remote", FunctionTransformer(_bool_to_int, feature_names_out="one-to-one"), ["is_remote"]),
            ("employment", Pipeline([
                ("fill", SimpleImputer(strategy="constant", fill_value="unknown")),
                ("onehot", OneHotEncoder(handle_unknown="ignore")),
            ]), ["employment"]),
            ("numeric", Pipeline([
                ("num", NumericFeatures(mode)),
                ("scale", StandardScaler()),
            ]), ["title", "skills"]),
        ],
        sparse_threshold=1.0,
    )


def get_feature_names(ct):
    """Имена всех столбцов матрицы, вида 'блок__признак' (для подписи коэффициентов)."""
    return list(ct.get_feature_names_out())
