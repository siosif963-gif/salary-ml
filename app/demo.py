"""Streamlit-демо: форма -> вероятности грейда. Тонкий слой над src/predict.py (вся логика там).

Запуск: make demo   (после make setup-demo и make all)
Лежит в app/, а не в src/: src/ - библиотека пайплайна, и CI не должен зависеть от streamlit.
"""
import sys
from pathlib import Path

# streamlit кладёт в sys.path папку скрипта (app/), а пакет src лежит уровнем выше
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import streamlit as st  # noqa: E402

from src.data import load_grade_train  # noqa: E402
from src.features import split_list  # noqa: E402
from src.predict import EMPLOYMENT_VALUES, ModelsNotFound, load_models, make_row, predict_grade  # noqa: E402

OTHER_CITY = "другой / не указан"


@st.cache_data
def top_values():
    """Частые города и навыки. Только train: test для демо не нужен."""
    train = load_grade_train()
    cities = train["cities"].map(split_list).explode().dropna().value_counts().head(10).index.tolist()
    skills = train["skills"].map(split_list).explode().dropna().value_counts().head(40).index.tolist()
    return cities, skills


@st.cache_resource
def get_models():
    return load_models()


st.title("Грейд вакансии по названию и навыкам")
st.warning("Учебная модель для портфолио, а не готовый инструмент: она часто ошибается "
           "(на отложенной проверочной выборке (test) модель full угадывает грейд в 65% случаев, masked — в 47%). Качество и оговорки: см. README.")

try:
    models = get_models()
except ModelsNotFound as e:
    st.error(str(e))
    st.stop()

cities, skills = top_values()

title = st.text_input("Название вакансии", value="Python-разработчик")
city = st.selectbox("Город", cities + [OTHER_CITY])
chosen = st.multiselect("Навыки (частые)", skills)
extra = st.text_input("Другие навыки через запятую")
is_remote = st.checkbox("Удалённая работа")
employment = st.selectbox("Занятость", ["не указана", *EMPLOYMENT_VALUES])

if title.strip():
    row = make_row(
        title,
        city=None if city == OTHER_CITY else city,
        skills=chosen + extra.split(","),
        is_remote=is_remote,
        employment=None if employment == "не указана" else employment,
    )
    table, masked_title = predict_grade(row, models)
    st.caption(f"Название для masked-модели: «{masked_title}»")
    left, right = st.columns(2)
    left.subheader("full (название как есть)")
    left.bar_chart(table["full"])
    right.subheader("masked (без слов-грейдов)")
    right.bar_chart(table["masked"])
    st.dataframe(table.round(3))
    st.caption("full легко «читает» слово Senior/Lead в названии; masked его не видит и "
               "опирается на остальные слова и навыки, поэтому менее уверена.")
