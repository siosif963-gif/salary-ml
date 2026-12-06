"""Streamlit-демо: форма -> вероятности грейда. Тонкий слой над src/predict.py (вся логика там).

Запуск: make demo   (после make setup-demo и make all)
Лежит в app/, а не в src/: src/ - библиотека пайплайна, и CI не должен зависеть от streamlit.
"""
import sys
from pathlib import Path

# streamlit кладёт в sys.path папку скрипта (app/), а пакет src лежит уровнем выше
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import altair as alt  # noqa: E402  (ставится вместе со streamlit, рисует графики)
import streamlit as st  # noqa: E402

from src.data import load_grade_train  # noqa: E402
from src.features import SEP, split_list  # noqa: E402
from src.predict import EMPLOYMENT_VALUES, ModelsNotFound, load_models, make_row, predict_grade  # noqa: E402

OTHER_CITY = "другой / не указан"


def top_with_spelling(column, n):
    """n самых частых значений списочной колонки, но в исходном написании («Москва», «Python»).

    Считаем частоту, как модель: split_list приводит к нижнему регистру («москва»).
    Для показа в форме берём самое частое исходное написание каждого значения.
    Модель регистр всё равно не различает, так что «Москва» и «москва» для неё одно и то же.
    """
    top = column.map(split_list).explode().dropna().value_counts().head(n).index
    original = column.dropna().str.split(SEP).explode().str.strip()
    spelling = original.groupby(original.str.lower()).agg(lambda s: s.value_counts().index[0])
    return [spelling[value] for value in top]


@st.cache_data
def top_values():
    """Частые города и навыки. Только train: test для демо не нужен."""
    train = load_grade_train()
    return top_with_spelling(train["cities"], 10), top_with_spelling(train["skills"], 40)


MODEL_LABELS = {"full": "full (название как есть)", "masked": "masked (без слов-грейдов)"}


def probability_chart(table):
    """Один график для обеих моделей: грейды по порядку junior → lead, ось 0–100%.

    Общая ось и общий масштаб, чтобы столбики двух моделей можно было сравнивать на глаз
    (у st.bar_chart у каждого графика своя ось и грейды по алфавиту).
    """
    data = (table.rename(columns=MODEL_LABELS)
            .rename_axis("грейд").reset_index()
            .melt(id_vars="грейд", var_name="модель", value_name="вероятность"))
    return (
        alt.Chart(data)
        .mark_bar()
        .encode(
            x=alt.X("грейд:N", sort=list(table.index), title=None, axis=alt.Axis(labelAngle=0)),
            xOffset=alt.XOffset("модель:N", sort=list(MODEL_LABELS.values())),
            y=alt.Y("вероятность:Q", scale=alt.Scale(domain=[0, 1]),
                    axis=alt.Axis(format="%"), title="вероятность"),
            color=alt.Color("модель:N", sort=list(MODEL_LABELS.values()),
                            legend=alt.Legend(orient="top", title=None, labelLimit=0)),
            tooltip=["модель", "грейд", alt.Tooltip("вероятность:Q", format=".0%")],
        )
        .properties(height=320)
    )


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
    st.altair_chart(probability_chart(table), width="stretch")
    st.dataframe(table.map("{:.0%}".format))
    st.caption("full легко «читает» слово Senior/Lead в названии; masked его не видит и "
               "опирается на остальные слова и навыки, поэтому менее уверена.")
