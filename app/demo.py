"""Streamlit-демо: форма -> вероятности грейда и объяснение ответа. Тонкий слой над src/predict.py.

Запуск: make demo   (после make setup-demo и make all)
Лежит в app/, а не в src/: src/ - библиотека пайплайна, и CI не должен зависеть от streamlit.
Оформление (цвета, без лишних кнопок, без телеметрии) - в .streamlit/config.toml.
"""
import sys
from pathlib import Path

# streamlit кладёт в sys.path папку скрипта (app/), а пакет src лежит уровнем выше
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import altair as alt  # noqa: E402  (ставится вместе со streamlit, рисует графики)
import streamlit as st  # noqa: E402

from src.data import load_grade_train  # noqa: E402
from src.features import SEP, split_list  # noqa: E402
from src.predict import (  # noqa: E402
    EMPLOYMENT_RU, EMPLOYMENT_VALUES, MODES, ModelsNotFound, explain, known_values, load_models, make_row,
    predict_grade, split_by_known,
)

REPO_URL = "https://github.com/siosif963-gif/salary-ml"
OTHER_CITY = "другой / не указан"
NO_EMPLOYMENT = "не указана"

# Как называем модели на странице: сначала по-человечески, техническое имя - мелко
MODEL_TITLES = {"full": "Видит всё название", "masked": "Без слов-подсказок"}
MODEL_TAGS = {"full": "модель full", "masked": "модель masked"}
MODEL_LABELS = {m: f"{MODEL_TITLES[m]} ({m})" for m in MODES}  # подписи в легенде графика

# Цвета двух моделей: синий и оранжевый - пара, которую различают и люди с нарушением
# цветового зрения. Для тёмной и светлой темы свои оттенки (под фон).
COLORS = {
    "dark": {"full": "#338ced", "masked": "#e76624"},
    "light": {"full": "#257de0", "masked": "#f47230"},
}

# Примеры для быстрого старта: (название, город, навыки)
EXAMPLES = {
    "Senior Python-разработчик": ("Senior Python-разработчик", "Москва", ["Python", "PostgreSQL", "Docker"]),
    "Python-разработчик": ("Python-разработчик", "Москва", ["Python", "PostgreSQL", "Docker"]),
    "Junior QA-инженер": ("Junior QA-инженер", "Казань", ["SQL"]),
    "Руководитель группы разработки": ("Руководитель группы разработки", "Санкт-Петербург", ["Управление людьми"]),
}


# --- Данные для формы ------------------------------------------------------------------

def spelling_of(column):
    """{'москва': 'Москва', 'python': 'Python'}: самое частое исходное написание каждого значения.

    Модель всё приводит к нижнему регистру (split_list), а в форме хочется «Москва» и «Python».
    Модель регистр всё равно не различает, так что «Москва» и «москва» для неё одно и то же.
    """
    original = column.dropna().str.split(SEP).explode().str.strip()
    return original.groupby(original.str.lower()).agg(lambda s: s.value_counts().index[0]).to_dict()


@st.cache_data
def form_lists():
    """Списки для формы. Только train: test для демо не нужен.

    Навыки - ровно те 50, которые модель различает (known_values), в обычном написании.
    Города - 10 самых частых в train (модель отдельно различает только первые 5, остальные
    для неё «другой город» - об этом страница предупреждает под полем).
    """
    train = load_grade_train()
    skill_spelling, city_spelling = spelling_of(train["skills"]), spelling_of(train["cities"])
    models = get_models()
    skill_options = [skill_spelling.get(s, s) for s in known_values(models, "skills")]
    top_cities = train["cities"].map(split_list).explode().dropna().value_counts().head(10).index
    city_options = [city_spelling[c] for c in top_cities]
    known_cities = [city_spelling.get(c, c) for c in known_values(models, "cities")]
    return skill_options, city_options, known_cities


@st.cache_resource
def get_models():
    return load_models()


# --- Тексты-пояснения ------------------------------------------------------------------

def confidence_words(probs):
    """Вероятности одной модели -> короткая оценка уверенности словами."""
    top = probs.sort_values(ascending=False)
    (g1, g2), (p1, p2) = top.index[:2], top.iloc[:2]
    if p1 - p2 < 0.10:
        return f"колеблется между {g1} и {g2}"
    if p1 >= 0.60:
        return "уверенно"
    return "скорее всего, но не уверена"


def bullets(header, items):
    """Заголовок и список причин в markdown: '**Заголовок:**' и пункты по одному в строке."""
    lines = [f"- {item}" for item in items] or ["- ничего заметного"]
    return f"**{header}:**\n" + "\n".join(lines)


def removed_words(title, masked_title):
    """Слова, которые маскирование вырезало из названия («Senior» и т.п.)."""
    kept = masked_title.lower().split()
    return [w for w in title.split() if w.lower() not in kept]


def verdict_text(table, title, masked_title):
    """Одна-две фразы: сходятся ли модели и почему могут расходиться."""
    full, masked = table["full"].idxmax(), table["masked"].idxmax()
    hint = removed_words(title, masked_title)
    hint_text = ", ".join(f"«{w}»" for w in hint)
    if full == masked:
        text = f"Обе модели сходятся: **{full}**."
        if hint:
            text += f" Слово-подсказка {hint_text} совпадает с тем, что говорят остальные признаки."
        return "success", text
    if hint:
        return "warning", (f"Модели расходятся. Модель full видит в названии {hint_text} и опирается на него "
                           f"(**{full}**). Модель masked этого слова не видит и судит по остальному — "
                           f"по нему вакансия больше похожа на **{masked}**.")
    return "warning", (f"Модели расходятся: **{full}** против **{masked}**. Слов-подсказок в названии нет, "
                       "так что обе судят по одним и тем же словам и навыкам, просто устроены по-разному.")


# --- График ----------------------------------------------------------------------------

def probability_chart(table, colors):
    """Один график для обеих моделей: грейды по порядку junior → lead, общая ось 0–100%.

    Общая ось, чтобы столбики двух моделей можно было сравнивать на глаз
    (у st.bar_chart у каждого графика своя ось и грейды по алфавиту).
    """
    data = (table.rename(columns=MODEL_LABELS)
            .rename_axis("грейд").reset_index()
            .melt(id_vars="грейд", var_name="модель", value_name="вероятность"))
    order = [MODEL_LABELS[m] for m in MODES]
    base = alt.Chart(data).encode(
        x=alt.X("грейд:N", sort=list(table.index), title=None,
                axis=alt.Axis(labelAngle=0, labelFontSize=13, ticks=False, domain=False)),
        xOffset=alt.XOffset("модель:N", sort=order, scale=alt.Scale(paddingInner=0.08)),
        y=alt.Y("вероятность:Q", scale=alt.Scale(domain=[0, 1]), title=None,
                axis=alt.Axis(format="%", tickCount=5, domain=False, ticks=False, gridOpacity=0.25)),
    )
    bars = base.mark_bar(cornerRadiusTopLeft=4, cornerRadiusTopRight=4).encode(
        color=alt.Color("модель:N", sort=order,
                        scale=alt.Scale(domain=order, range=[colors[m] for m in MODES]),
                        legend=alt.Legend(orient="top", title=None, labelLimit=0, labelFontSize=13)),
        tooltip=["модель", "грейд", alt.Tooltip("вероятность:Q", format=".0%")],
    )
    # подписи над столбиками - тем же цветом, что обычный текст (а не цветом модели)
    labels = base.mark_text(dy=-8, fontSize=12).encode(
        text=alt.Text("вероятность:Q", format=".0%"), detail="модель:N")
    return (bars + labels).properties(height=300).configure_view(strokeWidth=0)


# --- Страница --------------------------------------------------------------------------

st.set_page_config(page_title="Грейд вакансии", page_icon="📊", layout="wide")

st.title("Какой грейд у этой вакансии?")
st.markdown("Введите название вакансии и навыки — две модели оценят, для какого уровня она: "
            "**junior**, **middle**, **senior** или **lead**. Модели обучены на ~930 IT-вакансиях с Habr Career.")
# Тему меняет сам Streamlit (меню ⋮), страница по умолчанию берёт тему системы - см. .streamlit/config.toml
st.caption("Тема оформления — как в системе; сменить на светлую или тёмную: меню ⋮ справа сверху → Light / Dark.")

try:
    models = get_models()
except ModelsNotFound as e:
    st.error(str(e))
    st.stop()

skill_options, cities, known_cities = form_lists()
colors = COLORS.get(st.context.theme.type or "dark", COLORS["dark"])

# значения формы по умолчанию (храним в session_state, чтобы кнопки-примеры могли их менять)
st.session_state.setdefault("title", "Python-разработчик")
st.session_state.setdefault("city", "Москва")
st.session_state.setdefault("skills", ["Python", "PostgreSQL", "Docker"])


def use_example(name):
    title, city, example_skills = EXAMPLES[name]
    st.session_state.update(title=title, city=city, skills=example_skills, extra="")


form_col, result_col = st.columns([1, 1.7], gap="large")

with form_col:
    with st.container(border=True):
        st.subheader("Вакансия")
        title = st.text_input("Название", key="title", placeholder="например, Senior Java-разработчик")
        city = st.selectbox("Город", cities + [OTHER_CITY], key="city")
        if city != OTHER_CITY and city not in known_cities:
            st.caption(f"ℹ️ Модель отдельно различает только 5 самых частых городов ({', '.join(known_cities)}). "
                       f"{city} для неё — просто «другой город».")
        chosen = st.multiselect("Навыки, которые знает модель", skill_options, key="skills",
                                placeholder="выберите из списка",
                                help="Это все 50 навыков, которые модель различает: самые частые в вакансиях, "
                                     "на которых она обучалась.")
        extra = st.text_input("Другие навыки", key="extra", placeholder="через запятую: FastAPI, Airflow")
        extra_known, extra_unknown = split_by_known(extra.split(","), [s.lower() for s in skill_options])
        if extra_known:
            st.caption("✅ Модель знает: " + ", ".join(extra_known))
        if extra_unknown:
            st.caption("⚠️ Модель не знает: " + ", ".join(extra_unknown) + ". По названию они не учитываются — "
                       "только прибавляют к счётчику «сколько навыков указано».")
        employment = st.selectbox("Занятость", [NO_EMPLOYMENT, *EMPLOYMENT_VALUES],
                                  format_func=lambda v: EMPLOYMENT_RU.get(v, v))
        is_remote = st.toggle("Удалённая работа")

    st.caption("Попробуйте пример:")
    for name in EXAMPLES:
        st.button(name, on_click=use_example, args=(name,), width="stretch")

with result_col:
    if not title.strip():
        st.info("Введите название вакансии слева.")
        st.stop()

    row = make_row(title, city=None if city == OTHER_CITY else city, skills=chosen + extra.split(","),
                   is_remote=is_remote, employment=None if employment == NO_EMPLOYMENT else employment)
    table, masked_title = predict_grade(row, models)

    # Карточки с ответом каждой модели и объяснением «почему»
    cards = st.columns(2)
    for card, mode in zip(cards, MODES):
        probs = table[mode]
        grade, p = probs.idxmax(), probs.max()
        pros, cons = explain(row, models[mode], grade)
        with card.container(border=True):
            st.markdown(f"<span style='color:{colors[mode]}; font-size:0.9em'>■</span> "
                        f"**{MODEL_TITLES[mode]}** · <span style='opacity:0.6'>{MODEL_TAGS[mode]}</span>",
                        unsafe_allow_html=True)
            if mode == "masked":
                st.caption(f"Видит название так: «{masked_title}»")
            else:
                st.caption(f"Видит название так: «{title.strip()}»")
            st.markdown(f"## {grade}")
            st.progress(float(p), text=f"уверенность {p:.0%} — {confidence_words(probs)}")
            st.markdown(bullets("Что подтолкнуло к ответу", pros))
            st.markdown(bullets("Что тянуло в другую сторону", cons))

    kind, text = verdict_text(table, title.strip(), masked_title)
    getattr(st, kind)(text)

    with st.container(border=True):
        st.markdown("**Вероятность каждого грейда**")
        st.altair_chart(probability_chart(table, colors), width="stretch")
        st.caption("Как читать: каждая модель делит 100% между четырьмя грейдами. Один высокий столбик — "
                   "модель уверена; несколько похожих — сомневается. Наведите на столбик, чтобы увидеть точное число.")

    with st.expander("Как это работает и насколько этому верить"):
        st.markdown(f"""
**Зачем две модели.** В трети названий грейд написан прямо: «Senior», «Junior», «Ведущий», «Тимлид».
Модель **full** видит название целиком и легко «читает» такие слова. Модель **masked** видит название
с вырезанными словами-грейдами — ей приходится угадывать по остальным словам, навыкам и городу.
Сравнение показывает, сколько модель «понимает» сама, а сколько просто читает подсказку.

**Что значат проценты.** Это то, как модель делит свою уверенность между четырьмя грейдами (в сумме 100%).
Это не гарантия: 70% не значит, что модель права в 7 случаях из 10.

**«Что подтолкнуло к ответу».** Признаки этой вакансии, которые сильнее всего добавили баллов выбранному
грейду по сравнению с остальными (для masked — по весам логистической регрессии, для full — по SHAP-значениям
CatBoost). Это объяснение того, *как посчитала модель*, а не того, как устроен рынок.

**Насколько точно.** На отложенных вакансиях, которые модели не видели при обучении, full угадывает грейд
в 65% случаев, masked — в 47%. Чаще всего путаются middle и senior. Слова управленческой роли
(«руководитель группы») masked-модель видит, поэтому lead ей угадывать легче остальных.

**Это учебный проект**, а не готовый инструмент. Подробности, графики и ограничения — в [README]({REPO_URL}).
""")
