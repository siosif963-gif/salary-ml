"""Тесты src/predict.py. Тесты с моделями пропускаются, если models/ нет (как в CI)."""
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from src import predict as pr
from src.data import load_grade_train
from src.features import FEATURE_COLUMNS, build_features
from src.train_grade import CLASSES, MODELS_DIR

need_models = pytest.mark.skipif(
    not all((MODELS_DIR / f"grade_{m}.joblib").exists() for m in pr.MODES),
    reason="нет models/: сначала make all")


def test_row_has_same_columns_and_formats_as_train():
    train = load_grade_train()
    row = pr.make_row("Python dev", "Москва", ["Python", "Django"], True, "full_time")
    assert list(row.columns) == FEATURE_COLUMNS
    assert len(row) == 1
    assert row["skills"].iloc[0] == "Python; Django"      # формат CSV: через "; "
    assert row["is_remote"].dtype == train["is_remote"].dtype


def test_empty_fields_become_missing():
    row = pr.make_row("Python dev")
    assert row[["skills", "cities", "employment"]].isna().all(axis=None)
    assert not row["is_remote"].iloc[0]


def test_skills_string_from_cli():
    assert pr.make_row("x", skills="Python, Django,")["skills"].iloc[0] == "Python; Django"


def test_missing_models_message(monkeypatch, tmp_path):
    monkeypatch.setattr(pr, "MODELS_DIR", tmp_path)
    with pytest.raises(pr.ModelsNotFound, match="make all"):
        pr.load_models()


@need_models
def test_probabilities_are_four_numbers_summing_to_one():
    table, masked = pr.predict_grade(pr.make_row("Python developer", "Москва", ["Python"]))
    assert list(table.index) == CLASSES and list(table.columns) == list(pr.MODES)
    assert np.allclose(table.sum(), 1.0)
    assert ((table >= 0) & (table <= 1)).all(axis=None)


@need_models
def test_senior_word_makes_full_model_say_senior_and_is_masked():
    table, masked = pr.predict_grade(pr.make_row("Senior Python developer", "Москва", ["Python"]))
    assert table["full"].idxmax() == "senior"
    assert "senior" not in masked.lower()


@need_models
def test_streamlit_app_runs_without_exceptions():
    """Прогон демо через AppTest; пропускается, если streamlit не установлен (в CI его нет)."""
    pytest.importorskip("streamlit")
    from streamlit.testing.v1 import AppTest
    at = AppTest.from_file(str(Path(__file__).parent.parent / "app" / "demo.py"), default_timeout=60).run()
    assert not at.exception
    at.text_input(key="title").set_value("Senior Python developer").run()
    assert not at.exception
    assert any(m.value == "## senior" for m in at.markdown)  # карточка full с ответом
    assert any("Видит название так: «Python developer»" in c.value for c in at.caption)  # masked без «Senior»
    assert any(m.value.startswith("**Что подтолкнуло к ответу:**") for m in at.markdown)
    # кнопка-пример подставляет название в форму
    next(b for b in at.button if b.label == "Junior QA-инженер").click().run()
    assert not at.exception
    assert at.text_input(key="title").value == "Junior QA-инженер"


@need_models
def test_explain_names_the_grade_word_for_full_model():
    """«Почему»: у full-модели слово senior в названии - среди причин ответа senior."""
    models = pr.load_models()
    row = pr.make_row("Senior Python developer", "Москва", ["Python"])
    pros, cons = pr.explain(row, models["full"], "senior")
    assert "в названии: «senior»" in pros
    assert all(isinstance(x, str) for x in pros + cons)


@need_models
@pytest.mark.parametrize("mode", pr.MODES)
def test_explain_mentions_only_what_the_vacancy_has(mode):
    """В объяснении нет навыков/городов/занятости, которых в вакансии нет."""
    models = pr.load_models()
    row = pr.make_row("Python developer", "Казань", ["Python"], employment="full_time")
    for grade in CLASSES:
        for label in sum(pr.explain(row, models[mode], grade, top_n=50), []):
            if label.startswith("навык:"):
                assert label == "навык: python"
            assert "частичная" not in label and "не указана" not in label  # занятость - только полная
            assert "Москва" not in label


def _reconstruct(r):
    """Строка train -> те же поля через make_row (как если бы их ввели в форму)."""
    from src.features import SEP
    skills = [] if pd.isna(r["skills"]) else r["skills"].split(SEP)
    city = None if pd.isna(r["cities"]) else r["cities"]
    emp = None if pd.isna(r["employment"]) else r["employment"]
    return pr.make_row(r["title"], city, skills, r["is_remote"], emp)


@pytest.mark.parametrize("mode", pr.MODES)
def test_make_row_gives_same_features_as_original_train_row(mode):
    train = load_grade_train()
    # одна городская строка (без "; "), чтобы make_row мог её принять; в выборке есть пустая занятость
    one_city = ~train["cities"].fillna("").str.contains(";")
    # в train нет строк без навыков, поэтому одной строке навыки очищаем вручную (NaN, как в CSV)
    no_skills = train[one_city & train["employment"].notna()].head(1).copy()
    no_skills["skills"] = np.nan
    sample = pd.concat([train[one_city & train["employment"].isna()].head(3),
                        train[one_city & train["employment"].notna()].head(3),
                        no_skills])
    assert sample["employment"].isna().any() and sample["skills"].isna().any()
    ct = build_features(mode).fit(train)
    for _, r in sample.iterrows():
        a = ct.transform(r.to_frame().T[FEATURE_COLUMNS].astype({"is_remote": bool})).toarray()
        b = ct.transform(_reconstruct(r)).toarray()
        assert np.allclose(a, b)


def test_empty_employment_gives_unknown_feature():
    train = load_grade_train()
    ct = build_features("full").fit(train)
    names = list(ct.get_feature_names_out())
    unknown = [i for i, n in enumerate(names) if n.endswith("employment_unknown")]
    assert len(unknown) == 1
    assert ct.transform(pr.make_row("x")).toarray()[0, unknown[0]] == 1


def test_split_by_known_ignores_case_and_blanks():
    found, missing = pr.split_by_known(["Python", " fastapi ", "", "DOCKER"], ["python", "docker"])
    assert found == ["Python", "DOCKER"]
    assert missing == ["fastapi"]


@need_models
def test_known_values_match_what_the_model_uses():
    """Список «знакомых» навыков - это ровно топ, который видит модель: 50 навыков и 5 городов.
    Незнакомый навык не меняет признаки навыков, знакомый - меняет."""
    models = pr.load_models()
    skills, cities = pr.known_values(models, "skills"), pr.known_values(models, "cities")
    assert len(skills) == 50 and len(cities) == 5
    assert "python" in skills and "москва" in cities
    features = models["masked"].named_steps["features"]
    names = features.get_feature_names_out()
    skill_cols = [i for i, n in enumerate(names) if n.startswith("skills__")]

    def skill_part(skill_list):
        return features.transform(pr.make_row("Разработчик", "Москва", skill_list)).toarray()[0, skill_cols]

    base = skill_part(["Python"])
    assert np.array_equal(skill_part(["Python", "FastAPI-никому-не-известный"]), base)
    assert not np.array_equal(skill_part(["Python", skills[1] if skills[0] == "python" else skills[0]]), base)
