"""Тесты train_grade: только train, test не загружается."""
import json

import joblib
import numpy as np
import pandas as pd
import pytest
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline

from src import train_grade
from src.data import load_grade_train
from src.features import build_features
from src.train_grade import (CLASSES, N_SPLITS, TitleRuleClassifier, evaluate_cv,
                             make_cv, make_most_frequent)


@pytest.fixture(scope="module")
def train():
    return load_grade_train()


@pytest.fixture(scope="module")
def dummy_result(train):
    return evaluate_cv(make_most_frequent, train)


def _rule_predict(title, most_frequent="senior"):
    rule = TitleRuleClassifier().fit(None, [most_frequent, most_frequent, "junior"])
    return rule.predict(pd.DataFrame({"title": [title]}))[0]


def test_rule_single_grade():
    assert _rule_predict("Senior Python") == "senior"


def test_rule_no_word_gives_most_frequent():
    assert _rule_predict("Python", most_frequent="middle") == "middle"


def test_rule_several_grades_takes_senior():
    assert _rule_predict("Senior/Lead Java") == "lead"
    assert _rule_predict("Middle/Senior QA") == "senior"


def test_rule_russian_word():
    assert _rule_predict("Ведущий разработчик") == "lead"


def test_cv_folds_do_not_share_groups(train):
    folds = list(make_cv().split(train, train["grade"], groups=train["group"]))
    assert len(folds) == N_SPLITS
    for tr, va in folds:
        assert set(train["group"].iloc[tr]).isdisjoint(train["group"].iloc[va])


def test_evaluate_cv_has_5_folds(dummy_result):
    assert len(dummy_result["macro_f1"]) == 5


def test_confusion_sums_to_train_size(train, dummy_result):
    assert dummy_result["confusion"].shape == (len(CLASSES), len(CLASSES))
    assert dummy_result["confusion"].sum() == len(train) == 930


def test_metrics_in_unit_interval(train, dummy_result):
    rule_result = evaluate_cv(train_grade.make_title_rule, train)
    for res in (dummy_result, rule_result):
        for name in train_grade.METRICS:
            assert all(0 <= v <= 1 for v in res[name])


def test_features_built_inside_each_fold(train, monkeypatch):
    # считаем вызовы build_features: по одному на фолд = признаки обучаются внутри фолда
    calls = []
    real = train_grade.build_features
    monkeypatch.setattr(train_grade, "build_features", lambda mode: calls.append(mode) or real(mode))
    evaluate_cv(lambda: LogisticRegression(max_iter=200), train, mode="masked")
    assert calls == ["masked"] * 5


# --- 4.2: модели ---------------------------------------------------------------
def _small_model(name, mode):
    model = train_grade.MODEL_FACTORIES[name]()
    if name == "catboost":
        model.set_params(iterations=20)  # в тестах хватает 20 деревьев
    return Pipeline([("features", build_features(mode)), ("model", model)])


@pytest.mark.parametrize("name", ["logreg", "catboost"])
@pytest.mark.parametrize("mode", ["full", "masked"])
def test_models_fit_predict(train, name, mode):
    small = train.iloc[:200]
    pred = _small_model(name, mode).fit(small, small["grade"]).predict(small)
    assert set(np.asarray(pred).ravel()) <= set(CLASSES)


def test_saved_model_gives_same_predictions(train, tmp_path):
    small = train.iloc[:200]
    model = _small_model("logreg", "masked").fit(small, small["grade"])
    joblib.dump(model, tmp_path / "m.joblib")
    loaded = joblib.load(tmp_path / "m.joblib")
    assert (loaded.predict(small) == model.predict(small)).all()


def _fake_results(cat_full, log_full, cat_masked, log_masked):
    mk = lambda f1: {"macro_f1": f1, **{m: f1 for m in train_grade.METRICS + train_grade.CLASS_METRICS if m != "macro_f1"}}
    return {("catboost", "full"): mk(cat_full), ("logreg", "full"): mk(log_full),
            ("catboost", "masked"): mk(cat_masked), ("logreg", "masked"): mk(log_masked)}


def test_choose_best_rule():
    # full: CatBoost лучше в каждом фолде, mean(d)=0.07 > std(d)~0.01 -> catboost
    # masked: d = [+0.05, -0.05, +0.04, -0.04, 0.0], mean(d)~0 < std -> простая логрегрессия
    results = _fake_results([0.60, 0.62, 0.58, 0.61, 0.59], [0.53, 0.55, 0.51, 0.54, 0.52],
                            [0.45, 0.35, 0.44, 0.36, 0.40], [0.40, 0.40, 0.40, 0.40, 0.40])
    best, details = train_grade.choose_best(results)
    assert best == {"full": "catboost", "masked": "logreg"}
    assert details["full"]["mean_d"] > details["full"]["std_d"]
    assert details["masked"]["mean_d"] <= details["masked"]["std_d"]


def test_chosen_models_json_has_both_modes(tmp_path):
    results = _fake_results([0.6] * 5, [0.5] * 5, [0.4] * 5, [0.4] * 5)
    best, details = train_grade.choose_best(results)
    path = tmp_path / "chosen.json"
    train_grade.save_chosen_json(best, details, results, path)
    data = json.loads(path.read_text(encoding="utf-8"))
    assert set(data) == {"full", "masked"}
    assert "macro_f1" in data["full"] and "mean_d" in data["masked"]["selection"] and "reason" in data["masked"]["selection"]


def test_compute_metrics_perfect():
    y = ["junior", "middle", "senior", "lead"]
    m = train_grade.compute_metrics(y, y, [True, True, True, True])
    assert m["macro_f1"] == m["accuracy"] == m["macro_f1_no_grade_word"] == 1.0
    assert m["confusion"].trace() == 4


def test_tfidf_vocabulary_has_no_validation_only_tokens(train):
    # на одном фолде обучаем признаки как в evaluate_cv и смотрим словарь TF-IDF
    tr, va = next(make_cv().split(train, train["grade"], groups=train["group"]))
    tr_df, va_df = train.iloc[tr], train.iloc[va]
    ct = build_features("full").fit(tr_df, tr_df["grade"])
    title_pipe = ct.named_transformers_["title"]
    vec = title_pipe.named_steps["tfidf"]
    analyzer = vec.build_analyzer()
    prep = lambda df: title_pipe.named_steps["prepare"].transform(df["title"])  # как перед TF-IDF
    tr_tokens = {w for t in prep(tr_df) for w in analyzer(t)}
    only_val = {w for t in prep(va_df) for w in analyzer(t)} - tr_tokens
    assert only_val, "в валидации должны быть токены, которых нет в train-части"
    assert not (only_val & set(vec.vocabulary_))


def test_per_class_f1_present(dummy_result):
    for name in train_grade.CLASS_METRICS:
        assert len(dummy_result[name]) == 5
