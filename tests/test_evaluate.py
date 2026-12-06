"""Тесты evaluate: на синтетике; реальный test грузит только один smoke-тест."""
import numpy as np
import pandas as pd
import pytest

from src import evaluate as ev
from src.train_grade import CLASSES, MODELS_DIR


def _synthetic(n_groups=40, seed=0):
    rng = np.random.default_rng(seed)
    rows = []
    for g in range(n_groups):
        label = CLASSES[rng.integers(4)]
        for k in range(rng.integers(1, 4)):  # 1-3 копии группы
            rows.append({"source": "s", "external_id": f"{g}_{k}", "group": f"g{g}", "grade": label})
    df = pd.DataFrame(rows)
    # предсказания верны в ~70% случаев
    pred = np.where(rng.random(len(df)) < 0.7, df["grade"], rng.choice(CLASSES, len(df)))
    return df, pred


def test_bootstrap_contains_point_estimate_and_is_deterministic():
    df, pred = _synthetic()
    mask = np.ones(len(df), dtype=bool)
    ci = ev.bootstrap_ci(df["grade"], {"m": pred}, df["group"], mask, n_boot=200, seed=42)
    point = ev._macro_f1_fast(*(np.array([CLASSES.index(c) for c in x]) for x in (df["grade"], pred)))
    low, high = ci["m"]["all"]
    assert low <= point <= high
    again = ev.bootstrap_ci(df["grade"], {"m": pred}, df["group"], mask, n_boot=200, seed=42)
    assert ci == again


def test_one_row_per_group_unique():
    df, _ = _synthetic()
    idx = ev.one_row_per_group(df)
    assert df.iloc[idx]["group"].is_unique
    assert len(idx) == df["group"].nunique()


def test_evaluate_fails_without_models(tmp_path):
    df, _ = _synthetic()
    with pytest.raises(FileNotFoundError, match="src.train_grade all"):
        ev.evaluate(df, df, models_dir=tmp_path)


@pytest.mark.skipif(not (MODELS_DIR / "grade_full.joblib").exists(), reason="нет models/")
def test_smoke_on_real_test():
    from src.data import load_grade_test, load_grade_train
    result, table = ev.evaluate(load_grade_train(), load_grade_test(), n_boot=20)
    assert set(result["variants"]) == set(ev.VARIANTS)
    assert len(table) == result["n_test"]["total"]
    assert set(table["pred_full"]) <= set(CLASSES)


# --- 5.2: интерпретация --------------------------------------------------------
@pytest.fixture(scope="module")
def tiny_models():
    """Две маленькие модели (masked-логрегрессия и full-CatBoost) на 300 строках train."""
    from catboost import CatBoostClassifier
    from sklearn.linear_model import LogisticRegression
    from sklearn.pipeline import Pipeline
    from src.data import load_grade_train
    from src.features import build_features
    train = load_grade_train().iloc[:300]
    lr = Pipeline([("features", build_features("masked")), ("model", LogisticRegression(max_iter=500))])
    cb = Pipeline([("features", build_features("full")), ("model", CatBoostClassifier(
        iterations=10, depth=3, random_seed=42, allow_writing_files=False, verbose=0, thread_count=2))])
    return train, lr.fit(train, train["grade"]), cb.fit(train, train["grade"])


def test_interpret_helpers_on_tiny_models(tiny_models):
    train, lr, cb = tiny_models
    top = ev.logreg_top_features(lr, train, top_n=3, min_groups=5)
    assert len(top) == 12 and set(top["class"]) == set(CLASSES)
    assert (top["n_groups"] >= 5).all()
    imp, shap = ev.catboost_importance(cb, train, top_n=5)
    assert len(imp) == 5
    assert shap is None or len(shap) == 10


def test_label_unlabeled_only_empty_grades(tiny_models):
    from src.data import load_raw
    _, lr, _ = tiny_models
    raw = load_raw().iloc[:200]
    labeled, un = ev.label_unlabeled(raw, lr)
    assert len(labeled) == raw["experience_level"].isna().sum()
    assert set(labeled["pred"]) <= set(CLASSES)
    assert un["experience_level"].isna().all()
    check = ev.sanity_check(labeled)
    assert check["agree"] <= check["n_single_grade"]


def test_error_analysis_markdown():
    rng = np.random.default_rng(1)
    n = 60
    pred = pd.DataFrame({"source": "s", "external_id": [str(i) for i in range(n)], "title": "T",
                         "true": rng.choice(CLASSES, n), "no_grade_word": rng.random(n) < 0.5})
    for mode in ("full", "masked"):
        pred[f"pred_{mode}"] = rng.choice(CLASSES, n)
        p = rng.dirichlet(np.ones(4), n)
        for k, c in enumerate(CLASSES):
            pred[f"proba_{mode}_{c}"] = p[:, k]
    raw = pd.DataFrame({"source": "s", "external_id": [str(i) for i in range(n)], "skills": "Python"})
    md = ev.error_analysis(pred, raw, why_text="проверка")
    assert "full" in md and "masked" in md and "→" in md and "проверка" in md


def test_paired_diff_identical_predictions_is_zero():
    df, pred = _synthetic()
    mask = np.ones(len(df), dtype=bool)
    scores = ev.bootstrap_scores(df["grade"], {"a": pred, "b": pred}, df["group"], mask, n_boot=100)
    d = ev.paired_diff(scores, "a", "b")
    assert d["ci95"] == [0.0, 0.0] and d["share_le_0"] == 1.0


def test_paired_diff_detects_better_model():
    df, pred = _synthetic()
    bad = np.array(["senior"] * len(df))
    scores = ev.bootstrap_scores(df["grade"], {"good": df["grade"].to_numpy(), "bad": bad}, df["group"],
                                 np.ones(len(df), dtype=bool), n_boot=100)
    d = ev.paired_diff(scores, "good", "bad")
    assert d["ci95"][0] > 0 and d["share_le_0"] == 0.0


def test_why_text_numbers_come_from_data():
    rng = np.random.default_rng(3)
    n = 80
    pred = pd.DataFrame({"true": rng.choice(CLASSES, n), "no_grade_word": rng.random(n) < 0.5})
    for mode in ("full", "masked"):
        pred[f"pred_{mode}"] = rng.choice(CLASSES, n)
    top = pd.DataFrame({"class": "lead", "rank": [1, 2], "label": ["навык: управление людьми", "слово: группы"]})
    text = ev.make_why_text(pred, top)
    n_wrong = int((pred["pred_full"] != pred["true"]).sum())
    assert f"из {n_wrong} ошибок" in text and "управление людьми" in text


def test_feature_group_counts_ignores_copies_of_one_group():
    from scipy import sparse
    # признак 0: 14 копий группы "a" + одна строка в "b" и одна в "c" -> строк 16, групп 3
    groups = ["a"] * 14 + ["b", "c", "d"]
    X = sparse.csr_matrix(np.array([[1]] * 16 + [[0]]))
    n_groups = ev.feature_group_counts(X, groups)
    assert n_groups[0] == 3 and (X != 0).sum() == 16
    assert not (n_groups >= ev.MIN_FEATURE_GROUPS).any()  # в топ не попадёт


def test_blue_collar_mask():
    m = ev.blue_collar_mask(["Слесарь-ремонтник", "Руководитель проекта", "Python разработчик"])
    assert m.tolist() == [True, False, False]
