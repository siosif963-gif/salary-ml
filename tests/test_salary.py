import numpy as np
import pandas as pd
import pytest

from src.data import load_raw
from src.salary import (GradeMedianRegressor, build_salary_dataset, corrected_paired_ttest, evaluate_salary_cv,
                        make_salary_cv, paired_vs_baseline)


def make_raw(rows):
    base = {"source": "s", "external_id": "1", "title": "Dev", "company": "A", "skills": "",
            "cities": "", "is_remote": False, "employment": "", "last_seen": "2026-11-30", "published_at": "2026-11-01T00:00:00Z",
            "currency": "RUR", "salary_min": None, "salary_max": None, "experience_level": None}
    return pd.DataFrame([{**base, **r} for r in rows])


@pytest.fixture(scope="module")
def real():
    return build_salary_dataset(load_raw())


def test_real_dataset(real):
    assert len(real) > 200
    assert real["salary"].notna().all()
    assert real["group"].is_unique
    assert set(real["grade"]) <= {"junior", "middle", "senior", "lead", "unknown"}


def test_only_rur_and_grade_mapping():
    raw = make_raw([
        {"external_id": "1", "title": "A", "salary_min": 100000, "experience_level": "intern"},
        {"external_id": "2", "title": "B", "salary_min": 100000},
        {"external_id": "3", "title": "C", "salary_min": 100000, "currency": "USD"},
        {"external_id": "4", "title": "D"},  # без зарплаты
    ])
    df = build_salary_dataset(raw).set_index("external_id")
    assert list(df.index) == ["1", "2"]
    assert df.loc["1", "grade"] == "junior"
    assert df.loc["2", "grade"] == "unknown"


def test_salary_midpoint_or_single_bound():
    raw = make_raw([
        {"external_id": "1", "title": "A", "salary_min": 100000, "salary_max": 200000},
        {"external_id": "2", "title": "B", "salary_min": 80000},
        {"external_id": "3", "title": "C", "salary_max": 90000},
    ])
    df = build_salary_dataset(raw).set_index("external_id")
    assert df.loc["1", "salary"] == 150000
    assert df.loc["2", "salary"] == 80000
    assert df.loc["3", "salary"] == 90000


def test_outlier_removed_and_newest_in_group_kept():
    raw = make_raw([
        {"external_id": "1", "title": "A", "salary_min": 1000},  # выброс
        {"external_id": "2", "title": "B", "salary_min": 100000, "last_seen": "2026-10-01"},
        {"external_id": "3", "title": "b!", "salary_min": 120000, "last_seen": "2026-11-01"},
    ])
    df = build_salary_dataset(raw)
    assert list(df["external_id"]) == ["3"]


def test_cv_splits(real):
    splits = list(make_salary_cv(real))
    assert len(splits) == 50
    for _, _, tr, va in splits:
        assert not set(real["group"].iloc[tr]) & set(real["group"].iloc[va])
    again = list(make_salary_cv(real))
    assert all(np.array_equal(a[3], b[3]) for a, b in zip(splits, again))
    # разные повторы дают разные разбиения
    assert not np.array_equal(splits[0][3], splits[5][3])


def test_baseline_median():
    X = pd.DataFrame({"grade": ["junior", "junior", "junior", "senior", "senior"]})
    y = np.array([10, 20, 30, 100, 200.0])
    m = GradeMedianRegressor().fit(X, y)
    pred = m.predict(pd.DataFrame({"grade": ["junior", "senior", "lead"]}))
    assert list(pred) == [20, 150, 30]  # lead не виден -> общая медиана 30


def test_paired_vs_baseline():
    base = pd.DataFrame({"mae": [10.0, 10.0, 10.0, 10.0]})
    model = pd.DataFrame({"mae": [8.0, 9.0, 12.0, 10.0]})
    res = paired_vs_baseline(model, base)
    assert res["mean_d"] == pytest.approx(-0.25)
    assert res["std_d"] == pytest.approx(np.std([-2, -1, 2, 0], ddof=1))
    assert res["share_worse"] == 0.25  # d>0 только в одном из четырёх


def test_evaluate_runs(real):
    scores = evaluate_salary_cv(GradeMedianRegressor, real, n_repeats=2)
    assert len(scores) == 10
    assert (scores["mae"] > 0).all()


def test_models_fit_and_predict_positive(real):
    from src.salary import make_catboost, make_ridge
    small = real.iloc[:80]
    for factory in (make_ridge, make_catboost):
        m = factory().fit(small, small["salary"].values)
        pred = m.predict(small)
        assert pred.shape == (80,) and (pred > 0).all()


def test_no_salary_leak_in_features(real):
    from src.salary import build_salary_features
    ct = build_salary_features().fit(real)
    names = list(ct.get_feature_names_out())
    assert not [n for n in names if "salary" in n or "currency" in n]
    # и входные колонки трансформера: только разрешённые
    used = {c for name, _, cols in ct.transformers_ if name != "remainder"
            for c in ([cols] if isinstance(cols, str) else cols)}
    assert used == {"title", "skills", "cities", "is_remote", "grade"}


def test_run_all_writes_files(tmp_path):
    from src.salary import run_all
    run_all(n_repeats=1, reports_dir=tmp_path, verbose=False)
    for f in ("salary_cv.csv", "salary_cv_summary.md", "salary_paired.json", "12_salary_cv.png"):
        assert (tmp_path / f).exists()
    assert len(pd.read_csv(tmp_path / "salary_cv.csv")) == 40  # 4 модели x 5 фолдов x 2 схемы


def test_same_last_seen_uses_published_at():
    raw = make_raw([
        {"external_id": "1", "title": "A", "salary_min": 100000, "published_at": "2026-11-01T10:00:00Z"},
        {"external_id": "2", "title": "A", "salary_min": 200000, "published_at": "2026-11-20T10:00:00Z"},
    ])
    df = build_salary_dataset(raw)
    assert list(df["external_id"]) == ["2"]  # одинаковая last_seen, позже опубликована вторая


def test_corrected_ttest():
    zero = corrected_paired_ttest(np.zeros(50), 214, 53)
    assert zero == {"t": 0.0, "p": 1.0}
    d = np.array([-1.0, -2.0, -3.0, -1.5] * 12 + [-2.0, -1.0])
    res = corrected_paired_ttest(d, 214, 53)
    assert res["t"] < 0 and 0 < res["p"] < 1
    # поправка делает вывод осторожнее обычного t-теста
    from scipy import stats
    assert res["p"] > stats.ttest_1samp(d, 0).pvalue


def test_no_title_ablation_has_no_title_features(real):
    from src.salary import build_salary_features
    names = build_salary_features(use_title=False).fit(real).get_feature_names_out()
    assert not [n for n in names if n.startswith("title__")]


def test_company_cv_has_no_shared_companies(real):
    splits = list(make_salary_cv(real, group_col="company_group"))
    assert len(splits) == 50
    for _, _, tr, va in splits:
        assert not set(real["company_group"].iloc[tr]) & set(real["company_group"].iloc[va])
