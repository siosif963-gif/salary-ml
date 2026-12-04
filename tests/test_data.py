import pandas as pd
import pytest

from src.data import (RAW_PATH, build_grade_dataset, export_raw, get_repo_path, has_commit,
                      load_grade_test, load_grade_train, load_raw, load_split, make_split,
                      normalize_text)


def test_load_raw_rows_and_unique_key():
    df = load_raw()
    assert len(df) == 2794
    assert not df.duplicated(["source", "external_id"]).any()


def test_export_is_byte_identical(tmp_path):
    repo = get_repo_path()  # тот же путь, что и в CLI (учитывает JOBPULSE_REPO)
    if not (repo / ".git").exists() or not has_commit(repo):
        pytest.skip("нет клона JobPulse или закреплённого коммита")
    out = tmp_path / "v.csv"
    export_raw(repo, out)
    assert out.read_bytes() == RAW_PATH.read_bytes()


@pytest.fixture(scope="module")
def grade_df():
    return build_grade_dataset(load_raw())


def test_grade_classes(grade_df):
    assert set(grade_df["grade"]) == {"junior", "middle", "senior", "lead"}


def test_grade_no_missing(grade_df):
    assert grade_df["grade"].notna().all()
    assert grade_df["group"].notna().all()


def test_no_target_leak_columns(grade_df):
    assert "experience_level" not in grade_df.columns
    assert "experience_label" not in grade_df.columns


def test_normalize_text():
    assert normalize_text("  Senior  Python-Developer (Ёлка)! ") == "senior python developer елка"
    assert normalize_text("C++/C#, Go") == "c c go"
    assert normalize_text(None) == ""


# --- разбиение train/test: проверяем СОХРАНЁННЫЙ файл grade_split.csv ---
@pytest.fixture(scope="module")
def split_df():
    return load_split()


def _with_split(grade_df, split_df):
    return grade_df.merge(split_df, on=["source", "external_id"], validate="1:1")


def test_saved_split_matches_fresh_computation(grade_df, split_df):
    # смена версии sklearn не должна молча менять разбиение
    assert make_split(grade_df).equals(split_df)


def test_split_covers_all_rows_once(grade_df, split_df):
    assert len(split_df) == len(grade_df) == 1162
    assert not split_df.duplicated(["source", "external_id"]).any()
    assert set(split_df["split"]) == {"train", "test"}


def test_split_no_overlap_by_key_and_group(grade_df, split_df):
    d = _with_split(grade_df, split_df)
    train, test = d[d.split == "train"], d[d.split == "test"]
    keys = lambda x: set(zip(x.source, x.external_id))
    assert not keys(train) & keys(test)
    assert not set(train["group"]) & set(test["group"])


def test_split_test_share(split_df):
    assert 0.17 <= (split_df["split"] == "test").mean() <= 0.23


def test_split_stratified(grade_df, split_df):
    d = _with_split(grade_df, split_df)
    diff = (d["grade"].value_counts(normalize=True)
            - d[d.split == "test"]["grade"].value_counts(normalize=True)).abs()
    assert diff.max() <= 0.03


def test_load_train_has_no_test_rows():
    train, test = load_grade_train(), load_grade_test()
    assert len(train) + len(test) == 1162
    assert not set(zip(train.source, train.external_id)) & set(zip(test.source, test.external_id))
    assert not set(train["group"]) & set(test["group"])


def test_load_fails_if_split_out_of_sync(tmp_path, monkeypatch):
    import src.data as data
    broken = load_split().iloc[:-1]  # потеряли одну строку
    path = tmp_path / "s.csv"
    broken.to_csv(path, index=False)
    monkeypatch.setattr(data, "load_split", lambda p=path: pd.read_csv(p, dtype={"external_id": str}))
    with pytest.raises(ValueError, match="разошлись"):
        data.load_grade_train()
