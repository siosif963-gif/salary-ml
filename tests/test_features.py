import re
from collections import Counter

import numpy as np

import pytest
from sklearn.model_selection import GroupShuffleSplit

from src.data import load_grade_train
from src.features import (FEATURE_COLUMNS, TOKEN_PATTERN, build_features, get_feature_names,
                          make_title_pipeline, prepare_title, prepare_titles)
from src.grade_words import MASK_ONLY_STEMS, find_grades, mask_grade_words
from tests.grade_detector import DETECTOR

# Законные слова с подстрокой из детектора, не связанные со старшинством: лидогенерация /
# лидогенератор (продажи). Исключение «international» из плана не понадобилось: в детекторе нет «intern».
ALLOWED = ("лидоген",)


@pytest.fixture(scope="module")
def train():
    return load_grade_train()  # только train, test не загружаем


@pytest.fixture(scope="module")
def inner_split(train):
    """Делит train на две части по группам (для проверки fit на одной, transform на другой)."""
    idx_a, idx_b = next(GroupShuffleSplit(test_size=0.25, random_state=42).split(train, groups=train["group"]))
    return train.iloc[idx_a]["title"], train.iloc[idx_b]["title"]


def test_prepare_title_modes_equal_without_grade_words(train):
    same = 0
    for t in train["title"]:
        words = re.findall(r"[^\W_]+", prepare_title(t, "full"))
        if find_grades(t) or any(w.startswith(MASK_ONLY_STEMS) for w in words):
            continue
        assert prepare_title(t, "full") == prepare_title(t, "masked"), t
        same += 1
    assert same > 300  # проверка не пустая


def test_prepare_title_examples():
    assert prepare_title("Cтарший Python-разработчик", "full") == "старший python-разработчик"
    assert prepare_title("Cтарший Python-разработчик", "masked") == "python-разработчик"
    with pytest.raises(ValueError):
        prepare_title("x", "other")


def test_token_pattern_keeps_tech_names():
    tokens = re.findall(TOKEN_PATTERN, "c++ c# .net node.js 1с go asp.net python.")
    assert tokens == ["c++", "c#", ".net", "node.js", "1с", "go", "asp.net", "python"]
    assert re.findall(TOKEN_PATTERN, "middle+ qa") == ["middle", "qa"]


@pytest.mark.parametrize("mode", ["full", "masked"])
def test_fit_on_one_part_transform_other(inner_split, mode):
    part_a, part_b = inner_split
    pipe = make_title_pipeline(mode).fit(part_a)
    xa, xb = pipe.transform(part_a), pipe.transform(part_b)
    assert xa.shape[1] == xb.shape[1] == len(pipe.named_steps["tfidf"].vocabulary_) > 0
    assert xb.shape[0] == len(part_b)


def _vocab(train, mode):
    return make_title_pipeline(mode).fit(train["title"]).named_steps["tfidf"].vocabulary_


def test_masked_vocabulary_has_no_grade_substrings(train):
    bad = [tok for tok in _vocab(train, "masked")
           if any(d in w for w in tok.split() for d in DETECTOR)
           and not any(w.startswith(ALLOWED) for w in tok.split())]
    assert not bad, bad[:10]


def test_full_vocabulary_has_grade_words(train):
    vocab = _vocab(train, "full")
    assert "senior" in vocab and "lead" in vocab


# --- общий ColumnTransformer ---
@pytest.fixture(scope="module")
def inner_frames(train):
    idx_a, idx_b = next(GroupShuffleSplit(test_size=0.25, random_state=42).split(train, groups=train["group"]))
    return train.iloc[idx_a], train.iloc[idx_b]


@pytest.mark.parametrize("mode", ["full", "masked"])
def test_build_features_fit_one_part_transform_other(inner_frames, mode):
    part_a, part_b = inner_frames
    ct = build_features(mode).fit(part_a[FEATURE_COLUMNS])
    xa, xb = ct.transform(part_a[FEATURE_COLUMNS]), ct.transform(part_b[FEATURE_COLUMNS])
    assert xa.shape[1] == xb.shape[1] == len(get_feature_names(ct))
    assert not np.isnan(xa.toarray()).any() and not np.isnan(xb.toarray()).any()


def test_unknown_skill_city_employment_do_not_break(inner_frames):
    part_a, _ = inner_frames
    ct = build_features("masked").fit(part_a[FEATURE_COLUMNS])
    new = part_a[FEATURE_COLUMNS].head(2).copy()
    new["skills"] = "НеизвестныйНавык123; sql"
    new["cities"] = "Атлантида"
    new["employment"] = "contract"
    x = ct.transform(new)
    names = get_feature_names(ct)
    assert x[:, names.index("cities__другой город")].toarray().sum() == 2


def test_feature_columns_exclude_target_and_leaky():
    for bad in ["experience_level", "experience_label", "company", "group", "published_at", "last_seen"]:
        assert bad not in FEATURE_COLUMNS


def test_masked_feature_names_have_no_grade_substrings(train):
    ct = build_features("masked").fit(train[FEATURE_COLUMNS])
    title_names = [n[len("title__"):] for n in get_feature_names(ct) if n.startswith("title__")]
    bad = [n for n in title_names if any(d in w for w in n.split() for d in DETECTOR)
           and not any(w.startswith(ALLOWED) for w in n.split())]
    assert title_names and not bad, bad[:10]


def test_build_features_deterministic(train):
    x1 = build_features("full").fit_transform(train[FEATURE_COLUMNS])
    x2 = build_features("full").fit_transform(train[FEATURE_COLUMNS])
    assert (x1 != x2).nnz == 0


def test_sparse_output_accepted_by_models(train):
    from catboost import CatBoostClassifier
    from sklearn.linear_model import LogisticRegression
    x = build_features("masked").fit_transform(train[FEATURE_COLUMNS])
    assert x.format == "csr"
    LogisticRegression(max_iter=300).fit(x, train["grade"])
    CatBoostClassifier(iterations=5, verbose=0, random_state=42, allow_writing_files=False).fit(x[:200], train["grade"][:200])


def test_title_words_do_not_leak_grade_word(train):
    from src.features import NumericFeatures
    df = train.head(1).assign(title="Системный аналитик (Junior/Junior+)")
    assert NumericFeatures("masked").transform(df)[0, 1] == 2
    assert NumericFeatures("full").transform(df)[0, 1] == 4


def test_masked_length_equals_full_minus_removed_tokens(train):
    from src.features import NumericFeatures
    # сам признак title_words (до масштабирования), а не свой подсчёт
    feature_masked = NumericFeatures("masked").transform(train)[:, 1]
    feature_full = NumericFeatures("full").transform(train)[:, 1]
    changed = 0
    for t, n_masked, n_full in zip(train["title"], feature_masked, feature_full):
        full = Counter(re.findall(TOKEN_PATTERN, prepare_title(t, "full")))
        masked = Counter(re.findall(TOKEN_PATTERN, prepare_title(t, "masked")))
        assert not (masked - full), t                  # masked не добавляет новых токенов
        removed = full - masked                        # а только убирает
        assert n_full == sum(full.values())
        assert n_masked == n_full - sum(removed.values()), t
        changed += bool(removed)
    assert changed > 100


def test_masked_vocabulary_has_no_of_from_head_of(train):
    vocab = make_title_pipeline("masked").fit(train["title"]).named_steps["tfidf"].vocabulary_
    assert not [tok for tok in vocab if "of" in tok.split()]


def test_mask_cleans_leftover_punctuation():
    assert mask_grade_words("Системный аналитик (Junior/Junior+)") == "Системный аналитик"
    assert mask_grade_words("Python (Senior / Lead) Developer") == "Python Developer"
    assert mask_grade_words("Developer (Python / Senior)") == "Developer (Python)"
    assert mask_grade_words("Senior, Lead, QA") == "QA"
    assert "(" not in prepare_title("Аналитик ( / Senior)", "masked")


def test_cyrillic_s_in_cpp():
    assert prepare_title("Программист С++", "full") == "программист c++"
    assert prepare_title("Разработчик С#", "masked") == "разработчик c#"
    assert re.findall(TOKEN_PATTERN, prepare_title("Программист С++", "masked")) == ["программист", "c++"]


def test_all_feature_names_have_known_prefixes(train):
    ct = build_features("masked").fit(train)   # весь DataFrame, со всеми колонками
    prefixes = {n.split("__")[0] for n in get_feature_names(ct)}
    assert prefixes == {"title", "skills", "cities", "remote", "employment", "numeric"}
    assert "experience_level" not in " ".join(get_feature_names(ct))
