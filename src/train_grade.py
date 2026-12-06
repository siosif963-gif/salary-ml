"""Обучение и кросс-валидация модели грейда (только train; test здесь не загружается).

Что внутри: константы, схема CV (make_cv), два baseline (самый частый класс и правило по словам
в названии), две модели (логрегрессия, CatBoost), compute_metrics и evaluate_cv.

Команды:
  python -m src.train_grade baselines
      CV только для двух baseline -> reports/cv_baselines.csv
  python -m src.train_grade all
      CV для baseline и двух моделей x режимы full/masked, затем:
        reports/cv_results.csv, reports/cv_results.md  - таблица среднее ± std по фолдам
        reports/chosen_models.json                     - выбранная модель каждого режима и её CV-метрики
        reports/07_cv_macro_f1.png                     - график macro-F1
        models/grade_full.joblib, models/grade_masked.joblib - выбранные модели, обученные на ВСЁМ train

Правило выбора модели внутри режима (choose_best): d = macro-F1(CatBoost) - macro-F1(логрегрессия)
по фолдам. Если mean(d) > std(d), берём CatBoost, иначе логрегрессию: разница меньше разброса
между фолдами - это шум, а более простую модель легче объяснить.
"""
import argparse
import json
import time
import warnings

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, ClassifierMixin
import joblib
import matplotlib
matplotlib.use("Agg")  # рисуем в файл, окно не нужно
import matplotlib.pyplot as plt
from catboost import CatBoostClassifier
from sklearn.exceptions import ConvergenceWarning
from sklearn.dummy import DummyClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, balanced_accuracy_score, confusion_matrix, f1_score
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.pipeline import Pipeline

from src.data import ROOT, load_grade_train
from src.features import build_features
from src.grade_words import find_grades

CLASSES = ["junior", "middle", "senior", "lead"]  # порядок строк/столбцов матриц ошибок
RANDOM_STATE = 42
N_SPLITS = 5
N_BOOT_DEFAULT = 1000  # повторов бутстрепа в evaluate.py
REPORTS_DIR = ROOT / "reports"
MODELS_DIR = ROOT / "models"
MODES = ("full", "masked")

METRICS = ["macro_f1", "balanced_acc", "accuracy", "macro_f1_no_grade_word"]
CLASS_METRICS = [f"f1_{c}" for c in CLASSES]  # F1 по каждому классу


def make_cv():
    """5 фолдов: классы делятся примерно поровну, а вакансии одной группы не разрываются.

    Группа = повторные публикации (одинаковые название + компания). Если одна копия попадёт
    в train, а вторая в валидацию, модель «узнает» её, и оценка станет завышенной.
    Поэтому при split() обязательно передаём groups=train["group"].
    """
    return StratifiedGroupKFold(n_splits=N_SPLITS, shuffle=True, random_state=RANDOM_STATE)


# --- Baseline 1: самый частый класс -------------------------------------------
def make_most_frequent():
    return DummyClassifier(strategy="most_frequent")


# --- Baseline 2: правило по словам в названии ---------------------------------
# Что делать, если в названии несколько разных грейдов («Middle/Senior»).
# Сравнили два правила по train (21 такое название из 930), точность:
#   «старший из найденных» (lead > senior > middle > junior): 10 из 21
#   «младший из найденных»:                                    10 из 21
# Ничья. Берём «старший»: вилка «Middle/Senior» в вакансии обычно означает, что ищут
# скорее сильного кандидата, и это правило проще объяснить. Различие на 21 примере
# в любом случае статистически не значимо.
_SENIORITY = {g: i for i, g in enumerate(CLASSES)}  # junior=0 ... lead=3


class TitleRuleClassifier(ClassifierMixin, BaseEstimator):
    """Грейд по словам в названии: слово нашлось -> этот грейд, иначе самый частый класс.

    Всегда смотрит на ИСХОДНОЕ название (колонка title), поэтому одинаково работает
    в обоих режимах: это верхняя оценка того, что даёт «просто прочитать слово».
    """

    def fit(self, X, y):
        y = pd.Series(np.asarray(y))
        self.classes_ = np.array(sorted(y.unique()))
        self.most_frequent_ = y.value_counts().idxmax()  # запоминаем только это
        return self

    def _predict_title(self, title):
        found = find_grades(title)
        if not found:
            return self.most_frequent_
        return max(found, key=_SENIORITY.get)  # один грейд -> он; несколько -> старший

    def predict(self, X):
        return np.array([self._predict_title(t) for t in X["title"]])


def make_title_rule():
    return TitleRuleClassifier()


# --- Кросс-валидация ----------------------------------------------------------
def compute_metrics(y_true, y_pred, no_grade_word_mask):
    """Все метрики грейда для одного набора предсказаний (фолд CV или test в задаче 5).

    no_grade_word_mask - булев массив: True там, где в исходном названии нет слова-грейда.
    Возвращает dict: macro_f1, balanced_acc, accuracy, macro_f1_no_grade_word, f1_<класс> и confusion
    (строки = истина, столбцы = прогноз, порядок CLASSES).
    """
    y_true, y_pred = np.asarray(y_true), np.asarray(y_pred)
    sub = np.asarray(no_grade_word_mask, dtype=bool)
    out = {
        "macro_f1": f1_score(y_true, y_pred, labels=CLASSES, average="macro", zero_division=0),
        "balanced_acc": balanced_accuracy_score(y_true, y_pred),
        "accuracy": accuracy_score(y_true, y_pred),
        # то же macro-F1, но только на названиях без слова-грейда: там «подсказки» нет
        "macro_f1_no_grade_word": f1_score(y_true[sub], y_pred[sub], labels=CLASSES, average="macro", zero_division=0),
    }
    per_class = f1_score(y_true, y_pred, labels=CLASSES, average=None, zero_division=0)
    for c, value in zip(CLASSES, per_class):
        out[f"f1_{c}"] = value
    out["confusion"] = confusion_matrix(y_true, y_pred, labels=CLASSES)
    return out


def evaluate_cv(model_factory, train, mode=None):
    """CV по фолдам. model_factory() каждый раз создаёт НОВУЮ модель.

    mode="full"/"masked": модель оборачивается в Pipeline(features -> model), и признаки
    (словарь TF-IDF, топ навыков, scaler) обучаются только на train-части фолда.
    mode=None (baseline): пайплайн не нужен, моделям достаточно колонки title.

    Возвращает dict: по каждой метрике список из 5 значений (по фолдам) и
    confusion - матрица ошибок, сложенная по фолдам (строки = истина, столбцы = прогноз).
    """
    y = train["grade"]
    no_grade_word = train["title"].map(lambda t: len(find_grades(t)) == 0).to_numpy()  # по исходному названию
    result = {name: [] for name in METRICS + CLASS_METRICS}
    confusion = np.zeros((len(CLASSES), len(CLASSES)), dtype=int)

    for tr_idx, va_idx in make_cv().split(train, y, groups=train["group"]):
        if mode is None:
            model = model_factory()
            X = train[["title"]]
        else:
            model = Pipeline([("features", build_features(mode)), ("model", model_factory())])
            X = train
        model.fit(X.iloc[tr_idx], y.iloc[tr_idx])
        fold = compute_metrics(y.iloc[va_idx], model.predict(X.iloc[va_idx]), no_grade_word[va_idx])
        for name in result:
            result[name].append(fold[name])
        confusion += fold["confusion"]

    result["confusion"] = confusion
    return result


def summarize(results):
    """results: {(модель, режим): результат evaluate_cv} -> таблица «среднее ± std по фолдам»."""
    rows = {}
    for (name, mode), res in results.items():
        rows[(name, mode or "-")] = {
            m: f"{np.mean(res[m]):.3f} ± {np.std(res[m]):.3f}" for m in METRICS + CLASS_METRICS}
    table = pd.DataFrame.from_dict(rows, orient="index")
    table.index.names = ["model", "mode"]
    return table


# --- Модели ---------------------------------------------------------------------
# Гиперпараметры фиксированные, без подбора: подбор на 930 строках по тем же фолдам дал бы
# оптимистичную оценку CV, а честный подбор (вложенная CV) - лишняя сложность для учебного проекта.
def make_logreg():
    # class_weight="balanced": редкие классы (junior, lead) весят больше, чтобы macro-F1 не страдал.
    # max_iter с запасом: на дефолтных 100 итерациях lbfgs не сходится (ConvergenceWarning).
    return LogisticRegression(class_weight="balanced", C=1.0, max_iter=2000, random_state=RANDOM_STATE)


def make_catboost():
    # thread_count фиксирован, чтобы результат не зависел от числа ядер
    return CatBoostClassifier(iterations=500, depth=6, learning_rate=0.05, auto_class_weights="Balanced",
                              random_seed=RANDOM_STATE, thread_count=4, allow_writing_files=False, verbose=0)


MODEL_FACTORIES = {"logreg": make_logreg, "catboost": make_catboost}


def run_all(train):
    """Два baseline + две модели x два режима. Возвращает (results, секунды на каждый вариант)."""
    results, seconds = {}, {}
    for key, res in run_baselines(train).items():
        results[key] = res
    jobs = [(name, mode) for name in MODEL_FACTORIES for mode in MODES]
    for name, mode in jobs:
        t0 = time.time()
        with warnings.catch_warnings():
            warnings.simplefilter("error", ConvergenceWarning)  # незамеченной сходимости быть не должно
            results[(name, mode)] = evaluate_cv(MODEL_FACTORIES[name], train, mode)
        seconds[(name, mode)] = time.time() - t0
        print(f"  {name} / {mode}: CV за {seconds[(name, mode)]:.1f} с", flush=True)
    return results, seconds


def choose_best(results):
    """Выбирает модель в каждом режиме. Возвращает (best, details): имя модели и обоснование.

    d = macro-F1(CatBoost) - macro-F1(логрегрессия) по фолдах (фолды у моделей одинаковые).
    mean(d) > std(d): CatBoost выигрывает заметно -> берём его.
    Иначе разница меньше разброса между фолдами - это шум; берём более простую логрегрессию,
    её легче объяснить.
    """
    best, details = {}, {}
    for mode in MODES:
        d = np.array(results[("catboost", mode)]["macro_f1"]) - np.array(results[("logreg", mode)]["macro_f1"])
        mean_d, std_d = float(d.mean()), float(d.std())
        if mean_d > std_d:
            best[mode], reason = "catboost", "mean(d) > std(d): CatBoost лучше сверх разброса между фолдами"
        else:
            best[mode], reason = "logreg", "mean(d) <= std(d): разница в пределах шума, берём более простую модель"
        details[mode] = {"mean_d": mean_d, "std_d": std_d, "reason": reason}
    return best, details


def fit_and_save(best, train):
    """Обучает выбранную модель на ВСЁМ train и сохраняет в models/ (папка в .gitignore)."""
    MODELS_DIR.mkdir(exist_ok=True)
    for mode, name in best.items():
        model = Pipeline([("features", build_features(mode)), ("model", MODEL_FACTORIES[name]())])
        model.fit(train, train["grade"])
        joblib.dump(model, MODELS_DIR / f"grade_{mode}.joblib")


def save_chosen_json(best, details, results, path):
    chosen = {mode: {"model": name, "selection": details[mode],
                     **{m: {"mean": float(np.mean(results[(name, mode)][m])),
                            "std": float(np.std(results[(name, mode)][m]))} for m in METRICS + CLASS_METRICS}}
              for mode, name in best.items()}
    path.write_text(json.dumps(chosen, ensure_ascii=False, indent=2), encoding="utf-8")


def to_markdown(table):
    """Markdown-таблица без доп. зависимости (pandas.to_markdown требует tabulate)."""
    flat = table.reset_index()
    lines = ["| " + " | ".join(flat.columns) + " |", "|" + "---|" * len(flat.columns)]
    lines += ["| " + " | ".join(str(v) for v in row) + " |" for row in flat.to_numpy()]
    return "\n".join(lines) + "\n"


def plot_cv(results, path, n_no_word=None, n_total=None):
    """Два подграфика: macro-F1 по всем названиям и macro-F1 только на названиях без слова-грейда.
    Baseline серые, модели синие; над столбцами подписаны значения."""
    labels = [f"{n}\n{m or ''}".strip() for n, m in results]
    colors = ["#9a9a9a" if m is None else "#4c78a8" for _, m in results]
    right = "Названия без слова-грейда"
    if n_no_word:
        right += f" ({n_no_word} из {n_total})"
    fig, axes = plt.subplots(1, 2, figsize=(13, 5.5), sharey=True)
    for ax, metric, title in [(axes[0], "macro_f1", "Все названия"), (axes[1], "macro_f1_no_grade_word", right)]:
        means = [np.mean(r[metric]) for r in results.values()]
        stds = [np.std(r[metric]) for r in results.values()]
        ax.bar(range(len(means)), means, yerr=stds, capsize=4, color=colors)
        for x, (mean, std) in enumerate(zip(means, stds)):
            ax.text(x, mean + std + 0.015, f"{mean:.2f}", ha="center", fontsize=9)
        ax.set_xticks(range(len(means)))
        ax.set_xticklabels(labels, fontsize=8)
        ax.set_title(title)
        ax.set_ylim(0, 0.85)
        ax.grid(axis="y", alpha=0.3)
    axes[0].set_ylabel("macro-F1 (среднее ± std по 5 фолдам)")
    fig.suptitle("Модель грейда: кросс-валидация на train (серый - baseline)")
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)


# --- CLI ----------------------------------------------------------------------
def run_baselines(train):
    return {
        ("most_frequent", None): evaluate_cv(make_most_frequent, train),
        ("title_rule", None): evaluate_cv(make_title_rule, train),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=["baselines", "all"])
    args = parser.parse_args()

    start = time.time()
    train = load_grade_train()
    REPORTS_DIR.mkdir(exist_ok=True)
    if args.command == "baselines":
        results = run_baselines(train)
    else:
        results, _ = run_all(train)
    table = summarize(results)
    print(table.to_string())
    for key, res in results.items():
        print(f"\nМатрица ошибок {key[0]} {key[1] or ''} (строки = истина, столбцы = прогноз; {CLASSES}):")
        print(res["confusion"])

    if args.command == "baselines":
        table.to_csv(REPORTS_DIR / "cv_baselines.csv")
    else:
        table.to_csv(REPORTS_DIR / "cv_results.csv")
        (REPORTS_DIR / "cv_results.md").write_text(to_markdown(table), encoding="utf-8")
        best, details = choose_best(results)
        print("\nЛучшие модели:", best)
        print("Выбор (d = CatBoost - логрегрессия):", {m: (round(v["mean_d"], 3), round(v["std_d"], 3)) for m, v in details.items()})
        fit_and_save(best, train)
        save_chosen_json(best, details, results, REPORTS_DIR / "chosen_models.json")
        n_no_word = int(train["title"].map(lambda t: len(find_grades(t)) == 0).sum())
        plot_cv(results, REPORTS_DIR / "07_cv_macro_f1.png", n_no_word, len(train))
    print(f"\nВремя: {time.time() - start:.1f} с")


if __name__ == "__main__":
    main()
