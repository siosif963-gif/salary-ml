"""Дополнительный эксперимент: регрессия зарплаты на малых данных (~270 рублёвых вакансий).

Данные, схема CV, baseline, признаки, модели Ridge и CatBoost, парное сравнение с baseline.
Отдельного test нет: данных мало, поэтому только повторная групповая кросс-валидация.
Финальную модель не сохраняем: это эксперимент.

Команды:
  python -m src.salary baseline
      только печатает число строк на каждом шаге и CV baseline (файлов не пишет)
  python -m src.salary all
      baseline + Ridge + CatBoost (+ CatBoost без названия) на одних и тех же 50 разбиениях ->
      reports/salary_cv.csv, salary_cv_summary.md, salary_paired.json, 12_salary_cv.png
"""
import argparse
import json
import time

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")  # рисуем в файл, окно не нужно
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from catboost import CatBoostRegressor
from sklearn.compose import ColumnTransformer, TransformedTargetRegressor
from sklearn.linear_model import Ridge
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, OneHotEncoder
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import StratifiedGroupKFold

from src.data import ROOT, load_raw, make_group, normalize_text
from src.features import TopMultiHot, bool_to_int, make_title_pipeline

RANDOM_STATE = 42
N_SPLITS = 5
N_REPEATS = 10
REPORTS_DIR = ROOT / "reports"
# Допустимая зарплата (точка) в рублях. На фактических данных точки лежат в 25 000 - 500 000,
# так что порог ничего не убирает: он только страхует от опечаток вроде 1000 или 10 000 000.
SALARY_MIN_OK = 15_000
SALARY_MAX_OK = 1_000_000


def build_salary_dataset(raw, verbose=False):
    """Датасет зарплат: одна строка на группу, колонки salary (цель) и grade (признак).

    Грейд здесь ПРИЗНАК, не цель, поэтому утечки нет: вакансия с зарплатой и грейдом - обычный вход модели.
    """
    log = print if verbose else (lambda *a: None)
    # только рубли и хотя бы одна граница вилки
    df = raw[(raw["currency"] == "RUR") & (raw["salary_min"].notna() | raw["salary_max"].notna())].copy()
    log(f"RUR с зарплатой: {len(df)}")

    # Середина вилки; если граница одна, mean(axis=1) пропускает NaN и вернёт её саму.
    # «Одна граница» - грубая точка, но выбрасывать её на таких малых данных дорого.
    df["salary"] = df[["salary_min", "salary_max"]].mean(axis=1)

    # выбросы: правило по точке зарплаты (см. комментарий у констант)
    df = df[df["salary"].between(SALARY_MIN_OK, SALARY_MAX_OK)]
    log(f"после выбросов [{SALARY_MIN_OK}, {SALARY_MAX_OK}]: {len(df)}")

    # повторы: одна строка на группу, самая свежая. last_seen - дата снимка, у нескольких копий
    # она часто одинаковая, поэтому дальше смотрим на published_at (дата публикации, ISO-строка
    # сортируется как дата), и только потом на ключ - для детерминизма.
    df["group"] = make_group(df)
    # компания (нормализованная): группа для CV «новые работодатели»
    df["company_group"] = df["company"].map(normalize_text)
    df = df.sort_values(["last_seen", "published_at", "source", "external_id"],
                        ascending=[False, False, True, True])
    df = df.drop_duplicates("group", keep="first")
    log(f"после склейки групп: {len(df)}")

    # intern -> junior, как в задаче грейда; пустой грейд -> "unknown" (отдельное значение признака)
    df["grade"] = df["experience_level"].replace({"intern": "junior"}).fillna("unknown")
    cols = ["source", "external_id", "title", "company", "skills", "cities", "is_remote",
            "employment", "last_seen", "group", "company_group", "grade", "salary"]
    return df[cols].sort_values(["source", "external_id"]).reset_index(drop=True)


def make_salary_cv(df, n_repeats=N_REPEATS, group_col="group"):
    """Генератор разбиений (repeat, fold, train_idx, val_idx): 5 фолдов x n_repeats повторов.

    На ~270 строках одна CV шумная (зависит от того, как легли фолды), повторы с разными
    seed (42 + r) усредняют этот шум. Стратификация по grade, группы не разрываются.

    group_col="group" (по умолчанию): основная CV, копии одной вакансии (название + компания)
    не попадают в обе части. group_col="company_group": ни одна вакансия той же компании не
    попадает в обе части - проверка переноса на новых работодателей (строже основной).
    """
    for r in range(n_repeats):
        cv = StratifiedGroupKFold(n_splits=N_SPLITS, shuffle=True, random_state=RANDOM_STATE + r)
        for fold, (tr, va) in enumerate(cv.split(df, df["grade"], df[group_col])):
            yield r, fold, tr, va


class GradeMedianRegressor:
    """Baseline: предсказывает медианную зарплату грейда (для невиданного грейда - общую медиану)."""

    def fit(self, X, y):
        self.overall_ = float(np.median(y))
        self.medians_ = pd.Series(np.asarray(y), index=X["grade"].values).groupby(level=0).median().to_dict()
        return self

    def predict(self, X):
        return np.array([self.medians_.get(g, self.overall_) for g in X["grade"]])


def evaluate_salary_cv(model_factory, df, n_repeats=N_REPEATS, group_col="group"):
    """Обучает новую модель на каждом разбиении и считает MAE (главная, ₽), RMSE, R² на валидации.

    Возвращает DataFrame: repeat, fold, mae, rmse, r2. Порядок разбиений один и тот же для всех
    моделей, поэтому таблицы разных моделей можно сравнивать построчно (парно).
    model_factory() возвращает свежую модель с fit(df_train, y_train) и predict(df_val).
    """
    rows = []
    for r, fold, tr, va in make_salary_cv(df, n_repeats, group_col):
        model = model_factory()
        model.fit(df.iloc[tr], df["salary"].iloc[tr].values)
        pred = model.predict(df.iloc[va])
        y = df["salary"].iloc[va].values
        rows.append({
            "repeat": r, "fold": fold,
            "mae": mean_absolute_error(y, pred),
            "rmse": float(np.sqrt(mean_squared_error(y, pred))),
            "r2": r2_score(y, pred),
        })
    return pd.DataFrame(rows)


def paired_vs_baseline(model_scores, baseline_scores):
    """Парное сравнение MAE: d = MAE(модель) - MAE(baseline) на каждом разбиении.

    Парно, потому что обе модели считались на одних и тех же разбиениях: сложность разбиения
    (удачные и неудачные фолды) попадает в обе цифры и в разности сокращается. Сравнение
    «среднее ± std» двух моделей этого не учитывает и выглядит шумнее.
    d < 0 - модель лучше baseline. Возвращает среднее d, std d и долю разбиений с d > 0 (модель хуже).
    """
    d = model_scores["mae"].values - baseline_scores["mae"].values
    return {"mean_d": float(d.mean()), "std_d": float(d.std(ddof=1)), "share_worse": float((d > 0).mean())}


def build_salary_features(use_title=True):
    """ColumnTransformer признаков зарплаты. Обучается внутри каждого разбиения (в Pipeline).

    Название берём как есть (режим full): слова-грейды тут не подсказка, а законная часть входа,
    грейд и так является признаком. Навыков берём 20 (для грейда было 50): строк всего ~270,
    лишние редкие навыки только добавят шума.

    НЕЛЬЗЯ: salary_min, salary_max, currency и всё, что из них получено (например признак
    «зарплата задана одной границей») - это утечка из цели. Эти колонки в df вообще не попадают
    (их нет в build_salary_dataset), а ColumnTransformer берёт только перечисленные колонки.
    """
    # use_title=False - для абляции «без названия»
    title_block = [("title", make_title_pipeline("full"), "title")] if use_title else []
    return ColumnTransformer(
        title_block + [
            ("skills", TopMultiHot(top_n=20), "skills"),
            ("cities", TopMultiHot(top_n=5, add_other=True, add_missing=True), "cities"),
            ("remote", FunctionTransformer(bool_to_int, feature_names_out="one-to-one"), ["is_remote"]),
            ("grade", OneHotEncoder(handle_unknown="ignore"), ["grade"]),  # включая unknown
        ],
        sparse_threshold=1.0,
    )


def _log_target(regressor, use_title=True):
    """Признаки + модель; цель в логарифме, предсказание возвращается в рубли (exp).

    Зарплаты скошены вправо (много средних, мало очень высоких): в логарифме ошибка
    считается в процентах, а не в рублях, и редкие большие значения не тянут модель на себя.
    """
    pipe = Pipeline([("features", build_salary_features(use_title)), ("model", regressor)])
    return TransformedTargetRegressor(regressor=pipe, func=np.log, inverse_func=np.exp)


def make_ridge():
    # Гиперпараметры фиксированы и не подбираются (как в задаче 4): на 267 строках подбор
    # на тех же данных переобучился бы и дал бы оптимистичную оценку.
    return _log_target(Ridge(alpha=1.0))


def make_catboost():
    return _log_target(CatBoostRegressor(
        iterations=300, depth=4, learning_rate=0.05,  # маленькая глубина: данных мало
        random_seed=RANDOM_STATE, thread_count=4, allow_writing_files=False, verbose=0))


def make_catboost_no_title():
    """Абляция: те же признаки без названия. Показывает вклад названия (профессии) в качество.

    Это не проверка запоминания: копии одной вакансии никогда не бывают в train и валидации
    одновременно, поэтому заученные названия валидацию улучшить не могут. Выигрыш от названия
    - это перенос знания о профессии («менеджер по продажам» против «Data Engineer»)."""
    return _log_target(CatBoostRegressor(
        iterations=300, depth=4, learning_rate=0.05,
        random_seed=RANDOM_STATE, thread_count=4, allow_writing_files=False, verbose=0), use_title=False)


MODEL_FACTORIES = {"baseline": GradeMedianRegressor, "ridge": make_ridge, "catboost": make_catboost,
                   "catboost_no_title": make_catboost_no_title}
MODEL_NAMES = {"baseline": "Медиана по грейду", "ridge": "Ridge", "catboost": "CatBoost",
               "catboost_no_title": "CatBoost без названия"}
COMPARED = ("ridge", "catboost", "catboost_no_title")  # модели, сравниваемые с baseline


def _cv_block(df, group_col, n_repeats):
    """CV всех моделей на одной схеме разбиений + парные сравнения с t-тестом.

    Возвращает (scores, paired, title_effect): оценки по разбиениям, сравнение с baseline и
    сравнение CatBoost с CatBoost без названия (d = MAE(с названием) - MAE(без), d < 0 - название помогает).
    """
    scores = {n: evaluate_salary_cv(f, df, n_repeats, group_col) for n, f in MODEL_FACTORIES.items()}
    # средние размеры train/val по разбиениям (для поправки t-теста)
    sizes = [(len(tr), len(va)) for _, _, tr, va in make_salary_cv(df, n_repeats, group_col)]
    n_train, n_val = np.mean([s[0] for s in sizes]), np.mean([s[1] for s in sizes])
    paired = {}
    for n in COMPARED:
        paired[n] = paired_vs_baseline(scores[n], scores["baseline"])
        d = scores[n]["mae"].values - scores["baseline"]["mae"].values
        paired[n].update(corrected_paired_ttest(d, n_train, n_val))
    d = scores["catboost"]["mae"].values - scores["catboost_no_title"]["mae"].values
    title_effect = {"mean_d": float(d.mean()), "std_d": float(d.std(ddof=1)),
                    "share_worse": float((d > 0).mean()), **corrected_paired_ttest(d, n_train, n_val)}
    return scores, paired, title_effect


def _md_tables(scores, paired, title_effect):
    """Две таблицы markdown: метрики и парное сравнение (плюс строка про вклад названия)."""
    lines = ["| Модель | MAE | RMSE | R² |", "|---|---|---|---|"]
    for n, s in scores.items():
        lines.append(f"| {MODEL_NAMES[n]} | {s['mae'].mean():,.0f} ± {s['mae'].std(ddof=1):,.0f} "
                     f"| {s['rmse'].mean():,.0f} ± {s['rmse'].std(ddof=1):,.0f} "
                     f"| {s['r2'].mean():.3f} ± {s['r2'].std(ddof=1):.3f} |")
    lines += ["", "Парное сравнение MAE: d = MAE(модель) - MAE(baseline) на каждом разбиении "
              "(d < 0 - модель лучше).", "",
              "| Сравнение | среднее d, ₽ | std d, ₽ | доля разбиений, где модель хуже | t (поправка Nadeau-Bengio) | p |",
              "|---|---|---|---|---|---|"]
    rows = [(f"{MODEL_NAMES[n]} - baseline", r) for n, r in paired.items()]
    rows.append(("CatBoost - CatBoost без названия", title_effect))
    for name, r in rows:
        lines.append(f"| {name} | {r['mean_d']:,.0f} | {r['std_d']:,.0f} | {r['share_worse']:.0%} "
                     f"| {r['t']:.2f} | {r['p']:.3f} |")
    return lines


def _boxplot(ax, scores, paired, title):
    """Разности d = MAE(модель) - MAE(baseline) по разбиениям; линия 0 = «как baseline»."""
    d = [scores[n]["mae"].values - scores["baseline"]["mae"].values for n in paired]
    ax.boxplot(d, tick_labels=[MODEL_NAMES[n].replace(" без", "\nбез") for n in paired], showmeans=True,
               medianprops={"color": "tab:orange"},
               meanprops={"markerfacecolor": "tab:green", "markeredgecolor": "tab:green"})
    rng = np.random.default_rng(42)
    for i, v in enumerate(d, start=1):  # точки поверх боксов, со сдвигом по x, чтобы не слипались
        ax.scatter(rng.normal(i, 0.04, len(v)), v, s=10, alpha=0.4, color="gray")
    ax.axhline(0, color="red", lw=1)
    ax.set_title(title)


def run_all(n_repeats=N_REPEATS, reports_dir=None, verbose=True):
    """CV всех моделей на двух схемах (знакомые / новые компании), парное сравнение, таблицы, график."""
    t0 = time.time()
    reports_dir = reports_dir or REPORTS_DIR
    reports_dir.mkdir(exist_ok=True, parents=True)
    df = build_salary_dataset(load_raw(), verbose=verbose)
    # Основная CV не пускает копии одной вакансии в обе части, а «новые работодатели» - ни одной
    # вакансии той же компании. Так проверяем перенос модели на компании, которых она не видела.
    blocks = {"groups": _cv_block(df, "group", n_repeats),
              "companies": _cv_block(df, "company_group", n_repeats)}

    long = pd.concat([s.assign(model=n, cv=cv) for cv, (scores, _, _) in blocks.items()
                      for n, s in scores.items()], ignore_index=True)
    long.to_csv(reports_dir / "salary_cv.csv", index=False)
    out = {cv: {**paired, "title_effect": te} for cv, (_, paired, te) in blocks.items()}
    (reports_dir / "salary_paired.json").write_text(json.dumps(out, indent=2), encoding="utf-8")

    titles = {"groups": "Основная CV (группа = название + компания)",
              "companies": "Новые работодатели (группа = компания)"}
    lines = [f"CV: {N_SPLITS} фолдов x {n_repeats} повторов, {len(df)} вакансий. "
             "Среднее ± std по разбиениям, рубли."]
    for cv, (scores, paired, te) in blocks.items():
        lines += ["", f"## {titles[cv]}", ""] + _md_tables(scores, paired, te)
    (reports_dir / "salary_cv_summary.md").write_text("\n".join(lines) + "\n", encoding="utf-8")

    fig, axes = plt.subplots(1, 2, figsize=(12, 5), sharey=True)
    for ax, (cv, (scores, paired, _)) in zip(axes, blocks.items()):
        _boxplot(ax, scores, paired, titles[cv])
    axes[0].set_ylabel("MAE модели − MAE baseline, ₽\n(ниже 0 = лучше baseline)")
    axes[1].legend(handles=[
        Line2D([], [], color="red", lw=1, label="0 = как baseline"),
        Line2D([], [], color="tab:orange", lw=1.5, label="медиана"),
        Line2D([], [], color="tab:green", marker="^", ls="", label="среднее")],
        loc="upper center", bbox_to_anchor=(-0.05, -0.12), ncol=3, frameon=False)
    fig.suptitle("Зарплата: разность MAE с baseline по 50 разбиениям")
    fig.tight_layout()
    fig.savefig(reports_dir / "12_salary_cv.png", dpi=120)
    plt.close(fig)

    if verbose:
        print("\n".join(lines))
        print(f"время: {time.time() - t0:.1f} с")
    return blocks


def corrected_paired_ttest(d, n_train, n_val):
    """Скорректированный t-тест для повторной CV (Nadeau-Bengio): среднее d отличается от 0?

    Простыми словами: 50 разбиений сделаны из одних и тех же 267 строк, они похожи друг на
    друга и не независимы. Обычный t-тест считал бы их 50 независимыми опытами и был бы слишком
    оптимистичен. Поправка увеличивает дисперсию в (1/k + n_val/n_train) раз вместо 1/k.
    Возвращает t и двусторонний p-value (t-распределение, k - 1 степеней свободы).
    """
    from scipy import stats
    d = np.asarray(d, dtype=float)
    k = len(d)
    mean, var = d.mean(), d.var(ddof=1)
    if var == 0:  # все разности равны: t не определён, обрабатываем явно
        return {"t": 0.0 if mean == 0 else float(np.sign(mean) * np.inf), "p": 1.0 if mean == 0 else 0.0}
    t = mean / np.sqrt(var * (1 / k + n_val / n_train))
    return {"t": float(t), "p": float(2 * stats.t.sf(abs(t), df=k - 1))}


def run_baseline():
    t0 = time.time()
    df = build_salary_dataset(load_raw(), verbose=True)
    print("грейды:", df["grade"].value_counts().to_dict())
    scores = evaluate_salary_cv(GradeMedianRegressor, df)
    print(f"CV baseline (медиана по грейду), {len(scores)} разбиений:")
    for m in ["mae", "rmse", "r2"]:
        print(f"  {m}: {scores[m].mean():.3f} ± {scores[m].std(ddof=1):.3f}")
    print(f"время: {time.time() - t0:.1f} с")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("command", choices=["baseline", "all"])
    args = ap.parse_args()
    run_baseline() if args.command == "baseline" else run_all()


if __name__ == "__main__":
    main()
