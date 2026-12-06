"""Единственная финальная оценка модели грейда на test (задача 5).

Test загружается в main() этого модуля и в одном smoke-тесте (tests/test_evaluate.py; он проверяет
только форму результата, не цифры). Модели и параметры выбраны на CV в train_grade.py и здесь
не перевыбираются и не переобучаются.

Запуск: python -m src.evaluate   (сначала python -m src.train_grade all)
Интерпретация: python -m src.evaluate interpret  (задача 5.2; test повторно не загружается, берёт
reports/test_predictions.csv). Пишет coef_masked.csv, 09_logreg_coefficients.png, 10_catboost_importance.png,
error_analysis.md, unlabeled_predictions.csv (+README), 11_unlabeled_distribution.png.
Пишет:
  reports/metrics.json         - метрики, число примеров, 95% ДИ, ДИ разностей между вариантами (парный бутстреп),
                                 «одна строка на группу», CV для сравнения
  reports/test_predictions.csv - предсказания и вероятности по строкам test (для разбора ошибок, без повторной загрузки test)
  reports/08_confusion_test.png - матрицы ошибок full и masked
"""
import argparse
import json
import time

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import sparse

from catboost import Pool

from src.data import JOBPULSE_COMMIT, RAW_PATH, load_grade_test, load_grade_train, load_raw
from src.features import FEATURE_COLUMNS, get_feature_names
from src.grade_words import find_grades
from src.train_grade import (CLASSES, MODELS_DIR, N_BOOT_DEFAULT, REPORTS_DIR, RANDOM_STATE,
                             compute_metrics, make_most_frequent, make_title_rule)

N_BOOT = N_BOOT_DEFAULT  # 1000 повторов бутстрепа
VARIANTS = ["most_frequent", "title_rule", "full", "masked"]
KEY = ["source", "external_id"]
SNAPSHOT_DATE = RAW_PATH.stem.split("_")[-1]  # дата из имени замороженного CSV


def load_models(models_dir=MODELS_DIR):
    paths = {m: models_dir / f"grade_{m}.joblib" for m in ("full", "masked")}
    if not all(p.exists() for p in paths.values()):
        raise FileNotFoundError("Не найдены сохранённые модели в models/: сначала python -m src.train_grade all")
    return {m: joblib.load(p) for m, p in paths.items()}


def _macro_f1_fast(y_true, y_pred):
    """macro-F1 по CLASSES из векторов индексов классов (быстрее sklearn: бутстреп зовёт её тысячи раз).
    Класс без объектов и без предсказаний даёт F1=0, как zero_division=0 в compute_metrics."""
    k = len(CLASSES)
    cm = np.bincount(y_true * k + y_pred, minlength=k * k).reshape(k, k)
    tp = np.diag(cm).astype(float)
    denom = cm.sum(0) + cm.sum(1)
    return float(np.mean(np.where(denom > 0, 2 * tp / np.maximum(denom, 1), 0.0)))


def bootstrap_scores(y_true, preds, groups, mask, n_boot=N_BOOT, seed=RANDOM_STATE):
    """macro-F1 каждого варианта на каждом бутстреп-ресэмпле (всего и на подвыборке mask).

    Выбираем ГРУППЫ с возвращением и берём все их строки, а не отдельные строки: копии одной
    вакансии не независимы (в test, например, 9 одинаковых «Юрист обучения нейросетей»), и
    ресэмплинг строк дал бы слишком узкий интервал.
    preds: {вариант: массив предсказаний}. Ресэмплы ОДНИ И ТЕ ЖЕ для всех вариантов - это нужно
    для парных сравнений (paired_diff). Возвращает {вариант: {"all": массив, "no_grade_word": массив}}.
    """
    rng = np.random.default_rng(seed)
    code = {c: i for i, c in enumerate(CLASSES)}
    yt = np.array([code[c] for c in y_true])
    pr = {v: np.array([code[c] for c in p]) for v, p in preds.items()}
    mask = np.asarray(mask, dtype=bool)
    # строки каждой группы: group_rows[i] - индексы строк i-й группы
    codes, uniques = pd.factorize(pd.Series(np.asarray(groups)))
    group_rows = [np.flatnonzero(codes == g) for g in range(len(uniques))]

    scores = {v: {"all": np.full(n_boot, np.nan), "no_grade_word": np.full(n_boot, np.nan)} for v in preds}
    for i in range(n_boot):
        picked = rng.integers(0, len(group_rows), size=len(group_rows))
        idx = np.concatenate([group_rows[g] for g in picked])
        sub = idx[mask[idx]]
        for v in preds:
            scores[v]["all"][i] = _macro_f1_fast(yt[idx], pr[v][idx])
            if len(sub):  # на практике подвыборка не пуста; пустой ресэмпл остаётся nan и пропускается
                scores[v]["no_grade_word"][i] = _macro_f1_fast(yt[sub], pr[v][sub])
    return scores


def _ci95(values):
    values = values[~np.isnan(values)]
    return [float(np.percentile(values, 2.5)), float(np.percentile(values, 97.5))] if len(values) else None


def bootstrap_ci(y_true, preds, groups, mask, n_boot=N_BOOT, seed=RANDOM_STATE):
    """95% ДИ macro-F1 каждого варианта: {вариант: {"all": [low, high], "no_grade_word": [low, high]}}."""
    scores = bootstrap_scores(y_true, preds, groups, mask, n_boot, seed)
    return {v: {k: _ci95(arr) for k, arr in d.items()} for v, d in scores.items()}


def paired_diff(scores, a, b, subset="all"):
    """Разность macro-F1 a - b: точечная оценка берётся отдельно, здесь ДИ и доля ресэмплов с разностью <= 0.

    Парный бутстреп, а не «пересекаются ли ДИ двух вариантов»: оба варианта оцениваются на одних
    и тех же ресэмплах, их ошибки связаны (одни и те же трудные вакансии), и ДИ самой разности
    уже суммы их ДИ. Пересечение двух ДИ поэтому может скрывать реальную разницу.
    """
    d = scores[a][subset] - scores[b][subset]
    d = d[~np.isnan(d)]
    return {"ci95": [float(np.percentile(d, 2.5)), float(np.percentile(d, 97.5))],
            "share_le_0": float(np.mean(d <= 0))}


# пары для сравнения: (a, b, подвыборка); разность a - b
PAIRS = [("full", "title_rule", "all"), ("masked", "most_frequent", "all"), ("full", "masked", "all"),
         ("masked", "title_rule", "all"), ("full", "masked", "no_grade_word")]


def one_row_per_group(df):
    """Первая строка каждой группы по (source, external_id).

    Убирает вес шаблонных вакансий: 9 одинаковых «Юрист обучения нейросетей» считаются один раз.
    Возвращает индексы строк df (по порядку позиций)."""
    order = df.reset_index(drop=True).sort_values(KEY)
    return np.sort(order.drop_duplicates("group").index.to_numpy())


def _counts(y):
    y = pd.Series(np.asarray(y))
    return {"total": int(len(y)), **{c: int((y == c).sum()) for c in CLASSES}}


def _clean(metrics):
    """compute_metrics -> JSON: матрица списком, числа float."""
    return {k: (v.tolist() if isinstance(v, np.ndarray) else float(v)) for k, v in metrics.items()}


def evaluate(train, test, models_dir=MODELS_DIR, n_boot=N_BOOT):
    """Возвращает (metrics_dict, таблица предсказаний). Ничего не обучает, кроме двух baseline на train."""
    models = load_models(models_dir)  # проверка файлов до всего остального
    y = test["grade"].to_numpy()
    mask = test["title"].map(lambda t: len(find_grades(t)) == 0).to_numpy()  # по исходному названию

    baselines = {"most_frequent": make_most_frequent(), "title_rule": make_title_rule()}
    for b in baselines.values():
        b.fit(train[["title"]], train["grade"])
    preds, probas = {}, {}
    for name, b in baselines.items():
        preds[name] = np.asarray(b.predict(test[["title"]])).ravel()
    for mode, m in models.items():
        preds[mode] = np.asarray(m.predict(test)).ravel()
        probas[mode] = pd.DataFrame(m.predict_proba(test), columns=[f"proba_{mode}_{c}" for c in m.classes_])

    one = one_row_per_group(test)
    scores = bootstrap_scores(y, preds, test["group"], mask, n_boot=n_boot)
    ci = {v: {k: _ci95(arr) for k, arr in d.items()} for v, d in scores.items()}
    result = {
        "data_snapshot": SNAPSHOT_DATE, "jobpulse_commit": JOBPULSE_COMMIT,
        "n_bootstrap": n_boot, "classes": CLASSES,
        "n_test": _counts(y), "n_test_no_grade_word": _counts(y[mask]),
        "n_test_one_row_per_group": _counts(y[one]),
        "variants": {},
    }
    for v in VARIANTS:
        metrics = _clean(compute_metrics(y, preds[v], mask))
        one_metrics = _clean(compute_metrics(y[one], preds[v][one], mask[one]))
        result["variants"][v] = {
            "metrics": metrics,
            "macro_f1_ci95": ci[v]["all"], "macro_f1_no_grade_word_ci95": ci[v]["no_grade_word"],
            "one_row_per_group": one_metrics,
        }
    # парные разности на тех же ресэмплах; точечная разность считается по compute_metrics
    pair_metric = {"all": "macro_f1", "no_grade_word": "macro_f1_no_grade_word"}
    result["paired_differences"] = []
    for a_, b_, subset in PAIRS:
        point = (result["variants"][a_]["metrics"][pair_metric[subset]]
                 - result["variants"][b_]["metrics"][pair_metric[subset]])
        result["paired_differences"].append({"a": a_, "b": b_, "subset": subset, "diff": float(point),
                                             **paired_diff(scores, a_, b_, subset)})
    # CV выбранных моделей рядом с test: видно, не завышала ли CV
    chosen_path = REPORTS_DIR / "chosen_models.json"
    if chosen_path.exists():
        chosen = json.loads(chosen_path.read_text(encoding="utf-8"))
        for mode in ("full", "masked"):
            cv = chosen[mode]
            result["variants"][mode]["model"] = cv["model"]
            result["variants"][mode]["cv"] = {m: cv[m] for m in ("macro_f1", "macro_f1_no_grade_word")}
            result["variants"][mode]["test_vs_cv_macro_f1"] = {
                "cv": cv["macro_f1"]["mean"], "test": result["variants"][mode]["metrics"]["macro_f1"]}

    table = test[KEY + ["title", "group", "grade"]].rename(columns={"grade": "true"}).reset_index(drop=True)
    table["no_grade_word"] = mask
    for v in VARIANTS:
        table[f"pred_{v}"] = preds[v]
    table = pd.concat([table, *probas.values()], axis=1)
    return result, table


def plot_confusion(result, path):
    """Матрицы ошибок full и masked, нормированные по строкам (доля от истинного класса), с числами."""
    fig, axes = plt.subplots(1, 2, figsize=(11, 5))
    titles = {"full": "full (CatBoost)", "masked": "masked (логрегрессия)"}
    for ax, mode in zip(axes, ("full", "masked")):
        cm = np.array(result["variants"][mode]["metrics"]["confusion"])
        norm = cm / cm.sum(axis=1, keepdims=True).clip(min=1)
        ax.imshow(norm, vmin=0, vmax=1, cmap="Blues")
        for i in range(len(CLASSES)):
            for j in range(len(CLASSES)):
                ax.text(j, i, f"{norm[i, j]:.2f}\n({cm[i, j]})", ha="center", va="center",
                        color="white" if norm[i, j] > 0.5 else "black", fontsize=9)
        ax.set_xticks(range(len(CLASSES)), CLASSES)
        ax.set_yticks(range(len(CLASSES)), CLASSES)
        ax.set_xlabel("Предсказанный грейд")
        ax.set_ylabel("Истинный грейд")
        ax.set_title(titles[mode])
    fig.suptitle("Матрицы ошибок на test (доля по строке, в скобках число вакансий)")
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)


# ============================ Интерпретация (задача 5.2) ============================
PREFIX_RU = {"title": "слово", "skills": "навык", "cities": "город", "remote": "", "employment": "занятость", "numeric": ""}
NUMERIC_RU = {"remote__is_remote": "удалёнка", "numeric__n_skills": "число навыков", "numeric__title_words": "длина названия"}


def pretty_feature(name):
    """'skills__управление людьми' -> 'навык: управление людьми'."""
    if name in NUMERIC_RU:
        return NUMERIC_RU[name]
    block, _, rest = name.partition("__")
    return f"{PREFIX_RU.get(block, block)}: {rest}"


# В топ коэффициентов берём только признаки, которые есть минимум в 10 ГРУППАХ вакансий train. Копии одного
# шаблона (например, 14 одинаковых «Экономист в AI-проект») - это одна вакансия, поэтому считаем группы,
# а не строки: редкий признак с большим коэффициентом - это запоминание пары вакансий, а не закономерность.
# Модель не меняется, это только отбор для показа.
MIN_FEATURE_GROUPS = 10


def feature_group_counts(X, groups):
    """Для каждого столбца матрицы X: в скольких РАЗНЫХ группах он ненулевой хотя бы раз."""
    codes, uniques = pd.factorize(pd.Series(np.asarray(groups)))
    member = sparse.csr_matrix((np.ones(len(codes)), (codes, np.arange(len(codes)))), shape=(len(uniques), len(codes)))
    nonzero = sparse.csr_matrix(X != 0).astype(float)
    return np.asarray(((member @ nonzero) > 0).sum(axis=0)).ravel()


def logreg_top_features(model, train, top_n=10, min_groups=MIN_FEATURE_GROUPS):
    """Топ признаков с наибольшими ПОЛОЖИТЕЛЬНЫМИ коэффициентами по каждому классу (masked-логрегрессия),
    среди признаков, которые есть минимум в min_groups разных группах train.
    Признаки масштабированы/бинарные, поэтому коэффициенты сопоставимы между собой лишь грубо."""
    features = model.named_steps["features"]
    names = get_feature_names(features)
    clf = model.named_steps["model"]
    X = features.transform(train)
    n_rows = np.asarray((X != 0).sum(axis=0)).ravel()  # в скольких строках признак не ноль
    n_groups = feature_group_counts(X, train["group"])
    allowed = np.flatnonzero(n_groups >= min_groups)
    rows = []
    for k, cls in enumerate(clf.classes_):
        for rank, j in enumerate(allowed[np.argsort(-clf.coef_[k][allowed])[:top_n]], 1):
            rows.append({"class": cls, "rank": rank, "feature": names[j],
                         "label": pretty_feature(names[j]), "coef": float(clf.coef_[k][j]),
                         "n_train": int(n_rows[j]), "n_groups": int(n_groups[j])})
    return pd.DataFrame(rows)


def plot_logreg(top, path):
    # Коэффициенты относительные: в многоклассовой логрегрессии «разработчик» положителен и у middle, и у senior.
    fig, axes = plt.subplots(2, 2, figsize=(13, 9))
    for ax, cls in zip(axes.ravel(), CLASSES):
        d = top[top["class"] == cls].iloc[::-1]  # лучший признак сверху
        ax.barh(d["label"], d["coef"], color="#4c78a8")
        ax.set_title(f"Класс {cls}")
        ax.set_xlabel("коэффициент логрегрессии")
    fig.suptitle(f"Логрегрессия (masked): топ-10 признаков за каждый грейд (признак есть минимум в {MIN_FEATURE_GROUPS} группах вакансий train)")
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)


def catboost_importance(model, train, top_n=20):
    """Важность признаков CatBoost (full): PredictionValuesChange и, если быстро, средний |SHAP| по классам."""
    features, cb = model.named_steps["features"], model.named_steps["model"]
    names = get_feature_names(features)
    X = features.transform(train)
    pool = Pool(X, label=train["grade"].to_numpy())
    imp = pd.Series(cb.get_feature_importance(pool), index=names).sort_values(ascending=False)
    top = imp.head(top_n).rename("importance").reset_index().rename(columns={"index": "feature"})
    top["label"] = top["feature"].map(pretty_feature)
    values = cb.get_feature_importance(pool, type="ShapValues")  # (строки, классы, признаки + 1 свободный член)
    mean_abs = np.abs(values[:, :, :-1]).mean(axis=0)  # (классы, признаки)
    shap = pd.DataFrame(mean_abs.T, index=names, columns=[f"shap_{c}" for c in cb.classes_])
    shap["shap_total"] = shap.sum(axis=1)
    shap = shap.sort_values("shap_total", ascending=False).head(10)
    shap.insert(0, "label", [pretty_feature(n) for n in shap.index])
    return top, shap


def plot_catboost(top, shap, path):
    fig, axes = plt.subplots(1, 2, figsize=(16, 7))
    d = top.iloc[::-1]
    axes[0].barh(d["label"], d["importance"], color="#4c78a8")
    axes[0].set_title("PredictionValuesChange, топ-20")
    axes[0].set_xlabel("важность")
    d = shap.iloc[::-1]
    left = np.zeros(len(d))
    for col, color in zip([f"shap_{c}" for c in CLASSES], ["#4c78a8", "#f58518", "#54a24b", "#e45756"]):
        axes[1].barh(d["label"], d[col], left=left, label=col[5:], color=color)
        left += d[col].to_numpy()
    axes[1].set_title("Средний |SHAP| по классам, топ-10")
    axes[1].set_xlabel("средний |SHAP|")
    axes[1].legend()
    fig.suptitle("CatBoost (full): важность признаков, посчитано на train")
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)


def _top_unordered_pairs(pred, mode, k=2):
    """Самые частые пары ошибок без учёта направления: senior->lead и lead->senior считаются вместе."""
    wrong = pred[pred[f"pred_{mode}"] != pred["true"]]
    counts = wrong.apply(lambda r: " ↔ ".join(sorted([r["true"], r[f"pred_{mode}"]], key=CLASSES.index)), axis=1)
    return len(wrong), counts.value_counts().head(k)


def make_why_text(pred, top_coef):
    """Гипотезы «почему так». Числа берутся из данных (при перезапуске текст не расходится с файлами),
    сами объяснения - гипотезы по примерам, не доказанные факты."""
    n_f, pairs_f = _top_unordered_pairs(pred, "full")
    n_m, pairs_m = _top_unordered_pairs(pred, "masked")

    def err_rate(mode, flag):
        sub = pred[pred["no_grade_word"] == flag]
        return (sub[f"pred_{mode}"] != sub["true"]).mean()

    lead_labels = [l for l in top_coef[top_coef["class"] == "lead"].sort_values("rank")["label"] if not l.startswith("город")][:5]
    # к «управлению» относим только признаки, которые действительно про него; остальные просто перечисляем
    mgmt = [l for l in lead_labels if any(w in l for w in ("управлен", "групп", "отдел", "команд", "руковод"))]
    other = [l for l in lead_labels if l not in mgmt]
    return (
        f"1. Главная путаница у full - {pairs_f.index[0]} ({pairs_f.iloc[0]} из {n_f} ошибок), у masked - {pairs_m.index[0]} "
        f"({pairs_m.iloc[0]} из {n_m}), следом {pairs_m.index[1]} ({pairs_m.iloc[1]}). Это не поломка: по названию и навыкам соседние "
        f"грейды почти не отличить, а граница между ними у работодателей размыта. У full ошибок на названиях без слова-грейда "
        f"{err_rate('full', True):.0%}, со словом {err_rate('full', False):.0%}: слово сильно помогает, без него остаётся угадывание по навыкам.\n"
        "2. Самые уверенные ошибки full - не-разработческие роли (Project Manager, Sales Manager) с настоящим senior: там мало "
        "типичных для грейда технических навыков, и модель берёт самый частый для такой роли middle.\n"
        "3. Masked путает senior и lead. Слова «руководитель», «head», «директор» в masked вырезаются, поэтому уверенные lead-прогнозы "
        "на «Head of SEO» или «Руководитель IT проектов» идут через оставшиеся сигналы lead из словаря masked (coef_masked.csv). "
        f"Про управление из них: {'; '.join(mgmt) or 'нет'}; остальные признаки в топе lead: {'; '.join(other) or 'нет'}. "
        "На Habr грейд выбирает работодатель, и руководящие роли бывают и senior, и lead.\n"
        f"4. У masked ошибок на названиях, где слово-грейд было (оно вырезано), {err_rate('masked', False):.0%}, без слова {err_rate('masked', True):.0%}: "
        "это цена маскирования, а не признак плохой модели. Метки в данных шумные, поэтому часть «ошибок» может быть ошибкой "
        "разметки, а не модели."
    )


def error_analysis(pred, raw, why_text="", n_examples=5):
    """Markdown-разбор ошибок обеих моделей по таблице предсказаний test."""
    skills = raw.set_index(KEY)["skills"]
    pred = pred.copy()
    pred["skills"] = [skills.get((a, b), "") for a, b in zip(pred["source"], pred["external_id"])]
    lines = ["# Анализ ошибок на test", ""]
    for mode, label in (("full", "full (CatBoost)"), ("masked", "masked (логрегрессия)")):
        col = f"pred_{mode}"
        proba_cols = [f"proba_{mode}_{c}" for c in CLASSES]
        wrong = pred[pred[col] != pred["true"]].copy()
        wrong["conf"] = wrong[[f"proba_{mode}_{c}" for c in CLASSES]].max(axis=1)
        lines += [f"## {label}: ошибок {len(wrong)} из {len(pred)} ({len(wrong) / len(pred):.0%})", ""]
        pairs = wrong.groupby(["true", col]).size().sort_values(ascending=False).head(6)
        lines += ["Самые частые пары «истина → прогноз»:", "", "| истина → прогноз | число | доля от всех ошибок |", "|---|---|---|"]
        lines += [f"| {t} → {p} | {n} | {n / len(wrong):.0%} |" for (t, p), n in pairs.items()]
        lines += ["", "Доля ошибок по наличию слова-грейда в названии:", "", "| названия | вакансий | ошибок | доля ошибок |", "|---|---|---|---|"]
        for flag, name in ((False, "со словом-грейдом"), (True, "без слова-грейда")):
            sub = pred[pred["no_grade_word"] == flag]
            err = int((sub[col] != sub["true"]).sum())
            lines.append(f"| {name} | {len(sub)} | {err} | {err / max(len(sub), 1):.0%} |")
        top_pairs = set(pairs.index[:3])
        cand = wrong[[(t, p) in top_pairs for t, p in zip(wrong["true"], wrong[col])]].sort_values("conf", ascending=False)
        lines += ["", f"Самые уверенные ошибки среди трёх частых пар (топ-{n_examples}):", ""]
        for _, r in cand.head(n_examples).iterrows():
            lines.append(f"- «{r['title']}» | навыки: {str(r['skills'])[:80]} | истина: {r['true']}, "
                         f"прогноз: {r[col]} (вероятность {r['conf']:.2f})")
        lines.append("")
    if why_text:
        lines += ["## Почему так (гипотезы по примерам)", "", why_text, ""]
    return "\n".join(lines)


def label_unlabeled(raw, model):
    """Прогноз masked-модели для вакансий без experience_level (демонстрация, проверить нечем)."""
    un = raw[raw["experience_level"].isna()].reset_index(drop=True)
    out = un[KEY + ["title", "company"]].copy()
    out["pred"] = np.asarray(model.predict(un[FEATURE_COLUMNS])).ravel()
    proba = pd.DataFrame(model.predict_proba(un[FEATURE_COLUMNS]), columns=[f"proba_{c}" for c in model.classes_])
    return pd.concat([out, proba], axis=1), un


# Грубый список слов рабочих и инженерных ролей, чтобы оценить состав неразмеченных вакансий (не точная классификация)
BLUE_COLLAR_RE = (r"слесар|электромонт|электромех|электрослес|электрик|монтажник|(?<![а-я])водител|механик|мастер|рабоч|"
                  r"\bпто\b|котельн")


def blue_collar_mask(titles):
    return pd.Series(titles).str.contains(BLUE_COLLAR_RE, case=False, regex=True).to_numpy()


def sanity_check(labeled):
    """Слабая проверка без меток: у части названий слово-грейд всё же есть. Masked-модель его не видит,
    поэтому совпадение её прогноза с find_grades (ровно один найденный грейд) - не точность, а sanity-check."""
    found = labeled["title"].map(find_grades)
    one = found.map(len) == 1
    word = found[one].map(lambda g: next(iter(g)))
    agree = (labeled.loc[one, "pred"] == word)
    return {"n_with_grade_word": int((found.map(len) > 0).sum()), "n_single_grade": int(one.sum()),
            "agree": int(agree.sum()), "agree_share": float(agree.mean()) if one.sum() else float("nan"),
            "by_word_grade": {c: {"n": int((word == c).sum()),
                                  "agree_share": float(agree[word == c].mean()) if (word == c).any() else None}
                              for c in CLASSES}}


def plot_unlabeled(labeled, train, path):
    pred_share = labeled["pred"].value_counts(normalize=True).reindex(CLASSES).fillna(0)
    train_share = train["grade"].value_counts(normalize=True).reindex(CLASSES).fillna(0)
    x = np.arange(len(CLASSES))
    fig, ax = plt.subplots(figsize=(8, 5))
    ax.bar(x - 0.2, train_share, 0.4, label="train (настоящие метки)", color="#9a9a9a")
    ax.bar(x + 0.2, pred_share, 0.4, label=f"прогноз для {len(labeled)} вакансий без грейда", color="#4c78a8")
    for i in x:
        ax.text(i - 0.2, train_share.iloc[i] + 0.01, f"{train_share.iloc[i]:.0%}", ha="center", fontsize=9)
        ax.text(i + 0.2, pred_share.iloc[i] + 0.01, f"{pred_share.iloc[i]:.0%}", ha="center", fontsize=9)
    ax.set_xticks(x, CLASSES)
    ax.set_ylabel("доля")
    ax.set_ylim(0, max(train_share.max(), pred_share.max()) * 1.3)  # место под легенду
    ax.legend(loc="upper center")
    ax.set_title("Вакансии без грейда, masked-модель: ДЕМОНСТРАЦИЯ, проверить нечем", fontsize=11)
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)


UNLABELED_README = """# unlabeled_predictions.csv - ДЕМОНСТРАЦИЯ, проверить нечем

Прогноз masked-модели (логрегрессия) для вакансий JobPulse, у которых грейд не указан. Настоящих меток нет,
поэтому качество этих прогнозов измерить нельзя. Единственная слабая проверка - совпадение с словом-грейдом
в названии, там где оно есть (модель masked этих слов не видит); это не точность. Подробности: metrics_unlabeled.json.
"""


def interpret():
    t0 = time.time()
    models = load_models()
    train, raw = load_grade_train(), load_raw()
    REPORTS_DIR.mkdir(exist_ok=True)

    top = logreg_top_features(models["masked"], train)
    top.to_csv(REPORTS_DIR / "coef_masked.csv", index=False)
    plot_logreg(top, REPORTS_DIR / "09_logreg_coefficients.png")
    cb_top, shap = catboost_importance(models["full"], train)
    plot_catboost(cb_top, shap, REPORTS_DIR / "10_catboost_importance.png")
    cb_top.to_csv(REPORTS_DIR / "catboost_importance.csv", index=False)
    shap.to_csv(REPORTS_DIR / "catboost_shap_top10.csv")

    pred = pd.read_csv(REPORTS_DIR / "test_predictions.csv", dtype={"external_id": str})
    why = make_why_text(pred, top)
    (REPORTS_DIR / "error_analysis.md").write_text(error_analysis(pred, raw, why), encoding="utf-8")

    labeled, _ = label_unlabeled(raw, models["masked"])
    labeled.to_csv(REPORTS_DIR / "unlabeled_predictions.csv", index=False)
    (REPORTS_DIR / "unlabeled_predictions_README.md").write_text(UNLABELED_README, encoding="utf-8")
    plot_unlabeled(labeled, train, REPORTS_DIR / "11_unlabeled_distribution.png")
    check = sanity_check(labeled)
    (REPORTS_DIR / "metrics_unlabeled.json").write_text(json.dumps(check, ensure_ascii=False, indent=2), encoding="utf-8")

    for cls in CLASSES:
        print(cls, "|", "; ".join(top[top["class"] == cls]["label"].head(5)))
    print("CatBoost топ-10:", "; ".join(f"{l} ({v:.2f})" for l, v in zip(cb_top["label"][:10], cb_top["importance"][:10])))
    print("прогноз без грейда:", labeled["pred"].value_counts(normalize=True).round(3).to_dict(), "n =", len(labeled))
    print("sanity:", check)
    print(f"время: {time.time() - t0:.1f} с")


def main():
    train = load_grade_train()
    test = load_grade_test()  # единственная загрузка test в проекте
    result, table = evaluate(train, test)
    REPORTS_DIR.mkdir(exist_ok=True)
    (REPORTS_DIR / "metrics.json").write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    table.to_csv(REPORTS_DIR / "test_predictions.csv", index=False)
    plot_confusion(result, REPORTS_DIR / "08_confusion_test.png")

    print(f"test: {result['n_test']['total']} строк, без слова-грейда {result['n_test_no_grade_word']['total']}")
    print(f"{'вариант':14s} {'macro-F1 [95% ДИ]':26s} {'без слова [ДИ]':26s} bal.acc  acc    одна строка/группа")
    for v, r in result["variants"].items():
        m, ci1, ci2 = r["metrics"], r["macro_f1_ci95"], r["macro_f1_no_grade_word_ci95"]
        print(f"{v:14s} {m['macro_f1']:.3f} [{ci1[0]:.3f}, {ci1[1]:.3f}]    "
              f"{m['macro_f1_no_grade_word']:.3f} [{ci2[0]:.3f}, {ci2[1]:.3f}]    "
              f"{m['balanced_acc']:.3f}    {m['accuracy']:.3f}  {r['one_row_per_group']['macro_f1']:.3f}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", nargs="?", default="evaluate", choices=["evaluate", "interpret"])
    if parser.parse_args().command == "interpret":
        interpret()
    else:
        main()
