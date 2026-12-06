"""Сырые данные JobPulse: git-история snapshot.json -> замороженный CSV.

Пересоздать CSV (нужен клон JobPulse):  python -m src.data export [путь_к_клону]
Создать разбиение (один раз):          python -m src.data split
Весь остальной пайплайн читает только готовый CSV через load_raw().
"""
import argparse
import json
import os
import re
import subprocess
import sys
from pathlib import Path

import pandas as pd
from sklearn.model_selection import StratifiedGroupKFold

ROOT = Path(__file__).resolve().parent.parent
DEFAULT_REPO = ROOT.parent / "jobpulse"
# Коммит снимка от 2026-11-30: закреплён, чтобы выгрузка не зависела от новых коммитов
JOBPULSE_COMMIT = "e96a460a1816cfab06ff35d360decf9d9cd89ea4"
SNAPSHOT_FILE = "frontend/data/snapshot.json"
RAW_PATH = ROOT / "data" / "raw" / "vacancies_2026-11-30.csv"
SPLIT_PATH = ROOT / "data" / "processed" / "grade_split.csv"
SEP = "; "  # разделитель списков в CSV
# Фиксированный порядок колонок -> детерминированный файл
COLUMNS = [
    "source", "external_id", "id", "title", "company", "salary_min", "salary_max",
    "currency", "city", "cities", "is_remote", "experience_level", "experience_label",
    "employment", "skills", "url", "published_at", "parsed_at", "is_active",
    "last_seen", "n_snapshots",
]


def _git(repo, *args):
    return subprocess.run(["git", "-C", str(repo), *args], capture_output=True,
                          text=True, encoding="utf-8", check=True).stdout


def has_commit(repo):
    """Есть ли в клоне закреплённый коммит (нужно, чтобы пропускать тесты)."""
    r = subprocess.run(["git", "-C", str(repo), "cat-file", "-e", JOBPULSE_COMMIT + "^{commit}"],
                       capture_output=True)
    return r.returncode == 0


def get_repo_path(cli_arg=None):
    """Путь к клону JobPulse: аргумент CLI > JOBPULSE_REPO > ../jobpulse."""
    return Path(cli_arg or os.environ.get("JOBPULSE_REPO") or DEFAULT_REPO)


def export_raw(repo=DEFAULT_REPO, out_path=RAW_PATH):
    """Собирает все версии snapshot.json из истории git и пишет CSV (+ sample.csv рядом).

    Ключ вакансии - (source, external_id). По `id` дедуплицировать нельзя:
    это номер строки в БД JobPulse, он переиспользуется между снимками
    (по id получилось бы 1599 вакансий, по ключу - 2794).
    """
    shas = _git(repo, "log", "--format=%H", JOBPULSE_COMMIT, "--", SNAPSHOT_FILE).split()
    snaps = [json.loads(_git(repo, "show", f"{sha}:{SNAPSHOT_FILE}")) for sha in shas]
    # новые снимки первыми: порядок задаём явно, а не полагаемся на порядок git log
    snaps.sort(key=lambda snap: snap["generated_at"], reverse=True)
    frames = []
    for snap in snaps:
        df = pd.DataFrame(snap["vacancies"])
        df["last_seen"] = snap["generated_at"][:10]  # дата снимка
        frames.append(df)
    all_rows = pd.concat(frames, ignore_index=True)

    # Внутри одного снимка ключ уникален, поэтому size() = число снимков с вакансией
    counts = all_rows.groupby(["source", "external_id"]).size().rename("n_snapshots")
    # keep="first" = самая свежая версия вакансии
    df = all_rows.drop_duplicates(["source", "external_id"], keep="first")
    df = df.join(counts, on=["source", "external_id"])

    df["cities"] = df["cities"].apply(lambda x: SEP.join(x or []))
    df["skills"] = df["tech_stack"].apply(lambda x: SEP.join(x or []))
    df = df[COLUMNS].sort_values(["source", "external_id"]).reset_index(drop=True)

    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(out_path, index=False, lineterminator="\n")
    # маленький пример для репозитория: первые 20 строк
    df.head(20).to_csv(out_path.parent / "sample.csv", index=False, lineterminator="\n")
    print(f"Снимков: {len(shas)}, строк всего: {len(all_rows)}, уникальных вакансий: {len(df)}")
    return df


def load_raw(path=RAW_PATH):
    """Читает замороженный CSV (JobPulse не нужен). Списки остаются строками."""
    return pd.read_csv(path, dtype={"external_id": str})


def normalize_text(text):
    """Нижний регистр, ё -> е, пунктуация -> пробелы, лишние пробелы схлопнуты.

    Пустое значение (None/NaN) даёт "".
    """
    if text is None or pd.isna(text):
        return ""
    text = str(text).lower().replace("ё", "е")
    text = re.sub(r"[^\w\s]|_", " ", text)  # всё, кроме букв, цифр и пробелов
    return re.sub(r"\s+", " ", text).strip()


def make_group(df):
    """Группа повторных публикаций: нормализованное название + компания."""
    return df["title"].map(normalize_text) + " | " + df["company"].map(normalize_text)


def build_grade_dataset(raw):
    """Датасет для классификации грейда из сырого CSV. Строки не удаляются, кроме вакансий без грейда."""
    df = raw[raw["experience_level"].notna()].copy()
    # intern объединяем с junior: классов 4 (junior, middle, senior, lead)
    df["grade"] = df["experience_level"].replace({"intern": "junior"})
    # group = название + компания. Одну вакансию часто перевыкладывают под новым
    # external_id; такие копии должны попасть целиком в train или в test, иначе
    # модель "узнает" вакансию и оценка будет завышена. Группы используются при
    # разбиении (задача 1.4), сами повторы не удаляем.
    df["group"] = make_group(df)
    # experience_level и experience_label - это и есть ответ (грейд), поэтому
    # удаляем их: в признаки они попасть не должны.
    cols = ["source", "external_id", "title", "company", "skills", "cities", "city",
            "is_remote", "employment", "published_at", "last_seen", "group", "grade"]
    return df[cols].reset_index(drop=True)


def make_split(grade_df):
    """Делит датасет на train/test (~80/20): группы целиком, классы стратифицированы.

    Почему не train_test_split: он не умеет держать группу целиком в одной части,
    а копии вакансии не должны попасть и в train, и в test.
    Почему не GroupShuffleSplit: он держит группы, но не стратифицирует по грейду.
    StratifiedGroupKFold умеет и то, и другое; test = первый из 5 фолдов (~20%).
    Возвращает DataFrame: source, external_id, split.
    """
    cv = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=42)
    _, test_idx = next(cv.split(grade_df, grade_df["grade"], grade_df["group"]))
    out = grade_df[["source", "external_id"]].copy()
    out["split"] = "train"
    out.loc[out.index[test_idx], "split"] = "test"
    return out.reset_index(drop=True)


def load_split(path=SPLIT_PATH):
    """Сохранённое разбиение (source, external_id, split)."""
    return pd.read_csv(path, dtype={"external_id": str})


def _load_grade_with_split():
    # датасет строится в памяти из замороженного CSV (2794 строки, быстро)
    df = build_grade_dataset(load_raw()).merge(
        load_split(), on=["source", "external_id"], how="left", validate="1:1")
    if df["split"].isna().any():
        raise ValueError("датасет и grade_split.csv разошлись, пересоздайте split --force")
    return df


def load_grade_train():
    """Train-часть датасета грейда. Задачи 2-4 пользуются только этой функцией."""
    df = _load_grade_with_split()
    return df[df["split"] == "train"].drop(columns="split").reset_index(drop=True)


def load_grade_test():
    """Test-часть. Только для src/evaluate.py, задача 5."""
    df = _load_grade_with_split()
    return df[df["split"] == "test"].drop(columns="split").reset_index(drop=True)


def main():
    parser = argparse.ArgumentParser(prog="python -m src.data")
    sub = parser.add_subparsers(dest="command", required=True)
    p_export = sub.add_parser("export", help="пересоздать сырой CSV из клона JobPulse")
    p_export.add_argument("repo", nargs="?", help="путь к клону JobPulse (иначе JOBPULSE_REPO)")
    p_split = sub.add_parser("split", help="создать grade_split.csv (один раз)")
    p_split.add_argument("--force", action="store_true", help="перезаписать существующий файл")
    args = parser.parse_args()

    if args.command == "export":
        export_raw(get_repo_path(args.repo))
        print(f"Записано в {RAW_PATH}")
    else:
        # разбиение делается один раз и коммитится: не перезаписываем без --force
        if SPLIT_PATH.exists() and not args.force:
            sys.exit(f"{SPLIT_PATH} уже существует, не перезаписываю (используйте --force)")
        sp = make_split(build_grade_dataset(load_raw()))
        sp.to_csv(SPLIT_PATH, index=False, lineterminator="\n")
        print(f"Записано в {SPLIT_PATH}: {sp['split'].value_counts().to_dict()}")


if __name__ == "__main__":
    main()
