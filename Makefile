# Единый запуск проекта. Список целей: make help
PY ?= .venv/bin/python
# ClearMetadataPreprocessor убирает метки времени выполнения, чтобы ноутбуки не менялись в git на пустом месте
JUPYTER_EXEC = $(PY) -m jupyter nbconvert --to notebook --execute --inplace --ClearMetadataPreprocessor.enabled=True

.DEFAULT_GOAL := help
.PHONY: help setup all notebooks test clean

help: ## Показать список целей
	@grep -E '^[a-z]+:.*## ' $(MAKEFILE_LIST) | awk -F':.*## ' '{printf "  make %-10s %s\n", $$1, $$2}'

setup: ## Создать .venv (Python 3.12) и поставить точные версии из requirements-lock.txt
	python3.12 -m venv .venv
	.venv/bin/pip install -r requirements-lock.txt

all: ## Весь пайплайн: CV грейда, оценка на test, интерпретация, зарплата (около 30 секунд)
	$(PY) -m src.train_grade all
	$(PY) -m src.evaluate
	$(PY) -m src.evaluate interpret
	$(PY) -m src.salary all

notebooks: ## Выполнить оба ноутбука (после make all)
	$(JUPYTER_EXEC) notebooks/01_eda.ipynb
	$(JUPYTER_EXEC) notebooks/02_results.ipynb

test: ## Запустить тесты
	$(PY) -m pytest -q

clean: ## Удалить models/ и catboost_info (отчёты в reports/ не трогаем)
	rm -rf models catboost_info
