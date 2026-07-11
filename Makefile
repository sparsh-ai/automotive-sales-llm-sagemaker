.PHONY: build check lint serve-demo setup test typecheck validate-data

setup:
	python -m pip install -e '.[dev]'

lint:
	python -m ruff check src tests

typecheck:
	python -m mypy src

test:
	python -m pytest -q

validate-data:
	python -m automotive_sales_llm.data validate --input data/processed

build:
	python -m build

check: lint typecheck test validate-data build

serve-demo:
	python -m http.server 8765 --directory demo
