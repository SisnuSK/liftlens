.PHONY: setup data abtest models policy threeway report app all test test-fast lint format

setup:
	uv sync

data:
	uv run python -m liftlens.data

abtest:
	uv run python -m liftlens.pipeline abtest

models:
	uv run python -m liftlens.pipeline models

policy:
	uv run python -m liftlens.pipeline policy

threeway:
	uv run python -m liftlens.pipeline threeway

report:
	uv run python -m liftlens.report

app:
	uv run streamlit run app/streamlit_app.py

all: data abtest models policy threeway report

test:
	uv run pytest

test-fast:
	uv run pytest -m "not slow"

lint:
	uv run ruff check .
	uv run ruff format --check .

format:
	uv run ruff check --fix .
	uv run ruff format .
