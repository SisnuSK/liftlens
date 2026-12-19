.PHONY: setup data abtest test test-fast lint format

setup:
	uv sync

data:
	uv run python -m liftlens.data

abtest:
	uv run python -m liftlens.pipeline abtest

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
