.PHONY: setup data test test-fast lint format

setup:
	uv sync

data:
	uv run python -m liftlens.data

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
