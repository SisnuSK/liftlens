.PHONY: setup data abtest models policy test test-fast lint format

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
