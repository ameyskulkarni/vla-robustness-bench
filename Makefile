# Short, documented aliases for the commands used in every phase.
# Run `make` or `make help` to list them. Recipes must be indented with a tab.

.DEFAULT_GOAL := help
.PHONY: help lint format test check-env

help:  ## List the available targets
	@grep -E '^[a-zA-Z_-]+:.*## ' $(MAKEFILE_LIST) | awk -F ':.*## ' '{printf "  %-12s %s\n", $$1, $$2}'

lint:  ## Check formatting, lint rules and types (changes nothing)
	ruff format --check .
	ruff check .
	mypy

format:  ## Rewrite files: apply ruff formatting and safe lint fixes
	ruff format .
	ruff check --fix .

test:  ## Run the fast unit tests (no GPU or simulator needed)
	pytest

check-env:  ## Verify Python, GPU, LeRobot, MUJOCO_GL and libero
	python scripts/check_env.py
