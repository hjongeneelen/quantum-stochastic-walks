PYTHON ?= python

.PHONY: install test lint typecheck experiments check clean

install:
	$(PYTHON) -m pip install -e ".[dev]"

test:
	$(PYTHON) -m pytest --cov=quantum_walk --cov-report=term-missing --cov-fail-under=85

lint:
	$(PYTHON) -m ruff check src tests

typecheck:
	$(PYTHON) -m mypy src tests

experiments:
	$(PYTHON) -m quantum_walk.experiments

check: lint typecheck test

clean:
	rm -rf build dist *.egg-info .pytest_cache .mypy_cache .ruff_cache .coverage htmlcov
