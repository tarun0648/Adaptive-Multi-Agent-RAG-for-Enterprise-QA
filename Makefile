# ARGUS -- developer entry points.
# Every command here is expected to work from a clean clone on a machine with
# only Docker and uv installed.

SHELL := /bin/bash
.DEFAULT_GOAL := help

COMPOSE      := docker compose -f infra/docker-compose.yml
COMPOSE_TEST := docker compose -f infra/docker-compose.test.yml
PY           := backend/.venv/bin/python

.PHONY: help install up down logs ps test test-up test-down lint fmt typecheck check \
        migrate seed eval clean

help:  ## Show this help
	@grep -hE '^[a-zA-Z_-]+:.*?## ' $(MAKEFILE_LIST) \
		| awk 'BEGIN {FS = ":.*?## "}; {printf "  \033[36m%-14s\033[0m %s\n", $$1, $$2}'

install:  ## Create the backend virtualenv and install dependencies
	cd backend && uv venv --python 3.11 && uv pip install -e ".[dev]"
	cd backend && ../$(PY) -m pre_commit install || true

up:  ## Start the development stack (MySQL, Redis, Qdrant, API)
	$(COMPOSE) up -d --build
	@echo "Waiting for services to report healthy..."
	@for i in $$(seq 1 60); do \
		if [ "$$($(COMPOSE) ps --format '{{.Health}}' | grep -c healthy)" -ge 4 ]; then \
			echo "All services healthy."; $(COMPOSE) ps; exit 0; fi; \
		sleep 5; \
	done; \
	echo "Timed out waiting for health."; $(COMPOSE) ps; exit 1

down:  ## Stop the development stack (volumes preserved)
	$(COMPOSE) down

logs:  ## Tail the API logs
	$(COMPOSE) logs -f api

ps:  ## Show the development stack status
	$(COMPOSE) ps

test-up:  ## Start the ephemeral test stack
	$(COMPOSE_TEST) up -d
	@echo "Waiting for the test stack..."
	@for i in $$(seq 1 40); do \
		if [ "$$($(COMPOSE_TEST) ps --format '{{.Health}}' | grep -c healthy)" -ge 3 ]; then \
			echo "Test stack ready."; exit 0; fi; \
		sleep 3; \
	done; \
	echo "Test stack did not become healthy."; $(COMPOSE_TEST) ps; exit 1

test-down:  ## Stop and remove the ephemeral test stack
	$(COMPOSE_TEST) down -v

test: test-up  ## Run the full test suite with coverage
	cd backend && .venv/bin/python -m pytest -v --cov=src/argus --cov-report=term-missing \
		--cov-report=xml --cov-fail-under=80

lint:  ## Run ruff (lint only, no changes)
	cd backend && .venv/bin/ruff check .
	cd backend && .venv/bin/ruff format --check .

fmt:  ## Format the code with ruff
	cd backend && .venv/bin/ruff format .
	cd backend && .venv/bin/ruff check . --fix

typecheck:  ## Run mypy --strict over src/
	cd backend && .venv/bin/mypy --strict src/

check: lint typecheck test  ## Everything CI runs

# --- Not implemented yet ----------------------------------------------------
# These fail loudly rather than silently succeeding. A no-op `make migrate`
# would be indistinguishable from a working one, which is exactly the kind of
# thing that hides for three phases.

migrate:  ## (Phase 2) Apply Alembic migrations
	@echo "make migrate is not implemented yet."
	@echo "Alembic and the schema arrive in Phase 2; there is nothing to migrate."
	@exit 1

seed:  ## (Phase 2) Seed demo organisation and business data
	@echo "make seed is not implemented yet."
	@echo "Seeding arrives in Phase 2, after the schema exists."
	@exit 1

eval:  ## (Phase 8) Run the evaluation harness
	@echo "make eval is not implemented yet."
	@echo "The evaluation harness and its dataset arrive in Phase 8."
	@echo "No ARGUS evaluation number exists yet -- do not report one."
	@exit 1

clean:  ## Remove caches and build artefacts
	find . -type d -name __pycache__ -prune -exec rm -rf {} +
	rm -rf backend/.pytest_cache backend/.mypy_cache backend/.ruff_cache \
		backend/.coverage backend/coverage.xml backend/htmlcov
