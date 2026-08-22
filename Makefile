# ARGUS -- developer entry points.
# Every command here is expected to work from a clean clone on a machine with
# only Docker and uv installed.

SHELL := /bin/bash
.DEFAULT_GOAL := help

COMPOSE      := docker compose -f infra/docker-compose.yml
COMPOSE_TEST := docker compose -f infra/docker-compose.test.yml
PY           := backend/.venv/bin/python

.PHONY: help install up down logs logs-worker ps test test-up test-down lint fmt \
        typecheck check migrate migrate-down db-reset seed seed-verify corpus \
        devset bench worker eval clean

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

logs-worker:  ## Tail the ingestion worker logs
	$(COMPOSE) logs -f worker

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

# --- Database ---------------------------------------------------------------
# These run against whatever ARGUS_DATABASE__* points at, which is the dev stack
# by default. Set the variables (or use a .env) to target something else.

migrate:  ## Apply Alembic migrations up to head
	cd backend && .venv/bin/alembic upgrade head

migrate-down:  ## Roll every migration back to base (destroys all data)
	cd backend && .venv/bin/alembic downgrade base

db-reset:  ## Drop every table and trigger (refuses non-dev database names)
	cd backend && .venv/bin/python scripts/db_reset.py

seed: migrate  ## Load deterministic demo data (truncates the seeded tables first)
	cd backend && .venv/bin/python scripts/seed.py

seed-verify:  ## Prove the seed is deterministic across three fresh runs
	@cd backend && \
		a=$$(.venv/bin/python scripts/seed.py --verify) && \
		b=$$(.venv/bin/python scripts/seed.py --verify) && \
		c=$$(.venv/bin/python scripts/seed.py --verify) && \
		echo "run 1: $$a" && echo "run 2: $$b" && echo "run 3: $$c" && \
		if [ "$$a" = "$$b" ] && [ "$$b" = "$$c" ]; then \
			echo "Seed is deterministic."; \
		else \
			echo "SEED IS NOT DETERMINISTIC"; exit 1; \
		fi

# --- Retrieval ---------------------------------------------------------------

corpus:  ## Fetch the public-domain benchmark corpus (checksummed)
	cd backend && .venv/bin/python scripts/fetch_corpus.py

devset: corpus  ## Rebuild and validate the retrieval development query set
	cd backend && .venv/bin/python scripts/build_retrieval_devset.py

bench: devset  ## Benchmark every retrieval configuration and write JSON
	cd backend && .venv/bin/python scripts/bench_retrieval.py

worker:  ## Run the ingestion worker in the foreground (for debugging)
	cd backend && .venv/bin/python -m argus.ingestion.worker

# --- Not implemented yet ----------------------------------------------------
# Fails loudly rather than silently succeeding. A no-op `make eval` would be
# indistinguishable from a working one, which is exactly the kind of thing that
# hides for three phases.

eval:  ## (Phase 8) Run the evaluation harness
	@echo "make eval is not implemented yet."
	@echo "The evaluation harness and its dataset arrive in Phase 8."
	@echo "No ARGUS evaluation number exists yet -- do not report one."
	@exit 1

clean:  ## Remove caches and build artefacts
	find . -type d -name __pycache__ -prune -exec rm -rf {} +
	rm -rf backend/.pytest_cache backend/.mypy_cache backend/.ruff_cache \
		backend/.coverage backend/coverage.xml backend/htmlcov
