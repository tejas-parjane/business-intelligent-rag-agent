# Business Intelligence RAG agent - developer entry points.
#
# The interpreter path is detected per-platform, but the recipes use a POSIX
# shell (rm/find). On Windows run these from Git Bash or WSL; otherwise invoke the
# commands directly, e.g. `.venv\Scripts\python.exe -m pytest`.

VENV   ?= .venv
UV     ?= uv
COMPOSE ?= docker compose

ifeq ($(OS),Windows_NT)
VENV_PYTHON = $(VENV)/Scripts/python.exe
else
VENV_PYTHON = $(VENV)/bin/python
endif

.DEFAULT_GOAL := help
.PHONY: help install install-dev db-init db-seed db-check ingest ingest-tables \
        ask search serve demo eval test test-fast lint fmt format typecheck check \
        clean reset docker-build docker-up docker-down

help: ## Show this help
	@grep -hE '^[a-zA-Z_-]+:.*## ' $(MAKEFILE_LIST) \
		| sed -e 's/:[^#]*## /\t/' \
		| awk -F'\t' '{printf "  %-18s %s\n", $$1, $$2}'

install: ## Create the virtualenv and install runtime dependencies
	$(UV) venv $(VENV)
	$(UV) pip install --python $(VENV_PYTHON) -r requirements.txt
	$(UV) pip install --python $(VENV_PYTHON) -e .

install-dev: ## Install runtime + development dependencies
	$(UV) venv $(VENV)
	$(UV) pip install --python $(VENV_PYTHON) -r requirements.txt -r requirements-dev.txt
	$(UV) pip install --python $(VENV_PYTHON) -e .

db-init: ## Create schemas, tables, indexes and the pgvector extension
	$(VENV_PYTHON) -m app db init

db-seed: ## Load the simulated business replica fixtures
	$(VENV_PYTHON) -m app db seed

db-check: ## Verify connectivity and the pgvector extension
	$(VENV_PYTHON) -m app db check

ingest: ## Ingest documents (DOCS_PATH=..., default data/docs)
	$(VENV_PYTHON) -m app ingest docs $(if $(DOCS_PATH),$(DOCS_PATH),data/docs)

ingest-tables: ## Vectorize business table rows so individual rows become citable
	$(VENV_PYTHON) -m app ingest tables $(if $(TABLES),$(foreach t,$(TABLES),--table $(t)),)

serve: ## Run the FastAPI server
	$(VENV_PYTHON) -m app serve

ask: ## Ask a question end to end: make ask Q="..."
	$(VENV_PYTHON) -m app ask "$(Q)"

search: ## Search the knowledge base only: make search Q="..."
	$(VENV_PYTHON) -m app search "$(Q)"

demo: ## Start the API locally for the static client in web/
	$(VENV_PYTHON) -m app serve --reload

eval: ## Evaluate retrieval and generation quality (LLM=1 for judged metrics)
	$(VENV_PYTHON) -m app eval $(if $(LLM),--llm,)

test: ## Run the full test suite
	$(VENV_PYTHON) -m pytest

test-fast: ## Run the test suite, stopping at the first failure
	$(VENV_PYTHON) -m pytest -x -q

lint: ## Lint with Ruff (check only)
	$(VENV_PYTHON) -m ruff check app tests

fmt: ## Lint and format with Ruff (writes changes)
	$(VENV_PYTHON) -m ruff check app tests --fix
	$(VENV_PYTHON) -m ruff format app tests

format: ## Format with Ruff only (writes changes)
	$(VENV_PYTHON) -m ruff format app tests

typecheck: ## Type-check with mypy
	$(VENV_PYTHON) -m mypy app

check: lint typecheck test ## Run lint, typecheck and tests

clean: ## Remove caches and build artefacts
	rm -rf .pytest_cache .ruff_cache .mypy_cache *.egg-info build dist
	find . -path ./.venv -prune -o -name __pycache__ -type d -print0 | xargs -0 rm -rf

reset: ## Delete all documents, embeddings and query logs (destructive)
	$(VENV_PYTHON) -m app ops reset

docker-build: ## Build the container image
	$(COMPOSE) build

docker-up: ## Start the full stack (PostgreSQL/pgvector + API)
	$(COMPOSE) up -d

docker-down: ## Stop the stack
	$(COMPOSE) down
