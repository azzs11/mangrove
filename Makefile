# Every target runs inside the container; nothing here installs software on the host.

COMPOSE := docker compose
RUN     := $(COMPOSE) run --rm dev

# Commit of the working tree, marked dirty when there are uncommitted changes; recorded with results.
COMMIT := $(shell git rev-parse HEAD 2>/dev/null)$(shell git diff --quiet 2>/dev/null || echo -dirty)

.PHONY: help build lock shell test lint format typecheck check schema bench bench-regions clean-env

help:  ## List targets
	@grep -E '^[a-z-]+:.*##' $(MAKEFILE_LIST) | awk -F':.*## ' '{printf "  %-10s %s\n", $$1, $$2}'

build:  ## Build the development image
	$(COMPOSE) build dev

lock:  ## Re-resolve uv.lock (needs network; builds pycddlib to read its metadata)
	docker build --target toolchain -t mangrove-toolchain:dev .
	docker run --rm --cap-drop ALL --security-opt no-new-privileges:true \
		-v "$(CURDIR)":/workspace -w /workspace mangrove-toolchain:dev uv lock

shell:  ## Open a shell in the container
	$(RUN) bash

test:  ## Run the test suite
	$(RUN) pytest

lint:  ## Lint and check formatting
	$(RUN) ruff check .
	$(RUN) ruff format --check .

format:  ## Apply formatting and safe lint fixes
	$(RUN) ruff format .
	$(RUN) ruff check --fix .

typecheck:  ## Strict type check
	$(RUN) mypy

check: lint typecheck test  ## Everything CI runs

schema:  ## Regenerate the JSON Schema files from the pydantic models
	$(RUN) python scripts/write_schemas.py

bench:  ## Run benchmarks; results go to runs/benchmarks/ tagged with the current commit
	$(COMPOSE) run --rm -e MANGROVE_COMMIT="$(COMMIT)" dev python benchmarks/bench_restriction.py

bench-regions:  ## Train small networks and time exact region counts (long; see benchmarks/README.md)
	$(COMPOSE) run --rm -e MANGROVE_COMMIT="$(COMMIT)" dev python benchmarks/bench_regions.py

clean-env:  ## Remove the containers and images this project created
	$(COMPOSE) down --rmi local --volumes --remove-orphans
	-docker image rm mangrove-core:dev mangrove-toolchain:dev
