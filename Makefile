# Every target runs inside the container; nothing here installs software on the host.

COMPOSE := docker compose
RUN     := $(COMPOSE) run --rm dev

.PHONY: help build lock shell test lint format typecheck check clean-env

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

clean-env:  ## Remove the containers and images this project created
	$(COMPOSE) down --rmi local --volumes --remove-orphans
	-docker image rm mangrove-core:dev mangrove-toolchain:dev
