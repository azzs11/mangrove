# Every target runs inside the container; nothing here installs software on the host.

COMPOSE := docker compose
RUN     := $(COMPOSE) run --rm dev

# Commit of the working tree, marked dirty when there are uncommitted changes; recorded with results.
# External tools for conformance, pinned by digest and commit.
JULIA_IMAGE := julia:1.12-bookworm@sha256:709daad7eccdb0363b080df203601988cff8c6a9581162668b76804cca407888
TROPICALNN_REV := 784f19944beb90df4f85384e7ccfdb688200251e
MICROMAMBA_IMAGE := mambaorg/micromamba:2.4-debian13-slim@sha256:10bd2dd2e7bfae77e529c76a71f4126c222d74e99b908abc6e210da9eda0f6af
CONF_DIR = runs/conformance/$(COMMIT)
CASE_TIME_LIMIT ?= 600
# Same hardening as the core container: no network, read-only root, no capabilities.
TOOL_CPUS ?= 4
TOOL_MEMORY ?= 6g
TOOL_SANDBOX := --network none --read-only --tmpfs /tmp:exec --cap-drop ALL \
	--security-opt no-new-privileges:true --pids-limit 512 \
	--cpus $(TOOL_CPUS) --memory $(TOOL_MEMORY) --memory-swap $(TOOL_MEMORY)
COMMIT := $(shell git rev-parse HEAD 2>/dev/null)$(shell git diff --quiet 2>/dev/null || echo -dirty)

# The commit of the code itself: COMMIT can be overridden to point at older results.
HEAD_COMMIT := $(shell git rev-parse HEAD 2>/dev/null)$(shell git diff --quiet 2>/dev/null || echo -dirty)

.PHONY: recording study study-smoke study-report checkpoints checkpoints-report rounding rounding-report exam exam-abcrown exam-marabou exam-grade help build lock shell data test lint format typecheck check schema bench bench-regions bench-search dist suite suite-exists conform-tropicalnn conform-splinecam conform-polypart conform-parx conform-report docs figures films tropical check-polymake conform-canonicalpoly conform-canonicalpoly-fixed lock-tropicalnn lock-splinecam lock-canonicalpoly clean-env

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

dist:  ## Build the wheel and source archive into dist/ (needs network)
	docker run --rm --cap-drop ALL --security-opt no-new-privileges:true \
		-v "$(CURDIR)":/workspace -w /workspace mangrove-toolchain:dev uv build

check: lint typecheck test  ## Everything CI runs

schema:  ## Regenerate the JSON Schema files from the pydantic models
	$(RUN) python scripts/write_schemas.py

bench:  ## Run benchmarks; results go to runs/benchmarks/ tagged with the current commit
	$(COMPOSE) run --rm -e MANGROVE_COMMIT="$(COMMIT)" dev python benchmarks/bench_restriction.py

bench-regions:  ## Train small networks and time exact region counts (long; see benchmarks/README.md)
	$(COMPOSE) run --rm -e MANGROVE_COMMIT="$(COMMIT)" dev python benchmarks/bench_regions.py

bench-search:  ## Time certified maxima against full enumeration, and ACAS Xu (needs `make data`)
	$(COMPOSE) run --rm -e MANGROVE_COMMIT="$(COMMIT)" dev python benchmarks/bench_search.py

data:  ## Download the study datasets into data/ and check their hashes (needs network)
	docker run --rm --cap-drop ALL --security-opt no-new-privileges:true \
		-v "$(CURDIR)":/workspace -w /workspace mangrove-toolchain:dev python scripts/fetch_data.py

# The study uses more cores than the default cap; the memory cap is unchanged.
STUDY_CPUS    ?= 8
STUDY_WORKERS ?= 7
STUDY_RUN := MANGROVE_CPUS=$(STUDY_CPUS) $(COMPOSE) run --rm -e MANGROVE_COMMIT="$(COMMIT)" \
	-e STUDY_WORKERS=$(STUDY_WORKERS) -e OMP_NUM_THREADS=1 -e OPENBLAS_NUM_THREADS=1

study:  ## Run the study of docs/study/protocol.md on a clean commit (hours; resumes)
	$(STUDY_RUN) dev python scripts/study_global.py
	$(STUDY_RUN) dev python scripts/study_local.py

study-smoke:  ## Exercise every study script on a tiny configuration (not a result)
	$(STUDY_RUN) -e STUDY_SMOKE=1 dev sh -c 'python scripts/study_global.py \
		&& python scripts/study_local.py && python scripts/study_report.py'

checkpoints:  ## Film every training step of the two-input networks (E2; hours; resumes)
	$(STUDY_RUN) dev python scripts/checkpoint_films.py

checkpoints-report:  ## Analyse the films as docs/study/checkpoints.md says
	$(STUDY_RUN) dev python scripts/checkpoint_films.py report

rounding:  ## Round the two-input networks and measure the damage (E3; hours; resumes)
	$(STUDY_RUN) dev python scripts/rounding_study.py

rounding-report:  ## Analyse the rounding runs as docs/study/rounding.md says
	$(STUDY_RUN) dev python scripts/rounding_study.py report

exam:  ## Write the verifier exam of docs/study/verifiers.md (ONNX, VNN-LIB, exact answers)
	$(STUDY_RUN) dev python scripts/verifier_exam.py build

exam-abcrown:  ## Sit the verifier exam with alpha-beta-CROWN on CPU (writes exam/results/abcrown, resumes)
	docker build --platform linux/amd64 -t mangrove-abcrown:dev adapters/abcrown
	mkdir -p "runs/study/$(COMMIT)/exam/results/abcrown"
	docker run --rm --platform linux/amd64 $(TOOL_SANDBOX) \
		-v "$(CURDIR)/runs/study/$(COMMIT)/exam":/exam:ro \
		-v "$(CURDIR)/runs/study/$(COMMIT)/exam/results/abcrown":/out mangrove-abcrown:dev
	$(STUDY_RUN) -e MANGROVE_CODE="$(HEAD_COMMIT)" dev python scripts/verifier_exam.py grade abcrown

exam-grade:  ## Mark both verifiers' saved answers again (use COMMIT=<commit of the exam>)
	$(STUDY_RUN) -e MANGROVE_CODE="$(HEAD_COMMIT)" dev python scripts/verifier_exam.py grade abcrown
	$(STUDY_RUN) -e MANGROVE_CODE="$(HEAD_COMMIT)" dev python scripts/verifier_exam.py grade marabou

exam-marabou:  ## Sit the verifier exam with Marabou on CPU (writes exam/results/marabou, resumes)
	docker build --platform linux/amd64 -t mangrove-marabou:dev adapters/marabou
	mkdir -p "runs/study/$(COMMIT)/exam/results/marabou"
	docker run --rm --platform linux/amd64 $(TOOL_SANDBOX) \
		-v "$(CURDIR)/runs/study/$(COMMIT)/exam":/exam:ro \
		-v "$(CURDIR)/runs/study/$(COMMIT)/exam/results/marabou":/out mangrove-marabou:dev
	$(STUDY_RUN) -e MANGROVE_CODE="$(HEAD_COMMIT)" dev python scripts/verifier_exam.py grade marabou

study-report:  ## Analyse the study runs as the protocol says; writes report.md, report.json and figures
	$(STUDY_RUN) dev python scripts/study_report.py

suite:  ## Write the conformance suite to runs/conformance/<commit>/suite
	$(COMPOSE) run --rm -e MANGROVE_COMMIT="$(COMMIT)" dev python scripts/make_suite.py

suite-exists:
	@test -f "$(CONF_DIR)/suite/suite.json" || { echo "no suite for $(COMMIT); run make suite"; exit 1; }

conform-tropicalnn: suite-exists  ## Run TropicalNN.jl on the suite, sandboxed like the core container
	docker build -t mangrove-tropicalnn:dev adapters/tropicalnn
	mkdir -p "$(CONF_DIR)/out"
	docker run --rm $(TOOL_SANDBOX) -e CASE_TIME_LIMIT=$(CASE_TIME_LIMIT) \
		-v "$(CURDIR)/$(CONF_DIR)/suite":/suite:ro -v "$(CURDIR)/$(CONF_DIR)/out":/out \
		mangrove-tropicalnn:dev

docs:  ## Build the documentation site into site/ (strict: broken links fail)
	$(COMPOSE) run --rm dev mkdocs build --strict --site-dir site

recording:  ## README images from the pictures of scripts/record_site.mjs (needs Chrome on the host)
	$(COMPOSE) run --rm dev python scripts/recording.py

figures:  ## Region figures of the trained two-input networks; writes runs/figures/<commit>
	$(COMPOSE) run --rm -e MANGROVE_COMMIT="$(COMMIT)" dev python scripts/region_figures.py

films:  ## Check films between checkpoints of trained networks against the enumerator
	$(COMPOSE) run --rm -e MANGROVE_COMMIT="$(COMMIT)" dev python scripts/film_check.py

tropical:  ## Tropical objects of the trained two-input networks; writes runs/tropical/<commit>
	$(COMPOSE) run --rm -e MANGROVE_COMMIT="$(COMMIT)" dev python scripts/tropical_objects.py

check-polymake:  ## Recompute the dual subdivisions of make tropical with Polymake (adapters/oscar)
	@test -f "runs/tropical/$(COMMIT)/polynomials.json" || { echo "no polynomials for $(COMMIT); run make tropical"; exit 1; }
	docker build -t mangrove-tropicalnn:dev adapters/tropicalnn
	docker run --rm $(TOOL_SANDBOX) --entrypoint julia \
		-v "$(CURDIR)/adapters/oscar":/check:ro \
		-v "$(CURDIR)/runs/tropical/$(COMMIT)":/in:ro -v "$(CURDIR)/runs/tropical/$(COMMIT)":/out \
		mangrove-tropicalnn:dev /check/run.jl

conform-report: suite-exists  ## Compare tool results with the oracle; writes report.json and report.md
	$(COMPOSE) run --rm -e MANGROVE_COMMIT="$(COMMIT)" dev python scripts/conformance_report.py

conform-splinecam: suite-exists  ## Run SplineCam on the suite, sandboxed like the core container
	docker build -t mangrove-splinecam:dev adapters/splinecam
	mkdir -p "$(CONF_DIR)/out"
	docker run --rm $(TOOL_SANDBOX) -e CASE_TIME_LIMIT=$(CASE_TIME_LIMIT) \
		-v "$(CURDIR)/$(CONF_DIR)/suite":/suite:ro -v "$(CURDIR)/$(CONF_DIR)/out":/out \
		mangrove-splinecam:dev

lock-splinecam:  ## Re-resolve the SplineCam adapter's explicit conda lock (needs network)
	docker run --rm --cap-drop ALL --security-opt no-new-privileges:true \
		-v "$(CURDIR)/adapters/splinecam":/adapter $(MICROMAMBA_IMAGE) \
		bash -c 'micromamba create -y -q -n lock -f /adapter/environment.yml \
			&& micromamba env export -n lock --explicit --md5 > /adapter/explicit-linux-aarch64.txt'

conform-canonicalpoly: suite-exists  ## Run canonicalpoly (GPL-3.0, separate program) on the suite
	docker build -t mangrove-canonicalpoly:dev adapters/canonicalpoly
	mkdir -p "$(CONF_DIR)/out"
	docker run --rm $(TOOL_SANDBOX) -e CASE_TIME_LIMIT=$(CASE_TIME_LIMIT) \
		-v "$(CURDIR)/$(CONF_DIR)/suite":/suite:ro -v "$(CURDIR)/$(CONF_DIR)/out":/out \
		mangrove-canonicalpoly:dev

conform-canonicalpoly-fixed: suite-exists  ## Run canonicalpoly with the two fixes in adapters/canonicalpoly/fixes.py
	docker build --build-arg VARIANT=fixed -t mangrove-canonicalpoly-fixed:dev adapters/canonicalpoly
	mkdir -p "$(CONF_DIR)/out"
	docker run --rm $(TOOL_SANDBOX) -e CASE_TIME_LIMIT=$(CASE_TIME_LIMIT) \
		-v "$(CURDIR)/$(CONF_DIR)/suite":/suite:ro -v "$(CURDIR)/$(CONF_DIR)/out":/out \
		mangrove-canonicalpoly-fixed:dev

conform-polypart: suite-exists  ## Cross-check one-hidden-layer region counts with polypart (exact)
	docker build -t mangrove-polypart:dev adapters/polypart
	mkdir -p "$(CONF_DIR)/out"
	docker run --rm $(TOOL_SANDBOX) -e CASE_TIME_LIMIT=$(CASE_TIME_LIMIT) \
		-v "$(CURDIR)/$(CONF_DIR)/suite":/suite:ro -v "$(CURDIR)/$(CONF_DIR)/out":/out \
		mangrove-polypart:dev

conform-parx: suite-exists  ## Cross-check activation regions on R^n with parx (float64, any depth)
	docker build -t mangrove-parx:dev adapters/parx
	mkdir -p "$(CONF_DIR)/out"
	docker run --rm $(TOOL_SANDBOX) -e CASE_TIME_LIMIT=$(CASE_TIME_LIMIT) \
		-v "$(CURDIR)/$(CONF_DIR)/suite":/suite:ro -v "$(CURDIR)/$(CONF_DIR)/out":/out \
		mangrove-parx:dev

lock-canonicalpoly:  ## Re-resolve the canonicalpoly adapter's explicit conda lock (needs network)
	docker run --rm --cap-drop ALL --security-opt no-new-privileges:true \
		-v "$(CURDIR)/adapters/canonicalpoly":/adapter $(MICROMAMBA_IMAGE) \
		bash -c 'micromamba create -y -q -n lock -f /adapter/environment.yml \
			&& micromamba env export -n lock --explicit --md5 > /adapter/explicit-linux-aarch64.txt'

lock-tropicalnn:  ## Re-resolve the TropicalNN.jl adapter's Manifest.toml (needs network)
	docker run --rm --cap-drop ALL --security-opt no-new-privileges:true \
		-e JULIA_DEPOT_PATH=/tmp/depot -e JULIA_PKG_PRECOMPILE_AUTO=0 \
		-v "$(CURDIR)/adapters/tropicalnn":/adapter -w /adapter $(JULIA_IMAGE) \
		julia --project=/adapter -e 'using Pkg; \
			Pkg.add(url="https://github.com/Paul-Lez/TropicalNN.jl", rev="$(TROPICALNN_REV)"); \
			Pkg.add("JSON")'

clean-env:  ## Remove the containers and images this project created
	$(COMPOSE) down --rmi local --volumes --remove-orphans
	-docker image rm mangrove-core:dev mangrove-toolchain:dev
