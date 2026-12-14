# syntax=docker/dockerfile:1.7
#
# Development and CI image. Base images are pinned by digest so a rebuild
# months later gets the same userland. Update the digests deliberately, never by tag drift.

ARG PYTHON_IMAGE=python:3.12-slim-trixie@sha256:5b5fe805d367f8f5a359ded6ab2652b7f9a206453ee6ee789c0045ba6ec15016
ARG UV_IMAGE=ghcr.io/astral-sh/uv:0.13.9@sha256:d3b601f0c7b118bc1753febf7c41cc80981df678445e0254284eecf84db79a7d

FROM ${UV_IMAGE} AS uv

# ---------------------------------------------------------------------------------------------
# toolchain: system libraries, uv and an unprivileged user; no project dependencies yet.
# Used on its own to (re)generate uv.lock, because resolving pycddlib means building it.
# ---------------------------------------------------------------------------------------------
FROM ${PYTHON_IMAGE} AS toolchain

# pycddlib publishes wheels only for Windows, so it compiles here against the system cddlib
# and GMP. libcdd-dev must provide cddlib 0.94m or later for pycddlib 3.x.
RUN apt-get update \
 && apt-get install -y --no-install-recommends build-essential libcdd-dev libgmp-dev \
 && rm -rf /var/lib/apt/lists/*

COPY --from=uv /uv /uvx /usr/local/bin/

ARG UID=1000
ARG GID=1000
RUN groupadd --gid "${GID}" dev \
 && useradd --uid "${UID}" --gid "${GID}" --create-home --shell /bin/bash dev \
 && mkdir -p /opt/venv /workspace \
 && chown dev:dev /opt/venv /workspace

# The virtual environment lives outside the bind-mounted repo, so nothing built for Linux
# ever lands in the working tree on the host.
ENV UV_PROJECT_ENVIRONMENT=/opt/venv \
    UV_PYTHON_DOWNLOADS=never \
    UV_LINK_MODE=copy \
    UV_COMPILE_BYTECODE=1 \
    PATH=/opt/venv/bin:${PATH} \
    PYTHONDONTWRITEBYTECODE=1

USER dev
WORKDIR /workspace

# ---------------------------------------------------------------------------------------------
# core: Python dependencies from uv.lock plus the project installed in editable mode.
# The editable install points at /workspace/src, which the bind mount replaces with the live
# source at run time, so code edits need no rebuild; dependency edits do.
# ---------------------------------------------------------------------------------------------
FROM toolchain AS core

COPY --chown=dev:dev pyproject.toml uv.lock README.md LICENSE ./
RUN --mount=type=cache,target=/home/dev/.cache/uv,uid=1000,gid=1000 \
    uv sync --frozen --all-extras --no-install-project

COPY --chown=dev:dev src ./src
RUN --mount=type=cache,target=/home/dev/.cache/uv,uid=1000,gid=1000 \
    uv sync --frozen --all-extras
