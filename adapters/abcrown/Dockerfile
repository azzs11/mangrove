# α,β-CROWN adapter for the verifier exam. Build context: this folder.
# The tool's own uv.lock pins its environment; the CPU extra avoids every CUDA wheel. The image is
# linux/amd64: the locked vnnlib 1.0.2 has no wheel or source for linux/arm64, so on Apple silicon
# it runs under emulation (slower; the results are those of a native x86-64 machine).
FROM --platform=linux/amd64 python:3.11-slim-trixie@sha256:7032841967d07aa3353905945dc186901c89b6b319c61425f4439f677a4a8a34

ARG COMMIT=f01755042beff35d4937445afe20c93de8e55895
RUN apt-get update \
 && apt-get install -y --no-install-recommends git ca-certificates build-essential \
 && rm -rf /var/lib/apt/lists/*
COPY --from=ghcr.io/astral-sh/uv:0.13.9@sha256:d3b601f0c7b118bc1753febf7c41cc80981df678445e0254284eecf84db79a7d /uv /usr/local/bin/uv
RUN git clone https://github.com/Verified-Intelligence/alpha-beta-CROWN.git /opt/abcrown \
 && cd /opt/abcrown && git checkout $COMMIT && git submodule update --init --recursive \
 && UV_PROJECT_ENVIRONMENT=/opt/venv uv sync --frozen --extra cpu --no-dev \
 && chmod -R a+rX /opt/abcrown /opt/venv

COPY config.yaml run.py /opt/adapter/
RUN useradd --uid 1000 --create-home adapter
USER adapter
ENV PATH=/opt/venv/bin:$PATH PYTHONDONTWRITEBYTECODE=1
ENTRYPOINT ["python", "/opt/adapter/run.py"]
