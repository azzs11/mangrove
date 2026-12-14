# Marabou adapter for the verifier exam. Build context: this folder.
# maraboupy 2.0.0 ships x86-64 wheels only, so on Apple silicon the image runs under emulation;
# the answers are those of a native x86-64 machine. Every wheel is pinned by hash.
FROM --platform=linux/amd64 python:3.11-slim-trixie@sha256:7032841967d07aa3353905945dc186901c89b6b319c61425f4439f677a4a8a34

COPY requirements.txt /opt/adapter/
RUN python -m venv /opt/venv \
 && /opt/venv/bin/pip install --no-cache-dir --require-hashes --only-binary :all: -r /opt/adapter/requirements.txt
COPY run.py solve.py /opt/adapter/
RUN useradd --uid 1000 --create-home adapter
USER adapter
ENV PATH=/opt/venv/bin:$PATH PYTHONDONTWRITEBYTECODE=1
ENTRYPOINT ["python", "/opt/adapter/run.py"]
