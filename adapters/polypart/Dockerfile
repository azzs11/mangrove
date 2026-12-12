# polypart adapter (decisions 002 and 006). Build context: this folder.
FROM python:3.12-slim-trixie@sha256:5b5fe805d367f8f5a359ded6ab2652b7f9a206453ee6ee789c0045ba6ec15016

RUN apt-get update \
 && apt-get install -y --no-install-recommends build-essential libcdd-dev libgmp-dev \
 && rm -rf /var/lib/apt/lists/*

COPY requirements.txt /tmp/requirements.txt
RUN pip install --no-cache-dir --no-deps --require-hashes -r /tmp/requirements.txt

COPY run.py /opt/adapter/run.py
RUN useradd --uid 1000 --create-home adapter
USER adapter
ENV PYTHONDONTWRITEBYTECODE=1
ENTRYPOINT ["python", "/opt/adapter/run.py"]
