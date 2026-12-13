# parx adapter. Build context: this folder.
# `import parx` refuses to load unless a julia binary is on PATH, although the exact_python finder
# used here never starts Julia. The binary is copied from the same pinned image as TropicalNN.jl's.
FROM julia:1.12-bookworm@sha256:709daad7eccdb0363b080df203601988cff8c6a9581162668b76804cca407888 AS julia

FROM python:3.12-slim-trixie@sha256:5b5fe805d367f8f5a359ded6ab2652b7f9a206453ee6ee789c0045ba6ec15016
COPY --from=julia /usr/local/julia /usr/local/julia
ENV PATH=/usr/local/julia/bin:$PATH

COPY requirements.txt /tmp/requirements.txt
RUN pip install --no-cache-dir --no-deps --require-hashes -r /tmp/requirements.txt \
 && python -c "import parx.methods.exact_python"

COPY run.py /opt/adapter/run.py
RUN useradd --uid 1000 --create-home adapter
USER adapter
ENV PYTHONDONTWRITEBYTECODE=1
ENTRYPOINT ["python", "/opt/adapter/run.py"]
