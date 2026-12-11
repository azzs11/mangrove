# TropicalNN.jl adapter (decision 006). Build context: this folder.
# The Julia environment is pinned by Manifest.toml, created once with `make lock-tropicalnn`.
FROM julia:1.12-bookworm@sha256:709daad7eccdb0363b080df203601988cff8c6a9581162668b76804cca407888

RUN useradd --create-home --uid 1000 dev
# Packages and their precompiled code live in a read-only depot. At run time a writable depot on
# tmpfs is stacked in front of it for logs and any late compilation.
ENV JULIA_DEPOT_PATH=/opt/depot \
    JULIA_PROJECT=/opt/adapter \
    JULIA_NUM_THREADS=1
COPY Project.toml Manifest.toml /opt/adapter/
RUN julia -e 'using Pkg; Pkg.instantiate(); Pkg.precompile(); using TropicalNN, JSON' \
    && chmod -R a+rX /opt/depot /opt/adapter
COPY run.jl /opt/adapter/run.jl

USER dev
ENV JULIA_DEPOT_PATH=/tmp/depot:/opt/depot
ENTRYPOINT ["julia", "/opt/adapter/run.jl"]
