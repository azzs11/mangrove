# canonicalpoly adapter (decision 006). Build context: this folder. GPL-3.0: see LICENSE-NOTICE.
FROM mambaorg/micromamba:2.4-debian13-slim@sha256:10bd2dd2e7bfae77e529c76a71f4126c222d74e99b908abc6e210da9eda0f6af

COPY --chown=$MAMBA_USER:$MAMBA_USER explicit-linux-aarch64.txt /tmp/explicit.txt
RUN micromamba install -y -n base -f /tmp/explicit.txt && micromamba clean -a -y

ADD --checksum=sha256:6fe733bb889f677f9d86999be54a5a9a46dae446f1104afd3c68b18696fef488 \
    https://github.com/mmasden/canonicalpoly/archive/4127d6e0a203092fd47f6056c87d904816f1175a.tar.gz \
    /opt/canonicalpoly.tar.gz
USER root
RUN mkdir /opt/canonicalpoly \
    && tar -xzf /opt/canonicalpoly.tar.gz -C /opt/canonicalpoly --strip-components=1 \
    && rm /opt/canonicalpoly.tar.gz && chmod -R a+rX /opt/canonicalpoly
# VARIANT=fixed applies fixes.py (two bugs found by the harness); the default runs it as published.
ARG VARIANT=published
COPY fixes.py /opt/adapter/fixes.py
RUN if [ "$VARIANT" = fixed ]; then /opt/conda/bin/python /opt/adapter/fixes.py /opt/canonicalpoly/polyhedra/cx.py; fi
COPY run.py /opt/adapter/run.py
USER $MAMBA_USER

ENV PYTHONPATH=/opt/canonicalpoly \
    MPLCONFIGDIR=/tmp/matplotlib \
    MPLBACKEND=Agg \
    CANONICALPOLY_REVISION=4127d6e0a203092fd47f6056c87d904816f1175a \
    CANONICALPOLY_VARIANT=$VARIANT
ENTRYPOINT ["/usr/local/bin/_entrypoint.sh", "python", "/opt/adapter/run.py"]
