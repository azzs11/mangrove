# SplineCam adapter (decision 006). Build context: this folder.
# The conda environment is pinned by explicit-linux-aarch64.txt (URLs and hashes), created with
# `make lock-splinecam`; SplineCam's source is fetched at a fixed commit and checked by hash.
FROM mambaorg/micromamba:2.4-debian13-slim@sha256:10bd2dd2e7bfae77e529c76a71f4126c222d74e99b908abc6e210da9eda0f6af

COPY --chown=$MAMBA_USER:$MAMBA_USER explicit-linux-aarch64.txt /tmp/explicit.txt
RUN micromamba install -y -n base -f /tmp/explicit.txt && micromamba clean -a -y

ADD --checksum=sha256:9c0d1db288a6841eba942f2282f68e431706196527af249fe45b13da1f4193c6 \
    https://github.com/AhmedImtiazPrio/splinecam/archive/8b1bea1067ed4161b058f60bf7a820cc2091bbc3.tar.gz \
    /opt/splinecam.tar.gz
USER root
RUN mkdir /opt/splinecam && tar -xzf /opt/splinecam.tar.gz -C /opt/splinecam --strip-components=1 \
    && rm /opt/splinecam.tar.gz && chmod -R a+rX /opt/splinecam
COPY run.py /opt/adapter/run.py
USER $MAMBA_USER

ENV PYTHONPATH=/opt/splinecam \
    MPLCONFIGDIR=/tmp/matplotlib \
    XDG_CACHE_HOME=/tmp/cache \
    SPLINECAM_REVISION=8b1bea1067ed4161b058f60bf7a820cc2091bbc3
ENTRYPOINT ["/usr/local/bin/_entrypoint.sh", "python", "/opt/adapter/run.py"]
