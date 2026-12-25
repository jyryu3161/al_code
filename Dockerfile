# CPU replay only. Build context is allowlisted in .dockerignore.
FROM python:3.10-slim-bookworm@sha256:5be5aaecb962a41567bc8041f1e9e3432cb085b037fe057f9a562630b2e4b370
ENV PYTHONDONTWRITEBYTECODE=1 PIP_NO_CACHE_DIR=1 HOME=/tmp MPLCONFIGDIR=/tmp/mpl NUMBA_CACHE_DIR=/tmp/numba
RUN sed -i 's|http://deb.debian.org|https://deb.debian.org|g' /etc/apt/sources.list.d/debian.sources \
 && apt-get update \
 && apt-get install -y --no-install-recommends fontconfig fonts-liberation2 libgomp1 libxrender1 libxext6 libsm6 \
 && rm -rf /var/lib/apt/lists/*
WORKDIR /opt/aldock
COPY constraints/paper.txt ./constraints/
COPY install.sh ./
RUN ./install.sh --profile paper --installer pip --python /usr/local/bin/python
COPY paper/ ./paper/
COPY reproduce.sh ./
USER 65532:65532
ENTRYPOINT ["/opt/aldock/reproduce.sh"]
CMD ["--help"]
