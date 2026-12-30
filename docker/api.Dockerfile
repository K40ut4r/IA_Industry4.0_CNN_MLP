# MachinaIQ platform API. Models, reports and features are mounted read-only at run time (compose.yaml):
# the image holds code and pinned dependencies only, never data or trained artifacts.
ARG PYTHON_IMAGE=python:3.11.18-slim-bookworm
FROM ${PYTHON_IMAGE}

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1 \
    PYTHONPATH=/app/src \
    MACHINAIQ_STORE=/var/lib/machinaiq/evidence.sqlite \
    MACHINAIQ_RAW_DIR=/data/raw \
    HOME=/tmp \
    NUMBA_CACHE_DIR=/tmp/numba \
    MPLCONFIGDIR=/tmp/matplotlib

WORKDIR /app
COPY docker/requirements-api.txt docker/constraints.txt docker/
RUN pip install --only-binary=:all: -r docker/requirements-api.txt -c docker/constraints.txt

# Code and the configuration it reads (paths resolve from /app, as in the repository).
COPY src/machinaiq src/machinaiq
COPY params.yaml params.yaml
COPY configs configs

RUN useradd --uid 10001 --no-create-home --shell /usr/sbin/nologin machinaiq \
    && mkdir -p /var/lib/machinaiq /app/artifacts/platform /app/reports /app/data/processed /data/raw \
    && chown machinaiq /var/lib/machinaiq
USER machinaiq
VOLUME ["/var/lib/machinaiq"]
EXPOSE 8000

HEALTHCHECK --interval=10s --timeout=5s --start-period=60s --retries=12 \
    CMD python -c "import sys, urllib.request; sys.exit(urllib.request.urlopen('http://127.0.0.1:8000/health', timeout=4).status != 200)"

# One worker only: replay state lives in the process and the store is locked to it.
CMD ["python", "-m", "machinaiq.api", "--host", "0.0.0.0", "--port", "8000"]
