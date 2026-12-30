# MachinaIQ dashboard: a client of the API. It has no model, data or ML dependency.
ARG PYTHON_IMAGE=python:3.11.18-slim-bookworm
FROM ${PYTHON_IMAGE}

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1 \
    PYTHONPATH=/app/src \
    MACHINAIQ_API_URL=http://api:8000 \
    STREAMLIT_BROWSER_GATHER_USAGE_STATS=false \
    HOME=/tmp

WORKDIR /app
COPY docker/requirements-dashboard.txt docker/constraints.txt docker/
RUN pip install --only-binary=:all: -r docker/requirements-dashboard.txt -c docker/constraints.txt

# Only the package marker and the dashboard: serving, models and pipelines are not in this image.
COPY src/machinaiq/__init__.py src/machinaiq/__init__.py
COPY src/machinaiq/dashboard src/machinaiq/dashboard
# Light and dark themes (Settings menu in the app); bundled fonts only, no external requests.
COPY .streamlit/config.toml .streamlit/config.toml

RUN useradd --uid 10002 --no-create-home --shell /usr/sbin/nologin dashboard
USER dashboard
EXPOSE 8501

HEALTHCHECK --interval=10s --timeout=5s --start-period=30s --retries=12 \
    CMD python -c "import sys, urllib.request; sys.exit(urllib.request.urlopen('http://127.0.0.1:8501/_stcore/health', timeout=4).status != 200)"

CMD ["streamlit", "run", "src/machinaiq/dashboard/app.py", "--server.address", "0.0.0.0", "--server.port", "8501", \
     "--server.headless", "true", "--browser.gatherUsageStats", "false"]
