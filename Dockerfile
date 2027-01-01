FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    TZ=Asia/Shanghai \
    ALPHA_DATA_DIR=/app/data \
    DUCKDB_TEMP_DIR=/tmp/duckdb \
    DUCKDB_MEMORY_LIMIT=512MB \
    DUCKDB_THREADS=1 \
    PATH="/app/.venv/bin:$PATH"

WORKDIR /app

COPY --from=ghcr.io/astral-sh/uv:0.10.11 /uv /usr/local/bin/uv

COPY pyproject.toml uv.lock .python-version ./
RUN uv sync --frozen --no-dev

COPY src ./src

# Run as non-root. Host bind-mount ./data must be writable by uid 1000 (chown -R 1000:1000 data).
RUN useradd --create-home --uid 1000 app \
    && mkdir -p /app/data /tmp/duckdb \
    && chown -R app:app /app/data /tmp/duckdb
USER app

EXPOSE 8000

HEALTHCHECK --interval=30s --timeout=5s --start-period=15s --retries=3 \
    CMD python -c "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8000/api/v1/health', timeout=4)" || exit 1

CMD ["uvicorn", "src.web.app:app", "--host", "0.0.0.0", "--port", "8000", "--workers", "1"]
