FROM python:3.11-slim

WORKDIR /app

COPY pyproject.toml requirements.txt ./
COPY config ./config
COPY src ./src
COPY tests ./tests

ENV PYTHONPATH=/app/src \
    PYTHONUNBUFFERED=1 \
    ICESTORAGE_DB_PATH=/app/data/bms_wal.sqlite3

RUN mkdir -p /app/data

EXPOSE 8000

CMD ["python3", "-m", "icestorage_chiller_inv.cli", "serve", "--host", "0.0.0.0", "--port", "8000"]
