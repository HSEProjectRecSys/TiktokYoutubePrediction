FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1

WORKDIR /app

RUN apt-get update \
    && apt-get install --no-install-recommends -y libgomp1 \
    && rm -rf /var/lib/apt/lists/* \
    && groupadd --system app \
    && useradd --system --gid app --home-dir /app app

COPY --chown=app:app pyproject.toml README.md ./
COPY --chown=app:app src ./src
COPY --chown=app:app alembic.ini ./
COPY --chown=app:app alembic ./alembic
COPY --chown=app:app artifacts/lightgbm_tfidf.joblib ./artifacts/lightgbm_tfidf.joblib

RUN pip install --no-cache-dir .

USER app

EXPOSE 8000

CMD ["uvicorn", "tiktok_youtube_prediction.main:app", "--host", "0.0.0.0", "--port", "8000"]
