# fastapi-app image (SPEC.md section 9)
FROM python:3.11-slim

RUN apt-get update && apt-get install -y --no-install-recommends \
        gcc \
        libpq-dev \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app

COPY pyproject.toml ./

# Install third-party dependencies against a stub package first, so this layer is
# keyed only on pyproject.toml. Copying app/ before this step would invalidate it
# on every source edit and re-download ~2GB of torch (via sentence-transformers)
# for a one-line change.
RUN mkdir -p app && touch app/__init__.py \
    && pip install --no-cache-dir . \
    && rm -rf app

COPY app ./app
COPY migrations ./migrations
COPY alembic.ini ./
# Serves GET /viewer. Without this the route raises FileNotFoundError at
# request time rather than failing at build, so the page 500s in Docker while
# working fine when run natively.
COPY static ./static

RUN pip install --no-cache-dir --no-deps --force-reinstall .

EXPOSE 8000

CMD ["sh", "-c", "alembic upgrade head && python -m app.main"]
