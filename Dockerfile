FROM python:3.11-slim

WORKDIR /app

# build-essential is kept for wheels that still compile (xgboost/numpy fall back
# to source on some platforms); the Toolbox binary and its curl/wget fetch are
# gone along with the database.
RUN apt-get update && \
    apt-get install -y --no-install-recommends \
        gcc build-essential && \
    rm -rf /var/lib/apt/lists/*

# Copy project
COPY . .

# Install uv + dependency sync
RUN pip install uv
RUN uv sync --frozen

ENV PATH="/app/.venv/bin:$PATH"

EXPOSE 8000 7860

CMD ["bash", "-c", "echo 'Use docker-compose to run'"]
