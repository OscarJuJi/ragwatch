FROM python:3.11-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PYTHONUTF8=1 \
    PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1

RUN useradd --create-home --uid 10001 app
WORKDIR /app

COPY pyproject.toml README.md ./
COPY src ./src
RUN pip install .

COPY config ./config
COPY prompts ./prompts
COPY data/corpus ./data/corpus
COPY eval/drift/reference.json eval/drift/reference_centroids.npy ./eval/drift/

# The named volume mounted here inherits this ownership on first use.
RUN mkdir -p /home/app/.cache/ragwatch/models && chown -R app:app /home/app/.cache
ARG RAGWATCH_RELEASE
ENV RAGWATCH_IMAGE_RELEASE=${RAGWATCH_RELEASE}
USER app

EXPOSE 8000
# Open requests get 10 s after SIGTERM; compose's stop_grace_period covers that plus the closers.
CMD ["uvicorn", "ragwatch.api.app:create_app", "--factory", "--host", "0.0.0.0", "--port", "8000", "--timeout-graceful-shutdown", "10"]
