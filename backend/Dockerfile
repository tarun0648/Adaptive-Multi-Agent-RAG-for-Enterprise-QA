# Phase 1 image: correct and small enough, not yet optimised.
# Phase 11 replaces this with a multi-stage build that bakes the embedding and
# reranker weights into a layer so container start does not download ~500MB.
FROM python:3.11-slim AS runtime

ENV PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1

WORKDIR /app

# Copy metadata before source so a source-only change does not invalidate the
# dependency layer.
COPY pyproject.toml README.md ./
COPY src ./src

RUN pip install --no-cache-dir . \
    && useradd --create-home --uid 10001 argus \
    # Both of these are named-volume mount points. Docker gives an empty volume
    # the ownership of the directory it covers, so they must exist and belong to
    # the non-root user *before* the volume is attached -- otherwise the mount
    # lands as root-owned and the process cannot write to it.
    && mkdir -p /app/var/documents /home/argus/.cache/huggingface \
    && chown -R argus:argus /app /home/argus

USER argus

# sentence-transformers reads HF_HOME for its model cache; setting it here means
# the path is the same whether the container runs the API or the worker.
ENV HF_HOME=/home/argus/.cache/huggingface

EXPOSE 8000

# python:3.11-slim has no curl or wget; stdlib is the dependency-free option.
HEALTHCHECK --interval=10s --timeout=5s --start-period=20s --retries=5 \
    CMD python -c "import urllib.request,sys; sys.exit(0 if urllib.request.urlopen('http://127.0.0.1:8000/health', timeout=3).status==200 else 1)"

CMD ["uvicorn", "argus.main:create_app", "--factory", "--host", "0.0.0.0", "--port", "8000"]
