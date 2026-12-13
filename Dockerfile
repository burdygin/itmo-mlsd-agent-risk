FROM ghcr.io/astral-sh/uv:0.11.19 AS uv
FROM python:3.12-slim AS build
COPY --from=uv /uv /bin/uv
WORKDIR /app
ENV UV_LINK_MODE=copy UV_PYTHON_DOWNLOADS=never
COPY pyproject.toml uv.lock README.md ./
COPY src/ src/
RUN uv sync --frozen --no-default-groups --group ml --group serve --no-editable

FROM python:3.12-slim
RUN apt-get update && apt-get install -y --no-install-recommends libgomp1 \
    && apt-get clean && find /var/lib/apt/lists -type f -delete
WORKDIR /app
ENV PATH="/app/.venv/bin:${PATH}" PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 \
    RISK_CONFIG=/app/models/serving.json OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
COPY --from=build /app/.venv /app/.venv
COPY models/manifest.json models/catboost.cbm models/catboost.json models/serving.json ./models/
USER 10001:10001
EXPOSE 8001
HEALTHCHECK --interval=10s --timeout=2s --start-period=15s \
    CMD ["python", "-c", "from urllib.request import urlopen; urlopen('http://127.0.0.1:8001/readyz', timeout=1).close()"]
CMD ["uvicorn", "agent_risk.serving.risk:create_app", "--factory", "--host", "0.0.0.0", "--port", "8001", "--no-access-log"]
