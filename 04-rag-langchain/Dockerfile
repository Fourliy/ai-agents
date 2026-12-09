FROM python:3.14-slim

COPY --from=ghcr.io/astral-sh/uv:latest /uv /uvx /bin/
WORKDIR /app
COPY pyproject.toml uv.lock ./
COPY src ./src
COPY data ./data
RUN uv sync --frozen --no-dev

CMD ["uv", "run", "python", "-m", "assistant.main"]
