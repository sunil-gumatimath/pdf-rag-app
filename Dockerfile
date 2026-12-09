FROM ghcr.io/astral-sh/uv:0.9.25-python3.14-bookworm-slim

WORKDIR /app
ENV UV_COMPILE_BYTECODE=1 UV_LINK_MODE=copy

COPY pyproject.toml uv.lock .python-version ./
RUN uv sync --frozen --no-install-project

COPY . .
RUN uv sync --frozen

# Run unprivileged. Fixed uid/gid 10001 so an existing uploads volume
# can be chowned once: docker run --rm -v pdf-rag_uploads:/app/uploads <any-image> chown -R 10001:10001 /app/uploads
RUN groupadd --gid 10001 app \
    && useradd --uid 10001 --gid app --no-create-home app \
    && mkdir -p /app/uploads \
    && chown -R app:app /app
USER app

ENV PATH="/app/.venv/bin:$PATH"
EXPOSE 8000

CMD ["uvicorn", "main:app", "--host", "0.0.0.0", "--port", "8000"]
