FROM python:3.12
COPY --from=ghcr.io/astral-sh/uv:0.13.6 /uv /usr/local/bin/uv

RUN uv pip install --system torch==2.14.1 --index-url https://download.pytorch.org/whl/cu130
COPY pyproject.toml /build/
COPY src /build/src
RUN uv pip install --system "/build[walker]"
WORKDIR /opt/parallax
EXPOSE 8005
CMD ["uvicorn", "--factory", "parallax.walker.service:create_app", "--host", "0.0.0.0", "--port", "8005"]
