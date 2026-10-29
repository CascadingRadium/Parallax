# syntax=docker/dockerfile:1

FROM python:3.12
COPY --from=ghcr.io/astral-sh/uv:0.13.6 /uv /usr/local/bin/uv

COPY pyproject.toml /build/
COPY src /build/src
RUN --mount=type=cache,target=/root/.cache/uv \
    uv pip install --system /build

WORKDIR /opt/parallax
EXPOSE 8000
CMD ["python", "-m", "parallax.main"]
