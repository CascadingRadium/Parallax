# syntax=docker/dockerfile:1

FROM python:3.12
COPY --from=ghcr.io/astral-sh/uv:0.13.6 /uv /usr/local/bin/uv

COPY pyproject.toml /build/
COPY src /build/src
RUN uv pip install --system /build
RUN python -m nltk.downloader -d /usr/local/share/nltk_data wordnet
COPY src/parallax/prompts /opt/prompts
WORKDIR /opt/parallax
EXPOSE 8000
CMD ["uvicorn", "--factory", "parallax.app:create_app", "--host", "0.0.0.0", "--port", "8000"]
